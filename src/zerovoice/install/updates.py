"""Components & Updates service (Phase 6H-B): status, verification, updates and relocation for an installed copy.

Rules: only validated combinations (deps/combos.json, or a release feed's combos) are ever installed; upstream
versions are shown for information only. Every change is staged next to the active copy, validated, then swapped in
with the old copy kept until validation passes — failures, cancels and crashes roll back. Model files are never
written in place (shared hard links stay intact): staged copies get new directory entries. No user data, paths or
identifiers are sent in any request (only public package / model names; generic User-Agent).
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from .. import components as C
from . import downloader as D
from . import engine as E
from . import ffmpeg as F
from . import hardware as H

UA = {"User-Agent": "ZeroVoiceSetup/1.0"}
KEY_PACKAGES = {"app": ["pyside6-essentials", "numpy", "soundfile"], "qwen3tts": ["torch", "transformers", "qwen-tts"],
                "whisper": ["faster-whisper", "ctranslate2"]}
SOURCES = Path(__file__).with_name("release_sources.json")
NO_WINDOW = 0x08000000


class UpdateError(Exception):
    pass


def _rmtree(p: Path, tries: int = 25):
    """Remove a staging folder; a just-stopped installer process may still hold files for a moment."""
    import time
    for _ in range(tries):
        shutil.rmtree(p, ignore_errors=True)
        if not Path(p).exists():
            return
        time.sleep(0.2)


# ------------------------------------------------------------------ settings, feeds, combos
def options(app: Path) -> tuple[E.Options, dict]:
    st = C.install_state(app)
    if not st:
        raise UpdateError("This is not an installation made by Zero Voice Setup; components are managed manually here.")
    return E.Options(**{k: v for k, v in st["options"].items() if k in E.Options.__dataclass_fields__}), st


def settings_path(cfg: Path) -> Path:
    return Path(cfg) / "updates.json"


def load_settings(cfg: Path) -> dict:
    base = {"channel": "stable", "notify": False, "offline": False, "package_cache": "",
            "feeds": json.loads(SOURCES.read_text(encoding="utf-8"))["feeds"]}
    f = settings_path(cfg)
    if f.is_file():
        base.update(json.loads(f.read_text(encoding="utf-8")))
    return base


def save_settings(cfg: Path, s: dict):
    Path(cfg).mkdir(parents=True, exist_ok=True)
    settings_path(cfg).write_text(json.dumps(s, indent=1), encoding="utf-8")


def _get_json(url: str, timeout=20) -> dict:
    D._check_url(url)
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def load_feed(src: str, offline: bool = False) -> dict:
    """A release feed: HTTPS URL (online only), or a local file / folder (feed.json) for offline distribution."""
    if not src:
        return {}
    if src.startswith(("https://", "http://")):
        if offline:
            return {}
        feed = _get_json(src)
    else:
        p = Path(src)
        feed = json.loads(((p / "feed.json") if p.is_dir() else p).read_text(encoding="utf-8"))
        feed["_base"] = str(p if p.is_dir() else p.parent)
    if feed.get("schema") != "zerovoice.release-feed/1":
        raise UpdateError("Not a Zero Voice release feed.")
    return feed


def combos(app: Path, feed: dict | None = None) -> list[dict]:
    f = Path(app) / "deps" / "combos.json"
    out = json.loads(f.read_text(encoding="utf-8"))["combos"] if f.is_file() else []
    known = {c["id"] for c in out}
    out += [c for c in (feed or {}).get("combos", []) if c["id"] not in known]
    return out


def _channels(channel: str) -> set[str]:
    return {"stable"} if channel == "stable" else {"stable", "experimental"}


# ------------------------------------------------------------------ status
def env_versions(py: Path, pkgs: list[str]) -> dict:
    if not Path(py).is_file():
        return {}
    code = ("import json;from importlib import metadata as m\nout={}\nfor p in %r:\n try: out[p]=m.version(p)\n"
            " except m.PackageNotFoundError: pass\nprint(json.dumps(out))") % (pkgs,)
    r = subprocess.run([str(py), "-I", "-c", code], capture_output=True, text=True, timeout=60, creationflags=NO_WINDOW)
    return json.loads(r.stdout) if r.returncode == 0 else {}


def status(app: Path, hw: dict | None = None) -> dict:
    """Everything the Components & Updates page shows. Works read-only for the development checkout too."""
    st = C.install_state(app)
    managed = bool(st)
    if managed:
        o = options(app)[0]
        envs, models, ffdir = o.envs, o.models, o.ffmpeg
        installed = set(st["components"])
    else:
        from .. import paths
        envs, models, ffdir = paths.ENVS, paths.MODELS, paths.FFMPEG_DIR
        av = C.available()
        installed = {c for c, ok in av.items() if ok} | ({"gpu"} if av.get("tts") else set())
    hw = hw or H.detect()
    assess = H.assess(hw)
    mm = C.model_manifest(app)
    cur_combos = (st or {}).get("combos", {})
    rows = []
    for c in C.ORDER:
        s = C.COMPONENTS[c]
        env = s.get("env")
        rec = next((k for k in combos(app) if k["component"] == c and k["channel"] == "stable"), None)
        ver = env_versions(envs / env / "Scripts" / "python.exe", KEY_PACKAGES[env]) if env and c in installed else {}
        mods = {m: _model_rev(models / m) for m in s["models"]}
        loc = [str(envs / env)] if env else []
        loc += [str(models / m) for m in s["models"]]
        rows.append({"id": c, "title": s["title"], "purpose": s["purpose"], "without": s["without"],
                     "installed": c in installed, "required": s.get("required", False),
                     "version": ver or ({"zero-voice": E.VERSION} if c == "core" else {}),
                     "models": mods, "combo": cur_combos.get(c, rec["id"] if rec and c in installed else None),
                     "recommended": rec, "hardware": assess.get(c), "requires": s["requires"],
                     "dependents": C.dependents(c), "installed_mb": s.get("installed_mb", 0),
                     "download_mb": round(sum(mm.get(m, {}).get("bytes", 0) for m in s["models"]) / 2**20),
                     "location": loc})
    ff = Path(ffdir) if ffdir else next(iter(H.ffmpeg_candidates()), None)
    fchk = F.check(ff) if ff else {"ok": False, "version": None, "missing": ["ffmpeg.exe"], "lost": ["all FFmpeg features"]}
    rows.append({"id": "ffmpeg", "title": "FFmpeg (audio / video conversion)", "installed": bool(ff) and fchk["ok"],
                 "purpose": "Import and export of MP3, AAC, Opus, OGG, WMA and video audio; mastering filters; Speech to Text input.",
                 "without": "Only WAV / FLAC work; mastering, cleanup and Speech to Text are unavailable.",
                 "version": {"ffmpeg": fchk["version"] or "-"}, "check": fchk, "recommended": {"id": F.PIN["version"]},
                 "hardware": {"status": "tested", "reason": "CPU only."}, "requires": [], "dependents": [],
                 "installed_mb": 230, "download_mb": round(F.PIN["size"] / 2**20), "location": [str(ff) if ff else ""],
                 "models": {}, "combo": None, "required": False})
    return {"managed": managed, "app": str(app), "rows": rows, "hardware": hw}


def _model_rev(d: Path) -> str | None:
    for n in ("ZV_SOURCE.json", "ZV_PROVENANCE.json"):
        f = d / n
        if f.is_file():
            j = json.loads(f.read_text(encoding="utf-8"))
            return (j.get("revision") or j.get("commit_sha") or "")[:12] or None
    return None


def upstream(rows: list[dict], offline: bool = False) -> dict:
    """Latest public releases (PyPI JSON API, Hugging Face API). Information only — never installed from here."""
    if offline:
        return {"offline": True}
    out = {}
    mm = C.model_manifest()
    for r in rows:
        u = {}
        for pkg in (r.get("version") or {}):
            if pkg in ("zero-voice", "ffmpeg"):
                continue
            try:
                u[pkg] = _get_json(f"https://pypi.org/pypi/{pkg}/json")["info"]["version"]
            except Exception as e:  # noqa: BLE001
                u[pkg] = f"unavailable ({type(e).__name__})"
        for m in r.get("models") or {}:
            try:
                u[m] = _get_json(f"https://huggingface.co/api/models/{mm[m]['repo']}")["sha"][:12]
            except Exception as e:  # noqa: BLE001
                u[m] = f"unavailable ({type(e).__name__})"
        if u:
            out[r["id"]] = u
    return out


def check_updates(app: Path, channel: str = "stable", feed: dict | None = None) -> list[dict]:
    """Updates offered for this installation: validated dependency combinations, model revisions and app versions
    from the channel. Upstream-only releases are not offered."""
    st = C.install_state(app)
    inst = set(st.get("components", [])) if st else set()
    items = []
    chans = _channels(channel)
    for c in inst:
        cur = st.get("combos", {}).get(c) or next((k["id"] for k in combos(app) if k["component"] == c and k["channel"] == "stable"), None)
        for k in combos(app, feed):
            if k["component"] == c and k["channel"] in chans and k["id"] != cur:
                items.append({"kind": "dependency", "component": c, "from": cur, "to": k["id"], "combo": k,
                              "channel": k["channel"], "changelog": k.get("changelog", ""),
                              "warnings": k.get("warnings", []), "validated": k.get("validated", "")})
    for name, m in (feed or {}).get("models", {}).items():
        owner = next((c for c in inst if name in C.COMPONENTS[c]["models"]), None)
        if owner and m.get("channel", "stable") in chans and m["revision"][:12] != (st.get("models", {}).get(name) or "")[:12]:
            items.append({"kind": "model", "component": owner, "name": name, "from": st["models"].get(name), "to": m["revision"],
                          "entry": m, "changelog": m.get("changelog", ""), "warnings": m.get("warnings", []),
                          "validated": m.get("validated", ""), "channel": m.get("channel", "stable")})
    a = (feed or {}).get("app")
    if a and a.get("channel", "stable") in chans and _vt(a["version"]) > _vt(st.get("version", E.VERSION) if st else E.VERSION):
        items.append({"kind": "app", "component": "core", "from": st.get("version") if st else E.VERSION, "to": a["version"],
                      "entry": a, "changelog": a.get("changelog", ""), "warnings": a.get("warnings", []),
                      "validated": a.get("validated", ""), "channel": a.get("channel", "stable")})
    return items


def _vt(v: str) -> tuple:
    return tuple(int(x) if x.isdigit() else 0 for x in str(v).split("."))


def _space(path: Path, mb: float):
    free = H.free_gb(path) * 1024
    if free < mb * 1.1:
        raise UpdateError(f"Not enough space on {Path(path).anchor}: {mb * 1.1 / 1024:.1f} GB needed, {free / 1024:.1f} GB free.")


def _save_state(app: Path, st: dict):
    f = Path(app) / C.STATE_NAME
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, f)


# ------------------------------------------------------------------ dependency update (staged environment)
def apply_dependency(app: Path, combo: dict, *, cancel=None, progress=None, log=print, validate=None,
                     package_cache: str | None = None, offline: bool | None = None) -> dict:
    o, st = options(app)
    if package_cache:
        o.package_cache = Path(package_cache)
    if offline is not None:
        o.offline = offline
    comp = combo["component"]
    name = C.COMPONENTS[comp]["env"]
    a = H.assess(H.detect())                                  # hardware re-check before acceleration changes
    if comp in ("tts",) or (comp == "whisper" and "gpu" in o.components):
        g = a["tts" if comp == "tts" else "gpu"]
        if g["status"] == "unsupported":
            raise UpdateError(f"{C.COMPONENTS[comp]['title']}: {g['reason']}")
    env, staged, old = o.envs / name, o.envs / f"{name}.staged", o.envs / f"{name}.rollback"
    _space(o.envs, C.COMPONENTS[comp].get("installed_mb", 500))
    base_pins = combo.get("pins")
    if not base_pins:
        f = Path(app) / "deps" / combo["lock"]
        base_pins = [l.strip() for l in f.read_text(encoding="utf-8-sig").splitlines() if l.strip() and not l.startswith("#")]
    pins = list(base_pins)
    if comp == "whisper" and "gpu" not in o.components:
        pins = [p for p in pins if p.split("==")[0].lower() not in C.COMPONENTS["whisper"]["gpu_packages"]]
    inst = E.Installer(o, E.Payload.at(app), progress, log, cancel)
    shutil.rmtree(staged, ignore_errors=True)
    swapped = False
    try:
        inst._uv("venv", str(staged), "--python", str(Path(app) / "runtime" / "python" / "python.exe"), "--quiet")
        req = o.cache / "setup" / f"{name}.{combo['id']}.txt"
        req.parent.mkdir(parents=True, exist_ok=True)
        req.write_text("\n".join(pins) + "\n", encoding="utf-8")
        inst._uv("pip", "sync", "--python", str(staged / "Scripts" / "python.exe"), str(req), "--index-url", E.PYPI,
                 "--extra-index-url", E.TORCH_INDEX, "--index-strategy", "unsafe-best-match")
        if not inst._probe(name, staged / "Scripts" / "python.exe"):
            raise UpdateError("The staged environment does not work (import check failed); nothing was changed.")
        inst._check()
        shutil.rmtree(old, ignore_errors=True)
        os.replace(env, old); os.replace(staged, env); swapped = True       # activate
        log(f"activated {combo['id']} for {name}")
        ok = inst._probe(name, env / "Scripts" / "python.exe") and (validate(env) if validate else True)
        if os.environ.get("ZV_SETUP_FAIL_AT") == "activate":
            ok = False
        if not ok:
            raise UpdateError("Validation after activation failed")
    except BaseException as e:
        inst._kill()
        if swapped:
            shutil.rmtree(env, ignore_errors=True)
            os.replace(old, env)
            log(f"rolled back to the previous {name} environment")
        _rmtree(staged)
        raise UpdateError(f"Update not applied ({e}); the previous version is active.") if not isinstance(e, D.Cancelled) else e
    shutil.rmtree(old, ignore_errors=True)
    st.setdefault("combos", {})[comp] = combo["id"]
    st.setdefault("pins", {})[comp] = base_pins              # Repair / Modify keep this combination
    st.setdefault("envs", {})[name] = hashlib.sha256("\n".join(pins).encode()).hexdigest()[:16]
    _save_state(app, st)
    return {"ok": True, "component": comp, "combo": combo["id"]}


# ------------------------------------------------------------------ model update (staged folder, never in place)
def apply_model(app: Path, name: str, entry: dict, *, cancel=None, progress=None, log=print, base: str | None = None) -> dict:
    o, st = options(app)
    cur, staged, old = o.models / name, o.models / f"{name}.staged", o.models / f"{name}.rollback"
    need = sum(f["size"] for f in entry["files"].values()) / 2**20
    _space(o.models, need)
    shutil.rmtree(staged, ignore_errors=True)
    swapped = False
    try:
        for rel, f in entry["files"].items():
            if cancel is not None and cancel.is_set():
                raise D.Cancelled()
            dst = staged / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            here = cur / rel
            if D.verify(here, f["size"], f["sha256"], cancel):
                D.place(here, dst)                            # new directory entry; the shared file is untouched
                continue
            url = (entry.get("url") or E.HF).format(repo=entry["repo"], rev=entry["revision"], file=rel, base=base or "")
            tmp = o.cache / "downloads" / f"{name}@{entry['revision'][:12]}" / rel
            D.download(url, tmp, f["size"], f["sha256"], cancel=cancel, progress=progress)
            shutil.move(str(tmp), str(dst))
            log(f"{name}/{rel}: downloaded and verified")
        (staged / "ZV_SOURCE.json").write_text(json.dumps({"repo": entry["repo"], "revision": entry["revision"],
                                                            "license": entry.get("license"), "files": entry["files"]}, indent=1), encoding="utf-8")
        shutil.rmtree(old, ignore_errors=True)
        if cur.exists():
            os.replace(cur, old)
        os.replace(staged, cur); swapped = True
        bad = [r for r, f in entry["files"].items() if not D.verify(cur / r, f["size"], None)]
        if bad or os.environ.get("ZV_SETUP_FAIL_AT") == "activate":
            raise UpdateError(f"Validation after activation failed {bad[:3]}")
    except BaseException as e:
        if swapped:
            shutil.rmtree(cur, ignore_errors=True)
            if old.exists():
                os.replace(old, cur)
            log(f"rolled back {name}")
        shutil.rmtree(staged, ignore_errors=True)
        raise UpdateError(f"Model update not applied ({e}); the previous revision is active.") if not isinstance(e, D.Cancelled) else e
    shutil.rmtree(old, ignore_errors=True)                    # removes directory entries only
    st.setdefault("models", {})[name] = entry["revision"]
    st.setdefault("model_overrides", {})[name] = {k: entry[k] for k in ("repo", "revision", "license", "files") if k in entry}
    _save_state(app, st)
    return {"ok": True, "model": name, "revision": entry["revision"]}


# ------------------------------------------------------------------ application update (run while the app is closed)
def apply_app(app: Path, entry: dict, *, cancel=None, progress=None, log=print, base: str | None = None, smoke=True) -> dict:
    o, st = options(app)
    app = Path(app)
    src = entry["url"]
    if not src.startswith(("https://", "http://")):
        zpath = Path(base or "") / src                        # local feed (offline distribution)
        if not D.verify(zpath, entry["size"], entry["sha256"], cancel):
            raise UpdateError("The update package does not match its checksum.")
    else:
        zpath = D.download(src, o.cache / "downloads" / Path(src).name, entry["size"], entry["sha256"], cancel=cancel,
                           progress=progress)
    staged, back = app / ".update-staged", app / ".update-rollback"
    shutil.rmtree(staged, ignore_errors=True); shutil.rmtree(back, ignore_errors=True)
    with zipfile.ZipFile(zpath) as z:
        if any(Path(n).is_absolute() or ".." in Path(n).parts for n in z.namelist()):
            raise UpdateError("Unsafe path in the update package.")
        z.extractall(staged)
    man = json.loads((staged / "payload_manifest.json").read_text(encoding="utf-8"))
    for rel, d in man.items():
        if hashlib.sha256((staged / rel).read_bytes()).hexdigest() != d:
            shutil.rmtree(staged, ignore_errors=True)
            raise UpdateError(f"Update package damaged ({rel}).")
    old_man = json.loads((app / "payload_manifest.json").read_text(encoding="utf-8"))
    touched = sorted(set(man) | set(old_man) | {"payload_manifest.json"})
    try:
        for rel in touched:                                  # back up every file the update replaces or removes
            if (app / rel).is_file():
                (back / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(app / rel, back / rel)
        for rel in touched:
            if (staged / rel).is_file():
                (app / rel).parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(staged / rel, app / rel)
            elif rel in old_man:
                (app / rel).unlink(missing_ok=True)
        inst = E.Installer(o, E.Payload.at(app), progress, log, cancel)
        res = inst.smoke() if smoke else {"ok": True}
        if not res.get("ok") or os.environ.get("ZV_SETUP_FAIL_AT") == "activate":
            raise UpdateError(f"The updated application did not start: {res.get('error')}")
    except BaseException as e:
        for rel in touched:                                  # restore exactly the previous files
            if (back / rel).is_file():
                shutil.copy2(back / rel, app / rel)
            elif rel not in old_man:
                (app / rel).unlink(missing_ok=True)
        shutil.rmtree(staged, ignore_errors=True); shutil.rmtree(back, ignore_errors=True)
        log("application update rolled back")
        raise UpdateError(f"Application update not applied ({e}); the previous version is active.")
    shutil.rmtree(staged, ignore_errors=True); shutil.rmtree(back, ignore_errors=True)
    st["version"] = entry["version"]
    _save_state(app, st)
    return {"ok": True, "version": entry["version"]}


# ------------------------------------------------------------------ FFmpeg, relocation
def install_ffmpeg(app: Path, *, cancel=None, progress=None) -> dict:
    o, st = options(app)
    b = F.install(Path(app) / "runtime" / "ffmpeg", o.cache / "downloads", cancel, progress)
    _set_layout(app, st, ffmpeg=str(b))
    return {"ok": True, "ffmpeg": str(b), "check": F.check(b)}


def use_ffmpeg(app: Path, bin_dir: Path) -> dict:
    res = F.check(bin_dir)
    if not res["ok"]:
        raise UpdateError(f"This FFmpeg lacks {', '.join(res['missing'])} ({', '.join(res['lost'])}).")
    _set_layout(app, options(app)[1], ffmpeg=str(bin_dir))
    return res


def _set_layout(app: Path, st: dict, **changes):
    lay = Path(app) / "zerovoice.layout.json"
    d = json.loads(lay.read_text(encoding="utf-8"))
    d.update({k: str(v) for k, v in changes.items()})
    tmp = lay.with_suffix(".tmp"); tmp.write_text(json.dumps(d, indent=1, ensure_ascii=False), encoding="utf-8"); os.replace(tmp, lay)
    st["options"].update({k: str(v) for k, v in changes.items()})
    _save_state(app, st)


def relocate(app: Path, what: str, new_root: Path, *, log=print) -> dict:
    """Move the AI models or the Python environments to another folder (the app must be restarted afterwards).
    Setup-placed folders only; each moved item is checked; any failure moves everything back."""
    assert what in ("models", "envs")
    o, st = options(app)
    old_root, new_root = getattr(o, what), Path(new_root)
    errs = E.check_path(new_root, what, 120 if what == "envs" else 200)
    if errs or not E.writable(new_root):
        raise UpdateError("; ".join(errs) or f"No permission to write to {new_root}.")
    if new_root.resolve() == old_root.resolve():
        return {"ok": True, "moved": []}
    if what == "models":
        items = [m for c in st["components"] for m in C.COMPONENTS[c]["models"] if (old_root / m / "ZV_SOURCE.json").is_file()]
        mm = C.model_manifest(app)
        size = sum(mm[m]["bytes"] if "bytes" in mm[m] else sum(f["size"] for f in mm[m]["files"].values()) for m in items) / 2**20
    else:
        items = [C.COMPONENTS[c]["env"] for c in st["components"] if C.COMPONENTS[c].get("env") and (old_root / C.COMPONENTS[c]["env"]).is_dir()]
        size = sum(C.COMPONENTS[c].get("installed_mb", 0) for c in st["components"])
    if any((new_root / i).exists() for i in items):
        raise UpdateError(f"{new_root} already contains folders with the same names.")
    if Path(old_root).anchor.upper() != new_root.anchor.upper():
        _space(new_root, size)
    new_root.mkdir(parents=True, exist_ok=True)
    moved = []
    try:
        for i in items:
            shutil.move(str(old_root / i), str(new_root / i)); moved.append(i)
            ok = (new_root / i / "Scripts" / "python.exe").is_file() if what == "envs" else all(
                D.verify(new_root / i / r, f["size"], None) for r, f in mm[i]["files"].items())
            if not ok:
                raise UpdateError(f"{i} did not arrive complete")
        if what == "envs":
            for i in items:
                if subprocess.run([str(new_root / i / "Scripts" / "python.exe"), "-I", "-c", E.PROBES[i]],
                                  capture_output=True, creationflags=NO_WINDOW).returncode:
                    raise UpdateError(f"environment {i} does not work after the move")
        _set_layout(app, st, **{what: new_root})
    except BaseException as e:
        for i in reversed(moved):
            shutil.move(str(new_root / i), str(old_root / i))
        raise UpdateError(f"Nothing was moved ({e}).")
    log(f"moved {what} to {new_root}: {moved}")
    return {"ok": True, "moved": moved, "restart": True}
