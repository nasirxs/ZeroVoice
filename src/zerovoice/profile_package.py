"""Phase 6M-C: portable voice profiles — one `.zvprofile` file (versioned ZIP, like the 6P project container).

Contents: `zerovoice-profiles.json` (format, version, the profiles' settings — voice / performance, generation method,
accent, model settings, seed, pauses + Final Studio (post), mastering, cleanup — optionally the 15 favourite slots,
and a size + SHA-256 for every other file). By default nothing else: no recordings, no voice prompts / embeddings.
Only when the owner explicitly confirms consent, the voice-cloning assets of the profiles' voices are added: the
voice profile JSON, its prompt (speaker embedding) and the speaker's consent record. Original / reference recordings
are never exported.

Import validates format, version, archive safety (reuses project.container's checks), checksums and each profile's
settings, shows a preview, and applies Rename / Replace / Skip per profile. Factory presets and protected voices
(Owner Signature) are never overwritten; existing profiles and favourites change only where the user chose so.
Importing never generates or touches any audio. Pure Python, no Qt.
"""
from __future__ import annotations

import json
import os
import time
import zipfile
from pathlib import Path, PurePosixPath

from .project.container import ContainerError, _hash_copy, _safe_name
from .user_presets import FIELDS, SLOTS, VOICE_REF, PresetError, UserPresets
from . import voices as V

FORMAT = "zerovoice.profiles"
VERSION = 1
EXT = ".zvprofile"
MANIFEST = "zerovoice-profiles.json"
ENGINE = "qwen3tts-12hz-1.7b-base"
ACTIONS = ("import", "rename", "replace", "skip")


class PackageError(Exception):
    pass


def _voice_files(voice_id: str, root: Path) -> list[tuple[str, Path]]:
    """Authorized cloning assets of one voice: profile JSON, prompt (embedding), consent record. Never recordings."""
    info = V.resolve(voice_id, root)                         # consent + prompt checksum verified
    speaker, _, name = voice_id.partition("/")
    prof = root / speaker / "signature" / f"{name}.json"
    return [(f"voices/{speaker}/{V.CONSENT_FILE}", root / speaker / V.CONSENT_FILE),
            (f"voices/{speaker}/signature/{prof.name}", prof),
            (f"voices/{speaker}/signature/{Path(info['prompt_path']).name}", Path(info["prompt_path"]))]


def export(store: UserPresets, pids: list[str], dst: Path, favorites: bool = False,
           voice_assets: bool = False, consent_confirmed: bool = False, voices_root: Path | None = None) -> dict:
    """Write the custom profiles `pids` to `dst` atomically. Returns the manifest."""
    dst = Path(dst)
    if dst.suffix.lower() != EXT:
        dst = dst.with_name(dst.name + EXT)
    pids = [p for p in dict.fromkeys(pids)]
    if not pids:
        raise PackageError("Choose at least one custom profile to export.")
    for p in pids:
        if p not in store.items:
            raise PackageError("Only custom profiles can be exported (factory presets are part of every install).")
    if voice_assets and not consent_confirmed:
        raise PackageError("Voice-cloning assets are exported only after you confirm consent.")
    root = Path(voices_root or V.VOICES_DIR)
    profiles = [{"ref": p, **{k: store.items[p].get(k) for k in FIELDS}} for p in pids]
    files: list[tuple[str, Path]] = []
    if voice_assets:
        for vid in sorted({d["voice"] for d in profiles if d.get("voice")}):
            try:
                files += _voice_files(vid, root)
            except V.VoiceError as e:
                raise PackageError(f"Cannot include voice '{vid}': {e}") from e
    files = list(dict(files).items())                        # one consent record per speaker
    man = {"format": FORMAT, "version": VERSION, "app": "Zero Voice", "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "engine": ENGINE, "profiles": profiles,
           "favorites": ([r if r and (r in pids or store.is_protected(r)) else None for r in store.favorites]
                         if favorites else None),
           "voice_assets": bool(files), "files": []}
    tmp = dst.with_name(f".{dst.name}.saving-{os.getpid()}.tmp")
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
            for rel, p in files:
                with open(p, "rb") as f, z.open(rel, "w") as out:
                    sha = _hash_copy(f, out)
                man["files"].append({"path": rel, "size": p.stat().st_size, "sha256": sha})
            z.writestr(MANIFEST, json.dumps(man, indent=1))
        read(tmp)                                            # verify before replacing anything
        os.replace(tmp, dst)
        return man
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read(path: Path) -> dict:
    """Validate a package fully (format, version, safe names, sizes, checksums, profile schema); return the manifest."""
    path = Path(path)
    if not path.is_file() or not zipfile.is_zipfile(path):
        raise PackageError(f"{path.name} is not a Zero Voice profile file (damaged or incomplete).")
    try:
        with zipfile.ZipFile(path) as z:
            if MANIFEST not in z.namelist():
                raise PackageError(f"{path.name} is incomplete: no profile manifest.")
            man = json.loads(z.read(MANIFEST).decode("utf-8"))
            if not isinstance(man, dict) or man.get("format") != FORMAT:
                raise PackageError(f"{path.name} is not a Zero Voice profile file.")
            if not isinstance(man.get("version"), int) or man["version"] > VERSION:
                raise PackageError(f"{path.name} was made by a newer Zero Voice (profiles v{man.get('version')}).")
            listed = {}
            for e in man.get("files") or []:
                n = str(_safe_name(e["path"]))
                if PurePosixPath(n).parts[0] != "voices" or len(PurePosixPath(n).parts) not in (3, 4) \
                        or n.lower() in {k.lower() for k in listed}:
                    raise PackageError(f"Unexpected entry in profile file: {n!r}")
                listed[n] = e
            for n in z.namelist():
                if n != MANIFEST and n not in listed:
                    raise PackageError(f"Unexpected entry in profile file: {n!r}")
            for n, e in listed.items():
                with z.open(n) as f:
                    if _hash_copy(f) != e["sha256"] or z.getinfo(n).file_size != e["size"]:
                        raise PackageError(f"{path.name} is damaged ({n} does not match its checksum).")
    except (zipfile.BadZipFile, ContainerError, OSError, ValueError, KeyError, TypeError, UnicodeDecodeError) as e:
        if isinstance(e, PackageError):
            raise
        raise PackageError(f"{path.name} is damaged: {e}") from e
    profs = man.get("profiles")
    if not isinstance(profs, list) or not profs:
        raise PackageError(f"{path.name} contains no profiles.")
    fav = man.get("favorites")
    if fav is not None and (not isinstance(fav, list) or len(fav) != SLOTS
                            or any(r is not None and not isinstance(r, str) for r in fav)):
        raise PackageError(f"{path.name} has invalid favourite slots.")
    return man


def preview(store: UserPresets, path: Path, voices_root: Path | None = None) -> dict:
    """What an import would do: per profile its name, contents, a suggested action and warnings."""
    man = read(path)
    root = Path(voices_root or V.VOICES_DIR)
    have = {v["id"] for v in V.list_voices(root)}
    packed = {"/".join(PurePosixPath(e["path"]).parts[1:2]) + "/" + PurePosixPath(e["path"]).stem
              for e in man["files"] if e["path"].endswith(".json")}
    names = {d["name"].casefold(): pid for pid, d in store.items.items()}
    factory_names = store.names() - set(names)
    out = []
    for d in man["profiles"]:
        warn = []
        name = str(d.get("name") or "").strip()
        try:
            store._check_name(name or "?", ignore=names.get(name.casefold()))
        except PresetError as e:
            if name.casefold() not in names:
                warn.append(str(e))
        try:
            store._clean(d)
        except PresetError as e:
            warn.append(f"Not compatible: {e}")
        voice = d.get("voice")
        if voice and voice not in have:
            warn.append(f"Voice '{voice}' is not installed" + (" (included in this file)." if voice in packed
                                                              else "; the current voice will be used until you add it."))
        dup = names.get(name.casefold())
        protected = name.casefold() in factory_names
        action = "skip" if any(w.startswith("Not compatible") for w in warn) else \
            "rename" if dup or protected else "import"
        out.append({"ref": d.get("ref"), "name": name, "base": d.get("base"), "voice": voice,
                    "accent": d.get("accent"), "seed": d.get("seed"), "params": len(d.get("params") or {}),
                    "post": d.get("post") or {}, "mastering": d.get("mastering"), "cleanup": d.get("cleanup"),
                    "duplicate_of": dup, "protected_name": protected, "action": action, "warnings": warn})
    return {"manifest": man, "profiles": out, "favorites": man.get("favorites"),
            "voice_assets": sorted(packed), "engine": man.get("engine")}


def _unique(store: UserPresets, name: str) -> str:
    base, n = f"{name} (imported)", 2
    cand = base
    while cand.casefold() in store.names():
        cand = f"{base} {n}"; n += 1
    return cand[:60]


def import_(store: UserPresets, path: Path, actions: dict | None = None, favorites: bool = False,
            voice_assets: bool = False, voices_root: Path | None = None) -> dict:
    """Apply an import. actions: {index: "import"|"rename"|"replace"|"skip"} (default = the preview's suggestion).
    Returns {"added": [...], "replaced": [...], "skipped": [...], "voices": [...], "warnings": [...], "map": {...}}."""
    pv = preview(store, path, voices_root)
    man = pv["manifest"]
    rep = {"added": [], "replaced": [], "skipped": [], "voices": [], "warnings": [], "map": {}}
    if voice_assets and man["files"]:
        rep["voices"], w = _install_voices(path, man, Path(voices_root or V.VOICES_DIR))
        rep["warnings"] += w
    items = dict(store.items)
    for i, p in enumerate(pv["profiles"]):
        act = (actions or {}).get(i, p["action"])
        if act not in ACTIONS:
            raise PackageError(f"Unknown action {act!r}.")
        src = man["profiles"][i]
        if act == "skip":
            rep["skipped"].append(p["name"]); continue
        try:
            clean = store._clean(src)
        except PresetError as e:
            rep["skipped"].append(p["name"]); rep["warnings"].append(f"{p['name']}: {e}"); continue
        if act == "replace" and p["duplicate_of"] and not p["protected_name"]:
            pid = p["duplicate_of"]
            store.items[pid] = {**store.items[pid], **clean, "modified": time.strftime("%Y-%m-%d %H:%M:%S")}
            rep["replaced"].append(p["name"])
        else:
            if act == "replace":
                rep["warnings"].append(f"'{p['name']}' is protected or new: imported under a new name instead.")
            name = p["name"]
            if act in ("rename", "replace") or name.casefold() in store.names():
                name = _unique(store, name)
            try:
                name = store._check_name(name)
            except PresetError as e:
                rep["skipped"].append(p["name"]); rep["warnings"].append(str(e)); continue
            pid = f"user_{os.urandom(4).hex()}"
            store.items[pid] = {"name": name, **clean, "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                                "imported": Path(path).name}
            rep["added"].append(name)
        rep["map"][p["ref"]] = pid
    if favorites and pv["favorites"]:
        for slot, ref in enumerate(pv["favorites"]):
            if not ref:
                continue                                     # empty imported slot: keep the current assignment
            r = rep["map"].get(ref) or (ref if store.is_protected(ref) and (ref.startswith(VOICE_REF) or
                                                                             ref in store.factory) else None)
            if r:
                store.favorites[slot] = r
    try:
        store.save()
    except OSError:
        store.items = items
        raise
    return rep


def _install_voices(path: Path, man: dict, root: Path) -> tuple[list[str], list[str]]:
    """Add packaged voices that are not installed. Never overwrites an existing voice profile, prompt or consent record
    (the Owner Signature Voice and every other installed voice stay untouched)."""
    done, warn = [], []
    by_voice: dict[str, list[dict]] = {}
    for e in man["files"]:
        parts = PurePosixPath(e["path"]).parts
        by_voice.setdefault(parts[1], []).append(e)
    with zipfile.ZipFile(path) as z:
        for speaker, entries in by_voice.items():
            if not V.SLUG.match(speaker):
                warn.append(f"Voice folder '{speaker}' has an invalid name; not installed."); continue
            for e in entries:
                if not e["path"].endswith(".json") or len(PurePosixPath(e["path"]).parts) != 4:
                    continue
                prof = json.loads(z.read(e["path"]))
                vid = f"{speaker}/{PurePosixPath(e['path']).stem}"
                if prof.get("engine") not in (None, ENGINE):
                    warn.append(f"Voice '{vid}' needs model {prof.get('engine')}; not installed."); continue
                dst = root / speaker / "signature" / PurePosixPath(e["path"]).name
                if dst.exists():
                    warn.append(f"Voice '{vid}' is already installed; kept unchanged."); continue
                prompt = f"voices/{speaker}/signature/{prof.get('prompt_file')}"
                consent = f"voices/{speaker}/{V.CONSENT_FILE}"
                if prompt not in {x["path"] for x in entries} or consent not in {x["path"] for x in entries}:
                    warn.append(f"Voice '{vid}' is incomplete in this file; not installed."); continue
                pdst = dst.parent / prof["prompt_file"]
                if pdst.exists():
                    warn.append(f"Voice '{vid}': a different prompt file exists; not installed."); continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                cdst = root / speaker / V.CONSENT_FILE
                if not cdst.exists():
                    cdst.write_bytes(z.read(consent))
                pdst.write_bytes(z.read(prompt))
                prof = {**prof, "protected": False, "default": False, "kind": "custom",
                        "imported": time.strftime("%Y-%m-%d %H:%M:%S")}
                prof.pop("prompt_source_audio", None); prof.pop("original_recordings", None)
                if prof.pop("tone_reference", None):
                    warn.append(f"Voice '{vid}': no reference recording is included, so accent conversion is not "
                                "available for it (speech generation works).")
                tmp = dst.with_suffix(".json.tmp")
                tmp.write_text(json.dumps(prof, indent=2), encoding="utf-8")
                tmp.replace(dst)
                try:
                    V.resolve(vid, root)                     # consent + prompt checksum
                    done.append(vid)
                except V.VoiceError as x:
                    warn.append(f"Voice '{vid}': {x}")
    return done, warn
