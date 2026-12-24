"""Zero Voice Setup engine (Phase 6H-A): preflight, transactional install, validation, repair, modify, uninstall.

Every change is journaled; on failure or cancel the journal is undone in reverse, so only things this run created
are removed — never pre-existing folders, files, models or user data. Python packages come from pinned lock files
through uv (online from the official indexes, or offline from a package cache); model files are reused from verified
local copies (hard link on the same volume) or downloaded from their pinned Hugging Face revision, always checked
against the size and SHA-256 recorded in models.json. Used by the wizard and by `zv_setup.pyw --silent`.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os
import shutil
import subprocess
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .. import components as C
from . import downloader as D
from . import hardware

NO_WINDOW = 0x08000000
PYPI = "https://pypi.org/simple"
TORCH_INDEX = "https://download.pytorch.org/whl/cu130"
HF = "https://huggingface.co/{repo}/resolve/{rev}/{file}"
PROBES = {"app": "import PySide6.QtWidgets, numpy, soundfile, sounddevice, psutil",
          "qwen3tts": "import torch, transformers, qwen_tts, soundfile",
          "whisper": "import faster_whisper, ctranslate2"}
USER_DIRS = ("projects", "recordings", "voices", "exports", "cache", "config")
BAD_CHARS = set('<>"|?*')
VERSION = "0.1.0"


class SetupError(Exception):
    pass


@dataclass
class Options:
    app: Path
    envs: Path | None = None
    models: Path | None = None
    projects: Path | None = None
    recordings: Path | None = None
    voices: Path | None = None
    cache: Path | None = None
    exports: Path | None = None
    config: Path | None = None
    components: list = field(default_factory=lambda: ["core"])
    offline: bool = False
    package_cache: Path | None = None
    model_sources: list = field(default_factory=list)
    ffmpeg: Path | None = None
    lean_tts: bool = False              # Gradio-free candidate set: off until all optional features are verified
    shortcuts: bool = True
    desktop: bool = True
    shortcut_root: Path | None = None   # tests: put "Start menu" and "Desktop" shortcuts under this folder
    associate: bool = True
    ext: str = ".zvproj"
    progid: str = "ZeroVoice.Project"
    uninstall_key: str = "ZeroVoice"
    smoke_test: bool = True

    def __post_init__(self):
        self.app = Path(self.app)
        d = {"envs": self.app / "envs", "models": self.app / "models", "projects": self.app / "Projects",
             "recordings": self.app / "Projects" / "Recordings", "voices": self.app / "Voice Library",
             "cache": self.app / "cache", "exports": self.app / "Projects" / "Exports", "config": self.app / "config"}
        for k, v in d.items():
            setattr(self, k, Path(getattr(self, k)) if getattr(self, k) else v)
        self.package_cache = Path(self.package_cache) if self.package_cache else None
        self.model_sources = [Path(p) for p in self.model_sources]
        self.ffmpeg = Path(self.ffmpeg) if self.ffmpeg else None
        self.shortcut_root = Path(self.shortcut_root) if self.shortcut_root else None
        self.components = C.resolve(self.components)

    def to_json(self) -> dict:
        return {k: (str(v) if isinstance(v, Path) else [str(x) for x in v] if isinstance(v, list) and k == "model_sources" else v)
                for k, v in asdict(self).items()}


@dataclass
class Payload:
    """Where Setup takes its files from: the Setup bundle, or an installed copy (Repair / Modify)."""
    app: Path
    python: Path
    uv: Path

    @classmethod
    def at(cls, root: Path) -> "Payload":
        root = Path(root)
        if (root / "app" / "src").is_dir():                      # Setup bundle: payload\app, payload\runtime
            return cls(root / "app", root / "runtime" / "python", root / "runtime" / "uv" / "uv.exe")
        return cls(root, root / "runtime" / "python", root / "runtime" / "uv" / "uv.exe")   # installed copy


# ---------------------------------------------------------------- journal (rollback)
class Journal:
    def __init__(self):
        self.items: list[tuple[str, str]] = []

    def mkdir(self, p: Path):
        p = Path(p)
        top = None
        q = p
        while not q.exists():
            top = q
            q = q.parent
        p.mkdir(parents=True, exist_ok=True)
        if top is not None:
            self.items.append(("dir", str(top)))

    def file(self, p: Path):
        self.items.append(("file", str(p)))

    def reg(self, key: str):
        self.items.append(("reg", key))

    def undo(self, log):
        for kind, p in reversed(self.items):
            try:
                if kind == "dir":
                    shutil.rmtree(p, ignore_errors=False) if Path(p).exists() else None
                elif kind == "file":
                    Path(p).unlink(missing_ok=True)
                elif kind == "reg":
                    _reg_delete_tree(p)
                log(f"rolled back {kind} {p}")
            except OSError as e:
                log(f"rollback could not remove {p}: {e}")
        self.items.clear()


# ---------------------------------------------------------------- registry helpers (HKCU only)
def _reg_set(key: str, values: dict):
    import winreg
    with winreg.CreateKeyEx(winreg.HKEY_CURRENT_USER, key, 0, winreg.KEY_WRITE) as k:
        for name, v in values.items():
            winreg.SetValueEx(k, name, 0, winreg.REG_DWORD if isinstance(v, int) else winreg.REG_SZ, v)


def _reg_get(key: str, name: str = "") -> str | None:
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as k:
            return winreg.QueryValueEx(k, name)[0]
    except OSError:
        return None


def _reg_delete_tree(key: str):
    import winreg
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key, 0, winreg.KEY_ALL_ACCESS) as k:
            while True:
                try:
                    sub = winreg.EnumKey(k, 0)
                except OSError:
                    break
                _reg_delete_tree(key + "\\" + sub)
        winreg.DeleteKey(winreg.HKEY_CURRENT_USER, key)
    except FileNotFoundError:
        pass


def _notify_shell():
    import ctypes
    ctypes.windll.shell32.SHChangeNotify(0x08000000, 0, None, None)


def _ps(script: str, timeout=60):
    enc = base64.b64encode(script.encode("utf-16-le")).decode()
    r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc], capture_output=True,
                       text=True, timeout=timeout, creationflags=NO_WINDOW)
    if r.returncode:
        raise SetupError(f"PowerShell failed: {r.stderr.strip()[:300]}")
    return r.stdout


def _q(s) -> str:
    return "'" + str(s).replace("'", "''") + "'"


# ---------------------------------------------------------------- helpers
def lock_lines(payload: Payload, comp: str, opts: Options) -> list[str]:
    spec = C.COMPONENTS[comp]
    pins = C.install_state(opts.app).get("pins", {}).get(comp)      # validated combination activated by an update
    if not pins:
        name = "qwen3tts.no-gradio.txt" if comp == "tts" and opts.lean_tts else spec["lock"]
        f = payload.app / "deps" / name
        if not f.is_file():
            f = Path(__file__).resolve().parents[3] / "deps" / name          # development checkout
        pins = [l.strip() for l in f.read_text(encoding="utf-8-sig").splitlines() if l.strip() and not l.startswith("#")]
    if comp == "whisper" and "gpu" not in opts.components:
        pins = [p for p in pins if p.split("==")[0].lower() not in spec["gpu_packages"]]
    return pins


def required_gb(opts: Options) -> dict[str, float]:
    """Space per drive: application + runtime + environments + models (+10 % margin). Installed sizes measured."""
    mm = C.model_manifest()
    need: dict[str, float] = {}

    def add(path: Path, mb: float):
        d = Path(path).anchor.upper() or str(path)
        need[d] = need.get(d, 0) + mb / 1024

    add(opts.app, 160)
    for c in opts.components:
        s = C.COMPONENTS[c]
        mb = s.get("installed_mb", 0)
        if c == "whisper" and "gpu" not in opts.components:
            mb = s.get("installed_mb_cpu", mb)
        if mb:
            add(opts.envs, mb)
        for m in s["models"]:
            add(opts.models, mm.get(m, {}).get("bytes", 0) / 2**20)
    return {k: round(v * 1.1, 1) for k, v in need.items()}


def check_path(p: Path, label: str, max_len: int = 200) -> list[str]:
    s = str(p)
    errs = []
    if not p.is_absolute() or not p.drive:
        errs.append(f"{label}: use a full path on a local drive ({s}).")
    if any(c in BAD_CHARS for c in s[2:]):
        errs.append(f"{label}: contains a character Windows does not allow in folder names.")
    if len(s) > max_len:
        errs.append(f"{label}: path is too long ({len(s)} characters; keep it under {max_len}).")
    if any(part.endswith((" ", ".")) for part in p.parts[1:]):
        errs.append(f"{label}: a folder name ends with a space or dot.")
    return errs


def writable(p: Path) -> bool:
    q = Path(p)
    while not q.exists() and q.parent != q:
        q = q.parent
    try:
        t = q / f".zv_write_test_{os.getpid()}"
        t.write_bytes(b"x"); t.unlink()
        return True
    except OSError:
        return False


# ---------------------------------------------------------------- installer
class Installer:
    def __init__(self, opts: Options, payload: Payload, progress=None, log=None, cancel: threading.Event | None = None):
        self.o, self.p = opts, payload
        self.cancel = cancel or threading.Event()
        self.j = Journal()
        self.lines: list[str] = []
        self._progress = progress
        self._log = log
        self.proc: subprocess.Popen | None = None
        self.report: dict = {"steps": [], "warnings": []}
        self.state_prev = C.install_state(self.o.app)

    # --- reporting
    def log(self, m: str):
        self.lines.append(time.strftime("%H:%M:%S ") + m)
        if self._log:
            self._log(m)

    def progress(self, step: str, frac: float | None = None, detail: str = ""):
        if self._progress:
            self._progress(step, frac, detail)

    def _check(self):
        if self.cancel.is_set():
            raise D.Cancelled()
        fail = os.environ.get("ZV_SETUP_FAIL_AT")        # test hook: simulate a failure at a named step
        if fail and fail == getattr(self, "_step", None):
            raise SetupError(f"Simulated failure at step '{fail}' (ZV_SETUP_FAIL_AT).")

    # --- preflight
    def preflight(self) -> tuple[list[str], list[str]]:
        o, errs, warns = self.o, [], []
        for k in ("app", "envs", "models", "projects", "recordings", "voices", "cache", "exports", "config"):
            p = getattr(o, k)
            errs += check_path(p, k.capitalize(), 120 if k == "envs" else 200)
            if not writable(p):
                errs.append(f"{k.capitalize()}: no permission to write to {p}.")
        if (o.app / ".git").exists() or (o.app.exists() and any(o.app.iterdir()) and not (o.app / C.STATE_NAME).is_file()):
            errs.append(f"Application folder {o.app} is not empty and is not a Zero Voice installation. Choose an "
                        f"empty folder (an existing Zero Voice working folder is never installed over).")
        mine = self.state_prev.get("envs", {})
        for c in o.components:                      # never touch an environment this Setup did not create
            name = C.COMPONENTS[c].get("env")
            if name and (o.envs / name).exists() and name not in mine:
                errs.append(f"{o.envs / name} already exists and was not installed by this Setup. Choose another "
                            f"folder for Python environments (existing environments are never modified).")
        for drive, gb in required_gb(o).items():
            free = hardware.free_gb(Path(drive))
            if free < gb:
                errs.append(f"Not enough space on {drive}: {gb} GB needed, {free} GB free.")
        if not self.p.python.joinpath("python.exe").is_file() or not self.p.uv.is_file():
            errs.append("Setup files are incomplete (runtime missing). Download Setup again.")
        if o.offline and o.package_cache is None:
            errs.append("Offline installation needs a package folder (a previously downloaded package cache).")
        ff = o.ffmpeg or next(iter(hardware.ffmpeg_candidates()), None)
        if ff is None or not (Path(ff) / "ffmpeg.exe").is_file():
            warns.append("FFmpeg was not found. Import and export of MP3/AAC/video and Speech to Text need it: install "
                         "FFmpeg from https://ffmpeg.org/download.html and run Setup → Repair, or choose its folder.")
        else:
            o.ffmpeg = Path(ff)
        hw = hardware.assess(hardware.detect())
        for c in o.components:
            st = hw.get(c, {}).get("status")
            if st == "unsupported" and c != "gpu":
                errs.append(f"{C.COMPONENTS[c]['title']}: {hw[c]['reason']}")
            elif st == "experimental":
                warns.append(f"{C.COMPONENTS[c]['title']}: {hw[c]['reason']}")
        if "gpu" in o.components and hw["gpu"]["status"] == "unsupported":
            errs.append(f"NVIDIA acceleration: {hw['gpu']['reason']}")
        return errs, warns

    # --- main
    def install(self, validate: bool = True) -> dict:
        errs, warns = self.preflight()
        self.report["warnings"] = warns
        if errs:
            raise SetupError("\n".join(errs))
        t0 = time.time()
        steps = [("app", self.step_app), ("runtime", self.step_runtime)]
        steps += [(f"env:{C.COMPONENTS[c]['env']}", lambda c=c: self.step_env(c)) for c in self.o.components
                  if C.COMPONENTS[c].get("env")]
        steps += [(f"models:{c}", lambda c=c: self.step_models(c)) for c in self.o.components if C.COMPONENTS[c]["models"]]
        steps += [("folders", self.step_folders), ("integration", self.step_integration), ("state", self.step_state)]
        try:
            for i, (name, fn) in enumerate(steps):
                self._step = name
                self._check()
                self.progress(name, i / len(steps))
                s = time.time()
                fn()
                self.report["steps"].append({"step": name, "seconds": round(time.time() - s, 1)})
                self.log(f"done {name} ({time.time() - s:.1f} s)")
            if validate:
                self._step = "validate"
                self._check()
                self.report["validation"] = self.validate()
        except BaseException as e:
            self.log(f"FAILED at {getattr(self, '_step', '?')}: {type(e).__name__}: {e} — rolling back")
            self._kill()
            self.j.undo(self.log)
            self.report.update(ok=False, error=str(e) or type(e).__name__, cancelled=isinstance(e, D.Cancelled))
            self._write_log()
            raise
        self.report.update(ok=True, seconds=round(time.time() - t0, 1), components=self.o.components)
        self.progress("done", 1.0)
        self._write_log()
        return self.report

    def _write_log(self):
        try:
            d = self.o.cache / "logs" if self.o.cache.exists() else None
            if d:
                d.mkdir(parents=True, exist_ok=True)
                (d / "setup.log").write_text("\n".join(self.lines), encoding="utf-8")
        except OSError:
            pass

    # --- steps
    def step_app(self):
        man = json.loads((self.p.app / "payload_manifest.json").read_text(encoding="utf-8")) \
            if (self.p.app / "payload_manifest.json").is_file() else None
        if man is None:
            raise SetupError("Setup payload has no manifest.")
        self.j.mkdir(self.o.app)
        if Path(self.p.app).resolve() == self.o.app.resolve():
            return                                                   # repair/modify from the installed copy
        for n, (rel, digest) in enumerate(man.items()):
            if n % 50 == 0:
                self._check(); self.progress("app", None, f"{n}/{len(man)} files")
            src, dst = self.p.app / rel, self.o.app / rel
            if dst.is_file() and hashlib.sha256(dst.read_bytes()).hexdigest() == digest:
                continue
            if not dst.exists():
                self.j.mkdir(dst.parent)
                self.j.file(dst)
            shutil.copy2(src, dst)
        dst = self.o.app / "payload_manifest.json"
        if not dst.exists():
            self.j.file(dst)
        shutil.copy2(self.p.app / "payload_manifest.json", dst)

    def step_runtime(self):
        rt = self.o.app / "runtime"
        if (rt / "python" / "python.exe").is_file() and (rt / "uv" / "uv.exe").is_file():
            return
        self.j.mkdir(rt)
        if Path(self.p.python).resolve() != (rt / "python").resolve():
            shutil.copytree(self.p.python, rt / "python", dirs_exist_ok=True)
            (rt / "uv").mkdir(exist_ok=True)
            shutil.copy2(self.p.uv, rt / "uv" / "uv.exe")

    def _uv(self, *args) -> None:
        uv = self.o.app / "runtime" / "uv" / "uv.exe"
        cache = self.o.package_cache or (self.o.cache / "uv")
        env = {**os.environ, "UV_CACHE_DIR": str(cache), "UV_PYTHON_DOWNLOADS": "never", "UV_NO_PROGRESS": "1",
               "UV_LINK_MODE": "hardlink"}
        cmd = [str(uv), *args] + (["--offline"] if self.o.offline else [])
        self.log("uv " + " ".join(args[:3]) + " …")
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                     encoding="utf-8", errors="replace", creationflags=NO_WINDOW)
        out = []
        threading.Thread(target=lambda: out.extend(self.proc.stdout), daemon=True).start()
        while self.proc.poll() is None:
            if self.cancel.is_set():
                self._kill()
                raise D.Cancelled()
            time.sleep(0.2)
        time.sleep(0.2)
        code, self.proc = self.proc.returncode, None
        text = "".join(out)
        self.lines.append(text[-4000:])
        if code:
            hint = ""
            if "offline" in text.lower() or "not found in the cache" in text.lower() or "network" in text.lower():
                hint = (" A package is missing from the offline package folder. Connect to the internet and turn off "
                        "offline mode, or choose a complete package folder.")
            raise SetupError(f"Package installation failed.{hint}\n{text.strip()[-600:]}")

    def _kill(self):
        p = self.proc
        if p and p.poll() is None:
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True, creationflags=NO_WINDOW)

    def step_env(self, comp: str):
        name = C.COMPONENTS[comp]["env"]
        env = self.o.envs / name
        py = env / "Scripts" / "python.exe"
        pins = lock_lines(self.p, comp, self.o)
        digest = hashlib.sha256("\n".join(pins).encode()).hexdigest()[:16]
        prev = self.state_prev.get("envs", {}).get(name)
        if py.is_file() and prev == digest and self._probe(name, py):
            self.log(f"environment {name} already installed and verified"); return
        self.j.mkdir(self.o.envs)
        if not py.is_file():
            self.j.mkdir(env)
            self._uv("venv", str(env), "--python", str(self.o.app / "runtime" / "python" / "python.exe"), "--quiet")
        req = self.o.cache / "setup" / f"{name}.lock.txt"
        self.j.mkdir(req.parent)
        req.write_text("\n".join(pins) + "\n", encoding="utf-8")
        self.progress(f"env:{name}", None, f"{len(pins)} packages")
        self._uv("pip", "sync", "--python", str(py), str(req), "--index-url", PYPI, "--extra-index-url", TORCH_INDEX,
                 "--index-strategy", "unsafe-best-match")
        if not self._probe(name, py):
            raise SetupError(f"The {name} environment was installed but does not work (import check failed).")
        self.report.setdefault("envs", {})[name] = digest

    def _probe(self, name: str, py: Path) -> bool:
        r = subprocess.run([str(py), "-I", "-c", PROBES[name]], capture_output=True, text=True, timeout=300,
                           creationflags=NO_WINDOW)
        if r.returncode:
            self.log(f"probe {name} failed: {r.stderr.strip()[-300:]}")
        return r.returncode == 0

    def step_models(self, comp: str):
        mm = C.model_manifest(self.o.app)
        for name in C.COMPONENTS[comp]["models"]:
            m = mm[name]
            root = self.o.models / name
            self.j.mkdir(root)
            total, done = m["bytes"], 0
            for rel, f in m["files"].items():
                self._check()
                dst = root / Path(rel)
                tick = lambda b, d=done: self.progress(f"models:{name}", (d + b) / total, rel)  # noqa: E731
                if D.verify(dst, f["size"], f["sha256"], self.cancel, tick):
                    done += f["size"]; continue
                if dst.exists():                         # present but wrong: never overwrite silently
                    raise SetupError(f"{dst} exists but does not match the verified file. Remove it or run Repair.")
                src = next((s / name / Path(rel) for s in self.o.model_sources
                            if (s / name / Path(rel)).is_file() and (s / name / Path(rel)).stat().st_size == f["size"]), None)
                if src is not None and D.verify(src, f["size"], f["sha256"], self.cancel, tick):
                    self.j.mkdir(dst.parent); self.j.file(dst)
                    how = D.place(src, dst)
                    self.log(f"{name}/{rel}: {how} from {src.parent}")
                elif self.o.offline:
                    raise SetupError(f"Offline installation: {name}/{rel} is not in the chosen model folders.")
                else:
                    # partial downloads live in <cache>\downloads (not rolled back) so a cancelled or interrupted
                    # installation resumes where it stopped; the model folder only receives verified files
                    tmp = self.o.cache / "downloads" / name / Path(rel)
                    tmp.parent.mkdir(parents=True, exist_ok=True)
                    D.download(HF.format(repo=m["repo"], rev=m["revision"], file=rel), tmp, f["size"], f["sha256"],
                               cancel=self.cancel, progress=lambda h, s, d=done: self.progress(f"models:{name}", (d + h) / total, rel))
                    self.j.mkdir(dst.parent); self.j.file(dst)
                    shutil.move(str(tmp), str(dst))
                    self.log(f"{name}/{rel}: downloaded and verified")
                done += f["size"]
            src_info = root / "ZV_SOURCE.json"
            if not src_info.exists():
                self.j.file(src_info)
            src_info.write_text(json.dumps({k: m[k] for k in ("repo", "revision", "license")}, indent=1), encoding="utf-8")

    def step_folders(self):
        for k in USER_DIRS:
            self.j.mkdir(getattr(self.o, k))
        lay = self.o.app / "zerovoice.layout.json"
        if not lay.exists():
            self.j.file(lay)
        data = {k: str(getattr(self.o, k)) for k in ("envs", "models", "projects", "recordings", "voices", "cache",
                                                       "exports", "config")}
        data["output"] = str(self.o.exports)
        data["ffmpeg"] = str(self.o.ffmpeg) if self.o.ffmpeg else ""
        lay.write_text(json.dumps(data, indent=1, ensure_ascii=False), encoding="utf-8")

    def _targets(self):
        pyw = self.o.envs / "app" / "Scripts" / "pythonw.exe"
        ico = self.o.app / "src" / "zerovoice" / "app" / "assets" / "branding" / "ZeroVoice.ico"
        return pyw, ico

    def _shortcut_dirs(self) -> tuple[Path, Path]:
        if self.o.shortcut_root:
            return self.o.shortcut_root / "Start Menu" / "Zero Voice", self.o.shortcut_root / "Desktop"
        start = Path(os.environ["APPDATA"]) / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Zero Voice"
        return start, Path(_ps("[Environment]::GetFolderPath('Desktop')").strip())

    def step_integration(self):
        pyw, ico = self._targets()
        made = {"shortcuts": [], "registry": []}
        if self.o.shortcuts:
            start, desk = self._shortcut_dirs()
            self.j.mkdir(start)
            links = [(start / "Zero Voice.lnk", self.o.app / "scripts" / "zero_voice.pyw", "Zero Voice - local AI voice production"),
                     (start / "Zero Voice Setup.lnk", self.o.app / "scripts" / "zv_setup.pyw", "Modify, repair or uninstall Zero Voice")]
            if self.o.desktop:
                self.j.mkdir(desk)
                links.append((desk / "Zero Voice.lnk", self.o.app / "scripts" / "zero_voice.pyw", "Zero Voice - local AI voice production"))
            script = "$s = New-Object -ComObject WScript.Shell\n"
            for lnk, target, desc in links:
                if not lnk.exists():
                    self.j.file(lnk)
                args = f'-I "{target}"' + (" --maintenance" if target.name == "zv_setup.pyw" else "")
                script += (f"$l = $s.CreateShortcut({_q(lnk)}); $l.TargetPath = {_q(pyw)}; $l.Arguments = {_q(args)}; "
                           f"$l.WorkingDirectory = {_q(self.o.app)}; $l.IconLocation = {_q(str(ico) + ',0')}; "
                           f"$l.Description = {_q(desc)}; $l.Save()\n")
                made["shortcuts"].append(str(lnk))
            _ps(script)
        if self.o.associate:
            ext_key, prog = rf"Software\Classes\{self.o.ext}", rf"Software\Classes\{self.o.progid}"
            for k in (ext_key, prog):
                if _reg_get(k) is None:
                    self.j.reg(k)
            _reg_set(ext_key, {"": self.o.progid})
            _reg_set(prog, {"": "Zero Voice Project"})
            _reg_set(prog + r"\DefaultIcon", {"": f'"{ico}",0'})
            _reg_set(prog + r"\shell\open\command", {"": f'"{pyw}" -I "{self.o.app / "scripts" / "zero_voice.pyw"}" "%1"'})
            made["registry"] += [ext_key, prog]
            _notify_shell()
        key = rf"Software\Microsoft\Windows\CurrentVersion\Uninstall\{self.o.uninstall_key}"
        if _reg_get(key, "DisplayName") is None:
            self.j.reg(key)
        _reg_set(key, {"DisplayName": "Zero Voice", "DisplayVersion": VERSION, "Publisher": "Zero Voice",
                       "DisplayIcon": str(ico), "InstallLocation": str(self.o.app), "NoModify": 0, "NoRepair": 0,
                       "UninstallString": f'"{pyw}" -I "{self.o.app / "scripts" / "zv_setup.pyw"}" --maintenance',
                       "EstimatedSize": int(sum(required_gb(self.o).values()) * 1024 * 1024 / 1.1)})
        made["registry"].append(key)
        self.report["integration"] = made

    def step_state(self):
        f = self.o.app / C.STATE_NAME
        if not f.exists():
            self.j.file(f)
        envs = {**self.state_prev.get("envs", {}), **self.report.get("envs", {})}
        state = {"version": VERSION, "installed": time.strftime("%Y-%m-%d %H:%M:%S"), "options": self.o.to_json(),
                 "components": self.o.components, "envs": envs,
                 "models": {m: C.model_manifest(self.o.app)[m]["revision"] for c in self.o.components for m in C.COMPONENTS[c]["models"]},
                 "integration": self.report.get("integration", {}),
                 **{k: self.state_prev[k] for k in ("combos", "pins", "model_overrides") if k in self.state_prev}}
        state["version"] = self.state_prev.get("version", VERSION) if self.p.app.resolve() == self.o.app.resolve() else VERSION
        f.write_text(json.dumps(state, indent=1, ensure_ascii=False), encoding="utf-8")

    # --- validation
    def validate(self) -> dict:
        res = {}
        for c in self.o.components:
            name = C.COMPONENTS[c].get("env")
            if name:
                res[f"env:{name}"] = self._probe(name, self.o.envs / name / "Scripts" / "python.exe")
        if self.o.smoke_test:
            res["launch"] = self.smoke()
        if not all(v is True or (isinstance(v, dict) and v.get("ok")) for v in res.values()):
            raise SetupError(f"Validation failed: {res}")
        return res

    def smoke(self) -> dict:
        """Start the installed app exactly like the shortcut (pythonw, no console), with a minimal PATH that has
        no developer tools, and let it reach the worker."""
        out = self.o.cache / "logs" / "setup_smoke.json"
        ini = self.o.cache / "setup" / "smoke.ini"
        for p in (out, ini):
            p.parent.mkdir(parents=True, exist_ok=True); p.unlink(missing_ok=True)
        sysroot = os.environ.get("SystemRoot", r"C:\Windows")
        path = os.pathsep.join([str(Path(sysroot) / "System32"), sysroot] + ([str(self.o.ffmpeg)] if self.o.ffmpeg else []))
        keep = ("SystemRoot", "SystemDrive", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP", "USERNAME",
                "COMPUTERNAME", "HOMEDRIVE", "HOMEPATH", "PROGRAMDATA", "WINDIR", "NUMBER_OF_PROCESSORS", "PROCESSOR_ARCHITECTURE")
        env = {k: v for k, v in os.environ.items() if k.upper() in {x.upper() for x in keep}}
        env["PATH"] = path
        pyw, _ = self._targets()
        try:
            r = subprocess.run([str(pyw), "-I", str(self.o.app / "scripts" / "zero_voice.pyw"), "--smoke-test", str(out),
                                "--settings", str(ini)], env=env, timeout=180, creationflags=NO_WINDOW)
            rep = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {"error": f"no report (exit {r.returncode})"}
        except subprocess.TimeoutExpired:
            rep = {"error": "the application did not finish its start test within 3 minutes"}
        finally:
            ini.unlink(missing_ok=True)
        rep["ok"] = "error" not in rep
        return rep


# ---------------------------------------------------------------- maintenance
def verify_install(app: Path, payload: Payload | None = None, full_hash: bool = False, log=print) -> dict:
    st = C.install_state(app)
    if not st:
        raise SetupError(f"{app} is not a Zero Voice installation.")
    o = Options(**{k: v for k, v in st["options"].items() if k in Options.__dataclass_fields__})
    problems = []
    man = json.loads((app / "payload_manifest.json").read_text(encoding="utf-8"))
    for rel, d in man.items():
        f = app / rel
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != d:
            problems.append(("app", rel))
    for c in o.components:
        name = C.COMPONENTS[c].get("env")
        if name:
            py = o.envs / name / "Scripts" / "python.exe"
            r = subprocess.run([str(py), "-I", "-c", PROBES[name]], capture_output=True, creationflags=NO_WINDOW) if py.is_file() else None
            if r is None or r.returncode:
                problems.append(("env", name))
        for m in C.COMPONENTS[c]["models"]:
            for rel, f in C.model_manifest(app)[m]["files"].items():
                p = o.models / m / rel
                if not D.verify(p, f["size"], f["sha256"] if full_hash else None):
                    problems.append(("model", f"{m}/{rel}"))
    return {"options": o, "problems": problems}


def repair(app: Path, payload: Payload, progress=None, log=print, cancel=None, full_hash: bool = True) -> dict:
    v = verify_install(app, payload, full_hash, log)
    o, probs = v["options"], v["problems"]
    log(f"repair: {len(probs)} problem(s): {probs[:10]}")
    if not probs:
        return {"ok": True, "problems": []}
    if any(k == "app" for k, _ in probs) and Path(payload.app).resolve() == Path(app).resolve():
        raise SetupError("Application files are damaged; run Repair from the Zero Voice Setup download.")
    for kind, item in probs:                     # damaged model files are re-fetched; never kept
        if kind == "model":
            (o.models / item).unlink(missing_ok=True)
    inst = Installer(o, payload, progress, log, cancel)
    inst.state_prev = {**inst.state_prev, "envs": {k: v for k, v in inst.state_prev.get("envs", {}).items()
                                                    if ("env", k) not in probs}}
    rep = inst.install()
    rep["problems"] = probs
    return rep


def modify(app: Path, payload: Payload, components: list[str], progress=None, log=print, cancel=None, **changes) -> dict:
    st = C.install_state(app)
    o = Options(**{**{k: v for k, v in st["options"].items() if k in Options.__dataclass_fields__},
                   "components": components, **changes})
    removed = [c for c in st["components"] if c not in o.components]
    inst = Installer(o, payload, progress, log, cancel)
    rep = inst.install(validate=False)
    for c in removed:
        remove_component(o, c, log)
    rep["removed"] = removed
    rep["validation"] = inst.validate()               # after removal: reflects the final component set
    return rep


def remove_component(o: Options, comp: str, log=print):
    s = C.COMPONENTS[comp]
    if s.get("env"):
        shutil.rmtree(o.envs / s["env"], ignore_errors=True)
        log(f"removed environment {s['env']}")
    for m in s["models"]:
        _remove_model(o.models / m, m, log, C.model_manifest(o.app))


def _remove_model(root: Path, name: str, log, mm: dict | None = None):
    """Remove only the files Setup placed (manifest + ZV_SOURCE.json), then empty folders."""
    if not (root / "ZV_SOURCE.json").is_file():
        log(f"kept {root} (not placed by Setup)"); return
    for rel in (mm or C.model_manifest()).get(name, {}).get("files", {}):
        (root / rel).unlink(missing_ok=True)
    (root / "ZV_SOURCE.json").unlink(missing_ok=True)
    for d in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda p: -len(p.parts)) + [root]:
        try:
            d.rmdir()
        except OSError:
            pass
    log(f"removed model {name}")


def uninstall(app: Path, remove_cache: bool = False, log=print) -> dict:
    """Remove the application, its environments, Setup-placed models, shortcuts and registrations. Projects,
    recordings, voice library, exports and settings are always kept (Setup never deletes user data)."""
    st = C.install_state(app)
    if not st:
        raise SetupError(f"{app} is not a Zero Voice installation.")
    o = Options(**{k: v for k, v in st["options"].items() if k in Options.__dataclass_fields__})
    integ = st.get("integration", {})
    for lnk in integ.get("shortcuts", []):
        Path(lnk).unlink(missing_ok=True)
    for d in {Path(l).parent for l in integ.get("shortcuts", []) if Path(l).parent.name == "Zero Voice"}:
        try:
            d.rmdir()
        except OSError:
            pass
    for key in integ.get("registry", []):
        if key.endswith(o.ext) and _reg_get(key) != o.progid:
            continue                                   # another program owns the extension now: leave it
        _reg_delete_tree(key)
    _notify_shell()
    for c in st["components"]:
        remove_component(o, c, log)
    for d in (o.envs, o.models):
        try:
            d.rmdir()
        except OSError:
            pass
    man = json.loads((app / "payload_manifest.json").read_text(encoding="utf-8")) if (app / "payload_manifest.json").is_file() else {}
    for rel in man:
        (app / rel).unlink(missing_ok=True)
    shutil.rmtree(app / "runtime", ignore_errors=True)
    for f in ("payload_manifest.json", "zerovoice.layout.json", C.STATE_NAME):
        (app / f).unlink(missing_ok=True)
    for sub in ("src", "scripts", "deps"):
        shutil.rmtree(app / sub, ignore_errors=True) if (app / sub).is_dir() and not any(
            p.is_file() and p.suffix != ".pyc" for p in (app / sub).rglob("*")) else None
    if remove_cache:
        for sub in ("tmp", "uv", "setup", "stt", "timeline", "logs", "hf", "torch", "xdg"):
            shutil.rmtree(o.cache / sub, ignore_errors=True)     # cache\workspace (recovery) is always kept
    kept = [str(getattr(o, k)) for k in USER_DIRS if getattr(o, k).exists()]
    try:
        app.rmdir()
    except OSError:
        pass
    log(f"uninstalled; kept user data: {kept}")
    return {"ok": True, "kept": kept}
