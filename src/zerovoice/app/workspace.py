"""Phase 6P: the private working area for open projects (`cache\\workspace`, Git-ignored, never uploaded).

An open single-file project is extracted here; new generations are created here until they are saved as a
`.zvproj` file. Raw recordings are NOT kept here (they go to the projects' Recordings folder and are copied into the
project on save), so cleaning up the workspace can never remove an original recording.
"""
from __future__ import annotations

import ctypes
import json
import os
import secrets
import time
from pathlib import Path

from zerovoice.paths import CACHE  # noqa: E402
LOCK = ".zv_session.json"


def root(settings) -> Path:
    return Path(settings.get("paths/workspace") or CACHE / "workspace")


def inside(settings, p) -> bool:
    if p is None:
        return False
    try:
        Path(p).resolve().relative_to(root(settings).resolve())
        return True
    except ValueError:
        return False


def new_folder(settings, stem: str) -> Path:
    """A fresh, unique working folder `<workspace>\\<stamp>-<id>\\<stem>.zvproj` (not created)."""
    return root(settings) / f"{time.strftime('%Y%m%d_%H%M%S')}-{secrets.token_hex(3)}" / f"{stem}.zvproj"


def pid_alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    if os.name != "nt":
        try:
            os.kill(pid, 0)
            return True
        except OSError:
            return False
    k = ctypes.windll.kernel32
    h = k.OpenProcess(0x1000, False, int(pid))          # PROCESS_QUERY_LIMITED_INFORMATION
    if not h:
        return False
    code = ctypes.c_ulong()
    try:
        return bool(k.GetExitCodeProcess(h, ctypes.byref(code))) and code.value == 259     # STILL_ACTIVE
    finally:
        k.CloseHandle(h)


def write_lock(folder: Path, file: Path | None, autosaved: bool = False):
    f = Path(folder) / LOCK
    old = read_lock(folder) or {}
    d = {"pid": os.getpid(), "file": str(file) if file else None, "started": old.get("started") or time.time(),
         "autosaved": time.time() if autosaved else old.get("autosaved")}
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(d), encoding="utf-8")
    os.replace(tmp, f)


def read_lock(folder: Path) -> dict | None:
    try:
        return json.loads((Path(folder) / LOCK).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def clear_lock(folder):
    if folder:
        (Path(folder) / LOCK).unlink(missing_ok=True)


def orphans(settings) -> list[tuple[Path, dict]]:
    """Working folders left by a session that ended unexpectedly and that hold an autosave (newest first)."""
    out = []
    r = root(settings)
    if not r.is_dir():
        return out
    for lock in r.glob(f"*/*.zvproj/{LOCK}"):
        d = read_lock(lock.parent)
        if d and d.get("autosaved") and not pid_alive(int(d.get("pid") or 0)) and (lock.parent / "project.json").is_file():
            out.append((lock.parent, d))
    return sorted(out, key=lambda x: -(x[1].get("autosaved") or 0))
