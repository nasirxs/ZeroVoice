"""Timeline source cache: each audio file is converted once to raw interleaved stereo float32 at 48 kHz
(`<key>.48k.f32`; FFmpeg + soxr VHQ, or an exact copy when the file is already 48 kHz). Sources are memory-mapped, so
an hour of audio costs page cache, not process heap. Originals are never modified (project rule). Keys are content
hashes, so re-importing the same file is free. Writes are atomic (.partial -> rename).
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import threading
from pathlib import Path

import numpy as np
import soundfile as sf

from .model import SR

from zerovoice.paths import CACHE as _CACHE  # noqa: E402
CACHE = _CACHE / "timeline"
_NOWIN = 0x08000000 if os.name == "nt" else 0   # CREATE_NO_WINDOW: no console flash from the GUI app


class SourceError(RuntimeError):
    pass


def file_key(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:20]


class SourceCache:
    def __init__(self, folder: Path = CACHE):
        self.folder = Path(folder)
        self._mem: dict[str, np.ndarray] = {}
        self._lock = threading.Lock()
        self._klocks: dict[str, threading.Lock] = {}

    def path(self, key: str) -> Path:
        return self.folder / f"{key}.48k.f32"

    def prepare(self, src: str | Path) -> str:
        """Convert `src` into the cache (blocking; run off the GUI thread). Returns the key."""
        src = Path(src)
        if not src.is_file():
            raise SourceError(f"File not found: {src}")
        key = file_key(src)
        with self._key_lock(key):     # concurrent imports of the same file convert it once
            return self._prepare_locked(src, key)

    def _key_lock(self, key: str) -> threading.Lock:
        with self._lock:
            return self._klocks.setdefault(key, threading.Lock())

    def _prepare_locked(self, src: Path, key: str) -> str:
        out = self.path(key)
        if out.is_file():
            return key
        self.folder.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.name + ".partial")
        try:
            info = sf.info(str(src))
        except Exception:
            info = None
        try:
            if info is not None and info.samplerate == SR:
                with open(tmp, "wb") as f:   # already 48 kHz: exact sample copy in chunks, no resampling
                    for blk in sf.blocks(str(src), blocksize=1 << 18, dtype="float32", always_2d=True):
                        _stereo(blk).tofile(f)
            else:
                cmd = ["ffmpeg", "-hide_banner", "-nostdin", "-y", "-i", str(src), "-vn",
                       "-af", "aresample=resampler=soxr:precision=28", "-ar", str(SR), "-ac", "2",
                       "-f", "f32le", str(tmp)]
                r = subprocess.run(cmd, capture_output=True, text=True, creationflags=_NOWIN)
                if r.returncode != 0:
                    last = (r.stderr.strip().splitlines() or ["ffmpeg failed"])[-1]
                    raise SourceError(f"Could not read {src.name}: {last}")
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        os.replace(tmp, out)
        return key

    def audio(self, key: str) -> np.ndarray:
        """(frames, 2) float32, read-only memory map (empty array for an empty source). Cached per key."""
        a = self._mem.get(key)
        if a is None:
            with self._lock:
                a = self._mem.get(key)
                if a is None:
                    f = self.path(key)
                    n = f.stat().st_size // 8
                    a = (np.memmap(f, dtype=np.float32, mode="r", shape=(n, 2)) if n
                         else np.zeros((0, 2), np.float32))
                    self._mem[key] = a
        return a

    def frames(self, key: str) -> int:
        return self.path(key).stat().st_size // 8

    def unused(self, keep: set[str]) -> tuple[list[Path], int]:
        """Cached 48 kHz copies whose key is not in `keep` (and their total size in bytes)."""
        if not self.folder.is_dir():
            return [], 0
        files = [f for f in self.folder.glob("*.48k.f32") if f.name[:-len(".48k.f32")] not in keep]
        return files, sum(f.stat().st_size for f in files)

    def remove(self, files: list[Path]) -> int:
        """Delete cache copies (never originals). A copy still mapped by an open view is skipped, not forced."""
        n = 0
        for f in files:
            if f.parent != self.folder or not f.name.endswith(".48k.f32"):
                continue
            with self._lock:
                self._mem.pop(f.name[:-len(".48k.f32")], None)
            try:
                f.unlink(); n += 1
            except OSError:
                pass
        return n

    def add_array(self, data: np.ndarray, key: str | None = None) -> str:
        """Register in-memory 48 kHz audio (tests, future generated takes)."""
        data = _stereo(np.asarray(data, dtype=np.float32))
        key = key or hashlib.sha256(data.tobytes()).hexdigest()[:20]
        out = self.path(key)
        if not out.is_file():
            self.folder.mkdir(parents=True, exist_ok=True)
            tmp = out.with_name(out.name + ".partial")
            data.tofile(tmp)
            os.replace(tmp, out)
        self._mem.pop(key, None)
        return key


def _stereo(x: np.ndarray) -> np.ndarray:
    if x.ndim == 1:
        x = x[:, None]
    x = np.repeat(x, 2, axis=1) if x.shape[1] == 1 else x[:, :2]
    return np.ascontiguousarray(x, dtype="<f4")
