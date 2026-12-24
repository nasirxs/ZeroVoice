"""Resumable, verified downloads for Zero Voice Setup (6H-A). Standard library only.

A file is written to `<target>.part`; an interrupted download resumes with an HTTP Range request; the final file
only appears (atomic rename) after its size and SHA-256 match the pinned manifest. Corrupt or incomplete files are
never used. Only HTTPS sources are accepted (HTTP only for 127.0.0.1 test servers).
"""
from __future__ import annotations

import hashlib
import os
import shutil
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

CHUNK = 1 << 20
UA = "ZeroVoiceSetup/1.0"


class Cancelled(Exception):
    pass


class IntegrityError(Exception):
    pass


def sha256(path: Path, cancel: threading.Event | None = None, progress=None) -> str:
    h, done = hashlib.sha256(), 0
    with open(path, "rb") as f:
        while b := f.read(CHUNK * 4):
            if cancel is not None and cancel.is_set():
                raise Cancelled()
            h.update(b); done += len(b)
            if progress:
                progress(done)
    return h.hexdigest()


def verify(path: Path, size: int | None, digest: str | None, cancel=None, progress=None) -> bool:
    p = Path(path)
    if not p.is_file() or (size is not None and p.stat().st_size != size):
        return False
    return digest is None or sha256(p, cancel, progress) == digest


def _check_url(url: str):
    u = urlparse(url)
    if not (u.scheme == "https" or (u.scheme == "http" and u.hostname in ("127.0.0.1", "localhost"))):
        raise ValueError(f"Refusing insecure download source: {url}")


def download(url: str, target: Path, size: int | None, digest: str | None, *, cancel: threading.Event | None = None,
             progress=None, retries: int = 4, timeout: float = 30.0) -> Path:
    """Download `url` to `target` (resume, retry with backoff, cancel, size + SHA-256 check). Returns target."""
    _check_url(url)
    target = Path(target)
    if verify(target, size, digest, cancel):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    attempt = 0
    while True:
        if cancel is not None and cancel.is_set():
            raise Cancelled()
        have = part.stat().st_size if part.exists() else 0
        if size is not None and have > size:          # garbage from another file: start over
            part.unlink(); have = 0
        try:
            if size is None or have < size:
                req = urllib.request.Request(url, headers={"User-Agent": UA, **({"Range": f"bytes={have}-"} if have else {})})
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    if have and r.status != 206:      # server ignored the range: restart cleanly
                        have = 0
                    with open(part, "ab" if have else "wb") as f:
                        while b := r.read(CHUNK):
                            if cancel is not None and cancel.is_set():
                                raise Cancelled()
                            f.write(b); have += len(b)
                            if progress:
                                progress(have, size)
            if size is not None and part.stat().st_size != size:
                raise IntegrityError(f"{target.name}: incomplete ({part.stat().st_size} of {size} bytes)")
            if digest is not None and sha256(part, cancel) != digest:
                part.unlink()                          # corrupt: never resume from it
                raise IntegrityError(f"{target.name}: checksum mismatch")
            os.replace(part, target)
            return target
        except Cancelled:
            raise                                      # keep .part: the next run resumes
        except (urllib.error.URLError, OSError, IntegrityError, TimeoutError) as e:
            attempt += 1
            if attempt > retries:
                raise IntegrityError(f"Download failed after {retries} retries: {target.name} ({e})") from e
            time.sleep(min(2 ** attempt, 20) if not isinstance(e, IntegrityError) else 0.5)


def place(src: Path, dst: Path) -> str:
    """Reuse a verified local file: hard link when on the same volume (no extra space), else copy."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    if tmp.exists():
        tmp.unlink()
    try:
        os.link(src, tmp); how = "linked"
    except OSError:
        shutil.copy2(src, tmp); how = "copied"
    os.replace(tmp, dst)
    return how
