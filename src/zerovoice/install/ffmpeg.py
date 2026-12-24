"""FFmpeg component (Phase 6H-B): pinned download, functional verification, reuse of existing installations.

FFmpeg is never redistributed with Zero Voice. Setup downloads the pinned build below from its upstream publisher
(BtbN FFmpeg-Builds, linked from ffmpeg.org) on the user's request and verifies its SHA-256 (GitHub release digest).
The GPL build is pinned because Voice Expert's speed / pitch effects need librubberband (GPL); Zero Voice runs
ffmpeg.exe as a separate program and does not link to it. Its licence travels inside the downloaded archive.
"""
from __future__ import annotations

import shutil
import subprocess
import zipfile
from pathlib import Path

from . import downloader as D

NO_WINDOW = 0x08000000
PIN = {
    "version": "9.1 (n9.1-34-g0cad0744d7)", "license": "GPL-3.0 (upstream build; not redistributed by Zero Voice)",
    "source": "https://github.com/BtbN/FFmpeg-Builds (autobuild-2026-12-14-12-45)",
    "url": "https://github.com/FFmpeg-Builds/FFmpeg-Builds/releases/download/autobuild-2026-12-14-12-45/"
           "ffmpeg-n9.1-34-g0cad0744d7-win64-gpl-shared-9.1.zip",
    "size": 92170234, "sha256": "12ac39d52b937d44f97022ea9e2889bb61dc7c88f826eef4b86557de7ec42f6a",
}
ENCODERS = ["pcm_s16le", "pcm_s24le", "pcm_f32le", "flac", "libmp3lame", "aac", "libvorbis", "libopus", "wmav2"]
FILTERS = ["aresample=44100:resampler=soxr", "ebur128=peak=true:framelog=quiet", "acompressor", "alimiter",
           "afftdn=nr=1", "agate", "deesser", "equalizer=f=1000:t=q:w=1:g=2", "highpass=f=80", "highshelf=g=1",
           "lowshelf=g=1", "bandreject=f=50", "volume=0.5", "pan=mono|c0=c0", "rubberband=tempo=1.0"]
# feature that is lost when a filter / encoder is missing (shown instead of failing silently)
NEEDED_FOR = {"rubberband": "Voice Expert speed / pitch", "libmp3lame": "MP3 export", "libopus": "Opus export",
              "libvorbis": "OGG export", "aac": "AAC / M4A export", "wmav2": "WMA export",
              "afftdn": "noise reduction", "deesser": "de-essing", "ebur128": "loudness measurement",
              "aresample": "high-quality resampling (soxr)"}


def _run(exe: Path, args: list[str], timeout=30) -> subprocess.CompletedProcess:
    return subprocess.run([str(exe), "-hide_banner", "-nostdin", *args], capture_output=True, text=True,
                          timeout=timeout, creationflags=NO_WINDOW, errors="replace")


def check(bin_dir: Path) -> dict:
    """Functional check: every required encoder and audio filter must process a 0.2 s test signal."""
    exe = Path(bin_dir) / "ffmpeg.exe"
    if not exe.is_file():
        return {"ok": False, "version": None, "missing": ["ffmpeg.exe"], "lost": ["all FFmpeg features"]}
    try:
        v = _run(exe, ["-version"]).stdout.splitlines()[0]
    except (OSError, IndexError, subprocess.SubprocessError):
        return {"ok": False, "version": None, "missing": ["ffmpeg.exe (does not run)"], "lost": ["all FFmpeg features"]}
    src = ["-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:duration=0.2"]
    missing = []
    for e in ENCODERS:
        fmt = {"libopus": "ogg", "libvorbis": "ogg", "aac": "adts", "libmp3lame": "mp3", "flac": "flac",
               "wmav2": "asf"}.get(e, "wav")
        if _run(exe, [*src, "-c:a", e, "-f", fmt, "-y", "NUL"]).returncode:
            missing.append(e)
    for f in FILTERS:
        if _run(exe, [*src, "-af", f, "-f", "null", "-"]).returncode:
            missing.append(f.split("=")[0])
    return {"ok": not missing, "version": v.replace("ffmpeg version ", "").split(" Copyright")[0], "missing": missing,
            "lost": sorted({NEEDED_FOR.get(m, m) for m in missing})}


def install(dest: Path, downloads: Path, cancel=None, progress=None) -> Path:
    """Download (resumable, SHA-256 verified) and extract the pinned build into dest\\<version>\\; returns bin dir.
    Extraction goes to a staging folder first; an existing verified copy is reused."""
    name = Path(PIN["url"]).name
    target = Path(dest) / name.removesuffix(".zip")
    if check(target / "bin")["ok"]:
        return target / "bin"
    z = D.download(PIN["url"], Path(downloads) / name, PIN["size"], PIN["sha256"], cancel=cancel, progress=progress)
    stage = target.with_name(target.name + ".staged")
    shutil.rmtree(stage, ignore_errors=True)
    with zipfile.ZipFile(z) as zz:
        for m in zz.infolist():                      # refuse absolute / parent paths (zip slip)
            p = Path(m.filename)
            if p.is_absolute() or ".." in p.parts:
                raise D.IntegrityError(f"unsafe path in archive: {m.filename}")
        zz.extractall(stage)
    inner = next((p for p in stage.iterdir() if p.is_dir()), stage)
    res = check(inner / "bin")
    if not res["ok"]:
        shutil.rmtree(stage, ignore_errors=True)
        raise D.IntegrityError(f"Downloaded FFmpeg is missing {res['missing']}")
    shutil.rmtree(target, ignore_errors=True)
    shutil.move(str(inner), str(target))
    shutil.rmtree(stage, ignore_errors=True)
    return target / "bin"
