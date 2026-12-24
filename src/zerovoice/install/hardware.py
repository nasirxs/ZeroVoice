"""System detection and compatibility assessment for Zero Voice Setup (6H-A). Standard library only.

Classification is deliberately conservative: `tested` only for what was verified on the reference machine;
`experimental` for configurations that meet the documented minimums but were not tested; `unsupported` otherwise.
No compatibility is claimed for AMD / Intel GPUs or for CPU voice generation (not validated).
"""
from __future__ import annotations

import ctypes
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

NO_WINDOW = 0x08000000
# Verified reference configuration (HARDWARE.md, Phases 3-6).
TESTED_GPUS = {"NVIDIA GeForce RTX 3080"}
TESTED_DRIVER = 621.01
# Documented minimums (NVIDIA release notes; NOT tested here): CUDA 13.0 runtime (torch cu130) needs an R580+ driver,
# CUDA 12.x libraries (CTranslate2 / Faster Whisper) need R525+ on Windows.
MIN_DRIVER_CUDA13 = 580.0
MIN_DRIVER_CUDA12 = 525.0
MIN_VRAM_TTS_GB = 8.0          # estimate: tested on 10 GB; the 1.7B model in bf16 plus activations
DRIVER_URL = "https://www.nvidia.com/Download/index.aspx"


def _run(cmd: list[str], timeout: float = 10) -> str:
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, creationflags=NO_WINDOW)
        return r.stdout.strip() if r.returncode == 0 else ""
    except (OSError, subprocess.SubprocessError):
        return ""


def _ram_gb() -> float:
    class MS(ctypes.Structure):
        _fields_ = [("len", ctypes.c_ulong), ("load", ctypes.c_ulong), ("total", ctypes.c_ulonglong),
                    ("avail", ctypes.c_ulonglong), ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong),
                    ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong), ("ae", ctypes.c_ulonglong)]
    m = MS(); m.len = ctypes.sizeof(MS)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return round(m.total / 2**30, 1)


def _cpu() -> str:
    try:
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
    except OSError:
        return platform.processor()


def _nvidia() -> list[dict]:
    smi = shutil.which("nvidia-smi") or str(Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe")
    out = _run([smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader,nounits"])
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 3:
            try:
                gpus.append({"name": parts[0], "vram_gb": round(float(parts[1]) / 1024, 1),
                             "driver": parts[2], "vendor": "NVIDIA"})
            except ValueError:
                pass
    return gpus


def _other_gpus() -> list[str]:
    out = _run(["powershell", "-NoProfile", "-Command",
                "(Get-CimInstance Win32_VideoController).Name"], timeout=20)
    return [n.strip() for n in out.splitlines() if n.strip()]


def ffmpeg_candidates() -> list[Path]:
    found = []
    w = shutil.which("ffmpeg")
    if w:
        found.append(Path(w).parent)
    base = Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "WinGet" / "Packages"
    if base.is_dir():
        found += [p.parent for p in base.glob("*FFmpeg*/*/bin/ffmpeg.exe")]
    seen, out = set(), []
    for p in found:
        if str(p).lower() not in seen:
            seen.add(str(p).lower()); out.append(p)
    return out


def detect() -> dict:
    v = sys.getwindowsversion()
    nv = _nvidia()
    names = _other_gpus()
    others = [n for n in names if not any(g["name"] in n or n in g["name"] for g in nv)]
    return {"windows": f"Windows {'11' if v.build >= 22000 else v.major} (build {v.build})", "build": v.build,
            "arch": platform.machine(), "cpu": _cpu(), "cores": os.cpu_count(), "ram_gb": _ram_gb(),
            "nvidia": nv, "other_gpus": others, "ffmpeg": [str(p) for p in ffmpeg_candidates()]}


def _drv(g: dict) -> float:
    try:
        return float(g["driver"])
    except (KeyError, ValueError):
        return 0.0


def assess(hw: dict) -> dict[str, dict]:
    """Per component: status tested | experimental | unsupported, mode (gpu/cpu) and a plain-language reason."""
    res = {}
    x64 = hw["arch"].upper() in ("AMD64", "X86_64")
    res["core"] = ({"status": "tested", "reason": "Windows 11 x64 is the tested platform."} if x64 and hw["build"] >= 22000
                   else {"status": "experimental", "reason": "Windows 10 x64 has not been tested."} if x64
                   else {"status": "unsupported", "reason": "Zero Voice needs 64-bit Windows on x64."})
    g = max(hw["nvidia"], key=lambda d: d["vram_gb"], default=None)
    if g is None:
        gpu = {"status": "unsupported", "reason": "No NVIDIA GPU found. "
               + ("Other GPUs (" + ", ".join(hw["other_gpus"]) + ") are not supported. " if hw["other_gpus"] else "")}
    elif _drv(g) < MIN_DRIVER_CUDA12:
        gpu = {"status": "unsupported", "reason": f"NVIDIA driver {g['driver']} is too old. Install the latest "
               f"Game Ready or Studio driver from {DRIVER_URL} (Setup never replaces display drivers)."}
    elif g["name"] in TESTED_GPUS and _drv(g) >= TESTED_DRIVER:
        gpu = {"status": "tested", "reason": f"{g['name']} {g['vram_gb']} GB, driver {g['driver']} (tested)."}
    else:
        gpu = {"status": "experimental", "reason": f"{g['name']} {g['vram_gb']} GB, driver {g['driver']}: "
               f"meets the documented minimum but has not been tested."}
    res["gpu"] = gpu
    if g is None or _drv(g) < MIN_DRIVER_CUDA13:
        why = ("needs an NVIDIA GPU" if g is None else
               f"needs NVIDIA driver {MIN_DRIVER_CUDA13:.0f} or newer (installed {g['driver']}); update it from {DRIVER_URL}")
        res["tts"] = {"status": "unsupported", "reason": f"Voice generation {why}. CPU generation is not supported."}
    elif g["vram_gb"] < MIN_VRAM_TTS_GB:
        res["tts"] = {"status": "unsupported", "reason": f"Voice generation needs at least {MIN_VRAM_TTS_GB:.0f} GB "
                      f"of GPU memory (estimate; {g['vram_gb']} GB found)."}
    else:
        res["tts"] = {"status": gpu["status"], "reason": gpu["reason"]}
    if gpu["status"] != "unsupported":
        res["whisper"] = {"status": gpu["status"], "mode": "gpu", "reason": gpu["reason"]}
    else:
        res["whisper"] = {"status": "tested", "mode": "cpu",
                          "reason": "Runs on the CPU (int8, tested; about 1.4× real time on the reference CPU)."}
    if hw["ram_gb"] < 8:
        res["whisper"] = {"status": "unsupported", "mode": "cpu", "reason": "Transcription needs at least 8 GB RAM."}
    for c in ("voicedesign", "openvoice"):
        res[c] = dict(res["tts"])
    return res


def recommend(assessment: dict, mode: str) -> list[str]:
    ok = lambda c: assessment[c]["status"] != "unsupported"  # noqa: E731
    if mode == "minimal":
        return ["core"]
    if mode == "full":
        return [c for c in ("core", "gpu", "tts", "whisper", "voicedesign", "openvoice") if ok(c)]
    # recommended: what the hardware runs well; the experimental accent tools stay opt-in
    return [c for c in ("core", "gpu", "tts", "whisper") if ok(c)]


def free_gb(path: Path) -> float:
    p = Path(path)
    while not p.exists() and p.parent != p:
        p = p.parent
    return round(shutil.disk_usage(p).free / 2**30, 1)
