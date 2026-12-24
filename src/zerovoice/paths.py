"""Installation layout (Phase 6H-A): the one place that knows where Zero Voice keeps its folders.

Without a layout file (the development checkout) every folder is the historical one, relative to the application
folder — existing checkouts keep working unchanged. Zero Voice Setup writes `zerovoice.layout.json` next to `src\\` so
an installed copy can keep environments, models, projects, recordings, voices, cache and exports anywhere
(spaces and Unicode supported). Standard library only: imported by the UI, the worker and the installer.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

APP = Path(__file__).resolve().parents[2]          # application folder (holds src\, scripts\)
LAYOUT_NAME = "zerovoice.layout.json"
KEYS = ("envs", "models", "projects", "recordings", "voices", "cache", "exports", "output", "config", "ffmpeg")


def defaults(app: Path = APP) -> dict[str, Path | None]:
    return {"envs": app / "envs", "models": app / "models", "projects": app / "projects",
            "recordings": app / "projects" / "Recordings", "voices": app / "voice_samples", "cache": app / "cache",
            "exports": app / "projects" / "exports", "output": app / "output", "config": app / "config",
            "ffmpeg": None}


EXPLICIT: set[str] = set()      # keys a layout file sets (installed copy); others follow their defaults


def load(app: Path = APP) -> dict[str, Path | None]:
    d = defaults(app)
    f = app / LAYOUT_NAME
    if f.is_file():
        raw = json.loads(f.read_text(encoding="utf-8"))
        for k in KEYS:
            if raw.get(k):
                d[k] = Path(raw[k])
                EXPLICIT.add(k)
    return d


L = load()
ENVS, MODELS, PROJECTS, RECORDINGS = L["envs"], L["models"], L["projects"], L["recordings"]
VOICES, CACHE, EXPORTS, OUTPUT, CONFIG = L["voices"], L["cache"], L["exports"], L["output"], L["config"]
FFMPEG_DIR = L["ffmpeg"]


def env_python(name: str, gui: bool = False) -> Path:
    return ENVS / name / "Scripts" / ("pythonw.exe" if gui else "python.exe")


def model(name: str) -> Path:
    return MODELS / name


def use_ffmpeg() -> None:
    """Put the FFmpeg chosen by Setup first on PATH (child processes inherit it). No-op in the dev checkout."""
    if FFMPEG_DIR and (FFMPEG_DIR / "ffmpeg.exe").is_file():
        p = os.environ.get("PATH", "")
        if str(FFMPEG_DIR) not in p.split(os.pathsep):
            os.environ["PATH"] = str(FFMPEG_DIR) + os.pathsep + p


use_ffmpeg()
