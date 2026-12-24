"""Component catalog and availability (Phase 6H-A) — the shared component-management service.

Used by the app and worker (which features exist), by Zero Voice Setup (what to install) and later by the
Component / Update Manager (6H-B). Standard library only. Facts are marked: `tested` = verified on the reference
machine (RTX 3080 10 GB, driver 621.01, Windows 11 x64); anything else is an estimate and is labelled so.
"""
from __future__ import annotations

import json
from pathlib import Path

from .paths import APP, env_python, model

# Model manifests (files, sizes, SHA-256, pinned revisions) generated from the verified ZV_PROVENANCE.json files.
MODELS_FILE = Path(__file__).with_name("install") / "models.json"

COMPONENTS: dict[str, dict] = {
    "core": {
        "title": "Zero Voice application", "required": True, "requires": [], "env": "app",
        "lock": "app.runtime.lock.txt", "models": [], "installed_mb": 260,
        "purpose": "Editor, timeline, recording, mastering, export, projects, packages and the Speech-to-Text "
                   "interface. Includes the private Python runtime and the audio engine.",
        "without": ""},
    "gpu": {
        "title": "NVIDIA acceleration", "requires": [], "hardware": "nvidia", "models": [], "installed_mb": 0,
        "purpose": "CUDA runtime libraries inside the AI environments (no CUDA Toolkit, display driver untouched). "
                   "Adds about 1.8 GB to transcription; voice generation always includes its CUDA runtime.",
        "without": "Voice generation is unavailable; transcription runs on the CPU (slower)."},
    "tts": {
        "title": "Qwen3-TTS voice generation and cloning", "requires": ["core", "gpu"], "env": "qwen3tts",
        "lock": "qwen3tts.lock.txt", "models": ["Qwen3-TTS-12Hz-1.7B-Base"], "installed_mb": 3330,
        "purpose": "Generate narration in your consented voices, regenerate takes, create voice profiles, batch.",
        "without": "Generate, Regenerate, voice creation, voice tests and batch generation are unavailable."},
    "whisper": {
        "title": "Faster Whisper transcription and Voice Quality Inspector", "requires": ["core"],
        "env": "whisper", "lock": "whisper.lock.txt", "gpu_packages": ["nvidia-cublas-cu12", "nvidia-cudnn-cu12"],
        "models": ["faster-whisper-large-v3"], "installed_mb": 2030, "installed_mb_cpu": 260,
        "purpose": "Speech to Text, Inspect (word timing, pronunciation checks), subtitles timed from audio.",
        "without": "Speech to Text, Inspect and audio-timed subtitles are unavailable."},
    "voicedesign": {
        "title": "VoiceDesign (optional)", "requires": ["tts"], "models": ["Qwen3-TTS-12Hz-1.7B-VoiceDesign"],
        "installed_mb": 0,
        "purpose": "Designed voices used by the experimental accent pipelines.",
        "without": "Accent takes that use designed voices are unavailable."},
    "openvoice": {
        "title": "OpenVoice V2 (optional)", "requires": ["tts"], "models": ["OpenVoiceV2", "WavMark"],
        "installed_mb": 0,
        "purpose": "Tone-colour conversion for the experimental accent pipelines (vendored code, MIT).",
        "without": "Accent takes that use conversion are unavailable."},
}
ORDER = ["core", "gpu", "tts", "whisper", "voicedesign", "openvoice"]

# worker job -> components it needs (everything else is pure audio work available with the core)
OP_NEEDS = {"load": ["tts"], "generate_units": ["tts"], "regenerate": ["tts"], "create_voice": ["tts"],
            "voice_test": ["tts"], "accent_takes": ["tts", "voicedesign", "openvoice"],
            "transcribe": ["whisper"], "inspect_file": ["whisper"], "check": ["whisper"]}


def model_manifest(app: Path | None = None) -> dict:
    """Pinned model files; revisions an update activated in this installation (state "model_overrides") win."""
    mm = json.loads(MODELS_FILE.read_text(encoding="utf-8")) if MODELS_FILE.is_file() else {}
    for name, m in install_state(app or APP).get("model_overrides", {}).items():
        mm[name] = {**m, "bytes": sum(f["size"] for f in m["files"].values())}
    return mm


def _model_ok(name: str) -> bool:
    d = model(name)
    files = model_manifest().get(name, {}).get("files")
    if files:
        return all((d / f).is_file() for f in files)
    return d.is_dir() and any(d.iterdir())


def available() -> dict[str, bool]:
    """Which components are present (cheap: file presence; Setup's Repair does the full hash check)."""
    tts_env = env_python("qwen3tts").is_file()
    return {"core": True,
            "tts": tts_env and _model_ok("Qwen3-TTS-12Hz-1.7B-Base"),
            "whisper": env_python("whisper").is_file() and _model_ok("faster-whisper-large-v3"),
            "voicedesign": tts_env and _model_ok("Qwen3-TTS-12Hz-1.7B-VoiceDesign"),
            "openvoice": tts_env and _model_ok("OpenVoiceV2") and _model_ok("WavMark")}


def missing_for(op: str, avail: dict | None = None) -> list[str]:
    avail = available() if avail is None else avail
    return [c for c in OP_NEEDS.get(op, []) if not avail.get(c)]


def missing_message(missing: list[str]) -> str:
    names = ", ".join(COMPONENTS[c]["title"] for c in missing)
    return f"Not installed: {names}. Add it in Settings > Components & Updates (or Zero Voice Setup > Modify)."


def resolve(selected) -> list[str]:
    """Add every component the selection depends on; return them in install order."""
    out, todo = set(), list(selected)
    while todo:
        c = todo.pop()
        if c not in out:
            out.add(c)
            todo += COMPONENTS[c]["requires"]
    out.add("core")
    return [c for c in ORDER if c in out]


def dependents(comp: str) -> list[str]:
    return [c for c in ORDER if comp in COMPONENTS[c]["requires"]]


STATE_NAME = "zerovoice.install.json"


def install_state(app: Path = APP) -> dict:
    f = app / STATE_NAME
    return json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
