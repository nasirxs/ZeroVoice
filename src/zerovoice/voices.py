"""Saved voice profiles. A voice is usable only if its speaker folder holds a consent record.

Layout: voice_samples/<speaker>/consent.md and voice_samples/<speaker>/signature/<profile>.json, where the profile
names a reusable prompt file (`prompt_file`) and its SHA-256 (`prompt_sha256`). Voice id = "<speaker>/<profile>".
Pure Python (no torch), so the UI process can list voices too.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from zerovoice.paths import VOICES as VOICES_DIR  # noqa: E402
CONSENT_FILE = "consent.md"
DEFAULT_VOICE = "owner/owner_signature"
# Profile architecture (Phase 6L-F). Every profile is <speaker>/signature/<id>.json + its prompt file:
#   kind "factory" (shipped/approved, `protected`: never edited or deleted by the app) or "custom" (user-made, 6B);
#   group "voice" (identity) or "performance" (an approved delivery of the same identity); `sort` orders the list.
# Upcoming (not implemented): up to FAVORITE_SLOTS favourite slots that reference profile ids, and a custom profile
# manager; both build on these ids, so no second profile system is needed.
FAVORITE_SLOTS = 15


class VoiceError(Exception):
    pass


def _profiles(root: Path):
    for prof in sorted(root.glob("*/signature/*.json")):
        try:
            d = json.loads(prof.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if "prompt_file" in d:
            yield prof, d


def list_voices(root: Path | None = None) -> list[dict]:
    root = root or VOICES_DIR
    out = []
    for prof, d in _profiles(root):
        speaker = prof.parents[1]
        out.append({"id": f"{speaker.name}/{prof.stem}", "name": d.get("name", prof.stem),
                    "engine": d.get("engine"), "language": d.get("language"), "default": bool(d.get("default")),
                    "consent": (speaker / CONSENT_FILE).is_file(), "profile": str(prof),
                    "group": d.get("group", "voice"), "role": d.get("role"), "kind": d.get("kind", "custom"),
                    "protected": bool(d.get("protected") or d.get("default")), "sort": d.get("sort", 1000)})
    # default first, then identities, then performances of them (stable within a group)
    out.sort(key=lambda v: (not v["default"], v["group"] == "performance", v["sort"], v["name"].lower()))
    return out


def resolve(voice_id: str = DEFAULT_VOICE, root: Path | None = None, verify: bool = True) -> dict:
    """Return the profile dict plus absolute `prompt_path`; refuses voices without consent or with a changed prompt."""
    root = root or VOICES_DIR
    speaker, _, name = voice_id.partition("/")
    prof = root / speaker / "signature" / f"{name}.json"
    if not speaker or not name or not prof.is_file():
        raise VoiceError(f"Unknown voice '{voice_id}'.")
    if not (root / speaker / CONSENT_FILE).is_file():
        raise VoiceError(f"Voice '{voice_id}' has no consent record ({CONSENT_FILE}); it cannot be used.")
    d = json.loads(prof.read_text(encoding="utf-8"))
    prompt = prof.parent / d["prompt_file"]
    if not prompt.is_file():
        raise VoiceError(f"Voice prompt missing: {prompt.name}")
    if verify and d.get("prompt_sha256") and hashlib.sha256(prompt.read_bytes()).hexdigest() != d["prompt_sha256"]:
        raise VoiceError(f"Voice prompt {prompt.name} does not match its recorded SHA-256; refusing to use it.")
    return {**d, "id": voice_id, "prompt_path": str(prompt)}


# ---------------- new profiles (Phase 6B) ----------------
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402

SLUG = re.compile(r"^[a-z0-9][a-z0-9_]{1,39}$")
MIN_REF_S, MAX_REF_S = 5.0, 90.0
AUDIO_EXT = {".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aac", ".wma"}


def slugify(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]
    return s if len(s) >= 2 else "voice"


def write_consent(speaker: str, speaker_name: str, relation: str, statement: str, root: Path | None = None) -> Path:
    root = root or VOICES_DIR
    """Consent record for a speaker folder, written only after the user confirmed it in the app."""
    if not SLUG.match(speaker):
        raise VoiceError("Speaker id: 2-40 lowercase letters, digits or _.")
    if not speaker_name.strip() or not statement.strip():
        raise VoiceError("Speaker name and the consent statement are required.")
    f = root / speaker / CONSENT_FILE
    if f.exists():
        return f
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(f"# Voice consent record\n\n- Speaker: {speaker_name.strip()}\n- Relationship: {relation.strip()}\n"
                 f"- Recorded: {time.strftime('%Y-%m-%d %H:%M:%S')} (confirmed in Zero Voice)\n\n## Statement\n\n"
                 f"{statement.strip()}\n\nVoice data for this speaker stays on this computer and is never uploaded.\n",
                 encoding="utf-8")
    return f


def _decode(src: Path, sr: int = 48000):
    import numpy as np
    exe = shutil.which("ffmpeg")
    if not exe:
        raise VoiceError("FFmpeg not found (needed to read the recording).")
    r = subprocess.run([exe, "-hide_banner", "-loglevel", "error", "-i", str(src), "-ac", "1", "-ar", str(sr),
                        "-f", "f32le", "pipe:1"], capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    if r.returncode != 0:
        raise VoiceError(f"Cannot read {src.name}: {r.stderr.decode(errors='replace').strip()[-200:]}")
    return np.frombuffer(r.stdout, np.float32).copy()


def new_profile_files(speaker: str, profile: str, name: str, references: list[str], root: Path | None = None) -> dict:
    """Copy the original recordings (untouched) into <speaker>/reference/, build one 48 kHz/24-bit mono working
    reference (≤ 90 s) and return paths plus `finish(info)` that writes the profile JSON with the prompt SHA-256."""
    import numpy as np
    import soundfile as sf
    root = root or VOICES_DIR
    if not SLUG.match(speaker) or not SLUG.match(profile):
        raise VoiceError("Profile id: 2-40 lowercase letters, digits or _.")
    spk = root / speaker
    if not (spk / CONSENT_FILE).is_file():
        raise VoiceError("No consent record for this speaker; it must be confirmed first.")
    sig = spk / "signature"
    prof = sig / f"{profile}.json"
    if prof.exists():
        raise VoiceError(f"Profile '{speaker}/{profile}' already exists.")
    srcs = [Path(r) for r in references]
    if not srcs or any(not f.is_file() or f.suffix.lower() not in AUDIO_EXT for f in srcs):
        raise VoiceError("Choose one or more audio files (WAV, FLAC, MP3, M4A, OGG).")
    (spk / "reference").mkdir(parents=True, exist_ok=True)
    kept, parts = [], []
    for f in srcs:
        dst = spk / "reference" / f.name
        k = 1
        while dst.exists() and dst.read_bytes() != f.read_bytes():
            dst = spk / "reference" / f"{f.stem}_{k}{f.suffix}"; k += 1
        if not dst.exists():
            shutil.copy2(f, dst)                   # the original recording, byte for byte
        kept.append(dst)
        parts.append(_decode(dst))
    gap = np.zeros(int(0.3 * 48000), np.float32)
    w = np.concatenate([x for p in parts for x in (p, gap)][:-1])
    dur = len(w) / 48000
    if dur < MIN_REF_S:
        raise VoiceError(f"Only {dur:.1f} s of audio; at least {MIN_REF_S:.0f} s of clear speech is needed "
                         "(30-60 s recommended).")
    w = w[: int(MAX_REF_S * 48000)]
    peak = float(np.max(np.abs(w))) or 1.0
    sig.mkdir(parents=True, exist_ok=True)
    ref = sig / f"{profile}_reference.wav"
    sf.write(ref, w, 48000, subtype="PCM_24")
    prompt = sig / f"{profile}.prompt.pt"

    def finish(info) -> Path:
        d = {"name": name.strip() or profile, "engine": "qwen3tts-12hz-1.7b-base",
             "prompt_file": prompt.name, "prompt_sha256": hashlib.sha256(prompt.read_bytes()).hexdigest(),
             "prompt_mode": "x_vector_only (speaker embedding only; same method as the default voice)",
             "prompt_source_audio": str(ref.relative_to(root)), "original_recordings": [str(k.relative_to(root))
                                                                                         for k in kept],
             "tone_reference": [ref.relative_to(spk).as_posix()], "language": "English", "seed": 1234,
             "generation_params": "model defaults (generation_config.json)", "reference_seconds": round(min(dur,
                                                                                                         MAX_REF_S), 2),
             "reference_peak": round(peak, 4), "created": time.strftime("%Y-%m-%d %H:%M:%S"), "default": False,
             "status": "Custom profile created in Zero Voice (not reviewed)"}
        tmp = prof.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(d, indent=2), encoding="utf-8")
        tmp.replace(prof)
        return prof

    return {"reference_wav": str(ref), "prompt_path": str(prompt), "finish": finish, "seconds": dur}
