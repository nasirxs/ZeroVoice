"""EXPERIMENTAL accent alternatives (Phase 6B) — reuses the Phase 3C pipeline A, no new models.

    VoiceDesign (native American / British delivery, designed voice)  →  OpenVoice V2 tone-colour conversion
    towards the selected voice profile (identity)  →  WavMark watermark (kept, as in Phase 3C)  →  24 kHz take.

The original voice was preferred over every converted variant in a listening review: the conversion keeps the accent of the designed voice but only part of the speaker's identity. So accent takes are only
ever ADDED as extra, clearly labelled takes. They are never selected automatically, never replace an existing take,
and the default accent is always the original Signature voice.

Models load one at a time (the Base model is unloaded first; VoiceDesign is unloaded before OpenVoice).
"""
from __future__ import annotations

import gc
import json
from pathlib import Path

import numpy as np

from zerovoice.paths import model as _model  # noqa: E402
VD_DIR = _model("Qwen3-TTS-12Hz-1.7B-VoiceDesign")
ORIGINAL = "signature"
ACCENTS = {
    ORIGINAL: {"name": "Original Signature accent", "experimental": False},
    "us": {"name": "American English (experimental)", "experimental": True, "tag": "US"},
    "uk": {"name": "British English (experimental)", "experimental": True, "tag": "UK"},
}
TAU = 0.3                 # conversion strength used in the Phase 3C review
OUT_SR = 24000            # same rate as the Base model's takes
SEED_STRIDE = 5000        # accent take n of sentence i: seed = base + i + 5000 * n (never collides with +1000/attempt)
# Phase 3C VoiceDesign wording (voice description is pitch-based only)
VOICE_DESC = "An adult speaker with a low, warm, resonant voice"
DELIVERY = {
    "podcast": "Professional podcast host: confident, warm, conversational and clear, with relaxed pacing and friendly "
               "emphasis.",
    "hook": "Energetic YouTube intro: excited, punchy and intriguing, with wide pitch variation, strong emphasis on key "
            "words and short dramatic pauses.",
}
ACCENT_TEXT = {"us": "a natural General American accent",
               "uk": "a natural Standard Southern British (Received Pronunciation) accent"}


def instruct(accent: str, style: str) -> str:
    return f"{VOICE_DESC} and {ACCENT_TEXT[accent]}. {DELIVERY.get(style, DELIVERY['podcast'])}"


def available() -> tuple[bool, str]:
    from .engines.openvoice_converter import DEFAULT_DIR, WAVMARK_FILE
    for p, what in ((VD_DIR / "model.safetensors", "VoiceDesign model"), (DEFAULT_DIR / "checkpoint.pth",
                    "OpenVoice converter"), (WAVMARK_FILE, "WavMark watermark model")):
        if not p.is_file():
            return False, f"{what} not found ({p})"
    return True, "ok"


def tone_references(voice: dict) -> list[Path]:
    """Clips that define the target voice's tone colour. Profiles may list `tone_reference`; the owner profile uses
    the same two excerpts as the approved Phase 3C run."""
    prof = Path(voice["prompt_path"]).parent
    speaker = prof.parent
    refs = [speaker / r for r in voice.get("tone_reference") or []]
    if not refs and (speaker / "ref_12s.wav").is_file():
        refs = [speaker / "ref_12s.wav", speaker / "ref_28s.wav"]
    refs = [r for r in refs if r.is_file()]
    if not refs:
        raise FileNotFoundError(f"No reference audio for the tone colour of '{voice['id']}'.")
    return refs


def design(items: list[dict], accent: str, style: str, on_item=None, cancelled=lambda: False) -> list[np.ndarray]:
    """VoiceDesign pass: items [{"text", "seed"}] -> designed 24 kHz waveforms. Loads and fully unloads the model."""
    import torch
    from qwen_tts import Qwen3TTSModel
    m = Qwen3TTSModel.from_pretrained(str(VD_DIR), device_map="cuda:0", dtype=torch.bfloat16,
                                      attn_implementation="sdpa", local_files_only=True)
    out = []
    try:
        for k, it in enumerate(items):
            if cancelled():
                break
            torch.manual_seed(it["seed"]); torch.cuda.manual_seed_all(it["seed"])
            wavs, sr = m.generate_voice_design(text=it["text"], instruct=instruct(accent, style), language="English")
            w = np.asarray(wavs[0], np.float32)
            if sr != OUT_SR:
                import librosa
                w = librosa.resample(w, orig_sr=sr, target_sr=OUT_SR).astype(np.float32)
            out.append(w)
            if on_item:
                on_item(k)
    finally:
        del m
        gc.collect(); torch.cuda.empty_cache()
    return out


def convert(src_wavs: list[Path], voice: dict, on_item=None, cancelled=lambda: False) -> list[np.ndarray]:
    """OpenVoice tone-colour conversion of designed clips to the profile's voice (watermarked), 24 kHz."""
    import librosa
    import torch
    from .engines.openvoice_converter import ToneColorConverter
    tc = ToneColorConverter()
    out = []
    try:
        tgt = tc.extract_se(tone_references(voice))
        for k, src in enumerate(src_wavs):
            if cancelled():
                break
            w, sr = tc.convert(src, tc.extract_se([src]), tgt, tau=TAU)
            out.append(librosa.resample(np.asarray(w, np.float32), orig_sr=sr, target_sr=OUT_SR).astype(np.float32))
            if on_item:
                on_item(k)
    finally:
        tc.unload()
        gc.collect(); torch.cuda.empty_cache()
    return out


def describe() -> str:
    return json.dumps({k: v["name"] for k, v in ACCENTS.items()})
