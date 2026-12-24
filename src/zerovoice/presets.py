"""Approved style presets (src/zerovoice/style_presets.json) and their exact rendering.

Read-only with respect to the presets: nothing here writes the JSON. Rendering reproduces the approved takes
bit-exactly (verified in tests/test_presets_render.py). Torch is only needed by the render functions.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

PRESETS_FILE = Path(__file__).with_name("style_presets.json")
from zerovoice.paths import VOICES as _VOICES  # noqa: E402
SIGNATURE_DIR = _VOICES / "owner" / "signature"
TRIM = {"rel_db": -45.0, "margin_s": 0.04}


FACTORY_FILE = Path(__file__).with_name("factory_presets.json")   # 6H-B: public, voice-independent


def load_style_presets() -> dict:
    """The personal presets when this installation has them (the owner's Signature presets, never distributed),
    otherwise the public factory presets, which use whichever voice is selected."""
    f = PRESETS_FILE if PRESETS_FILE.is_file() else FACTORY_FILE
    return json.loads(f.read_text(encoding="utf-8"))["presets"]


def get_preset(name: str) -> dict:
    p = load_style_presets()
    if name not in p:
        raise KeyError(f"Unknown style preset '{name}'. Available: {', '.join(p)}")
    return p[name]


def unit_of(preset: dict) -> str:
    """'sentence' for per-sentence presets (individually regenerable), 'clip' for single-pass presets."""
    return "sentence" if preset["generation"]["mode"] == "paced" else "clip"


def trim_silence(w: np.ndarray, sr: int, rel_db: float = TRIM["rel_db"], margin: float = TRIM["margin_s"]) -> np.ndarray:
    fr = max(1, int(0.01 * sr))
    n = len(w) // fr
    if n == 0:
        return w
    rms = np.sqrt((w[: n * fr].reshape(n, fr) ** 2).mean(1) + 1e-12)
    on = np.where(20 * np.log10(rms / rms.max()) > rel_db)[0]
    if len(on) == 0:
        return w
    a, b = max(0, on[0] * fr - int(margin * sr)), min(len(w), (on[-1] + 1) * fr + int(margin * sr))
    return w[a:b]


def assemble(pieces: list[np.ndarray], sr: int, pause_s) -> tuple[np.ndarray, list[tuple[float, float]]]:
    """Join sentence audio with pauses; returns audio and each sentence's (start, end) in seconds.
    pause_s: one fixed pause, or a list with the pause AFTER each piece (Phase 6B per-sentence pauses)."""
    out, spans, pos = [], [], 0
    pauses = pause_s if isinstance(pause_s, (list, tuple)) else [pause_s] * len(pieces)
    for i, p in enumerate(pieces):
        if i:
            gap = np.zeros(int(pauses[i - 1] * sr), np.float32)
            out.append(gap); pos += len(gap)
        out.append(p.astype(np.float32)); spans.append((pos / sr, (pos + len(p)) / sr)); pos += len(p)
    return np.concatenate(out).astype(np.float32), spans


def render_sentence(engine, prompt_items, text: str, seed: int, trim: bool = True, **gen_params):
    """Approved presets use model defaults (no gen_params); Voice Expert overrides pass through unchanged."""
    r = engine.generate(text, prompt_items, language="English", seed=seed, **gen_params)
    return (trim_silence(r.wav, r.sample_rate) if trim else r.wav), r.sample_rate


def sentence_seed(base_seed: int, index: int, attempt: int = 0) -> int:
    """Approved rule: sentence i uses base + i. Regeneration attempt k (k >= 1) uses base + i + 1000*k."""
    return base_seed + index + 1000 * attempt
