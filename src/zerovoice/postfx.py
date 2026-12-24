"""Non-destructive voice post-processing (Phase 6B): speed, pitch, output gain, silence trim and pauses.

These are AUDIO operations applied after generation. They never reach the voice model and never modify a take: the
processed audio is a derived file `takes/fx/<take>.<settings-hash>.wav` next to the original, rebuilt from the
original whenever the settings change. With every setting at its default nothing is derived and the original takes
are used unchanged, so the approved presets stay bit-identical.

- speed: tempo change with pitch preserved (FFmpeg rubberband, formants preserved).
- pitch_st: pitch shift in semitones without changing duration (rubberband, formants preserved).
- gain_db: output gain.
- trim_db: extra lead/trail silence trim (frames quieter than this, relative to the take's loudest frame).
- sentence_pause_s / paragraph_pause_s: silence placed between units on the timeline and in assemblies
  (None = the preset's pause; the paragraph pause defaults to the sentence pause).
- bass_db / mid_db / treble_db / presence_db: tone shaping (shelves at 150 Hz / 8 kHz, peaks at 1 kHz / 3.5 kHz).
- deess: de-esser strength 0-1 (FFmpeg deesser).
- peak_protect: final true-peak protection of every adjusted take at PEAK_TARGET_DBTP (4x-oversampled lookahead
  limiter, then a guaranteed static trim). Only reached when something is adjusted: neutral = original takes.
Final Voice Studio (Phase 6C-A) edits these keys (STUDIO_KEYS); always rendered from the unchanged original take.
A unit (sentence) may override speed, pitch_st, gain_db, the tone keys, deess and pause_after_s.
Pure Python + NumPy; FFmpeg only inside `process`.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess

import numpy as np

DEFAULTS = {"speed": 1.0, "pitch_st": 0.0, "gain_db": 0.0, "trim_db": None,
            "sentence_pause_s": None, "paragraph_pause_s": None, "section_pause_s": None,
            "bass_db": 0.0, "mid_db": 0.0, "treble_db": 0.0, "presence_db": 0.0, "deess": 0.0, "peak_protect": True}
AUDIO_KEYS = ("speed", "pitch_st", "gain_db", "trim_db", "bass_db", "mid_db", "treble_db", "presence_db", "deess",
              "peak_protect")
TONE_KEYS = ("speed", "pitch_st", "gain_db", "bass_db", "mid_db", "treble_db", "presence_db", "deess")
UNIT_KEYS = TONE_KEYS + ("pause_after_s",)
STUDIO_KEYS = TONE_KEYS + ("peak_protect",)   # Final Voice Studio settings = a future saved/favourite profile
STUDIO_SCHEMA = "zerovoice.studio/1"
BOOL_KEYS = ("peak_protect",)
PEAK_TARGET_DBTP = -1.0
# key: (label, min, max, step, decimals, unit, help)
SPEC = {
    "speed": ("Speaking speed", 0.75, 1.50, 0.01, 2, "×",
              "Tempo of the generated speech; pitch and voice character are preserved (Rubber Band time-stretch). "
              "1.00 = as generated. Above ~1.25 or below ~0.85 artefacts become audible."),
    "pitch_st": ("Pitch", -6.0, 6.0, 0.5, 1, "st",
                 "Pitch shift in semitones without changing the speed; formants are preserved so the voice keeps its "
                 "size. Small values (±1–2 st) sound most natural; larger shifts change the perceived identity."),
    "gain_db": ("Output gain", -12.0, 12.0, 0.5, 1, "dB",
                "Level of the processed takes. Final loudness is still set by mastering."),
    "trim_db": ("Silence trim", -60.0, -25.0, 1.0, 0, "dB",
                "Removes leading/trailing silence quieter than this (relative to the loudest part). Higher (e.g. "
                "−30) trims more tightly. Off = keep the takes' own edges."),
    "sentence_pause_s": ("Sentence pause", 0.0, 2.0, 0.01, 2, "s",
                         "Silence between sentences on the timeline (per-sentence presets only). Default = preset."),
    "paragraph_pause_s": ("Paragraph pause", 0.0, 3.0, 0.01, 2, "s",
                          "Silence after the last sentence of a paragraph (blank line in the script). "
                          "Default = same as the sentence pause."),
    "section_pause_s": ("Section pause", 0.0, 3.0, 0.01, 2, "s",
                        "Mixed-performance narration: silence where the performance profile changes between "
                        "sentences (e.g. hook → narration). Off = the normal sentence/paragraph pause."),
    "bass_db": ("Bass", -6.0, 6.0, 0.5, 1, "dB", "Low shelf at 150 Hz: body and warmth."),
    "mid_db": ("Midrange", -6.0, 6.0, 0.5, 1, "dB", "Peak at 1 kHz: forwardness / boxiness."),
    "treble_db": ("Treble", -6.0, 6.0, 0.5, 1, "dB", "High shelf at 8 kHz: air and brightness."),
    "presence_db": ("Presence", 0.0, 6.0, 0.5, 1, "dB", "Peak at 3.5 kHz: clarity and articulation."),
    "deess": ("De-esser", 0.0, 1.0, 0.05, 2, "", "Strength of sibilance (s, sh) reduction. 0 = off."),
    "peak_protect": ("True-peak protection", 0, 1, 1, 0, "", "Adjusted audio never exceeds -1 dBTP."),
    "pause_after_s": ("Pause after", 0.0, 3.0, 0.01, 2, "s", "Silence after this sentence (overrides the pauses above)."),
}
TRIM_MARGIN_S = 0.04


class PostError(ValueError):
    pass


def _check(k, v):
    if k in BOOL_KEYS:
        if not isinstance(v, bool):
            raise PostError(f"{SPEC[k][0]} must be on or off (got {v!r}).")
        return v
    lo, hi = SPEC[k][1], SPEC[k][2]
    if not isinstance(v, (int, float)) or isinstance(v, bool) or not math.isfinite(v) or not lo <= v <= hi:
        raise PostError(f"{SPEC[k][0]} must be between {lo} and {hi} (got {v!r}).")
    return round(float(v), 4)


def normalize(post: dict | None) -> dict:
    """Validated full settings dict (unknown keys rejected, None keeps the default)."""
    post = dict(post or {})
    bad = set(post) - set(DEFAULTS)
    if bad:
        raise PostError(f"Unknown post-processing setting(s): {sorted(bad)}")
    out = dict(DEFAULTS)
    for k, v in post.items():
        out[k] = None if v is None and DEFAULTS[k] is None else _check(k, v if v is not None else DEFAULTS[k])
    return out


def normalize_unit(up: dict | None) -> dict:
    """Per-sentence overrides: only keys that are set."""
    up = {k: v for k, v in (up or {}).items() if v is not None}
    bad = set(up) - set(UNIT_KEYS)
    if bad:
        raise PostError(f"Unknown sentence setting(s): {sorted(bad)}")
    return {k: _check(k, v) for k, v in up.items()}


def compact(post: dict) -> dict:
    """Only the settings that differ from the defaults (what is stored and shown)."""
    return {k: v for k, v in normalize(post).items() if v != DEFAULTS[k]}


def effective_audio(post: dict, unit_post: dict | None = None) -> dict:
    p = normalize(post)
    a = {k: p[k] for k in AUDIO_KEYS}
    for k, v in (unit_post or {}).items():
        if k in a:
            a[k] = v
    return a


def is_identity(audio: dict) -> bool:
    """Neutral: nothing adjusted -> the original take is used unchanged (protection alone changes nothing)."""
    return all(audio.get(k, DEFAULTS[k]) == DEFAULTS[k] for k in AUDIO_KEYS if k not in BOOL_KEYS)


def studio_settings(post: dict | None) -> dict:
    """Portable Final Voice Studio settings (for the upcoming profile manager / favourite slots)."""
    p = normalize({k: v for k, v in (post or {}).items() if k in STUDIO_KEYS})
    return {"schema": STUDIO_SCHEMA, **{k: p[k] for k in STUDIO_KEYS}}


def from_studio_settings(d: dict) -> dict:
    if d.get("schema") != STUDIO_SCHEMA:
        raise PostError("Not Final Voice Studio settings.")
    return normalize({k: d[k] for k in STUDIO_KEYS if k in d})


def true_peak_db(x: np.ndarray, sr: int, over: int = 8) -> float:
    """Inter-sample (true) peak in dBTP, by FFT oversampling (mono or interleaved channels)."""
    x = np.asarray(x, np.float64)
    x = x[:, None] if x.ndim == 1 else x
    if not len(x):
        return -math.inf
    n = len(x)
    spec = np.fft.rfft(x, axis=0)
    up = np.fft.irfft(spec, n * over, axis=0) * over
    pk = max(float(np.max(np.abs(up))), float(np.max(np.abs(x))))
    return 20 * math.log10(pk) if pk > 0 else -math.inf


def settings_key(audio: dict) -> str:
    return hashlib.sha1(json.dumps({k: audio.get(k) for k in AUDIO_KEYS}, sort_keys=True).encode()).hexdigest()[:10]


def unit_pauses(n_units: int, base_pause_s: float | None, post: dict, paragraph_ends: set[int] | list[int],
                unit_posts: dict[int, dict] | None = None, unit_voices: list | None = None) -> list[float]:
    """Pause AFTER each unit (seconds). Defaults reproduce the preset's single fixed pause exactly."""
    p = normalize(post)
    sent = p["sentence_pause_s"] if p["sentence_pause_s"] is not None else (base_pause_s or 0.0)
    para = p["paragraph_pause_s"] if p["paragraph_pause_s"] is not None else sent
    ends = set(paragraph_ends)
    out = []
    for i in range(n_units):
        up = (unit_posts or {}).get(i) or {}
        pause = para if i in ends else sent
        if (p["section_pause_s"] is not None and unit_voices and i + 1 < n_units
                and unit_voices[i] != unit_voices[i + 1]):
            pause = max(pause, p["section_pause_s"])       # performance changes here: section boundary
        out.append(up["pause_after_s"] if "pause_after_s" in up else pause)
    return out


def _ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise PostError("FFmpeg was not found (needed for speed/pitch/gain processing).")
    return exe


def trim(w: np.ndarray, sr: int, rel_db: float, margin_s: float = TRIM_MARGIN_S) -> np.ndarray:
    from .presets import trim_silence
    return trim_silence(w, sr, rel_db=rel_db, margin=margin_s)


def process(w: np.ndarray, sr: int, audio: dict) -> np.ndarray:
    """Return processed float32 audio (same sample rate and channel count). The input array is not modified."""
    a = {k: audio.get(k, DEFAULTS[k]) for k in AUDIO_KEYS}
    x = np.asarray(w, np.float32)
    if a["trim_db"] is not None:
        x = trim(x, sr, a["trim_db"])
    filters = []
    if a["speed"] != 1.0 or a["pitch_st"] != 0.0:
        filters.append(f"rubberband=tempo={a['speed']:.6f}:pitch={2 ** (a['pitch_st'] / 12):.8f}"
                       ":formant=preserved:pitchq=quality:transients=smooth")
    if a["bass_db"]:
        filters.append(f"lowshelf=f=150:t=q:w=0.707:g={a['bass_db']:.2f}")
    if a["mid_db"]:
        filters.append(f"equalizer=f=1000:t=q:w=0.9:g={a['mid_db']:.2f}")
    if a["presence_db"]:
        filters.append(f"equalizer=f=3500:t=q:w=1.0:g={a['presence_db']:.2f}")
    if a["treble_db"]:
        filters.append(f"highshelf=f=8000:t=q:w=0.707:g={a['treble_db']:.2f}")
    if a["deess"]:
        filters.append(f"deesser=i={a['deess']:.3f}:m=0.5:f=0.5:s=o")
    if a["gain_db"] != 0.0:
        filters.append(f"volume={a['gain_db']:.4f}dB:precision=float")
    y = _ffmpeg_af(x, sr, filters) if filters else x.copy()
    if a["peak_protect"] and not is_identity(a):
        y = protect_peaks(y, sr)
    return y


def protect_peaks(y: np.ndarray, sr: int, target_db: float = PEAK_TARGET_DBTP) -> np.ndarray:
    """Keep the true peak at or below target: 4x-oversampled lookahead limiter (only when needed; keeps the
    loudness of everything below the ceiling), then a static trim as a hard guarantee."""
    if true_peak_db(y, sr) <= target_db - 0.05:
        return y
    lim = 10 ** ((target_db - 0.4) / 20)
    y = _ffmpeg_af(y, sr, [f"aresample={sr * 4}", f"alimiter=limit={lim:.5f}:attack=2:release=40:level=disabled",
                           f"aresample={sr}"], n_out=len(y))
    tp = true_peak_db(y, sr)
    if tp > target_db - 0.05:
        y = (y * 10 ** ((target_db - 0.05 - tp) / 20)).astype(np.float32)
    return y


def _ffmpeg_af(x: np.ndarray, sr: int, filters: list[str], n_out: int | None = None) -> np.ndarray:
    ch = 1 if x.ndim == 1 else x.shape[1]
    cmd = [_ffmpeg(), "-hide_banner", "-loglevel", "error", "-f", "f32le", "-ar", str(sr), "-ac", str(ch),
           "-i", "pipe:0", "-af", ",".join(filters), "-f", "f32le", "-ar", str(sr), "-ac", str(ch), "pipe:1"]
    r = subprocess.run(cmd, input=np.ascontiguousarray(x).tobytes(), capture_output=True,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0)
    if r.returncode != 0:
        raise PostError(f"FFmpeg processing failed: {r.stderr.decode(errors='replace').strip()[-300:]}")
    y = np.frombuffer(r.stdout, np.float32).copy()
    y = y if ch == 1 else y.reshape(-1, ch)
    if n_out is not None:                       # resampling round trip: exact original length (timing unchanged)
        y = y[:n_out] if len(y) >= n_out else np.concatenate([y, np.zeros((n_out - len(y),) + y.shape[1:], y.dtype)])
    return y
