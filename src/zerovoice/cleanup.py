"""Phase 6N-B: offline noise reduction and audio cleanup (FFmpeg filters only; no models, no new dependencies).

Chain (each stage optional, all off by default):
  highpass (rumble) -> notch filters at the mains frequency and its harmonics (hum) -> afftdn spectral noise
  reduction with a SAMPLED noise profile -> agate (gentle: at most -12 dB, so breaths stay audible).

- Noise profile: afftdn learns the noise from room tone. The room tone is either a range the user selected
  ("Capture noise profile") or, automatically, the quietest 0.5 s of the source. It is prepended to the audio while
  afftdn samples it and cut away afterwards. (Verified on a real microphone take: a manual noise floor alone gave
  about -1 dB, a sampled profile about -12 dB at unchanged speech level.)
- Adaptive (off by default): afftdn noise tracking (tn) follows slowly changing noise; with a sampled profile it
  reduces less (same take, Strong: -14 dB adaptive vs -23 dB fixed profile), so use it only for changing noise.
- Timing: afftdn delays its output by a fixed number of samples (measured once per rate with an impulse) - that delay
  is compensated, so the output has exactly the input's length and alignment. Notch / high-pass are IIR filters
  (phase only, no delay in samples).
- Neutral settings return the input unchanged (bit-identical). The input array is never modified; callers always
  render from the original source, never from a cleaned copy.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

from . import postfx

MODES = ("off", "light", "medium", "strong", "custom")
PRESETS = {"light": {"strength": 8.0, "highpass": 60}, "medium": {"strength": 14.0, "highpass": 80},
           "strong": {"strength": 20.0, "highpass": 90}}
DEFAULTS = {"mode": "off", "strength": 12.0, "adaptive": False, "hum": 0, "highpass": 0, "gate": False,
            "profile": None}
STRENGTH = (3.0, 30.0)
HIGHPASS = (0, 150)
GATE_RANGE = 0.25                     # -12 dB: the gate only lowers pauses, it never mutes breaths
ROOM_S = 0.5
_DELAY: dict[int, int] = {}


class CleanupError(RuntimeError):
    pass


def normalize(s: dict | None) -> dict:
    """Validated settings; presets fill strength / high-pass (custom keeps the user's values)."""
    d = dict(DEFAULTS)
    for k, v in (s or {}).items():
        if k in DEFAULTS:
            d[k] = v
    if d["mode"] not in MODES:
        raise CleanupError(f"unknown noise reduction mode {d['mode']!r}")
    if d["mode"] in PRESETS:
        d.update(PRESETS[d["mode"]])
    d["strength"] = float(min(STRENGTH[1], max(STRENGTH[0], float(d["strength"]))))
    d["highpass"] = int(d["highpass"]) if d["highpass"] else 0
    if d["highpass"] and not HIGHPASS[0] < d["highpass"] <= HIGHPASS[1]:
        raise CleanupError("high-pass must be 1-150 Hz (0 = off)")
    d["hum"] = int(d["hum"] or 0)
    if d["hum"] not in (0, 50, 60):
        raise CleanupError("hum removal must be 50 Hz, 60 Hz or off")
    d["adaptive"], d["gate"] = bool(d["adaptive"]), bool(d["gate"])
    p = d["profile"]
    if p is not None and not (isinstance(p, dict) and {"key", "a", "b"} <= set(p) and 0 <= p["a"] < p["b"]):
        raise CleanupError("invalid noise profile reference")
    return d


def is_neutral(s: dict | None) -> bool:
    d = normalize(s)
    return d["mode"] == "off" and not d["hum"] and not d["highpass"] and not d["gate"]


def settings_key(s: dict) -> str:
    return hashlib.sha1(json.dumps(normalize(s), sort_keys=True).encode()).hexdigest()[:10]


def describe(s: dict | None) -> str:
    d = normalize(s)
    if is_neutral(d):
        return "Off"
    parts = []
    if d["mode"] != "off":
        parts.append(f"{d['mode'].capitalize()} NR {d['strength']:.0f} dB" + (" adaptive" if d["adaptive"] else ""))
    if d["hum"]:
        parts.append(f"hum {d['hum']} Hz")
    if d["highpass"]:
        parts.append(f"HP {d['highpass']} Hz")
    if d["gate"]:
        parts.append("gate")
    if d["profile"]:
        parts.append("room-tone profile")
    return ", ".join(parts)


def _windows_db(x: np.ndarray, sr: int, win_s: float = 0.05) -> np.ndarray:
    m = x if x.ndim == 1 else x.mean(axis=1)
    w = max(1, int(sr * win_s)); n = len(m) // w
    if n == 0:
        return np.array([-120.0])
    return 20 * np.log10(np.sqrt((m[:n * w].reshape(n, w).astype(np.float64) ** 2).mean(axis=1)) + 1e-12)


def quietest(x: np.ndarray, sr: int, seconds: float = ROOM_S) -> tuple[int, int] | None:
    """Frames [a, b) of the quietest `seconds` of x (automatic room tone), or None if x is too short."""
    w = int(sr * 0.05); k = max(1, int(seconds / 0.05))
    db = _windows_db(x, sr)
    if len(db) < 2 * k:
        return None
    p = 10 ** (db / 10)
    run = np.convolve(p, np.ones(k), "valid")
    i = int(np.argmin(run))
    return i * w, (i + k) * w


def measure(before: np.ndarray, after: np.ndarray, sr: int) -> dict | None:
    """Noise floor (quietest 10 % of 50 ms windows) and speech level (loudest 5 %) before / after. None when the audio
    has no clear pauses (speech - floor < 15 dB or under 2 s): then a reduction cannot be measured reliably."""
    if len(before) < 2 * sr:
        return None
    b, a = _windows_db(before, sr), _windows_db(after, sr)
    fb, sb, fa, sa = (float(np.percentile(v, q)) for v, q in ((b, 10), (b, 95), (a, 10), (a, 95)))
    if sb - fb < 15:
        return None
    return {"floor_before": round(fb, 1), "floor_after": round(fa, 1), "reduction_db": round(fb - fa, 1),
            "speech_before": round(sb, 1), "speech_after": round(sa, 1), "speech_change_db": round(sa - sb, 1)}


def afftdn_delay(sr: int) -> int:
    """Output delay of afftdn in samples at this rate (measured with an impulse; cached)."""
    if sr not in _DELAY:
        x = np.zeros(sr, np.float32); x[sr // 4] = 0.5
        y = postfx._ffmpeg_af(x, sr, ["afftdn=nr=1"])
        _DELAY[sr] = int(np.argmax(np.abs(y))) - sr // 4
    return _DELAY[sr]


def _linear(d: dict) -> list[str]:
    f = [f"highpass=f={d['highpass']}:p=2"] if d["highpass"] else []
    if d["hum"]:
        f += [f"bandreject=f={d['hum'] * h}:t=q:w=30" for h in range(1, 5)]
    return f


def _zero_phase(x: np.ndarray, sr: int, filters: list[str]) -> np.ndarray:
    """Forward-backward filtering: no phase shift and no delay, so speech waveform and timing are unchanged."""
    y = postfx._ffmpeg_af(x, sr, filters, n_out=len(x))[::-1]
    return np.ascontiguousarray(postfx._ffmpeg_af(np.ascontiguousarray(y), sr, filters, n_out=len(x))[::-1])


def _filters(d: dict, floor_db: float, room_s: float | None) -> list[str]:
    f = []
    if d["mode"] != "off":
        f.append("asetnsamples=n=480:p=0")      # fixed 10 ms frames: commands and output are reproducible
        if room_s:
            f.append(f"asendcmd=c='0.0 afftdn sn start\\;{room_s:.4f} afftdn sn stop'")
        nf = "" if room_s else f":nf={min(-20.0, max(-80.0, floor_db)):.1f}"   # a sampled profile replaces nf
        f.append(f"afftdn=nr={d['strength']:.2f}{nf}:tn={int(d['adaptive'])}:gs=10")
    if d["gate"]:
        thr = 10 ** ((floor_db + 8) / 20)
        f.append(f"agate=threshold={min(0.5, thr):.6f}:range={GATE_RANGE}:attack=5:release=150")
    return f


def render(x: np.ndarray, sr: int, settings: dict | None, room: np.ndarray | None = None) -> np.ndarray:
    """Cleaned float32 copy of x (same length, same alignment). room: room-tone samples for the noise profile
    (None = the quietest 0.5 s of x)."""
    d = normalize(settings)
    x = np.asarray(x, np.float32)
    if is_neutral(d) or len(x) == 0:
        return x.copy()
    if d["mode"] != "off" and room is None:
        q = quietest(x, sr)
        room = x[q[0]:q[1]] if q else None
    floor_db = float(np.percentile(_windows_db(x, sr), 10))
    use_room = d["mode"] != "off" and room is not None and len(room) >= int(0.1 * sr)
    pre = np.asarray(room, np.float32).reshape((-1,) + x.shape[1:]) if use_room else x[:0]
    delay = afftdn_delay(sr) if d["mode"] != "off" else 0
    tail = np.zeros((delay,) + x.shape[1:], np.float32)
    z = np.concatenate([pre, x])
    lin = _linear(d)
    if lin:                                                   # rumble / hum: zero-phase, room tone filtered alike
        z = _zero_phase(z, sr, lin)
    rest = _filters(d, floor_db, len(pre) / sr if use_room else None)
    if not rest:
        return np.ascontiguousarray(z[len(pre):], np.float32)
    y = postfx._ffmpeg_af(np.concatenate([z, tail]), sr, rest)
    start = len(pre) + delay
    y = y[start:start + len(x)]
    if len(y) < len(x):
        y = np.concatenate([y, np.zeros((len(x) - len(y),) + x.shape[1:], np.float32)])
    return np.ascontiguousarray(y, np.float32)
