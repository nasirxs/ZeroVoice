"""Mastering tests on synthetic speech-like audio (no voice data): every preset hits its LUFS target within
0.5 LU, true peak <= ceiling, output is 48 kHz/24-bit, and the input file is never modified.

Run: envs\\qwen3tts\\Scripts\\python.exe -I tests\\test_mastering.py
"""
import hashlib
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zerovoice.mastering import MasteringError, load_presets, loudness_match, master  # noqa: E402

fails = []


def check(name, ok, detail=""):
    print(("PASS " if ok else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not ok:
        fails.append(name)


def speechlike(sr=24000, secs=8, seed=0):
    """Amplitude-modulated harmonic tone with bursts and pauses; quiet (-30 dBFS-ish) like raw TTS output."""
    rng = np.random.default_rng(seed)
    t = np.arange(sr * secs) / sr
    f0 = 140 + 20 * np.sin(2 * np.pi * 0.7 * t)
    ph = 2 * np.pi * np.cumsum(f0) / sr
    x = sum(np.sin(k * ph) / k for k in range(1, 12))
    env = (np.sin(2 * np.pi * 3.5 * t) > -0.2).astype(float) * (0.4 + 0.6 * rng.random(len(t)) ** 4)
    env = np.convolve(env, np.ones(240) / 240, mode="same")
    x = x * env + 0.02 * rng.standard_normal(len(t)) * (env > 0.5)  # sibilant-ish noise
    return (0.05 * x / np.max(np.abs(x))).astype(np.float32)


def main() -> int:
    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "cache" / "tmp") as td:
        d = Path(td)
        src = d / "in.wav"
        sf.write(src, speechlike(), 24000, subtype="FLOAT")
        h = hashlib.sha256(src.read_bytes()).hexdigest()
        for name, p in load_presets().items():
            for ch in ("mono", "stereo"):
                r = master(src, d / f"{name}.{ch}.wav", name, channels=ch)
                info = sf.info(r["output"])
                ok = (abs(r["after"]["integrated"] - r["target_lufs"]) <= 0.5 and r["after"]["true_peak"] <= p["true_peak"] + 0.05
                      and info.samplerate == 48000 and info.subtype == "PCM_24" and info.channels == (1 if ch == "mono" else 2))
                check(f"{name} {ch}", ok, f"I {r['after']['integrated']:.2f}/{r['target_lufs']} TP {r['after']['true_peak']:.2f}")
        r = loudness_match(src, d / "lm.wav", -16.0)
        check("loudness match -16 stereo", abs(r["after"]["integrated"] + 16) <= 0.5 and r["after"]["true_peak"] <= -0.95,
              f"I {r['after']['integrated']:.2f} TP {r['after']['true_peak']:.2f}")
        r = master(src, d / "custom.wav", "youtube_ready", lufs=-12.0, true_peak=-2.0)
        check("override lufs/tp", abs(r["after"]["integrated"] + 12) <= 0.5 and r["after"]["true_peak"] <= -1.95,
              f"I {r['after']['integrated']:.2f} TP {r['after']['true_peak']:.2f}")
        try:
            master(src, src, "podcast_pro"); check("refuses to overwrite input", False)
        except MasteringError:
            check("refuses to overwrite input", True)
        check("input unchanged", hashlib.sha256(src.read_bytes()).hexdigest() == h)
    print(f"\n{len(fails)} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
