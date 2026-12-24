"""Vendored OpenVoice converter checks (GPU, local weights). Run: envs\\qwen3tts\\Scripts\\python.exe -I tests\\test_openvoice.py"""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zerovoice.vendor.openvoice.mel_processing import spectrogram_torch  # noqa: E402

fails = 0


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")


# 1. Patched spectrogram equals the upstream (return_complex=False) formulation.
y = torch.randn(1, 22050) * 0.3
new = spectrogram_torch(y, 1024, 22050, 256, 1024)
pad = (1024 - 256) // 2
yp = torch.nn.functional.pad(y.unsqueeze(1), (pad, pad), mode="reflect").squeeze(1)
ref = torch.stft(yp, 1024, hop_length=256, win_length=1024, window=torch.hann_window(1024), center=False,
                 return_complex=True).abs().pow(2).add(1e-6).sqrt()
check("spectrogram matches upstream math", torch.allclose(new, ref, atol=1e-4), f"max diff {(new - ref).abs().max():.2e}")

# 2. Converter: load (no missing keys), convert synthetic voice-like audio, watermark round-trip.
from zerovoice.engines.openvoice_converter import ToneColorConverter  # noqa: E402

tc = ToneColorConverter()
check("checkpoint keys", tc.load_report["missing_keys"] == 0 and tc.load_report["unexpected_keys"] == 0, tc.describe())
tmp = Path(__file__).resolve().parents[1] / "cache" / "tmp" / "ov_test"
tmp.mkdir(parents=True, exist_ok=True)
sr = 22050
t = np.arange(int(sr * 4.0)) / sr
f0 = 120 + 20 * np.sin(2 * np.pi * 0.7 * t)
sig = sum(np.sin(2 * np.pi * np.cumsum(f0 * k) / sr) / k for k in range(1, 12)) * 0.1 * (0.6 + 0.4 * np.sin(2 * np.pi * 3 * t) ** 2)
a, b = tmp / "a.wav", tmp / "b.wav"
sf.write(a, sig.astype(np.float32), sr)
sf.write(b, (sig * 0.8).astype(np.float32)[::-1].copy(), sr)
before = a.read_bytes()
se_a, se_b = tc.extract_se([a]), tc.extract_se([b])
check("embedding shape", tuple(se_a.shape) == (1, 256, 1), str(tuple(se_a.shape)))
out, osr = tc.convert(a, se_a, se_b)
check("output finite, rate, length", np.isfinite(out).all() and osr == sr and abs(len(out) - len(sig)) < 1024,
      f"{len(out)} vs {len(sig)} @ {osr}")
check("watermark round-trip", tc.detect_watermark(out.copy(), 1) == "defa")
check("input unchanged", a.read_bytes() == before)
tc.unload()
check("VRAM released", torch.cuda.memory_allocated() < 50 * 1024**2, f"{torch.cuda.memory_allocated() / 1024**2:.1f} MB")
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
