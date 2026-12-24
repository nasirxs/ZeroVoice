"""Optimised generation paths must be bit-identical to the stock engine (GPU, Qwen Base, ~2 min).

Covers: stock vs lean loop vs CUDA-graph replay on several texts and seeds (incl. regeneration seeds base+i+1000k),
the Owner Signature x-vector prompt, graph reuse across calls, fallbacks, and VRAM release on unload.
Run: envs\\qwen3tts\\Scripts\\python.exe -I tests\\test_fast_predictor.py
"""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch  # noqa: E402

from zerovoice.engines import fast_predictor  # noqa: E402
from zerovoice.engines.qwen3tts import Qwen3TTSEngine  # noqa: E402
from zerovoice.presets import SIGNATURE_DIR, sentence_seed  # noqa: E402

fails = 0


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")


CASES = [("Welcome back to the show.", sentence_seed(1234, 0)),
         ("I've tried a lot of methods.", sentence_seed(1234, 3, attempt=1)),
         ("Numbers like 2026 and 3.5 percent should still be spoken clearly, even in a longer sentence.", 77),
         ("Short.", 5678)]

eng = Qwen3TTSEngine(fast=False)  # stock fallback path
eng.load()
check("stock engine has no fast path", not eng.fast_active and not getattr(eng.tts.model.talker.code_predictor, "_zv_fast", False))
sig = json.loads((SIGNATURE_DIR / "owner_signature.json").read_text(encoding="utf-8"))
items, _ = eng.load_prompt(SIGNATURE_DIR / sig["prompt_file"])
model = eng.tts.model
eng.generate("Warm up.", items, seed=1)


def run_all():
    return [eng.generate(t, items, seed=s).wav for t, s in CASES]


stock = run_all()
check("stock deterministic", all(np.array_equal(a, b) for a, b in zip(stock, run_all())))

for mode, graph in (("lean", False), ("cuda-graph", True)):
    check(f"{mode} installed", fast_predictor.install(model, cuda_graph=graph))
    out = run_all()
    for (t, s), a, b in zip(CASES, stock, out):
        check(f"{mode} bit-identical seed={s}", len(a) == len(b) and np.array_equal(a, b), f"{len(b) / 24000:.2f}s '{t[:28]}'")
    again = run_all()  # graphs are reused, not re-captured; RNG state must still line up
    check(f"{mode} repeat run identical", all(np.array_equal(a, b) for a, b in zip(stock, again)))
    fast_predictor.uninstall(model)
    check(f"{mode} uninstalled -> stock", not getattr(model.talker.code_predictor, "_zv_fast", False)
          and np.array_equal(eng.generate(*CASES[0][:1], items, seed=CASES[0][1]).wav, stock[0]))

# Unsupported configuration falls back to the stock generate (greedy sub-talker decoding).
fast_predictor.install(model, cuda_graph=True)
g_fast = eng.generate("Fallback check.", items, seed=9, subtalker_dosample=False).wav
fast_predictor.uninstall(model)
g_stock = eng.generate("Fallback check.", items, seed=9, subtalker_dosample=False).wav
check("greedy sub-talker falls back, identical", np.array_equal(g_fast, g_stock))

# Version guard: refuses to patch an unverified transformers version.
real = fast_predictor.transformers.__version__
fast_predictor.transformers.__version__ = "0.0.0"
check("unverified transformers version refused", fast_predictor.install(model) is False)
fast_predictor.transformers.__version__ = real
del model, items
eng.unload()

# Default engine (fast path on) loads, generates identically and frees VRAM on unload.
eng2 = Qwen3TTSEngine(fast=True, cuda_graph=True)
eng2.load()
items2, _ = eng2.load_prompt(SIGNATURE_DIR / sig["prompt_file"])
check("fast engine active", eng2.fast_active)
check("fast engine bit-identical", np.array_equal(eng2.generate(CASES[2][0], items2, seed=CASES[2][1]).wav, stock[2]))
del items2
eng2.unload()
check("VRAM released after unload", torch.cuda.memory_allocated() < 64 * 1024**2, f"{torch.cuda.memory_allocated() / 1024**2:.0f} MB")
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
