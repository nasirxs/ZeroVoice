"""Approved presets render bit-exactly through zerovoice.presets (GPU, Qwen Base, ~1 min).
Run: envs\\qwen3tts\\Scripts\\python.exe -I tests\\test_presets_render.py [--stock]
Default engine = Phase 3E fast path; --stock checks the stable fallback path."""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice.engines.qwen3tts import Qwen3TTSEngine  # noqa: E402
from zerovoice.presets import PRESETS_FILE, SIGNATURE_DIR, assemble, get_preset, render_sentence, sentence_seed  # noqa: E402
from zerovoice.text import split_sentences  # noqa: E402

fails = 0


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}")


before = hashlib.sha256(PRESETS_FILE.read_bytes()).hexdigest()
styles = SIGNATURE_DIR / "styles"
sig = json.loads((SIGNATURE_DIR / "owner_signature.json").read_text(encoding="utf-8"))
check("signature prompt unchanged", hashlib.sha256((SIGNATURE_DIR / sig["prompt_file"]).read_bytes()).hexdigest() == sig["prompt_sha256"])
eng = Qwen3TTSEngine(fast="--stock" not in sys.argv)
eng.load()
check("engine path", eng.fast_active == ("--stock" not in sys.argv), "fast" if eng.fast_active else "stock")
items, _ = eng.load_prompt(SIGNATURE_DIR / sig["prompt_file"])

# Podcast: per-sentence, seed base + i, trimmed, fixed pause
pod = get_preset("signature_podcast_pro")
rec = json.loads((styles / "signature_podcast_pro.json").read_text(encoding="utf-8"))
take = rec["takes"][0]
sents = split_sentences(take["text"])
pieces, sr = [], None
for i, s in enumerate(sents):
    w, sr = render_sentence(eng, items, s, sentence_seed(pod["generation"]["seed"], i))
    pieces.append(w)
w, spans = assemble(pieces, sr, pod["generation"]["sentence_pause_s"])
ref, _ = sf.read(styles / take["native_file"], dtype="float32")
check("podcast preset bit-exact", take["seed"] == 1234 and len(w) == len(ref) and np.array_equal(w, ref),
      f"{len(sents)} sentences, {len(w) / sr:.2f}s")

# Hook: single pass, seed 1234, no trim
hook = get_preset("signature_viral_hook")
hook_text = (ROOT / "benchmarks" / "scripts" / "07_hook.txt").read_text(encoding="utf-8").strip()
w, sr = render_sentence(eng, items, hook_text, hook["generation"]["seed"], trim=False)
ref, _ = sf.read(styles / "signature_viral_hook_s1234.native.wav", dtype="float32")
check("hook preset bit-exact", len(w) == len(ref) and np.array_equal(w, ref), f"{len(w) / sr:.2f}s")
eng.unload()
check("presets file unchanged", hashlib.sha256(PRESETS_FILE.read_bytes()).hexdigest() == before)
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
