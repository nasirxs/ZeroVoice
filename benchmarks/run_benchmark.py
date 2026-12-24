"""Zero Voice benchmark runner for the Qwen3-TTS engine.

Usage (engine env):
  envs\\qwen3tts\\Scripts\\python.exe -I benchmarks\\run_benchmark.py ^
      --prompt voice_samples\\owner\\prompt.pt [--seeds 1234 5678] [--only 01 03]

Writes to output/benchmarks/<timestamp>/ (Git-ignored):
  <case>_s<seed>.native.wav / .48k24.wav / .json, results.json, listening_sheet.csv
Speaker similarity and WER are NOT computed here (no scoring model approved yet); columns are left
blank rather than estimated. Fill the listening sheet by ear in a blind order.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zerovoice.audio_io import export_48k_24bit, level_stats, write_native  # noqa: E402
from zerovoice.engines.qwen3tts import DEFAULT_MODEL_DIR, Qwen3TTSEngine  # noqa: E402
from zerovoice.errors import ZVError  # noqa: E402

SCRIPTS = ROOT / "benchmarks" / "scripts"
# case id -> (script file, mode). "whole" = one generate call; "sentences" = sentence-by-sentence.
CASES = {
    "01_conversation": ("01_conversation.txt", "whole"),
    "02_documentary": ("02_documentary.txt", "whole"),
    "03_pronunciation": ("03_pronunciation.txt", "whole"),
    "04_emotional": ("04_emotional.txt", "whole"),
    "05_longform": ("05_longform.txt", "sentences"),
    "06_consistency_whole": ("06_consistency.txt", "whole"),
    "06_consistency_sentences": ("06_consistency.txt", "sentences"),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", required=True)
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--seeds", type=int, nargs="+", default=[1234])
    ap.add_argument("--only", nargs="*", help="case id prefixes to run, e.g. 01 05")
    ap.add_argument("--pause-ms", type=int, default=250)
    ap.add_argument("--language", default="English")
    args = ap.parse_args()

    cases = {k: v for k, v in CASES.items() if not args.only or any(k.startswith(o) for o in args.only)}
    out = ROOT / "output" / "benchmarks" / time.strftime("%Y%m%d_%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    try:
        eng = Qwen3TTSEngine(args.model_dir)
        load = eng.load()
        print(f"[load] {load.load_seconds}s, VRAM {load.vram_allocated_gb} GB", flush=True)
        items, payload = eng.load_prompt(args.prompt)
        results = {"started": time.strftime("%Y-%m-%d %H:%M:%S"), "load": asdict(load),
                   "prompt": args.prompt, "reference": payload.get("reference"), "runs": []}
        for case, (fname, mode) in cases.items():
            text = (SCRIPTS / fname).read_text(encoding="utf-8").strip()
            for seed in args.seeds:
                name = f"{case}_s{seed}"
                print(f"[run] {name} ({mode})", flush=True)
                if mode == "sentences":
                    r = eng.generate_long(text, items, pause_ms=args.pause_ms, language=args.language, seed=seed)
                else:
                    r = eng.generate(text, items, language=args.language, seed=seed)
                native = write_native(out / f"{name}.native.wav", r.wav, r.sample_rate)
                exp = export_48k_24bit(out / f"{name}.48k24.wav", r.wav, r.sample_rate)
                run = {"name": name, "case": case, "mode": mode, "seed": seed, "text": text,
                       "native": str(native), "export_48k24": exp, "levels": level_stats(r.wav), **r.stats}
                (out / f"{name}.json").write_text(json.dumps(run, indent=2, default=str), encoding="utf-8")
                results["runs"].append(run)
                print(f"      {r.stats['audio_seconds']}s audio, {r.stats['gen_seconds']}s, RTF {r.stats['rtf']}, "
                      f"peak VRAM {r.stats['peak_vram_reserved_gb']} GB", flush=True)
        results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
        (out / "results.json").write_text(json.dumps(results, indent=2, default=str), encoding="utf-8")

        # Blind listening sheet: randomized order with anonymous IDs; key stored separately.
        order = list(results["runs"]); random.Random(42).shuffle(order)
        with open(out / "listening_sheet.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["blind_id", "file", "similarity_1to5", "naturalness_1to5", "pronunciation_ok_y_n",
                        "artifacts_notes", "accent_notes", "emotion_match_1to5", "comments"])
            for i, r in enumerate(order, 1):
                w.writerow([f"B{i:02d}", Path(r["export_48k24"]["path"]).name, "", "", "", "", "", "", ""])
        print(f"[ok] {len(results['runs'])} runs -> {out}")
        return 0
    except ZVError as e:
        print(f"[error] {e}", file=sys.stderr)
        return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
