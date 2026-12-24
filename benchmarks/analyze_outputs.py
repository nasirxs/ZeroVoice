"""Objective signal checks on generated audio (no AI scoring): duration, words/s, longest internal silence,
leading/trailing silence, peak/RMS, clipping. Flags likely problems (truncation, run-on, long gaps).

Usage: python -I analyze_outputs.py <dir-with-*.native.wav-and-*.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

FRAME = 0.02  # 20 ms
SIL_DB = -45.0


def analyze(wav_path: Path, text: str | None) -> dict:
    x, sr = sf.read(wav_path, dtype="float64")
    n = int(sr * FRAME)
    frames = x[: len(x) // n * n].reshape(-1, n)
    db = 20 * np.log10(np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-12)
    voiced = db > SIL_DB
    idx = np.flatnonzero(voiced)
    lead = idx[0] * FRAME if idx.size else len(x) / sr
    trail = (len(voiced) - 1 - idx[-1]) * FRAME if idx.size else 0.0
    longest, cur = 0, 0
    for v in voiced[idx[0]: idx[-1] + 1] if idx.size else []:
        cur = 0 if v else cur + 1
        longest = max(longest, cur)
    dur = len(x) / sr
    words = len(text.split()) if text else None
    speech = voiced.sum() * FRAME
    r = {"file": wav_path.name, "seconds": round(dur, 2), "words": words,
         "words_per_s": round(words / dur, 2) if words else None,
         "speech_ratio": round(speech / dur, 2), "lead_s": round(lead, 2), "trail_s": round(trail, 2),
         "longest_internal_gap_s": round(longest * FRAME, 2),
         "peak_dbfs": round(20 * np.log10(np.max(np.abs(x)) + 1e-12), 1),
         "rms_dbfs": round(20 * np.log10(np.sqrt(np.mean(x ** 2)) + 1e-12), 1),
         "clipped": int(np.sum(np.abs(x) >= 0.999))}
    flags = []
    if words and r["words_per_s"] < 1.6:
        flags.append("slow/possible extra content")
    if words and r["words_per_s"] > 3.8:
        flags.append("fast/possible missing words")
    if r["longest_internal_gap_s"] > 1.5:
        flags.append("long internal gap")
    if r["trail_s"] > 2.0:
        flags.append("long trailing silence")
    if r["clipped"]:
        flags.append("clipping")
    r["flags"] = flags
    return r


def main() -> int:
    d = Path(sys.argv[1])
    rows = []
    for w in sorted(d.glob("*.native.wav")):
        meta = d / (w.name.replace(".native.wav", ".json"))
        text = json.loads(meta.read_text(encoding="utf-8-sig")).get("text") if meta.exists() else None
        if text is None and "__" in w.name:  # prompt_compare naming: <ref>__<case>
            case = w.name.split("__")[1].replace(".native.wav", "")
            p = (Path(__file__).resolve().parents[1] / "benchmarks" / "scripts") / f"{case}.txt"
            text = p.read_text(encoding="utf-8") if p.exists() else None
        rows.append(analyze(w, text))
    (d / "signal_checks.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    for r in rows:
        print(f"{r['file']:<48} {r['seconds']:>6}s {r['words_per_s'] or '-':>5} w/s gap {r['longest_internal_gap_s']:>4}s "
              f"trail {r['trail_s']:>4}s peak {r['peak_dbfs']:>6} rms {r['rms_dbfs']:>6} {'; '.join(r['flags'])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
