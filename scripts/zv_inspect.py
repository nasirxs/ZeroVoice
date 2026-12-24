"""Voice Quality Inspector CLI (run with envs\\qwen3tts\\Scripts\\python.exe -I; ASR runs in envs\\whisper as a subprocess).

Models are used strictly one at a time: Qwen generation (in-process, unloaded) -> Whisper (separate process, exits).

  inspect  AUDIO --script FILE | --text T          one-off report (JSON + Markdown) for any audio
  new      PROJECT --preset NAME --script FILE     render approved preset as attempt 0 per unit, then check
  check    PROJECT                                 transcribe + inspect takes without results, auto-select
  regen    PROJECT [--max-attempts 3 --max-total 8 --max-errors 0]   bounded regeneration of flagged unlocked units
  list     PROJECT
  approve  PROJECT UNIT TAKE | unapprove PROJECT UNIT | reject PROJECT UNIT TAKE
  compare  PROJECT UNIT                            loudness-matched copies of all takes of a unit for A/B
  assemble PROJECT                                 join selected takes -> native + preset-mastered output + report

Since Phase 5 M1 this is a thin wrapper over zerovoice.worker.jobs (the same code the desktop engine worker runs).
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zerovoice.worker import jobs  # noqa: E402
from zerovoice.worker.jobs import Context, EngineManager, JobError, summarize, transcribe  # noqa: E402,F401

WHISPER_PY = jobs.WHISPER_PY


def _cli_progress(ev: dict):
    if ev["stage"] == "generate" and ev.get("take"):
        print(f"  generated unit {ev['unit']} {ev['take']} ({ev['audio_s']:.1f}s in {ev['gen_s']:.1f}s)", flush=True)
    elif ev["stage"] == "regenerate_round":
        print(f"round {ev['done']}: regenerating units {ev['units']} (approved units untouched)", flush=True)


def _script(a) -> str:
    return Path(a.script).read_text(encoding="utf-8").strip() if a.script else a.text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("inspect"); p.add_argument("audio"); p.add_argument("--script"); p.add_argument("--text")
    p.add_argument("--asr", help="existing .asr.json (skip transcription)"); p.add_argument("--out-dir")
    p.add_argument("--max-sentence-wer", type=float, default=0.0)
    p = sp.add_parser("new"); p.add_argument("project"); p.add_argument("--preset", required=True)
    p.add_argument("--script"); p.add_argument("--text"); p.add_argument("--voice", default=jobs.DEFAULT_VOICE)
    sp.add_parser("check").add_argument("project")
    p = sp.add_parser("regen"); p.add_argument("project"); p.add_argument("--max-attempts", type=int, default=3)
    p.add_argument("--max-total", type=int, default=8); p.add_argument("--max-errors", type=int, default=0)
    sp.add_parser("list").add_argument("project")
    for c in ("approve", "reject"):
        p = sp.add_parser(c); p.add_argument("project"); p.add_argument("unit", type=int); p.add_argument("take")
    p = sp.add_parser("unapprove"); p.add_argument("project"); p.add_argument("unit", type=int)
    p = sp.add_parser("compare"); p.add_argument("project"); p.add_argument("unit", type=int)
    sp.add_parser("assemble").add_argument("project")
    a = ap.parse_args()
    if a.cmd in ("inspect", "new") and not (a.script or a.text):
        ap.error("--script or --text required")
    mgr, ctx = EngineManager(), Context(emit=_cli_progress)
    try:
        if a.cmd == "inspect":
            out = Path(a.out_dir) if a.out_dir else ROOT / "output" / "inspector" / time.strftime("%Y%m%d_%H%M%S")
            r = jobs.job_inspect_file(mgr, ctx, audio=a.audio, text=_script(a), out_dir=str(out), asr=a.asr,
                                      max_sentence_wer=a.max_sentence_wer)
            o = r["overall"]
            print(f"WER {o['wer'] * 100:.1f}% ({o['errors']}/{o['ref_words']}) flagged sentences {r['sentences_flagged']} -> {r['markdown']}")
        elif a.cmd == "new":
            r = jobs.job_project_new(mgr, ctx, project=a.project, preset=a.preset, script=_script(a), voice=a.voice)
            print(f"checked {sum(len(u['takes']) for u in r['units'])} take(s); flagged units: {r['flagged']}")
        elif a.cmd == "check":
            r = jobs.job_check(mgr, ctx, project=a.project)
            print(f"checked {r['checked']} take(s); flagged units: {r['flagged']}")
        elif a.cmd == "regen":
            r = jobs.job_regenerate(mgr, ctx, project=a.project, max_attempts=a.max_attempts, max_total=a.max_total,
                                    max_errors=a.max_errors)
            print(f"done; still flagged after limits: {r['still_flagged']}")
        elif a.cmd == "list":
            r = jobs.project_info(a.project)
            print(f"{r['preset']} ({r['unit']} units)")
            for u in r["units"]:
                for t in u["takes"]:
                    mark = ("*" if u["selected"] == t["id"] else " ") + {"approved": "A", "rejected": "x"}.get(t["status"], " ")
                    print(f"{mark} unit {u['index']:2d} {t['id']:8s} seed {t['seed']:6d} errors {t['errors']} "
                          f"low-conf {t['low_confidence']} {t['detail'] or ''}")
            print("(* selected, A approved, x rejected)")
        elif a.cmd in ("approve", "reject", "unapprove"):
            jobs.job_decide(mgr, ctx, project=a.project, action=a.cmd, unit=a.unit, take=getattr(a, "take", None))
            print(f"{a.cmd} unit {a.unit} ok")
        elif a.cmd == "compare":
            r = jobs.job_compare(mgr, ctx, project=a.project, unit=a.unit)
            print(f"loudness-matched takes -> {r['folder']}")
        elif a.cmd == "assemble":
            r = jobs.job_assemble(mgr, ctx, project=a.project)
            print(f"assembled {len(r['takes'])} unit(s) -> {Path(r['native']).parent}; not yet approved: {r['unapproved_units']}")
    except JobError as e:
        raise SystemExit(str(e))
    finally:
        mgr.unload()
    return 0


if __name__ == "__main__":
    sys.exit(main())
