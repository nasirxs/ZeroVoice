"""Zero Voice — Qwen3-TTS voice cloning test CLI (developer tool; end users will use the app UI).

Run with the engine env:  envs\\qwen3tts\\Scripts\\python.exe -I scripts\\zv_clone.py <command> ...

Commands
  load-test     Load the model (BF16, SDPA), report load time, RAM and VRAM.
  make-prompt   Build a reusable voice prompt (.pt) from a reference WAV/MP3 + transcript.
  generate      Generate speech from text with a saved prompt or a reference.

Outputs (always under output/ unless --out-dir is given):
  <name>.native.wav  model output, untouched (native rate, 32-bit float)
  <name>.48k24.wav   optional separate export (soxr VHQ resample, 24-bit PCM, no mastering)
  <name>.json        text, parameters, seed, timings, RTF, peak VRAM, model revision, warnings
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zerovoice.audio_io import export_48k_24bit, level_stats, write_native  # noqa: E402
from zerovoice.engines.qwen3tts import DEFAULT_MODEL_DIR, GEN_PARAM_NAMES, Qwen3TTSEngine  # noqa: E402
from zerovoice.errors import ZVError  # noqa: E402


def read_text(arg_text: str | None, arg_file: str | None, what: str) -> str | None:
    if arg_text and arg_file:
        raise ZVError(f"Give either --{what} or --{what}-file, not both.")
    if arg_file:
        p = Path(arg_file)
        if not p.is_file():
            raise ZVError(f"{what} file not found: {p}")
        return p.read_text(encoding="utf-8").strip()
    return arg_text.strip() if arg_text else None


def add_engine_args(ap):
    ap.add_argument("--model-dir", default=str(DEFAULT_MODEL_DIR))
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    ap.add_argument("--attn", default="sdpa", choices=["sdpa", "eager"])


def engine_from(args) -> Qwen3TTSEngine:
    eng = Qwen3TTSEngine(args.model_dir, dtype=args.dtype, attn_implementation=args.attn)
    st = eng.load()
    print(f"[load] {st.load_seconds}s | {st.dtype} | attn={st.attn_implementation} | "
          f"VRAM alloc {st.vram_allocated_gb} GB, reserved {st.vram_reserved_gb} GB | RAM {st.ram_rss_gb_after} GB",
          flush=True)
    return eng


def cmd_load_test(args):
    eng = engine_from(args)
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    rep = {"load": asdict(eng.load_stats), "time": time.strftime("%Y-%m-%d %H:%M:%S"),
           "generate_defaults": eng.tts.generate_defaults,
           "supported_languages": eng.tts.get_supported_languages()}
    (out / "load_test.json").write_text(json.dumps(rep, indent=2, default=str), encoding="utf-8")
    print(json.dumps(rep, indent=2, default=str))


def cmd_make_prompt(args):
    ref_text = read_text(args.ref_text, args.ref_text_file, "ref-text")
    eng = engine_from(args)
    items, info, secs = eng.build_prompt(args.ref, ref_text, x_vector_only=args.x_vector_only)
    for w in info.warnings:
        print(f"[warning] {w}")
    p = eng.save_prompt(items, args.out, info, extra={"model_sha": eng.load_stats.commit_sha,
                                                      "x_vector_only": args.x_vector_only})
    print(f"[prompt] saved {p} (encode {secs}s, ref {info.duration_s}s @ {info.sample_rate} Hz, {info.subtype})")


def cmd_generate(args):
    text = read_text(args.text, args.text_file, "text")
    if not text:
        raise ZVError("No text given. Use --text or --text-file.")
    if not args.prompt and not args.ref:
        raise ZVError("Give --prompt (saved voice prompt) or --ref with --ref-text.")
    eng = engine_from(args)
    ref_meta = None
    if args.prompt:
        items, payload = eng.load_prompt(args.prompt)
        ref_meta = payload.get("reference")
    else:
        ref_text = read_text(args.ref_text, args.ref_text_file, "ref-text")
        items, info, _ = eng.build_prompt(args.ref, ref_text, x_vector_only=args.x_vector_only)
        ref_meta = asdict(info)
        for w in info.warnings:
            print(f"[warning] {w}")
    gen = {k: getattr(args, k) for k in GEN_PARAM_NAMES}
    if args.sentences:
        res = eng.generate_long(text, items, pause_ms=args.pause_ms, language=args.language, seed=args.seed,
                                on_sentence=lambda i, n, r: print(f"  [{i + 1}/{n}] {r.stats['audio_seconds']}s "
                                                                  f"RTF {r.stats['rtf']}", flush=True), **gen)
    else:
        res = eng.generate(text, items, language=args.language, seed=args.seed, **gen)
    out = Path(args.out_dir)
    name = args.name or time.strftime("gen_%Y%m%d_%H%M%S")
    native = write_native(out / f"{name}.native.wav", res.wav, res.sample_rate)
    report = {"name": name, "text": text, "engine": "qwen3tts-12hz-1.7b-base", "load": asdict(eng.load_stats),
              "reference": ref_meta, "prompt_file": args.prompt, "generation": res.stats,
              "native": {"path": str(native), "sample_rate": res.sample_rate, "subtype": "FLOAT",
                         **level_stats(res.wav)}}
    if args.export48k:
        report["export_48k24"] = export_48k_24bit(out / f"{name}.48k24.wav", res.wav, res.sample_rate)
    (out / f"{name}.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    s = res.stats
    print(f"[done] {native.name}: {s['audio_seconds']}s audio in {s['gen_seconds']}s (RTF {s['rtf']}) | "
          f"peak VRAM alloc {s['peak_vram_allocated_gb']} GB, reserved {s['peak_vram_reserved_gb']} GB")
    if s.get("warning"):
        print(f"[warning] {s['warning']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="zv_clone", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    a = sub.add_parser("load-test"); add_engine_args(a)
    a.add_argument("--out-dir", default=str(ROOT / "output" / "load_test"))
    a.set_defaults(fn=cmd_load_test)

    a = sub.add_parser("make-prompt"); add_engine_args(a)
    a.add_argument("--ref", required=True, help="reference WAV/MP3/FLAC (your own or authorized voice)")
    a.add_argument("--ref-text"); a.add_argument("--ref-text-file")
    a.add_argument("--x-vector-only", action="store_true", help="no transcript; lower similarity")
    a.add_argument("--out", required=True, help="prompt file, e.g. voice_samples/owner/prompt.pt")
    a.set_defaults(fn=cmd_make_prompt)

    a = sub.add_parser("generate"); add_engine_args(a)
    a.add_argument("--prompt", help="saved voice prompt .pt")
    a.add_argument("--ref"); a.add_argument("--ref-text"); a.add_argument("--ref-text-file")
    a.add_argument("--x-vector-only", action="store_true")
    a.add_argument("--text"); a.add_argument("--text-file")
    a.add_argument("--language", default="English")
    a.add_argument("--sentences", action="store_true", help="generate sentence by sentence (long-form)")
    a.add_argument("--pause-ms", type=int, default=250)
    a.add_argument("--seed", type=int)
    a.add_argument("--out-dir", default=str(ROOT / "output"))
    a.add_argument("--name")
    a.add_argument("--export48k", action="store_true", help="also write separate 48 kHz / 24-bit WAV")
    a.add_argument("--do-sample", dest="do_sample", type=lambda s: s.lower() in ("1", "true", "yes"))
    a.add_argument("--top-k", dest="top_k", type=int)
    a.add_argument("--top-p", dest="top_p", type=float)
    a.add_argument("--temperature", type=float)
    a.add_argument("--repetition-penalty", dest="repetition_penalty", type=float)
    a.add_argument("--subtalker-dosample", dest="subtalker_dosample", type=lambda s: s.lower() in ("1", "true", "yes"))
    a.add_argument("--subtalker-top-k", dest="subtalker_top_k", type=int)
    a.add_argument("--subtalker-top-p", dest="subtalker_top_p", type=float)
    a.add_argument("--subtalker-temperature", dest="subtalker_temperature", type=float)
    a.add_argument("--max-new-tokens", dest="max_new_tokens", type=int)
    a.set_defaults(fn=cmd_generate)

    args = ap.parse_args(argv)
    try:
        args.fn(args)
        return 0
    except ZVError as e:
        print(f"[error] {e}", file=sys.stderr)
        return e.exit_code


if __name__ == "__main__":
    sys.exit(main())
