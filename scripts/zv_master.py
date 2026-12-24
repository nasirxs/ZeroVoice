"""Zero Voice mastering CLI. Input files are never modified.

  python -I zv_master.py <input.wav> [--preset podcast_pro|studio_voice|youtube_ready|viral_hook|all]
                         [--channels mono|stereo] [--lufs -16] [--tp -1] [--out-dir DIR] [--match -16]
  --match N  additionally writes a gain-only loudness-matched copy of the input at N LUFS (for fair A/B).
Outputs: <stem>.<preset>.<channels>.wav (48 kHz / 24-bit) + .json report (before/after LUFS, true peak, chain).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zerovoice.mastering import MasteringError, load_presets, loudness_match, master  # noqa: E402


def main() -> int:
    presets = load_presets()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--preset", default="all", choices=[*presets, "all"])
    ap.add_argument("--channels", choices=["mono", "stereo"])
    ap.add_argument("--lufs", type=float)
    ap.add_argument("--tp", type=float)
    ap.add_argument("--out-dir")
    ap.add_argument("--match", type=float, help="also write loudness-matched copy of the input at this LUFS")
    a = ap.parse_args()
    src = Path(a.input)
    out = Path(a.out_dir) if a.out_dir else src.parent / "mastered"
    stem = src.name.replace(".native.wav", "").replace(".48k24.wav", "").replace(".wav", "")
    try:
        rc = 0
        if a.match is not None:
            r = loudness_match(src, out / f"{stem}.unprocessed_LM{abs(int(a.match))}.wav", a.match)
            print(f"{'match':<14} {r['channels']:<6} I {r['before']['integrated']:>6.1f} -> {r['after']['integrated']:>6.1f} LUFS "
                  f"TP {r['after']['true_peak']:>5.1f} dBTP  {'OK' if r['within_spec'] else 'OUT OF SPEC'}")
        for name in (presets if a.preset == "all" else [a.preset]):
            ch = a.channels or presets[name].get("default_channels", "stereo")
            r = master(src, out / f"{stem}.{name}.{ch}.wav", name, channels=ch, lufs=a.lufs, true_peak=a.tp)
            ok = r["within_spec"]
            rc |= 0 if ok else 1
            print(f"{name:<14} {ch:<6} I {r['before']['integrated']:>6.1f} -> {r['after']['integrated']:>6.1f} LUFS "
                  f"(target {r['target_lufs']})  TP {r['after']['true_peak']:>5.1f} dBTP  LRA {r['after']['lra']:>4.1f}  "
                  f"{'OK' if ok else 'OUT OF SPEC'}")
        return rc
    except MasteringError as e:
        print(f"[error] {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
