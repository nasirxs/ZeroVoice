"""FFmpeg-based mastering for Zero Voice. Never modifies the input file.

Chain (all inside one FFmpeg run, float processing, soxr resampling):
  resample 48 kHz -> channels -> high-pass -> pre-gain (to ~-20 LUFS) -> EQ -> de-esser -> compressor
  -> output gain -> 4x oversampled limiter at the true-peak ceiling -> 48 kHz / 24-bit
The output gain is solved iteratively from EBU R128 measurements so the integrated loudness lands on target
(within +/-0.3 LU) while the oversampled limiter keeps true peak at or below the ceiling.
"""
from __future__ import annotations

import json
import math
import re
import subprocess
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

PRESETS_FILE = Path(__file__).with_name("mastering_presets.json")
PRE_GAIN_TARGET = -20.0  # LUFS level the dynamics stage is tuned for


class MasteringError(Exception):
    pass


@dataclass
class Loudness:
    integrated: float
    true_peak: float
    lra: float


def load_presets() -> dict:
    data = json.loads(PRESETS_FILE.read_text(encoding="utf-8"))
    return {k: v for k, v in data.items() if not k.startswith("_")}


def _run(args: list[str]) -> str:
    p = subprocess.run(["ffmpeg", "-hide_banner", "-nostdin", *args], capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    if p.returncode != 0:
        raise MasteringError(f"FFmpeg failed: {p.stderr.strip()[-800:]}")
    return p.stderr


def measure(path: str | Path, pre_filters: str | None = None) -> Loudness:
    """EBU R128 integrated loudness, true peak (4x oversampled) and LRA of a file (optionally after filters)."""
    af = f"{pre_filters}," if pre_filters else ""
    err = _run(["-i", str(path), "-af", f"{af}ebur128=peak=true:framelog=quiet", "-f", "null", "-"])
    summary = err[err.rfind("Summary:"):]
    i = re.search(r"I:\s+(-?[\d.]+|-inf) LUFS", summary)
    lra = re.search(r"LRA:\s+(-?[\d.]+) LU", summary)
    tp = re.search(r"Peak:\s+(-?[\d.]+|-inf) dBFS", summary)
    if not (i and tp and lra):
        raise MasteringError(f"Could not parse loudness for {path}")
    f = lambda s: -math.inf if s == "-inf" else float(s)  # noqa: E731
    return Loudness(f(i.group(1)), f(tp.group(1)), float(lra.group(1)))


def _eq_filter(b: dict) -> str:
    t = b.get("type", "peak")
    if t == "peak":
        return f"equalizer=f={b['f']}:t=q:w={b.get('q', 1.0)}:g={b['g']}"
    if t in ("lowshelf", "highshelf"):
        return f"{t}=f={b['f']}:t=q:w={b.get('q', 0.7)}:g={b['g']}"
    raise MasteringError(f"Unknown EQ type {t}")


def _db_to_lin(db: float) -> float:
    return 10 ** (db / 20)


def input_channels(path: str | Path) -> int:
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a:0", "-show_entries", "stream=channels",
                        "-of", "csv=p=0", str(path)], capture_output=True, text=True)
    try:
        return int(p.stdout.strip())
    except ValueError as e:
        raise MasteringError(f"Cannot read channel count of {path}") from e


def build_chain(p: dict, channels: str, pre_gain_db: float, out_gain_db: float | None, in_ch: int = 1) -> str:
    f = ["aresample=48000:resampler=soxr:precision=28"]
    src = "c0" if in_ch == 1 else "0.5*c0+0.5*c1"  # voice is mono; average L/R if stereo
    f.append(f"pan=mono|c0={src}" if channels == "mono" else f"pan=stereo|c0={src}|c1={src}")
    if p.get("highpass_hz"):
        f.append(f"highpass=f={p['highpass_hz']}:poles=2")
    f.append(f"volume={pre_gain_db:.3f}dB")
    f += [_eq_filter(b) for b in p.get("eq", [])]
    if p.get("deess", 0) > 0:
        f.append(f"deesser=i={p['deess']}:m=0.5:f=0.5")
    c = p.get("compressor")
    if c:
        f.append(f"acompressor=threshold={_db_to_lin(c['threshold']):.6f}:ratio={c['ratio']}:attack={c['attack']}"
                 f":release={c['release']}:makeup={_db_to_lin(c.get('makeup', 0)):.4f}:knee=2.5:detection=rms")
    if out_gain_db is not None:
        ceiling = p["true_peak"] - 0.3  # margin for inter-sample peaks after downsampling
        f += [f"volume={out_gain_db:.3f}dB", "aresample=192000:resampler=soxr:precision=28",
              f"alimiter=limit={max(_db_to_lin(ceiling), 0.0625):.6f}:attack=1:release=60:level=0",
              "aresample=48000:resampler=soxr:precision=28"]
    return ",".join(f)


def master(src: str | Path, dst: str | Path, preset: str | dict, channels: str | None = None,
           lufs: float | None = None, true_peak: float | None = None, overrides: dict | None = None) -> dict:
    """Master src -> dst (48 kHz / 24-bit WAV). Returns a report with before/after loudness."""
    src, dst = Path(src), Path(dst)
    if not src.is_file():
        raise MasteringError(f"Input not found: {src}")
    if src.resolve() == dst.resolve():
        raise MasteringError("Refusing to overwrite the input file.")
    presets = load_presets()
    p = deepcopy(presets[preset] if isinstance(preset, str) else preset)
    if overrides:
        p.update(overrides)
    channels = channels or p.get("default_channels", "stereo")
    if channels not in ("mono", "stereo"):
        raise MasteringError("channels must be mono or stereo")
    target = lufs if lufs is not None else p["lufs"][channels]
    if true_peak is not None:
        p["true_peak"] = true_peak

    in_ch = input_channels(src)
    before = measure(src)
    if before.integrated == -math.inf:
        raise MasteringError("Input is silent.")
    # Pre-gain so the dynamics stage sees a consistent level (mono-equivalent).
    pre = PRE_GAIN_TARGET - before.integrated
    # Loudness after EQ/de-ess/compression (before output gain), in the chosen channel layout.
    mid = measure(src, build_chain(p, channels, pre, None, in_ch))
    gain = target - mid.integrated
    after = None
    for _ in range(4):
        chain = build_chain(p, channels, pre, gain, in_ch)
        after = measure(src, chain)
        err = target - after.integrated
        if abs(err) <= 0.3 and after.true_peak <= p["true_peak"] + 0.05:
            break
        gain += err
    dst.parent.mkdir(parents=True, exist_ok=True)
    _run(["-y", "-i", str(src), "-af", chain, "-c:a", "pcm_s24le", "-ar", "48000", str(dst)])
    final = measure(dst)
    report = {"input": str(src), "output": str(dst), "preset": preset if isinstance(preset, str) else "custom",
              "channels": channels, "target_lufs": target, "true_peak_ceiling": p["true_peak"],
              "before": before.__dict__, "after": final.__dict__, "output_gain_db": round(gain, 2),
              "within_spec": abs(final.integrated - target) <= 0.5 and final.true_peak <= p["true_peak"] + 0.05,
              "filter_chain": chain}
    dst.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def loudness_match(src: str | Path, dst: str | Path, target_lufs: float = -16.0, true_peak: float = -1.0,
                   channels: str = "stereo") -> dict:
    """Gain-only match for fair A/B listening (no EQ/compression); oversampled limiter only if peaks exceed ceiling."""
    neutral = {"label": "loudness match", "lufs": {"mono": target_lufs, "stereo": target_lufs},
               "true_peak": true_peak, "highpass_hz": 0, "eq": [], "deess": 0, "compressor": None}
    return master(src, dst, neutral, channels=channels, lufs=target_lufs)
