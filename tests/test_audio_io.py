"""Focused tests for audio I/O and text splitting. No model, no voice data (synthetic tones only).

Run: envs\\qwen3tts\\Scripts\\python.exe -I tests\\test_audio_io.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zerovoice.audio_io import export_48k_24bit, load_reference, write_native  # noqa: E402
from zerovoice.errors import ReferenceAudioError  # noqa: E402

failures = []


def check(name, cond, detail=""):
    print(("PASS " if cond else "FAIL ") + name + (f"  ({detail})" if detail else ""))
    if not cond:
        failures.append(name)


def main() -> int:
    import os
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    from zerovoice.engines.qwen3tts import split_sentences  # light import; model not loaded

    with tempfile.TemporaryDirectory(dir=Path(__file__).resolve().parents[1] / "cache" / "tmp") as td:
        d = Path(td)
        sr = 48000
        t = np.arange(int(sr * 8)) / sr
        tone = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        stereo = np.stack([tone, tone * 0.5], axis=1)
        sf.write(d / "ref.wav", stereo, sr, subtype="PCM_24")
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(d / "ref.wav"), "-b:a", "192k",
                        str(d / "ref.mp3")], check=True)

        w, s, info = load_reference(d / "ref.wav")
        check("wav: native rate kept", s == 48000, f"{s}")
        check("wav: stereo mixed to mono", w.ndim == 1 and info.channels == 2)
        check("wav: duration", abs(info.duration_s - 8.0) < 0.01, f"{info.duration_s}")
        check("wav: subtype reported", info.subtype == "PCM_24", info.subtype)

        w2, s2, info2 = load_reference(d / "ref.mp3")
        check("mp3: decodes at native rate", s2 == 48000 and abs(info2.duration_s - 8.0) < 0.1, f"{s2} {info2.duration_s}")

        sf.write(d / "short.wav", tone[: sr * 2], sr)
        try:
            load_reference(d / "short.wav"); check("rejects <3 s reference", False)
        except ReferenceAudioError:
            check("rejects <3 s reference", True)
        for bad in (d / "missing.wav", d / "ref.txt"):
            try:
                load_reference(bad); check(f"rejects {bad.name}", False)
            except ReferenceAudioError:
                check(f"rejects {bad.name}", True)

        # Native write must be bit-exact float32 at model rate.
        g = np.random.default_rng(0).uniform(-0.9, 0.9, 24000 * 3).astype(np.float32)
        p = write_native(d / "x.native.wav", g, 24000)
        back, bsr = sf.read(p, dtype="float32")
        check("native: bit-exact float32 24 kHz", bsr == 24000 and np.array_equal(back, g) and sf.info(p).subtype == "FLOAT")

        # 48k/24 export: correct format, duration, and a 1 kHz tone stays 1 kHz.
        t24 = np.arange(24000 * 2) / 24000
        sine = (0.5 * np.sin(2 * np.pi * 1000 * t24)).astype(np.float32)
        e = export_48k_24bit(d / "x.48k24.wav", sine, 24000)
        y, ysr = sf.read(e["path"], dtype="float64")
        inf = sf.info(e["path"])
        spec = np.abs(np.fft.rfft(y[4800:-4800]))
        peak_hz = np.argmax(spec) * ysr / len(y[4800:-4800])
        check("export: 48 kHz PCM_24", ysr == 48000 and inf.subtype == "PCM_24")
        check("export: duration preserved", abs(len(y) / ysr - 2.0) < 0.001, f"{len(y) / ysr:.4f}s")
        check("export: 1 kHz tone preserved", abs(peak_hz - 1000) < 2, f"{peak_hz:.1f} Hz")
        check("export: level preserved (no gain change)", abs(np.max(np.abs(y[4800:-4800])) - 0.5) < 0.005)
        hot = np.full(2400, 1.2, dtype=np.float32)
        e2 = export_48k_24bit(d / "hot.wav", hot, 24000)
        check("export: over-full-scale reported", e2["samples_clipped_in_export"] > 0)

    for f in sorted((Path(__file__).resolve().parents[1] / "benchmarks" / "scripts").glob("*.txt")):
        n = len(split_sentences(f.read_text(encoding="utf-8")))
        check(f"split {f.name}", n >= 1, f"{n} sentences")
    s = split_sentences('Dr. Nguyen arrived at 4:45 p.m. today. "Really?" she asked! Mr. Smith and Mrs. Lee left the U.K. Yes.')
    exp = ['Dr. Nguyen arrived at 4:45 p.m. today.', '"Really?" she asked!', 'Mr. Smith and Mrs. Lee left the U.K. Yes.']
    check("split: abbreviations are not sentence ends", s == exp, str(s))
    s = split_sentences("First line.\n\nSecond paragraph here. Third.")
    check("split: paragraph boundary", s == ["First line.", "Second paragraph here.", "Third."], str(s))

    print(f"\n{len(failures)} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
