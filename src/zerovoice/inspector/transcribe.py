"""Faster Whisper transcription with word timestamps. Runs ONLY in envs\\whisper (CTranslate2 + CUDA 12 runtime wheels).

Offline (local model folder only). Inspector default: GPU only, float16, English. The script text is deliberately
NOT given to Whisper as a prompt, so the transcript reflects what was audible rather than what was expected.
Speech-to-Text Studio (6Q): --language auto|<code>, --task transcribe|translate, --no-words, --vad, --beam N,
--device auto (GPU, else CPU int8) | cuda | cpu, --progress (prints "[progress] <end_s> <duration_s>").
CLI: python -I -m zerovoice.inspector.transcribe <audio...> [--model DIR] [--out-dir DIR] [options]
"""
from __future__ import annotations

import os

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import argparse  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

from zerovoice.paths import model as _model  # noqa: E402
DEFAULT_MODEL = _model("faster-whisper-large-v3")
SETTINGS = {"language": "en", "beam_size": 5, "best_of": 5, "temperature": [0.0, 0.2, 0.4, 0.6, 0.8, 1.0],
            "condition_on_previous_text": False, "word_timestamps": True, "vad_filter": False}


def _add_cuda_dll_dirs() -> list[str]:
    """Make NVIDIA cuBLAS/cuDNN wheel DLLs visible to CTranslate2 (Windows); process-local, no PATH change."""
    added = []
    try:
        import nvidia  # namespace package from nvidia-*-cu12 wheels
        for base in nvidia.__path__:
            for sub in ("cublas", "cudnn"):
                d = Path(base) / sub / "bin"
                if d.is_dir():
                    os.add_dll_directory(str(d))
                    os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")
                    added.append(str(d))
    except ImportError:
        pass
    return added


class Transcriber:
    def __init__(self, model_dir: str | Path = DEFAULT_MODEL, compute_type: str = "float16", device: str = "cuda"):
        from ..errors import GPUUnavailableError, ModelNotFoundError
        self.dll_dirs = _add_cuda_dll_dirs()
        import ctranslate2
        gpu = ctranslate2.get_cuda_device_count() >= 1
        if device == "cuda" and not gpu:
            raise GPUUnavailableError("No CUDA device visible to CTranslate2; refusing CPU fallback.")
        self.device = "cuda" if device == "cuda" or (device == "auto" and gpu) else "cpu"
        if self.device == "cpu":
            compute_type = "int8"                   # CPU fallback: the same model, int8 (supported by CTranslate2)
        self.model_dir = Path(model_dir)
        if not (self.model_dir / "model.bin").is_file():
            raise ModelNotFoundError(f"Whisper model not found: {self.model_dir} (download requires approval)")
        from faster_whisper import WhisperModel
        t0 = time.perf_counter()
        self.model = WhisperModel(str(self.model_dir), device=self.device, compute_type=compute_type,
                                  local_files_only=True)
        self.compute_type = compute_type
        self.load_seconds = round(time.perf_counter() - t0, 2)

    def transcribe(self, audio: str | Path, settings: dict | None = None, progress=None) -> dict:
        t0 = time.perf_counter()
        st = {**SETTINGS, **(settings or {})}
        segs, info = self.model.transcribe(str(audio), **st)
        segments, words = [], []
        for s in segs:
            if progress:
                progress(s.end, info.duration)
            segments.append({"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip(),
                             "avg_logprob": round(s.avg_logprob, 4), "no_speech_prob": round(s.no_speech_prob, 4),
                             "compression_ratio": round(s.compression_ratio, 3), "temperature": s.temperature})
            words += [{"word": w.word, "start": round(w.start, 3), "end": round(w.end, 3),
                       "probability": round(w.probability, 4)} for w in (s.words or [])]
        dt = time.perf_counter() - t0
        return {"audio": str(audio), "model": self.model_dir.name, "compute_type": self.compute_type,
                "device": self.device, "beam_size": st["beam_size"], "language": info.language,
                "language_probability": round(info.language_probability, 4), "task": st.get("task", "transcribe"),
                "duration": round(info.duration, 3), "text": " ".join(s["text"] for s in segments),
                "segments": segments, "words": words, "seconds": round(dt, 2),
                "rtf": round(dt / max(info.duration, 1e-6), 3), "settings": st}

    def unload(self):
        self.model = None
        import gc
        gc.collect()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", nargs="+")
    ap.add_argument("--model", default=str(DEFAULT_MODEL))
    ap.add_argument("--compute-type", default="float16")
    ap.add_argument("--out-dir", help="default: next to each audio file")
    ap.add_argument("--language", help="auto = detect; default: English (inspector)")
    ap.add_argument("--task", choices=("transcribe", "translate"), default="transcribe")
    ap.add_argument("--no-words", action="store_true")
    ap.add_argument("--vad", action="store_true")
    ap.add_argument("--beam", type=int)
    ap.add_argument("--device", choices=("cuda", "auto", "cpu"), default="cuda")
    ap.add_argument("--progress", action="store_true")
    a = ap.parse_args(argv)
    st = {"task": a.task}
    if a.language:
        st["language"] = None if a.language == "auto" else a.language
    if a.no_words:
        st["word_timestamps"] = False
    if a.vad:
        st["vad_filter"] = True
    if a.beam:
        st.update(beam_size=a.beam, best_of=a.beam)
    prog = (lambda e, d: print(f"[progress] {e:.2f} {d:.2f}", flush=True)) if a.progress else None
    from ..errors import ZVError
    try:
        tr = Transcriber(a.model, a.compute_type, a.device)
    except ZVError as e:
        print(f"[error] {e}", file=sys.stderr)
        return e.exit_code
    print(f"[load] {tr.model_dir.name} {tr.device} {tr.compute_type} in {tr.load_seconds}s", flush=True)
    for f in a.audio:
        r = tr.transcribe(f, st, prog)
        p = Path(f)
        out = (Path(a.out_dir) if a.out_dir else p.parent) / (p.name + ".asr.json")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(r, indent=2), encoding="utf-8")
        print(f"[asr] {p.name}: {r['duration']}s RTF {r['rtf']} -> {out.name}", flush=True)
    tr.unload()
    return 0


if __name__ == "__main__":
    sys.exit(main())
