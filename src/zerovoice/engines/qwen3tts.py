"""Qwen3-TTS (Base) voice cloning engine for Zero Voice.

- Loads only from a local model directory; network access is disabled before transformers is imported.
- GPU only: raises GPUUnavailableError instead of falling back to CPU.
- Reusable voice prompts: build once from a reference, save/load as a .pt file.
"""
from __future__ import annotations

import os

# Offline before any Hugging Face import.
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil
import torch

from ..audio_io import ReferenceInfo, load_reference
from ..errors import GenerationError, GPUUnavailableError, ModelNotFoundError, ReferenceAudioError

from zerovoice.paths import model as _model  # noqa: E402
DEFAULT_MODEL_DIR = _model("Qwen3-TTS-12Hz-1.7B-Base")
PROMPT_FORMAT_VERSION = 1

# Sampling parameters accepted by Qwen3TTSModel.generate_voice_clone (qwen-tts 0.1.1).
GEN_PARAM_NAMES = ("do_sample", "top_k", "top_p", "temperature", "repetition_penalty",
                   "subtalker_dosample", "subtalker_top_k", "subtalker_top_p", "subtalker_temperature",
                   "max_new_tokens")


@dataclass
class LoadStats:
    model_dir: str
    commit_sha: str | None
    dtype: str
    attn_implementation: str
    device: str
    load_seconds: float
    ram_rss_gb_before: float
    ram_rss_gb_after: float
    vram_allocated_gb: float
    vram_reserved_gb: float
    vram_free_gb_after: float


@dataclass
class GenerationResult:
    wav: np.ndarray
    sample_rate: int
    stats: dict[str, Any] = field(default_factory=dict)


def _gb(x: float) -> float:
    return round(x / 1024**3, 3)


from ..text import _ABBREVIATIONS, split_sentences  # noqa: E402,F401  (moved; re-exported)


class Qwen3TTSEngine:
    def __init__(self, model_dir: str | Path = DEFAULT_MODEL_DIR, device: str = "cuda:0",
                 dtype: str = "bfloat16", attn_implementation: str = "sdpa", fast: bool = True,
                 cuda_graph: bool = True):
        self.model_dir = Path(model_dir)
        self.device = device
        self.dtype_name = dtype
        self.attn = attn_implementation
        self.fast = fast            # lean code-predictor loop (bit-identical output; see fast_predictor.py)
        self.cuda_graph = cuda_graph  # experimental: replay each frame's predictor steps as one CUDA graph
        self.fast_active = False
        self.tts = None
        self.load_stats: LoadStats | None = None

    # ---------- lifecycle ----------
    def load(self) -> LoadStats:
        if not torch.cuda.is_available():
            raise GPUUnavailableError("CUDA GPU not available. Zero Voice does not fall back to CPU; "
                                      "check the NVIDIA driver and that the correct environment is used.")
        if not (self.model_dir / "config.json").is_file() or not (self.model_dir / "speech_tokenizer" / "config.json").is_file():
            raise ModelNotFoundError(f"Model files not found in {self.model_dir}. Download the approved model first.")
        dtype = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}.get(self.dtype_name)
        if dtype is None:
            raise ValueError(f"Unsupported dtype {self.dtype_name}")
        if dtype is torch.bfloat16 and not torch.cuda.is_bf16_supported():
            raise GPUUnavailableError("This GPU does not support bfloat16.")

        from qwen_tts import Qwen3TTSModel  # imported late: heavy, and offline env must be set first

        proc = psutil.Process()
        rss0 = proc.memory_info().rss
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        self.tts = Qwen3TTSModel.from_pretrained(str(self.model_dir), device_map=self.device, dtype=dtype,
                                                 attn_implementation=self.attn, local_files_only=True)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        sha = None
        prov = self.model_dir / "ZV_PROVENANCE.json"
        if prov.is_file():
            sha = json.loads(prov.read_text(encoding="utf-8")).get("commit_sha")
        dev_param = next(self.tts.model.parameters())
        if dev_param.device.type != "cuda":
            raise GPUUnavailableError(f"Model loaded on {dev_param.device}, not the GPU. Refusing to continue.")
        if self.fast:
            from . import fast_predictor
            self.fast_active = fast_predictor.install(self.tts.model, cuda_graph=self.cuda_graph)
        self.load_stats = LoadStats(
            model_dir=str(self.model_dir), commit_sha=sha, dtype=str(dev_param.dtype).replace("torch.", ""),
            attn_implementation=getattr(self.tts.model.config, "_attn_implementation", self.attn),
            device=str(dev_param.device), load_seconds=round(dt, 2),
            ram_rss_gb_before=_gb(rss0), ram_rss_gb_after=_gb(proc.memory_info().rss),
            vram_allocated_gb=_gb(torch.cuda.memory_allocated()), vram_reserved_gb=_gb(torch.cuda.memory_reserved()),
            vram_free_gb_after=_gb(torch.cuda.mem_get_info()[0]))
        return self.load_stats

    def unload(self) -> None:
        self.tts = None
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    def _require(self):
        if self.tts is None:
            raise GenerationError("Engine not loaded. Call load() first.")

    # ---------- voice prompts ----------
    def build_prompt(self, ref_audio: str | Path, ref_text: str | None, x_vector_only: bool = False):
        """Build a reusable clone prompt. ICL mode (default) needs the exact reference transcript."""
        self._require()
        if not x_vector_only and not (ref_text and ref_text.strip()):
            raise ReferenceAudioError("A reference transcript is required (exact words spoken in the reference). "
                                      "Use x-vector-only mode only if no transcript exists (lower similarity).")
        wav, sr, info = load_reference(ref_audio)
        t0 = time.perf_counter()
        try:
            items = self.tts.create_voice_clone_prompt(ref_audio=(wav, sr), ref_text=ref_text,
                                                       x_vector_only_mode=x_vector_only)
        except torch.cuda.OutOfMemoryError as e:
            raise GenerationError("GPU ran out of memory while encoding the reference. Use a shorter clip (10-30 s).") from e
        return items, info, round(time.perf_counter() - t0, 3)

    @staticmethod
    def save_prompt(items, path: str | Path, info: ReferenceInfo, extra: dict | None = None) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": PROMPT_FORMAT_VERSION,
            "engine": "qwen3tts-12hz-base",
            "items": [{"ref_code": None if it.ref_code is None else it.ref_code.detach().cpu(),
                       "ref_spk_embedding": it.ref_spk_embedding.detach().cpu(),
                       "x_vector_only_mode": bool(it.x_vector_only_mode), "icl_mode": bool(it.icl_mode),
                       "ref_text": it.ref_text} for it in items],
            "reference": asdict(info),
            "extra": extra or {},
        }
        torch.save(payload, p)
        return p

    def load_prompt(self, path: str | Path):
        from qwen_tts.inference.qwen3_tts_model import VoiceClonePromptItem
        p = Path(path)
        if not p.is_file():
            raise ReferenceAudioError(f"Voice prompt not found: {p}")
        payload = torch.load(p, map_location="cpu", weights_only=True)
        if payload.get("format") != PROMPT_FORMAT_VERSION or payload.get("engine") != "qwen3tts-12hz-base":
            raise ReferenceAudioError(f"{p.name} is not a compatible Qwen3-TTS voice prompt.")
        dev = self.device
        items = [VoiceClonePromptItem(ref_code=None if d["ref_code"] is None else d["ref_code"].to(dev),
                                      ref_spk_embedding=d["ref_spk_embedding"].to(dev),
                                      x_vector_only_mode=d["x_vector_only_mode"], icl_mode=d["icl_mode"],
                                      ref_text=d["ref_text"]) for d in payload["items"]]
        return items, payload

    # ---------- generation ----------
    def generate(self, text: str, prompt_items, language: str = "English", seed: int | None = None,
                 **gen_params) -> GenerationResult:
        self._require()
        if not text or not text.strip():
            raise GenerationError("Generation text is empty.")
        unknown = set(gen_params) - set(GEN_PARAM_NAMES)
        if unknown:
            raise GenerationError(f"Unsupported generation parameter(s): {sorted(unknown)}")
        params = {k: v for k, v in gen_params.items() if v is not None}
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        try:
            wavs, sr = self.tts.generate_voice_clone(text=text, language=language,
                                                     voice_clone_prompt=prompt_items, **params)
        except torch.cuda.OutOfMemoryError as e:
            raise GenerationError("GPU ran out of memory. Split the text into shorter passages.") from e
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        wav = np.asarray(wavs[0], dtype=np.float32)
        dur = len(wav) / sr
        if dur == 0:
            raise GenerationError("Model returned empty audio.")
        hit_limit = None
        mnt = params.get("max_new_tokens", self.tts.generate_defaults.get("max_new_tokens", 2048))
        # 12 Hz codec: ~12 tokens per second of audio. Flag outputs that reached the token cap (likely truncated).
        if dur >= 0.98 * mnt / 12.0:
            hit_limit = f"Output reached max_new_tokens ({mnt}); audio may be truncated."
        return GenerationResult(wav=wav, sample_rate=int(sr), stats={
            "text_chars": len(text), "audio_seconds": round(dur, 3), "gen_seconds": round(dt, 3),
            "rtf": round(dt / dur, 3), "peak_vram_allocated_gb": _gb(torch.cuda.max_memory_allocated()),
            "peak_vram_reserved_gb": _gb(torch.cuda.max_memory_reserved()), "seed": seed,
            "params": params, "language": language, "warning": hit_limit})

    def generate_long(self, text: str, prompt_items, pause_ms: int = 250, language: str = "English",
                      seed: int | None = None, on_sentence=None, **gen_params) -> GenerationResult:
        """Sentence-by-sentence generation joined with fixed silence. Per-sentence stats enable regeneration."""
        sentences = split_sentences(text)
        if not sentences:
            raise GenerationError("No sentences found in text.")
        pieces, per, sr = [], [], None
        t0 = time.perf_counter()
        peak_a = peak_r = 0.0
        for i, s in enumerate(sentences):
            r = self.generate(s, prompt_items, language=language,
                              seed=None if seed is None else seed + i, **gen_params)
            sr = r.sample_rate
            pieces.append(r.wav)
            if i < len(sentences) - 1:
                pieces.append(np.zeros(int(sr * pause_ms / 1000), dtype=np.float32))
            per.append({"index": i, "text": s, **r.stats})
            peak_a, peak_r = max(peak_a, r.stats["peak_vram_allocated_gb"]), max(peak_r, r.stats["peak_vram_reserved_gb"])
            if on_sentence:
                on_sentence(i, len(sentences), r)
        wav = np.concatenate(pieces)
        dt = time.perf_counter() - t0
        dur = len(wav) / sr
        return GenerationResult(wav=wav, sample_rate=sr, stats={
            "mode": "sentences", "sentences": len(sentences), "pause_ms": pause_ms,
            "audio_seconds": round(dur, 3), "gen_seconds": round(dt, 3), "rtf": round(dt / dur, 3),
            "peak_vram_allocated_gb": peak_a, "peak_vram_reserved_gb": peak_r, "seed": seed,
            "per_sentence": per})
