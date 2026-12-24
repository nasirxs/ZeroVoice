"""OpenVoice V2 tone-colour converter for Zero Voice (local weights only, GPU only, watermark retained).

Converts the timbre ("tone colour") of a source utterance to a target speaker while keeping the source's words,
accent and prosody. Used to put the owner's timbre onto accent/style-designed speech.
Behaviour matches upstream ToneColorConverter (convert + WavMark watermark), minus network downloads.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import librosa
import numpy as np
import torch

from ..errors import GPUUnavailableError, ModelNotFoundError
from ..vendor.openvoice import utils as ov_utils
from ..vendor.openvoice.mel_processing import spectrogram_torch
from ..vendor.openvoice.models import SynthesizerTrn

from zerovoice.paths import model as _model  # noqa: E402
DEFAULT_DIR = _model("OpenVoiceV2") / "converter"
WAVMARK_FILE = (_model("WavMark") / "step59000_snr39.99_pesq4.35_BERP_none0.30_mean1.81_std1.81.model.pkl")


def _load_wavmark(device: str):
    if not WAVMARK_FILE.is_file():
        raise ModelNotFoundError(f"Watermark model not found: {WAVMARK_FILE}")
    from wavmark.models import my_model  # MIT; same constructor as wavmark.load_model()
    m = my_model.Model(16000, num_bit=32, n_fft=1000, hop_length=400, num_layers=8)
    m.load_state_dict(torch.load(WAVMARK_FILE, map_location="cpu", weights_only=True), strict=True)
    return m.eval().to(device)


class ToneColorConverter:
    def __init__(self, ckpt_dir: str | Path = DEFAULT_DIR, device: str = "cuda:0", watermark: bool = True):
        if not torch.cuda.is_available():
            raise GPUUnavailableError("CUDA GPU not available; refusing CPU fallback.")
        d = Path(ckpt_dir)
        if not (d / "config.json").is_file() or not (d / "checkpoint.pth").is_file():
            raise ModelNotFoundError(f"OpenVoice converter files not found in {d}")
        t0 = time.perf_counter()
        self.hps = ov_utils.get_hparams_from_file(str(d / "config.json"))
        self.model = SynthesizerTrn(len(getattr(self.hps, "symbols", [])), self.hps.data.filter_length // 2 + 1,
                                    n_speakers=self.hps.data.n_speakers, **self.hps.model).to(device).eval()
        ckpt = torch.load(d / "checkpoint.pth", map_location=device, weights_only=True)
        missing, unexpected = self.model.load_state_dict(ckpt["model"], strict=False)
        self.load_report = {"missing_keys": len(missing), "unexpected_keys": len(unexpected),
                            "version": getattr(self.hps, "_version_", "v1")}
        self.device = device
        self.sr = int(self.hps.data.sampling_rate)
        self.watermark_model = _load_wavmark(device) if watermark else None
        torch.cuda.synchronize()
        self.load_report.update(load_seconds=round(time.perf_counter() - t0, 2),
                                vram_allocated_gb=round(torch.cuda.memory_allocated() / 1024**3, 3),
                                watermark=self.watermark_model is not None, sample_rate=self.sr)

    def _spec(self, audio: np.ndarray) -> torch.Tensor:
        y = torch.from_numpy(audio.astype(np.float32)).to(self.device).unsqueeze(0)
        h = self.hps.data
        return spectrogram_torch(y, h.filter_length, h.sampling_rate, h.hop_length, h.win_length, center=False)

    @torch.no_grad()
    def extract_se(self, wav_paths: list[str | Path]) -> torch.Tensor:
        """Tone-colour embedding averaged over clips (upstream extract_se, without Whisper segmentation)."""
        gs = []
        for p in wav_paths:
            audio, _ = librosa.load(str(p), sr=self.sr)
            gs.append(self.model.ref_enc(self._spec(audio).transpose(1, 2)).unsqueeze(-1))
        return torch.stack(gs).mean(0)

    @torch.no_grad()
    def convert(self, src_path: str | Path, src_se: torch.Tensor, tgt_se: torch.Tensor, tau: float = 0.3,
                message: str = "default") -> tuple[np.ndarray, int]:
        audio, _ = librosa.load(str(src_path), sr=self.sr)
        spec = self._spec(audio)
        lengths = torch.LongTensor([spec.size(-1)]).to(self.device)
        out = self.model.voice_conversion(spec, lengths, sid_src=src_se, sid_tgt=tgt_se, tau=tau)[0][0, 0]
        out = out.float().cpu().numpy()
        return self._add_watermark(out, message), self.sr

    def _add_watermark(self, audio: np.ndarray, message: str) -> np.ndarray:
        """Upstream OpenVoice watermarking, unchanged: 32-bit WavMark payload chunks every 2 s (1 s each)."""
        if self.watermark_model is None:
            return audio
        bits = ov_utils.string_to_bits(message).reshape(-1)
        K, coeff = 16000, 2
        for n in range(len(bits) // 32):
            chunk = audio[(coeff * n) * K: (coeff * n + 1) * K]
            if len(chunk) != K:
                break
            sig = torch.FloatTensor(chunk).to(self.device)[None]
            msg = torch.FloatTensor(bits[n * 32: (n + 1) * 32]).to(self.device)[None]
            audio[(coeff * n) * K: (coeff * n + 1) * K] = self.watermark_model.encode(sig, msg).detach().cpu().squeeze().numpy()
        return audio

    @torch.no_grad()
    def detect_watermark(self, audio: np.ndarray, n_repeat: int = 1) -> str:
        bits, K, coeff = [], 16000, 2
        for n in range(n_repeat):
            chunk = audio[(coeff * n) * K: (coeff * n + 1) * K]
            if len(chunk) != K:
                return "Fail"
            sig = torch.FloatTensor(chunk).to(self.device).unsqueeze(0)
            bits.append((self.watermark_model.decode(sig) >= 0.5).int().cpu().numpy().squeeze())
        return ov_utils.bits_to_string(np.stack(bits).reshape(-1, 8))

    def unload(self):
        self.model = None
        self.watermark_model = None
        import gc
        gc.collect()
        torch.cuda.empty_cache()

    def describe(self) -> str:
        return json.dumps(self.load_report)
