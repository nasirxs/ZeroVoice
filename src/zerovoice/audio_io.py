"""Audio input/output helpers. No processing beyond what each function states."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf
import soxr

from .errors import ReferenceAudioError

SUPPORTED_REF_EXT = {".wav", ".mp3", ".flac"}


@dataclass
class ReferenceInfo:
    path: str
    sample_rate: int
    channels: int
    duration_s: float
    subtype: str
    peak_dbfs: float
    rms_dbfs: float
    clipped_samples: int
    warnings: list[str]


def _dbfs(x: float) -> float:
    return float(20 * np.log10(max(x, 1e-12)))


def load_reference(path: str | Path) -> tuple[np.ndarray, int, ReferenceInfo]:
    """Read a local WAV/MP3/FLAC reference at native rate. Returns mono float32 (mean of channels), sr, info.

    The file is only read; it is never modified or resampled here.
    """
    p = Path(path)
    if not p.is_file():
        raise ReferenceAudioError(f"Reference audio not found: {p}")
    if p.suffix.lower() not in SUPPORTED_REF_EXT:
        raise ReferenceAudioError(f"Unsupported reference format '{p.suffix}'. Use WAV, MP3 or FLAC.")
    try:
        meta = sf.info(str(p))
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
    except Exception as e:  # noqa: BLE001
        raise ReferenceAudioError(f"Could not read reference audio {p.name}: {e}") from e
    if data.size == 0:
        raise ReferenceAudioError(f"Reference audio {p.name} is empty.")

    mono = data.mean(axis=1).astype(np.float32)
    dur = len(mono) / sr
    peak = float(np.max(np.abs(data)))
    rms = float(np.sqrt(np.mean(mono.astype(np.float64) ** 2)))
    clipped = int(np.sum(np.abs(data) >= 0.999))
    warns = []
    if dur < 3:
        raise ReferenceAudioError(f"Reference is {dur:.1f}s; at least 3 s of clean speech is required.")
    if dur < 6:
        warns.append(f"Reference is short ({dur:.1f}s); 10-30 s usually gives better similarity.")
    if dur > 60:
        warns.append(f"Reference is long ({dur:.0f}s); 10-30 s is recommended and uses less VRAM.")
    if sr < 16000:
        warns.append(f"Low sample rate ({sr} Hz); record at 44.1 or 48 kHz.")
    if clipped > 0:
        warns.append(f"{clipped} clipped samples detected; re-record with lower input gain if audible.")
    if _dbfs(rms) < -35:
        warns.append(f"Reference is quiet (RMS {_dbfs(rms):.1f} dBFS).")
    info = ReferenceInfo(str(p), int(sr), int(data.shape[1]), round(dur, 3), meta.subtype,
                         round(_dbfs(peak), 2), round(_dbfs(rms), 2), clipped, warns)
    return mono, int(sr), info


def write_native(path: Path, wav: np.ndarray, sr: int) -> Path:
    """Write model output exactly as generated: native sample rate, 32-bit float, no processing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.asarray(wav, dtype=np.float32), sr, subtype="FLOAT")
    return path


def export_48k_24bit(path: Path, wav: np.ndarray, sr: int, target_sr: int = 48000) -> dict:
    """Separate processed export: very-high-quality resample to 48 kHz, 24-bit PCM. No gain/EQ/mastering.

    Samples beyond full scale are clipped only in this export (the native file keeps them); the count is reported.
    """
    x = np.asarray(wav, dtype=np.float32)
    y = soxr.resample(x, sr, target_sr, quality="VHQ") if sr != target_sr else x.copy()
    over = int(np.sum(np.abs(y) > 1.0))
    y = np.clip(y, -1.0, 1.0)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), y, target_sr, subtype="PCM_24")
    return {"path": str(path), "sample_rate": target_sr, "subtype": "PCM_24", "resampler": "soxr VHQ",
            "samples_clipped_in_export": over}


def level_stats(wav: np.ndarray) -> dict:
    x = np.asarray(wav, dtype=np.float64)
    return {"peak_dbfs": round(_dbfs(float(np.max(np.abs(x))) if x.size else 0.0), 2),
            "rms_dbfs": round(_dbfs(float(np.sqrt(np.mean(x ** 2))) if x.size else 0.0), 2),
            "samples_over_full_scale": int(np.sum(np.abs(x) > 1.0))}
