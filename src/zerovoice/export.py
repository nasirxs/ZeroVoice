"""Audio export via FFmpeg (never modifies the source; streams, so memory use does not grow with length).

Phase 6D formats (container -> encoder): WAV / AIFF (PCM 16/24-bit, WAV also 32-bit float), FLAC (16/24-bit,
compression 0-12), MP3 (LAME CBR 96-320 kbps or VBR V0-V6), AAC (.aac ADTS) and M4A (MP4) with FFmpeg's native AAC
encoder (96-320 kbps), OGG Vorbis (quality 0-10 or bitrate), Opus (.opus, 48 kHz, 32-256 kbps VBR), WMA (WMA v2,
64-192 kbps). The Phase 5 format keys (wav24, wav32f, flac, mp3_320, mp3_v0) keep working unchanged.
"""
from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

from .mastering import MasteringError, _run

# container: ext, allowed sample rates, options with (allowed values, default)
SPEC = {
    "wav": {"label": "WAV", "ext": ".wav", "rates": (22050, 24000, 32000, 44100, 48000, 88200, 96000),
            "bit_depth": ((16, 24, 32), 24)},
    "aiff": {"label": "AIFF", "ext": ".aiff", "rates": (22050, 24000, 32000, 44100, 48000, 88200, 96000),
             "bit_depth": ((16, 24), 24)},
    "flac": {"label": "FLAC", "ext": ".flac", "rates": (22050, 24000, 32000, 44100, 48000, 88200, 96000),
             "bit_depth": ((16, 24), 24), "compression": (tuple(range(13)), 5)},
    "mp3": {"label": "MP3", "ext": ".mp3", "rates": (32000, 44100, 48000),
            "bitrate": ((96, 128, 160, 192, 224, 256, 320), 320), "quality": ((None, 0, 1, 2, 3, 4, 5, 6), None)},
    "aac": {"label": "AAC", "ext": ".aac", "rates": (32000, 44100, 48000, 88200, 96000),
            "bitrate": ((96, 128, 160, 192, 256, 320), 256)},
    "m4a": {"label": "M4A (AAC)", "ext": ".m4a", "rates": (32000, 44100, 48000, 88200, 96000),
            "bitrate": ((96, 128, 160, 192, 256, 320), 256)},
    "ogg": {"label": "OGG Vorbis", "ext": ".ogg", "rates": (22050, 32000, 44100, 48000),
            "quality": ((None, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10), 6), "bitrate": ((None, 96, 128, 160, 192, 256, 320), None)},
    "opus": {"label": "Opus", "ext": ".opus", "rates": (48000,), "bitrate": ((32, 48, 64, 96, 128, 160, 192, 256), 128)},
    "wma": {"label": "WMA", "ext": ".wma", "rates": (32000, 44100, 48000), "bitrate": ((64, 96, 128, 160, 192), 192)},
}
OPTION_KEYS = ("bit_depth", "bitrate", "quality", "compression")
# Phase 5 keys -> (container, options)
LEGACY = {"wav24": ("wav", {"bit_depth": 24}), "wav32f": ("wav", {"bit_depth": 32}), "flac": ("flac", {"bit_depth": 24}),
          "mp3_320": ("mp3", {"bitrate": 320}), "mp3_v0": ("mp3", {"quality": 0})}
FORMATS = {k: {"ext": SPEC[c]["ext"]} for k, (c, _) in LEGACY.items()} | {k: {"ext": v["ext"]} for k, v in SPEC.items()}


class ExportError(Exception):
    pass


ROOT = Path(__file__).resolve().parents[2]
from zerovoice.paths import ENVS, MODELS, VOICES  # noqa: E402
PROTECTED_DIRS = (VOICES, MODELS, ENVS)


def protected_reason(dst: str | Path) -> str | None:
    """Why `dst` must never be written by an export (None if it may be). Voice data, models, environments, generation
    projects (takes, reports, masters) and render folders are off limits — whatever the user confirms."""
    d = Path(dst).resolve()
    for root in PROTECTED_DIRS:
        if d == root.resolve() or root.resolve() in d.parents:
            return f"{root.name}\\ holds voice data or system files and is never written by an export."
    for part in d.parents:
        if part.suffix in (".zvproj", ".renders"):
            return f"{part.name} is a project folder (takes, masters); export somewhere else."
    return None


def check_destination(dst: str | Path, overwrite: bool = False):
    """Raise ExportError if `dst` is protected, or exists and replacing it was not confirmed."""
    why = protected_reason(dst)
    if why:
        raise ExportError(f"Refusing to write {Path(dst).name}: {why}")
    if Path(dst).exists() and not overwrite:
        raise ExportError(f"{Path(dst).name} already exists; confirm replacing it first.")


def probe(path: str | Path) -> dict:
    p = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_name,sample_rate,channels,bits_per_raw_sample,sample_fmt:format=duration,bit_rate",
                        "-of", "json", str(path)], capture_output=True, text=True)
    if p.returncode != 0:
        raise ExportError(f"ffprobe failed for {path}")
    d = json.loads(p.stdout)
    s, f = d["streams"][0], d["format"]
    return {"codec": s["codec_name"], "sample_rate": int(s["sample_rate"]), "channels": int(s["channels"]),
            "duration": float(f["duration"]), "bit_rate": int(f.get("bit_rate", 0) or 0),
            "sample_fmt": s.get("sample_fmt"), "bits": s.get("bits_per_raw_sample")}


def resolve_options(fmt: str, codec: dict | None = None, sample_rate: int | None = 48000) -> tuple[str, dict, int]:
    """(container, full validated options, sample rate). Unsupported values raise ExportError naming what is allowed."""
    if fmt in LEGACY:
        cont, base = LEGACY[fmt]
        codec = {**base, **(codec or {})}
    elif fmt in SPEC:
        cont = fmt
    else:
        raise ExportError(f"Unknown format '{fmt}'. Choose from {', '.join(FORMATS)}.")
    sp = SPEC[cont]
    codec = {k: v for k, v in (codec or {}).items() if v is not None}
    bad = set(codec) - {k for k in OPTION_KEYS if k in sp}
    if bad:
        raise ExportError(f"{sp['label']} has no {', '.join(sorted(b.replace('_', ' ') for b in bad))} option.")
    opts = {}
    for k in OPTION_KEYS:
        if k in sp:
            allowed, default = sp[k]
            v = codec.get(k, default)
            if v not in allowed:
                raise ExportError(f"{sp['label']} {k.replace('_', ' ')} {v!r} not supported "
                                  f"(allowed: {', '.join(str(a) for a in allowed if a is not None)}).")
            opts[k] = v
    if cont == "mp3" and "quality" in codec and "bitrate" not in codec:
        opts["bitrate"] = None                       # VBR chosen
    if cont == "ogg" and "bitrate" in codec and "quality" not in codec:
        opts["quality"] = None                       # bitrate mode
    rate = sample_rate or (48000 if 48000 in sp["rates"] else sp["rates"][-1])
    if rate not in sp["rates"]:
        raise ExportError(f"{sp['label']} sample rate {rate} Hz not supported "
                          f"(allowed: {', '.join(str(r) for r in sp['rates'])}).")
    return cont, opts, rate


def codec_args(cont: str, o: dict) -> list[str]:
    if cont == "wav":
        return ["-c:a", {16: "pcm_s16le", 24: "pcm_s24le", 32: "pcm_f32le"}[o["bit_depth"]]]
    if cont == "aiff":
        return ["-c:a", {16: "pcm_s16be", 24: "pcm_s24be"}[o["bit_depth"]], "-write_id3v2", "1"]
    if cont == "flac":
        fmt = ["-sample_fmt", "s16"] if o["bit_depth"] == 16 else ["-sample_fmt", "s32", "-bits_per_raw_sample", "24"]
        return ["-c:a", "flac", *fmt, "-compression_level", str(o["compression"])]
    if cont == "mp3":
        return ["-c:a", "libmp3lame"] + (["-q:a", str(o["quality"])] if o.get("bitrate") is None
                                         else ["-b:a", f"{o['bitrate']}k"])
    if cont in ("aac", "m4a"):
        return ["-c:a", "aac", "-b:a", f"{o['bitrate']}k"] + (["-movflags", "+faststart"] if cont == "m4a" else [])
    if cont == "ogg":
        return ["-c:a", "libvorbis"] + (["-q:a", str(o["quality"])] if o.get("quality") is not None
                                        else ["-b:a", f"{o['bitrate']}k"])
    if cont == "opus":
        return ["-c:a", "libopus", "-b:a", f"{o['bitrate']}k", "-vbr", "on", "-application", "audio"]
    if cont == "wma":
        return ["-c:a", "wmav2", "-b:a", f"{o['bitrate']}k"]
    raise ExportError(cont)


def export(src: str | Path, dst: str | Path, fmt: str = "wav24", sample_rate: int = 48000,
           channels: int | None = None, title: str | None = None, artist: str | None = None,
           overwrite: bool = False, codec: dict | None = None) -> dict:
    src, dst = Path(src), Path(dst)
    cont, opts, sample_rate = resolve_options(fmt, codec, sample_rate)
    if not src.is_file():
        raise ExportError(f"Input not found: {src}")
    dst = dst.with_suffix(SPEC[cont]["ext"])
    if src.resolve() == dst.resolve():
        raise ExportError("Refusing to overwrite the source file.")
    check_destination(dst, overwrite)
    dst.parent.mkdir(parents=True, exist_ok=True)
    args = ["-y", "-i", str(src), "-map_metadata", "-1"]
    if sample_rate:
        args += ["-af", f"aresample={sample_rate}:resampler=soxr", "-ar", str(sample_rate)]
    if channels:
        args += ["-ac", str(channels)]
    if title:
        args += ["-metadata", f"title={title}"]
    if artist:
        args += ["-metadata", f"artist={artist}"]
    tmp = dst.with_name(dst.stem + ".partial" + dst.suffix)  # same extension: FFmpeg picks the container from it
    try:
        _run(args + codec_args(cont, opts) + [str(tmp)])
    except MasteringError as e:
        tmp.unlink(missing_ok=True)
        raise ExportError(str(e)) from e
    os.replace(tmp, dst)  # a killed export never leaves a truncated file under the final name
    return {"output": str(dst), "format": fmt, "container": cont, "options": opts, **probe(dst)}
