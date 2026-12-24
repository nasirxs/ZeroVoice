"""Phase 6D: every export format and option, verified with ffprobe (CPU only, short existing audio).

Source: the approved Owner Signature reference clip (read only), first 4 s, as the 48 kHz/24-bit render an export
gets. Output under cache\\tmp\\export_formats. Also: metadata, protection, legacy keys, the dialog."""
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from zerovoice.export import LEGACY, SPEC, ExportError, export, resolve_options

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "cache" / "tmp" / "export_formats"
CLIP = (Path(__file__).resolve().parents[1] / "voice_samples" / "owner" / "signature" / "owner_signature_reference_clip.native.wav")


@pytest.fixture(scope="module")
def src():
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True)
    p = WORK / "render.wav"
    if CLIP.is_file():
        h = hashlib.sha256(CLIP.read_bytes()).hexdigest()
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(CLIP), "-t", "4", "-af", "aresample=48000:resampler=soxr",
                        "-ar", "48000", "-ac", "2", "-c:a", "pcm_s24le", str(p)], check=True)
        assert hashlib.sha256(CLIP.read_bytes()).hexdigest() == h            # read only
    else:                                                                  # e.g. a fresh checkout without voice data
        t = np.arange(4 * 48000) / 48000
        w = 0.3 * np.sin(2 * np.pi * 180 * t) * (1 + 0.3 * np.sin(2 * np.pi * 3 * t))
        w += np.random.default_rng(1).normal(0, 0.05, t.size)          # broadband like speech (VBR bitrate checks)
        sf.write(p, np.stack([w, w], 1).astype(np.float32), 48000, subtype="PCM_24")
    return p


def ffprobe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                        "stream=codec_name,sample_rate,channels,sample_fmt,bits_per_raw_sample,bits_per_sample,bit_rate"
                        ":stream_tags:format=format_name,duration,bit_rate:format_tags", "-of", "json", str(path)],
                       capture_output=True, text=True, check=True)
    d = json.loads(r.stdout)
    return d["streams"][0], d["format"]


def decoded_seconds(path):
    """Length of the decoded audio (exact; ffprobe only estimates raw AAC from its bitrate)."""
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", "48000", "pipe:1"],
                       capture_output=True, check=True)
    return len(r.stdout) / 4 / 48000


# (format, codec options, sample rate, expected codec, extra checks)
CASES = [
    ("wav", {"bit_depth": 16}, 44100, "pcm_s16le", {"bits": 16}),
    ("wav", {"bit_depth": 24}, 48000, "pcm_s24le", {"bits": 24}),
    ("wav", {"bit_depth": 32}, 96000, "pcm_f32le", {"bits": 32}),
    ("aiff", {"bit_depth": 16}, 44100, "pcm_s16be", {"bits": 16}),
    ("aiff", {"bit_depth": 24}, 48000, "pcm_s24be", {"bits": 24}),
    ("flac", {"bit_depth": 16, "compression": 0}, 44100, "flac", {"raw_bits": 16}),
    ("flac", {"bit_depth": 24, "compression": 12}, 48000, "flac", {"raw_bits": 24}),
    ("mp3", {"bitrate": 320}, 48000, "mp3", {"kbps": 320}),
    ("mp3", {"bitrate": 128}, 44100, "mp3", {"kbps": 128}),
    ("mp3", {"quality": 0}, 44100, "mp3", {"vbr": True}),
    ("aac", {"bitrate": 256}, 48000, "aac", {"fmt": "aac"}),
    ("m4a", {"bitrate": 192}, 44100, "aac", {"fmt": "mov,mp4,m4a,3gp,3g2,mj2"}),
    ("ogg", {"quality": 6}, 48000, "vorbis", {"fmt": "ogg"}),
    ("ogg", {"bitrate": 160}, 44100, "vorbis", {"fmt": "ogg"}),
    ("opus", {"bitrate": 96}, 48000, "opus", {"fmt": "ogg"}),
    ("wma", {"bitrate": 192}, 44100, "wmav2", {"fmt": "asf"}),
]


@pytest.mark.parametrize("fmt,codec,rate,expect,extra", CASES,
                         ids=[f"{c[0]}-{'-'.join(f'{k}{v}' for k, v in c[1].items())}-{c[2]}" for c in CASES])
def test_format_verified_with_ffprobe(src, fmt, codec, rate, expect, extra):
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    dst = WORK / f"out_{fmt}_{'_'.join(f'{k}{v}' for k, v in codec.items())}_{rate}"
    r = export(src, dst, fmt, sample_rate=rate, channels=2, title="Zero Voice test", artist="Owner", codec=codec)
    out = Path(r["output"])
    assert out.suffix == SPEC[fmt]["ext"] and out.is_file() and not list(WORK.glob("*.partial*"))
    s, f = ffprobe(out)
    assert s["codec_name"] == expect
    assert int(s["sample_rate"]) == (48000 if fmt == "opus" else rate)   # Opus stores 48 kHz, decodes at 48 kHz
    assert int(s["channels"]) == 2
    assert abs(decoded_seconds(out) - 4.0) < 0.08                         # codec priming/padding only
    if "bits" in extra:
        assert int(s.get("bits_per_sample") or 0) == extra["bits"]
    if "raw_bits" in extra:
        assert int(s["bits_per_raw_sample"]) == extra["raw_bits"]
    if "kbps" in extra:
        assert abs(int(s["bit_rate"]) / 1000 - extra["kbps"]) < 2
    if extra.get("vbr"):
        assert 96_000 < int(f["bit_rate"]) < 300_000                       # V0 = variable, below the 320k CBR cap
    if "fmt" in extra:
        assert f["format_name"] == extra["fmt"]
    tags = {k.lower(): v for k, v in {**(s.get("tags") or {}), **(f.get("tags") or {})}.items()}
    if fmt != "aac":                                                      # raw ADTS has no tag container
        assert tags.get("title") == "Zero Voice test" and tags.get("artist") == "Owner", tags
    a, _ = sf.read(src, dtype="float32")
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before        # source never modified


def test_options_are_validated_and_legacy_keys_still_work(src):
    with pytest.raises(ExportError, match="sample rate"):
        resolve_options("opus", {"bitrate": 96}, 44100)
    with pytest.raises(ExportError, match="no bit depth"):
        resolve_options("mp3", {"bit_depth": 24})
    with pytest.raises(ExportError, match="not supported"):
        resolve_options("mp3", {"bitrate": 512})
    with pytest.raises(ExportError, match="Unknown format"):
        resolve_options("mp4a")
    assert resolve_options("mp3", {"quality": 0})[1]["bitrate"] is None              # VBR
    assert resolve_options("ogg", {"bitrate": 128})[1]["quality"] is None            # bitrate mode
    for key, codec in (("wav24", "pcm_s24le"), ("wav32f", "pcm_f32le"), ("flac", "flac"), ("mp3_320", "mp3"),
                       ("mp3_v0", "mp3")):
        r = export(src, WORK / f"legacy_{key}", key)
        assert r["codec"] == codec and key in LEGACY or key == "flac"
    with pytest.raises(ExportError, match="already exists"):
        export(src, WORK / "legacy_wav24", "wav24")
    with pytest.raises(ExportError, match="never written"):
        export(src, ROOT / "voice_samples" / "zz_no.ogg", "ogg", overwrite=True)
    assert not (ROOT / "voice_samples" / "zz_no.ogg").exists()


def test_export_dialog_offers_format_specific_options(qtbot):
    from zerovoice.app.dialogs import ExportDialog
    d = ExportDialog(None, WORK / "dlg.wav", False, None, False); qtbot.addWidget(d)
    assert [d.fmt.itemData(i) for i in range(d.fmt.count())] == list(SPEC)
    assert d.fmt.currentData() == "wav" and d.codec() == {"bit_depth": 24} and d.rate.currentData() == 48000
    vis = lambda box: d._form.isRowVisible(box)                           # noqa: E731
    assert vis(d.depth) and not vis(d.bitrate) and not vis(d.quality) and not vis(d.compression)
    d.fmt.setCurrentIndex(d.fmt.findData("flac"))
    assert vis(d.compression) and d.codec() == {"bit_depth": 24, "compression": 5}
    d.fmt.setCurrentIndex(d.fmt.findData("opus"))
    assert [d.rate.itemData(i) for i in range(d.rate.count())] == [48000] and d.path.text().endswith(".opus")
    assert d.codec() == {"bitrate": 128} and not vis(d.depth)
    d.fmt.setCurrentIndex(d.fmt.findData("mp3"))
    assert d.codec() == {"bitrate": 320}
    d.quality.setCurrentIndex(d.quality.findData(2))
    assert d.codec() == {"quality": 2}                                    # VBR replaces CBR
    d.bitrate.setCurrentIndex(d.bitrate.findData(192))
    assert d.codec() == {"bitrate": 192}                                  # and back
    d.fmt.setCurrentIndex(d.fmt.findData("ogg"))
    assert d.codec() == {"quality": 6}
    d.fmt.setCurrentIndex(d.fmt.findData("wma"))
    assert d.codec() == {"bitrate": 192} and d.path.text().endswith(".wma")
    o = d.options(48000, None)
    assert o["format"] == "wma" and o["codec"] == {"bitrate": 192}
