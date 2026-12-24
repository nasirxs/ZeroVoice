"""Phase 6J-A: timeline metadata + subtitles (shared service; Phase 6J-B's Video Production Package builds on it).

The FINAL exported audio is the source of truth. Segments come from the timeline exactly as it is rendered (audible
tracks only: mute / solo applied; the export range applied), in sample positions of the exported file (48 kHz
timeline positions converted to the export rate). The export's SHA-256, frames, rate and channels are recorded so a
consumer can detect metadata that does not belong to its audio. Pure Python (numpy + soundfile, no Qt).

Status vocabulary (every timing / text value carries one):
  verified    measured on the exact audio that plays (sample positions; Whisper words of the played file or of the
              final export; script text the inspector confirmed for an untrimmed clip)
  derived     computed from verified data (rate conversion ±1 sample; text of a trimmed clip from its own words;
              inspection made before timing-neutral processing)
  unverified  plausible but not confirmed (script text never inspected, or inspected with unresolved issues)
  unavailable nothing reliable (no text / words for a trimmed, processed, recorded or imported clip without a
              transcription) — never filled with invented values
Word timestamps are only given when they were measured on the audio that actually plays.
Schema: docs in METADATA_SCHEMA.md (zerovoice.timeline-metadata v1).
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import time
from pathlib import Path

import numpy as np

SCHEMA = "zerovoice.timeline-metadata"
VERSION = 1
SR = 48000
FORMATS = ("srt", "vtt", "csv", "json", "txt", "chapters")
EXT = {"chapters": "chapters.txt"}
STATUS = ("verified", "derived", "unverified", "unavailable")
PROD_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")


class MetadataError(ValueError):
    pass


BAD_CHARS = set('<>:"/\\|?*') | {chr(i) for i in range(32)}
RESERVED = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}


def safe_filename(name: str, default: str = "Untitled") -> str:
    """The user's own name (spaces, Unicode, any character Windows allows) made safe: characters Windows forbids
    become '_', trailing dots / spaces go, reserved device names get a '_' suffix, at most 180 characters."""
    s = "".join("_" if ch in BAD_CHARS else ch for ch in str(name or "")).strip().rstrip(". ")[:180].rstrip(". ")
    if not s:
        s = default
    if s.split(".")[0].upper() in RESERVED:
        s += "_"
    return s


def safe_key(text: str) -> str:
    """Machine-readable production key for automation (letters, digits, _ . -), derived — never imposed."""
    import unicodedata
    t = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode()
    k = re.sub(r"[^A-Za-z0-9_.-]+", "_", t).strip("._-")[:64]
    return k or ("ZV_" + hashlib.sha1(str(text or "").encode("utf-8")).hexdigest()[:8].upper())


def target(base: Path, fmt: str) -> Path:
    base = Path(base)
    return base.with_name(base.name + "." + EXT.get(fmt, fmt))


def audible_tracks(project):
    solo = any(t.solo for t in project.tracks)
    return [t for t in project.tracks if not t.mute and (t.solo or not solo)]


def file_sha256(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def probe(path: Path) -> dict:
    """Frames / rate / channels of an exported file (streaming; lossy formats libsndfile cannot read → None)."""
    import soundfile as sf
    try:
        i = sf.info(str(path))
        return {"frames": int(i.frames), "sample_rate": int(i.samplerate), "channels": int(i.channels)}
    except Exception:
        return {}


def measure_silence(path: Path, threshold_db: float = -50.0, min_s: float = 0.25, block: int = 1 << 16) -> list:
    """Silent stretches of the exported audio (all channels below threshold), streamed block by block."""
    import soundfile as sf
    try:
        f = sf.SoundFile(str(path))
    except Exception:
        return []
    thr, sr, out, start, pos = 10 ** (threshold_db / 20), f.samplerate, [], None, 0
    win = max(1, sr // 100)                                   # 10 ms resolution
    with f:
        while True:
            x = f.read(block, dtype="float32", always_2d=True)
            if not len(x):
                break
            n = len(x) // win * win
            pk = np.abs(x[:n]).max(axis=1).reshape(-1, win).max(axis=1) if n else np.zeros(0)
            if len(x) > n:
                pk = np.append(pk, np.abs(x[n:]).max())
            for i, v in enumerate(pk):
                p = pos + i * win
                if v < thr and start is None:
                    start = p
                elif v >= thr and start is not None:
                    if p - start >= min_s * sr:
                        out.append((start, p))
                    start = None
            pos += len(x)
    if start is not None and pos - start >= min_s * sr:
        out.append((start, pos))
    return out


def source_kind(path) -> str:
    """'recording' for microphone takes (Recordings folder or a .recording.json sidecar), else 'import'."""
    p = Path(path)
    rec = "Recordings" in p.parts or p.with_suffix(".recording.json").exists() or \
        p.with_name(p.name + ".recording.json").exists()
    return "recording" if rec else "import"


def section_dicts(project, stale=None) -> list[dict]:
    """Project sections with their snapshots decoded (for build)."""
    out = []
    for s in project.sections:
        m = json.loads(s.meta) if s.meta else {}
        out.append({"id": s.id, "title": s.title, "chapter": s.chapter, "chapter_title": s.chapter_title,
                    "keys": s.keys, "info": m.get("info") or {}, "key_map": m.get("key_map") or {},
                    "kinds": m.get("kinds") or {}, "origin": m.get("origin") or {},
                    "stale": (stale or {}).get(s.id)})
    return out


def _load_asr(path) -> dict | None:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8")) if path and Path(path).is_file() else None
    except (OSError, ValueError):
        return None


def _clean_word(w: str) -> str:
    return w.strip()


def sentence_id(i: int) -> str:
    return f"S{i + 1:03d}"


def build(project, *, a: int = 0, b: int | None = None, info: dict | None = None, key_map: dict | None = None,
          kinds: dict | None = None, export: dict | None = None, production_id: str = "", project_name: str = "",
          final_asr: dict | None = None, silence: list | None = None, sections: list | None = None) -> dict:
    """Metadata for the timeline range [a, b) (48 kHz samples) as exported.

    info: the generation record (takes.json-like: script, units with text / takes / inspection / selected).
    key_map: {source key: {"unit", "take", "processed", "frames", "asr": path of the Whisper JSON of that file}}.
    kinds: {source key: "recording" | "import"} for non-narration sources.
    export: {"file", "sha256", "sample_rate", "channels", "frames", "format", "source", "lossy"} or None (timeline only).
    final_asr: Whisper JSON of the exported file (optional final-audio transcription)."""
    b = project.length if b is None else b
    info, key_map, kinds = info or {}, key_map or {}, kinds or {}
    out_sr = int((export or {}).get("sample_rate") or SR)

    def to_out(x48: int) -> int:
        return round((x48 - a) * out_sr / SR)
    sections = sections if sections is not None else section_dicts(project)
    units, KM, KIND = {}, {}, {}
    for sid, inf, kmap, kd in [(None, info, key_map, kinds)] + [(x["id"], x["info"], x["key_map"], x["kinds"])
                                                                 for x in sections]:
        for u in inf.get("units") or []:
            units[(sid, u["index"])] = (u, inf)
        for k, e in kmap.items():
            KM[k] = {**e, "_uk": (sid, e["unit"])}
        KIND.update(kd)
    key_map, kinds = KM, KIND
    sec_of = {k: x for x in sections for k in x["keys"]}
    warnings: list[str] = []
    for x in sections:
        if x.get("stale"):
            warnings.append(f"Section {x['id']} ({x['title']}): {x['stale']}")
    segs, excluded = [], {"muted_or_not_soloed_tracks": [t.name for t in project.tracks
                                                         if t.clips and t not in audible_tracks(project)]}
    for t in audible_tracks(project):
        for c in t.clips:
            s, e = max(c.position, a), min(c.end, b)
            if e <= s or c.gain == 0:
                continue
            segs.append((t, c, s, e))
    segs.sort(key=lambda x: (x[2], x[3]))
    if (final_asr or {}).get("timeline"):    # transcript of the timeline mix (seconds from timeline 0, 48 kHz)
        final_words = [(to_out(round(w["start"] * SR)), to_out(round(w["end"] * SR)), _clean_word(w["word"]),
                        w.get("probability")) for w in final_asr.get("words") or []
                       if a <= round(w["start"] * SR) and round(w["end"] * SR) <= b]
    else:                                     # transcript of the exported file itself
        final_words = [(round(w["start"] * out_sr), round(w["end"] * out_sr), _clean_word(w["word"]),
                        w.get("probability")) for w in (final_asr or {}).get("words") or []]
    rows = []
    for n, (t, c, s, e) in enumerate(segs):
        src_in, src_out = c.src_in + (s - c.position), c.src_in + (e - c.position)
        km = key_map.get(c.source) or key_map.get(c.raw_source) or {}
        unit, uinf = units.get(km.get("_uk"), (None, info)) if km else (None, info)
        sec = sec_of.get(c.source) or sec_of.get(c.raw_source)
        kind = "narration" if km else kinds.get(c.raw_source or c.source, "import")
        full = bool(km) and src_in == 0 and src_out >= int(km.get("frames") or 0) - 1
        seg = {"order": n + 1, "id": f"seg{n + 1:04d}", "kind": kind, "track": t.name, "clip_id": c.id,
               "label": c.label, "start": to_out(s), "end": to_out(e),
               "start_s": round(to_out(s) / out_sr, 6), "end_s": round(to_out(e) / out_sr, 6),
               "duration_s": round((to_out(e) - to_out(s)) / out_sr, 6),
               "timeline_start_48k": s, "timeline_end_48k": e, "source_in_48k": src_in, "source_out_48k": src_out,
               "timing_status": "verified" if out_sr == SR and export else "derived",
               "coverage": ("full" if full else "partial") if km else "n/a",
               "processed": bool(km.get("processed")), "cleaned": bool(c.raw_source), "gain": c.gain,
               "sentence_id": None, "take": km.get("take"), "voice": None, "text": "", "text_status": "unavailable",
               "script_text": None, "script_text_audible": False, "inspection": None, "issues": [], "words": [],
               "word_status": "unavailable", "overlaps": [], "section": sec["id"] if sec else None,
               "section_title": sec["title"] if sec else None, "speech_start": None, "speech_end": None}
        if unit is not None:
            ui = unit["index"]
            seg["sentence_id"] = (f"{sec['id']}." if km["_uk"][0] else "") + sentence_id(ui)
            seg["voice"] = unit.get("voice") or uinf.get("voice")
            seg["script_text"] = unit.get("text")
            take = next((x for x in unit.get("takes") or [] if x["id"] == km.get("take")), None) or {}
            ins = take.get("inspection")
            if unit.get("selected") and unit["selected"] != km.get("take"):
                seg["issues"].append(f"timeline plays take {km.get('take')}, the project selects {unit['selected']}")
            if ins:
                seg["inspection"] = {k: ins.get(k) for k in ("errors", "wer", "low_confidence", "detail")}
                approved = unit.get("approved") == km.get("take")
                if ins.get("errors"):
                    seg["issues"].append(f"{ins['errors']} transcription difference(s) (WER {ins.get('wer')})"
                                         + (" — approved by owner" if approved else " — unresolved"))
                if ins.get("low_confidence"):
                    seg["issues"].append(f"{ins['low_confidence']} low-confidence word(s) (listen)")
            # words measured on the file that plays (not on a later processed copy)
            asr = None if km.get("processed") else ({"duration": km.get("asr_s"), "words": km["words"]}
                                                    if "words" in km else _load_asr(km.get("asr")))
            words = []
            if asr and abs(float(asr.get("duration") or 0) - float(km.get("native_s") or asr.get("duration") or 0)) < .05:
                for w in asr.get("words") or []:
                    ws, we = round(w["start"] * SR), round(w["end"] * SR)
                    if ws >= src_in and we <= src_out:
                        words.append({"word": _clean_word(w["word"]), "start": to_out(c.position + ws - c.src_in),
                                      "end": to_out(c.position + we - c.src_in),
                                      "probability": w.get("probability")})
                seg["word_status"] = ("verified" if out_sr == SR else "derived") if words else "unavailable"
            seg["words"] = words
            if full:
                seg["script_text_audible"] = True
                seg["text"] = unit.get("text") or ""
                clean = bool(ins) and not ins.get("errors") or (bool(ins) and unit.get("approved") == km.get("take"))
                seg["text_status"] = "derived" if km.get("from_metadata") else \
                    ("verified" if not (km.get("processed") or c.raw_source) else "derived") if clean else "unverified"
                if not ins and not km.get("from_metadata"):
                    seg["issues"].append("not inspected")
            elif words:
                seg["text"], seg["text_status"] = " ".join(w["word"] for w in words), "derived"
                seg["issues"].append("clip trimmed / split: text from its own measured words, not the script")
            else:
                seg["issues"].append("clip trimmed / split and no measured words: audible text unknown")
        elif kind in ("recording", "import"):
            seg["issues"].append(f"{kind}: no transcription")
        if final_words and seg["word_status"] == "unavailable":   # final-audio words only where none were measured
            fw = [w for w in final_words if w[0] >= seg["start"] and w[1] <= seg["end"]]
            if fw:
                seg["words"] = [{"word": w[2], "start": w[0], "end": w[1], "probability": w[3]} for w in fw]
                seg["word_status"] = "verified"
                if seg["text_status"] in ("unavailable",):
                    seg["text"], seg["text_status"] = " ".join(w[2] for w in fw), "derived"
                    seg["issues"] = [i for i in seg["issues"] if "no transcription" not in i and "unknown" not in i]
        if seg["words"]:                       # measured speech inside the clip (clip edges are exact positions)
            seg["speech_start"], seg["speech_end"] = seg["words"][0]["start"], seg["words"][-1]["end"]
        rows.append(seg)
    # overlaps (any audible clips sounding at the same time)
    for i, x in enumerate(rows):
        for y in rows[i + 1:]:
            if y["start"] >= x["end"]:
                break
            x["overlaps"].append(y["id"]); y["overlaps"].append(x["id"])
    if any(r["overlaps"] for r in rows):
        warnings.append(f"{sum(1 for r in rows if r['overlaps'])} segment(s) overlap other audio (subtitles may "
                        "overlap).")
    # timeline gaps (no audible clip) — exact
    gaps, cur = [], 0
    end_out = to_out(b)
    for r in rows:
        if r["start"] > cur:
            gaps.append({"start": cur, "end": r["start"], "duration_s": round((r["start"] - cur) / out_sr, 6)})
        cur = max(cur, r["end"])
    if end_out > cur:
        gaps.append({"start": cur, "end": end_out, "duration_s": round((end_out - cur) / out_sr, 6)})
    # sentences
    sentences = []
    for (sid, ui), (u, _) in units.items():
        id_ = (f"{sid}." if sid else "") + sentence_id(ui)
        on = [r for r in rows if r["sentence_id"] == id_]
        sentences.append({"id": id_, "section": sid, "index": ui, "text": u.get("text"),
                          "selected_take": u.get("selected"),
                          "approved_take": u.get("approved"), "on_timeline": bool(on),
                          "segments": [r["id"] for r in on], "start": min((r["start"] for r in on), default=None),
                          "end": max((r["end"] for r in on), default=None),
                          "status": "audible" if on else "not in the exported audio"})
    sentences.sort(key=lambda x: (x["start"] is None, x["start"] or 0, x["section"] or "", x["index"]))
    sec_rows = []
    for x in sections:
        on = [r for r in rows if r["section"] == x["id"]]
        sec_rows.append({"id": x["id"], "title": x["title"], "chapter": x["chapter"],
                         "chapter_title": x["chapter_title"] or x["title"],
                         "origin": {k: v for k, v in (x.get("origin") or {}).items() if k != "path"},  # no abs paths
                         "start": min((r["start"] for r in on), default=None),
                         "end": max((r["end"] for r in on), default=None), "segments": [r["id"] for r in on]})
    sec_rows.sort(key=lambda x: (x["start"] is None, x["start"] or 0))
    for x in sec_rows:
        x["start_s"] = None if x["start"] is None else round(x["start"] / out_sr, 6)
        x["end_s"] = None if x["end"] is None else round(x["end"] / out_sr, 6)
    chs, cw = chapters(sec_rows, to_out(b), out_sr)
    warnings += cw
    missing = [s["id"] for s in sentences if not s["on_timeline"]]
    if missing:
        warnings.append(f"Sentence(s) not in the exported audio: {', '.join(missing)}.")
    n_unver = sum(1 for r in rows if r["text_status"] == "unverified")
    if n_unver:
        warnings.append(f"{n_unver} narration segment(s) not inspected or with unresolved issues.")
    n_rec = sum(1 for r in rows if r["kind"] != "narration" and r["text_status"] == "unavailable")
    if n_rec:
        warnings.append(f"{n_rec} recorded / imported segment(s) have no transcription (Transcribe final audio).")
    n_part = sum(1 for r in rows if r["coverage"] == "partial" and r["text_status"] == "unavailable")
    if n_part:
        warnings.append(f"{n_part} trimmed / split narration segment(s) have unknown audible text.")
    if not export:
        warnings.append("No exported audio: timings are timeline positions (48 kHz) without an audio fingerprint.")
    if (export or {}).get("lossy"):
        warnings.append("Lossy format: encoders may add a few ms of delay; use WAV/FLAC for sample-exact work.")
    expected = to_out(b)
    if export and export.get("frames") is not None and abs(int(export["frames"]) - expected) > max(2, out_sr // 1000):
        warnings.append(f"Exported audio has {export['frames']} frames, the timeline gives {expected}: the metadata "
                        "may not match this audio.")
    return {"schema": SCHEMA, "version": VERSION, "generated": time.strftime("%Y-%m-%dT%H:%M:%S"), "app": "Zero Voice",
            "production_id": production_id or None, "project": project_name or None,
            "production_key": PROD_ID.match(production_id or "") and production_id or
            safe_key(production_id or project_name or "zerovoice"),
            "audio": ({k: export.get(k) for k in ("file", "sha256", "sample_rate", "channels", "frames", "format",
                                                  "source")} | {"duration_s": round(expected / out_sr, 6)}
                      if export else None),
            "timeline": {"sample_rate": SR, "range_48k": [a, b], "frames_48k": b - a, "positions_unit": "samples",
                         "positions_rate": out_sr},
            "script": {"text": info.get("script"), "sentence_unit": info.get("unit", "sentence")},
            "voice": {"profile": info.get("voice"), "preset": info.get("preset")},
            "segments": rows, "sentences": sentences, "sections": sec_rows, "chapters": chs, "gaps": gaps,
            "silences": [{"start": s, "end": e, "duration_s": round((e - s) / out_sr, 6)} for s, e in silence or []],
            "final_transcription": bool(final_asr), "excluded": excluded, "warnings": warnings,
            "status_legend": {"verified": "measured on the audio that plays", "derived": "computed from verified data",
                              "unverified": "not confirmed", "unavailable": "no reliable data"}}


END = re.compile(r"[.!?…][\"'”’)\]]*$")


# ---------------- YouTube chapters ----------------
def yt_time(seconds: int, long: bool) -> str:
    h, r = divmod(int(seconds), 3600); m, s = divmod(r, 60)
    return f"{h}:{m:02d}:{s:02d}" if long else f"{m}:{s:02d}"


def chapters(sec_rows: list, total: int, sr: int) -> tuple[list, list]:
    """Chapters = sections marked as chapters (never every sentence), from their exact start in the final audio.
    Checked against YouTube's rules: first at 0:00, at least 3, ascending, each at least 10 s, non-empty titles."""
    ch = [x for x in sec_rows if x["chapter"] and x["start"] is not None]
    if not ch:
        return [], []
    warn = []
    long = total / sr >= 3600
    out = []
    for i, x in enumerate(ch):
        start = 0 if i == 0 else x["start"]
        if i == 0 and x["start"] > 0:
            warn.append(f"YouTube chapters must start at 0:00: '{x['chapter_title']}' (at "
                        f"{x['start'] / sr:.2f} s) is listed at 0:00.")
        title = " ".join(str(x["chapter_title"] or "").split())
        if not title:
            warn.append(f"Chapter of section {x['id']} has no title.")
        out.append({"start": start, "start_s": round(start / sr, 6), "timestamp": yt_time(start // sr, long),
                    "title": title, "section": x["id"]})
    for i, c in enumerate(out):
        end = out[i + 1]["start"] if i + 1 < len(out) else total
        c["duration_s"] = round((end - c["start"]) / sr, 6)
        if end - c["start"] < 10 * sr:
            warn.append(f"Chapter '{c['title']}' is {c['duration_s']:.1f} s; YouTube needs at least 10 s per chapter.")
        if i and c["timestamp"] == out[i - 1]["timestamp"]:
            warn.append(f"Chapters '{out[i - 1]['title']}' and '{c['title']}' have the same timestamp.")
    if len(out) < 3:
        warn.append(f"{len(out)} chapter(s): YouTube shows chapters only with at least 3.")
    return out, warn


def to_chapters(meta) -> str:
    return "".join(f"{c['timestamp']} {c['title']}\n" for c in meta.get("chapters") or [])


# ---------------- subtitles ----------------
def _wrap(text: str, max_chars: int, max_lines: int) -> list[str] | None:
    words, lines, cur = text.split(), [], ""
    for w in words:
        if cur and len(cur) + 1 + len(w) > max_chars:
            lines.append(cur); cur = w
        else:
            cur = f"{cur} {w}".strip()
    if cur:
        lines.append(cur)
    return lines if len(lines) <= max_lines else None


def _chunks(words: list[str], max_chars: int, max_lines: int) -> list[list[str]]:
    out, cur = [], []
    for w in words:
        if cur and _wrap(" ".join(cur + [w]), max_chars, max_lines) is None:
            out.append(cur); cur = []
        cur.append(w)
    if cur:
        out.append(cur)
    return out


def cues(meta: dict, max_chars: int = 42, max_lines: int = 2, max_dur: float = 6.0) -> list[dict]:
    """Readable cues. With measured words: split at word boundaries using their real times (status verified/derived).
    Without: one cue per segment span; a long text is split by characters across the span (timing 'estimated')."""
    sr = meta["timeline"]["positions_rate"]
    out = []
    for r in meta["segments"]:
        if not r["text"] or r["text_status"] == "unavailable":
            continue
        if r["words"]:
            group = []
            for w in r["words"]:
                trial = group + [w]
                txt = " ".join(x["word"] for x in trial)
                if group and (_wrap(txt, max_chars, max_lines) is None or (w["end"] - group[0]["start"]) / sr > max_dur):
                    out.append({"start": group[0]["start"], "end": group[-1]["end"], "text": " ".join(
                        x["word"] for x in group), "timing": r["word_status"], "segment": r["id"]})
                    group = []
                group.append(w)
                if END.search(w["word"]):              # readable: a sentence ends a subtitle
                    out.append({"start": group[0]["start"], "end": group[-1]["end"], "text": " ".join(
                        x["word"] for x in group), "timing": r["word_status"], "segment": r["id"]})
                    group = []
            if group:
                out.append({"start": group[0]["start"], "end": group[-1]["end"],
                            "text": " ".join(x["word"] for x in group), "timing": r["word_status"], "segment": r["id"]})
            continue
        ws = r["text"].split()
        span = r["end"] - r["start"]
        if _wrap(r["text"], max_chars, max_lines) is not None and span / sr <= max_dur:
            out.append({"start": r["start"], "end": r["end"], "text": r["text"], "timing": "derived", "segment": r["id"]})
            continue
        total = len(" ".join(ws)) or 1
        for n in range(max(2, len(_chunks(ws, max_chars, max_lines))), len(ws) + 1):
            parts = _balanced(ws, n)                          # n groups of similar length
            durs = [span * len(" ".join(p)) / total for p in parts]
            if all(_wrap(" ".join(p), max_chars, max_lines) is not None for p in parts) and \
                    max(durs) <= max_dur * sr:
                break
        pos = r["start"]
        for i, p in enumerate(parts):                         # times proportional to characters: an estimate
            end = r["end"] if i == len(parts) - 1 else pos + round(span * len(" ".join(p)) / total)
            out.append({"start": pos, "end": end, "text": " ".join(p), "timing": "estimated", "segment": r["id"]})
            pos = end
    for c in out:
        c["lines"] = _wrap(c["text"], max_chars, max_lines) or [c["text"]]
    return out


def _balanced(words: list[str], n: int) -> list[list[str]]:
    total = len(" ".join(words)); out, cur, acc = [], [], 0
    for i, w in enumerate(words):
        cur.append(w); acc += len(w) + 1
        left = len(words) - i - 1
        if len(out) < n - 1 and (acc >= total * (len(out) + 1) / n or left == n - 1 - len(out)) and left:
            out.append(cur); cur = []
    return out + ([cur] if cur else [])


def _ts(samples: int, sr: int, sep: str) -> str:
    ms = round(samples * 1000 / sr)
    h, ms = divmod(ms, 3600000); m, ms = divmod(ms, 60000); s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


def srt(meta, cl) -> str:
    sr = meta["timeline"]["positions_rate"]
    return "".join(f"{i}\n{_ts(c['start'], sr, ',')} --> {_ts(c['end'], sr, ',')}\n" + "\n".join(c["lines"]) + "\n\n"
                   for i, c in enumerate(cl, 1))


def vtt(meta, cl) -> str:
    sr = meta["timeline"]["positions_rate"]
    head = "WEBVTT\n\nNOTE Zero Voice " + (meta.get("production_id") or "") + " — timing statuses in the JSON metadata\n\n"
    return head + "".join(f"{c['segment']}-{i}\n{_ts(c['start'], sr, '.')} --> {_ts(c['end'], sr, '.')}\n"
                          + "\n".join(c["lines"]) + "\n\n" for i, c in enumerate(cl, 1))


CSV_COLS = ("order", "id", "kind", "section", "sentence_id", "take", "voice", "track", "start", "end", "start_s",
            "end_s", "duration_s", "speech_start", "speech_end", "timing_status", "coverage", "processed", "cleaned", "text_status", "word_status", "text",
            "issues", "overlaps")


def sentence_rows(meta) -> list[dict]:
    """Sentence-level rows: a script sentence per narration segment; transcribed audio (imported / recorded / trimmed)
    split into sentences at end punctuation of its measured words (times from those words)."""
    out = []
    for r in meta["segments"]:
        if not r["words"] or r["script_text_audible"]:
            out.append(r); continue
        cur, n = [], 0
        for i, w in enumerate(r["words"]):
            cur.append(w)
            if END.search(w["word"]) or i == len(r["words"]) - 1:
                n += 1
                out.append({**r, "id": f"{r['id']}.{n:02d}", "sentence_id": r["sentence_id"] or
                            f"{r['section'] or r['id']}.T{n:03d}", "start": cur[0]["start"], "end": cur[-1]["end"],
                            "start_s": round(cur[0]["start"] / meta["timeline"]["positions_rate"], 6),
                            "end_s": round(cur[-1]["end"] / meta["timeline"]["positions_rate"], 6),
                            "duration_s": round((cur[-1]["end"] - cur[0]["start"]) / meta["timeline"]["positions_rate"],
                                                6), "speech_start": cur[0]["start"], "speech_end": cur[-1]["end"],
                            "timing_status": r["word_status"], "text": " ".join(x["word"] for x in cur),
                            "text_status": "derived"})
                cur = []
    return out


def to_csv(meta) -> str:
    f = io.StringIO()
    w = csv.writer(f, lineterminator="\n")
    w.writerow(CSV_COLS)
    for r in sentence_rows(meta):
        w.writerow([("; ".join(r[k]) if isinstance(r[k], list) else r[k]) for k in CSV_COLS])
    return f.getvalue()


EMPTY = ("No subtitle text: the audio has no transcript or verified script text (imported or recorded audio, or "
         "trimmed clips). Use Generate Subtitles and transcribe the final audio.")


def needs_transcription(meta) -> list[str]:
    """Segments whose spoken text is unknown (ids)."""
    return [r["id"] for r in meta["segments"] if r["text_status"] == "unavailable"]


def to_txt(meta) -> str:
    lines = [r["text"] for r in meta["segments"] if r["text"] and r["text_status"] != "unavailable"]
    return "\n".join(lines) + ("\n" if lines else "")


def write_all(meta: dict, base: Path, formats=FORMATS, max_chars: int = 42, max_lines: int = 2,
              max_dur: float = 6.0) -> list[Path]:
    """Write `<base>.<ext>` for each format (each file atomically). Returns the files."""
    base = Path(base)
    cl = cues(meta, max_chars, max_lines, max_dur)
    if not cl and ({"srt", "vtt", "txt"} & set(formats)):
        raise MetadataError(EMPTY)                           # never write an empty subtitle / transcript file
    base.parent.mkdir(parents=True, exist_ok=True)
    meta = {**meta, "subtitles": {"max_chars": max_chars, "max_lines": max_lines, "max_duration_s": max_dur,
                                  "cues": len(cl), "estimated_cues": sum(1 for c in cl if c["timing"] == "estimated")}}
    data = {"srt": lambda: srt(meta, cl), "vtt": lambda: vtt(meta, cl), "csv": lambda: to_csv(meta),
            "json": lambda: json.dumps(meta, indent=1, ensure_ascii=False), "txt": lambda: to_txt(meta),
            "chapters": lambda: to_chapters(meta)}
    out = []
    for k in formats:
        if k not in data:
            raise MetadataError(f"Unknown format {k!r}.")
        p = target(base, k)
        tmp = p.with_name(p.name + ".tmp")
        tmp.write_text(data[k](), encoding="utf-8-sig" if k == "csv" else "utf-8", newline="")
        tmp.replace(p)
        out.append(p)
    return out
