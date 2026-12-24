"""Speech-to-Text Studio (Phase 6Q): transcripts built from the existing Faster Whisper output.

A transcript keeps measured timing (from Whisper) apart from the text the user edits: every sentence stores the
measured text; `edited` = the text differs. Timestamps are seconds from the start of the transcribed audio.
Exports reuse the 6J-A subtitle writers (cues, SRT, VTT) and file-name rules. No new engine, no new model.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
import time
from pathlib import Path

from . import metadata as M

SCHEMA, VERSION, SR = "zerovoice.transcript", 1, M.SR
# languages of the installed faster-whisper large-v3 (faster_whisper.tokenizer._LANGUAGE_CODES, verified 2026-12-15)
LANGS = tuple("af am ar as az ba be bg bn bo br bs ca cs cy da de el en es et eu fa fi fo fr gl gu ha haw he hi hr ht "
              "hu hy id is it ja jw ka kk km kn ko la lb ln lo lt lv mg mi mk ml mn mr ms mt my ne nl nn no oc pa pl "
              "ps pt ro ru sa sd si sk sl sn so sq sr su sv sw ta te tg th tk tl tr tt uk ur uz vi yi yo zh yue"
              .split())
FORMATS = ("txt", "srt", "vtt", "csv", "json")
END = re.compile(r"[.!?…。！？؟۔][\"'”’)\]»]*$")           # sentence end, incl. Urdu / Arabic / CJK
PAUSE = 1.5                                                # a pause this long also ends a sentence (s)
LONG_WORDS, SHORT_PAUSE, MAX_SPAN = 12, 0.35, 15.0           # unpunctuated speech: split at natural pauses
EMPTY = "The transcript is empty: nothing was recognised, or all text was deleted. Nothing was exported."
DEFAULTS = {"language": "auto", "task": "transcribe", "words": True, "vad": False, "beam": 5, "device": "auto"}


class TranscriptError(ValueError):
    pass


def settings_of(**kw) -> dict:
    s = {**DEFAULTS, **{k: v for k, v in kw.items() if k in DEFAULTS}}
    s["beam"] = int(s["beam"]); s["words"] = bool(s["words"]); s["vad"] = bool(s["vad"])
    return s


def cache_key(fingerprint: str, settings: dict) -> str:
    """Audio fingerprint + every setting that changes the result (device excluded: same model, same output)."""
    s = {k: v for k, v in settings_of(**settings).items() if k != "device"}
    return hashlib.sha256((fingerprint + json.dumps(s, sort_keys=True)).encode("utf-8")).hexdigest()[:32]


def cache_load(folder: Path, key: str) -> dict | None:
    p = Path(folder) / f"{key}.json"
    try:
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None
    except (OSError, ValueError):
        return None


def cache_save(folder: Path, key: str, tr: dict):
    _atomic(Path(folder) / f"{key}.json", json.dumps(tr, ensure_ascii=False))


def _atomic(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    tmp.write_text(text, encoding="utf-8", newline="")
    os.replace(tmp, path)


def sentences(asr: dict) -> list[dict]:
    """Sentences with measured start / end. With word timestamps: split at end punctuation (any script) or a long
    pause; text keeps Whisper's own spacing (so languages without spaces stay correct). Without: Whisper segments."""
    words = [w for w in asr.get("words") or [] if str(w.get("word", "")).strip()]
    out = []
    if words:
        group = []
        for w in words:
            gap = w["start"] - group[-1]["end"] if group else 0.0
            if group and (gap >= PAUSE or (gap >= SHORT_PAUSE and len(group) >= LONG_WORDS)
                          or w["end"] - group[0]["start"] > MAX_SPAN):
                out.append(group); group = []
            group.append(w)
            if END.search(w["word"].strip()):
                out.append(group); group = []
        if group:
            out.append(group)
        res = []
        for g in out:
            text = "".join(w["word"] for w in g).strip()
            res.append({"start": round(g[0]["start"], 3), "end": round(g[-1]["end"], 3), "text": text, "measured": text,
                        "timing": "word", "words": [{"word": w["word"].strip(), "start": round(w["start"], 3),
                                                     "end": round(w["end"], 3),
                                                     "probability": w.get("probability")} for w in g]})
        return res
    return [{"start": round(s["start"], 3), "end": round(s["end"], 3), "text": s["text"].strip(),
             "measured": s["text"].strip(), "timing": "segment", "words": []}
            for s in asr.get("segments") or [] if s.get("text", "").strip()]


def from_asr(asr: dict, source: dict, settings: dict, name: str = "") -> dict:
    return {"schema": SCHEMA, "version": VERSION, "id": hashlib.sha1(f"{time.time_ns()}".encode()).hexdigest()[:12],
            "name": name or Path(source.get("path") or "Transcript").stem, "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "source": source, "settings": settings_of(**settings), "language": asr.get("language"),
            "language_probability": asr.get("language_probability"), "task": asr.get("task", settings.get("task")),
            "model": asr.get("model"), "device": asr.get("device"), "duration": asr.get("duration"),
            "sentences": sentences(asr)}


def edited(s: dict) -> bool:
    return s["text"].strip() != s["measured"].strip()


def text_of(tr: dict) -> str:
    return "\n".join(s["text"].strip() for s in tr["sentences"] if s["text"].strip())


def word_count(text: str) -> int:
    n = len(text.split())
    cjk = len(re.findall(r"[぀-ヿ㐀-鿿가-힯]", text))   # no spaces: count characters
    return max(n, cjk)


def stats(tr: dict) -> dict:
    t = text_of(tr)
    return {"words": word_count(t), "sentences": sum(bool(s["text"].strip()) for s in tr["sentences"]),
            "edited": sum(edited(s) for s in tr["sentences"]), "duration": tr.get("duration") or
            (tr["sentences"][-1]["end"] if tr["sentences"] else 0.0)}


def is_stale(tr: dict, fingerprint: str | None) -> bool:
    """True when the audio the transcript was measured on has changed (or is gone): timestamps may be wrong."""
    return fingerprint is None or fingerprint != tr["source"].get("fingerprint")


def timeline_fingerprint(project, a: int, b: int) -> str:
    """Cheap fingerprint of what a timeline range plays (clips, gains, sources) — no rendering needed."""
    d = project.to_dict()
    return "tl:" + hashlib.sha256(json.dumps([d.get("tracks"), d.get("sources"), a, b], sort_keys=True,
                                             default=str).encode("utf-8")).hexdigest()


def at(tr: dict, t: float) -> int:
    """Index of the sentence playing at t seconds (-1 = none)."""
    for i, s in enumerate(tr["sentences"]):
        if s["start"] <= t < max(s["end"], s["start"] + 0.05):
            return i
    return -1


# ---------------- exports (6J-A writers and naming)

def _meta(tr: dict) -> dict:
    """The transcript as 6J-A metadata segments so the same cue rules apply. Edited text has no word timing any
    more: its cues are placed within the measured sentence span (timing 'estimated')."""
    segs = []
    for i, s in enumerate(tr["sentences"], 1):
        if not s["text"].strip():
            continue
        words = [] if edited(s) or not s["words"] else [
            {"word": w["word"], "start": round(w["start"] * SR), "end": round(w["end"] * SR)} for w in s["words"]]
        segs.append({"id": f"T{i:04d}", "text": s["text"].strip(), "text_status": "edited" if edited(s) else "verified",
                     "word_status": "verified", "words": words, "start": round(s["start"] * SR),
                     "end": round(max(s["end"], s["start"] + 0.2) * SR)})
    return {"timeline": {"positions_rate": SR}, "segments": segs}


def cues(tr: dict, max_chars: int = 42, max_lines: int = 2, max_dur: float = 6.0) -> list[dict]:
    return M.cues(_meta(tr), max_chars, max_lines, max_dur)


def to_txt(tr: dict, timestamps: bool = False) -> str:
    rows = [s for s in tr["sentences"] if s["text"].strip()]
    if timestamps:
        return "".join(f"[{M._ts(round(s['start'] * SR), SR, '.')} --> {M._ts(round(s['end'] * SR), SR, '.')}] "
                       f"{s['text'].strip()}\n" for s in rows)
    return "".join(s["text"].strip() + "\n" for s in rows)


CSV_COLS = ("index", "start", "end", "start_s", "end_s", "duration_s", "timing", "edited", "text", "measured_text")


def to_csv(tr: dict) -> str:
    f = io.StringIO()
    w = csv.DictWriter(f, CSV_COLS, lineterminator="\n")
    w.writeheader()
    for i, s in enumerate((s for s in tr["sentences"] if s["text"].strip()), 1):
        w.writerow({"index": i, "start": M._ts(round(s["start"] * SR), SR, "."),
                    "end": M._ts(round(s["end"] * SR), SR, "."), "start_s": s["start"], "end_s": s["end"],
                    "duration_s": round(s["end"] - s["start"], 3), "timing": "measured " + s["timing"],
                    "edited": edited(s), "text": s["text"].strip(), "measured_text": s["measured"]})
    return f.getvalue()


def to_json(tr: dict, production_id: str = "", file_name: str = "") -> str:
    d = {**tr, "production_id": production_id or None,
         "production_key": M.PROD_ID.match(production_id or "") and production_id or
         M.safe_key(production_id or file_name or tr.get("name") or "transcript"),
         "file_name": file_name or None, "app": "Zero Voice", "exported": time.strftime("%Y-%m-%dT%H:%M:%S"),
         "timing_note": "start/end are measured by Faster Whisper (seconds from the start of the transcribed audio); "
                        "'edited' sentences keep their measured times, their text was changed by the user.",
         "sentences": [{**s, "edited": edited(s)} for s in tr["sentences"]]}
    d["source"] = {k: v for k, v in tr["source"].items() if k != "path"} | {"file": Path(tr["source"].get("path") or "").name or None}
    return json.dumps(d, ensure_ascii=False, indent=2)


def targets(base: Path, formats) -> list[Path]:
    return [M.target(base, k) for k in formats]


def export(tr: dict, base: Path, formats=FORMATS, txt_timestamps: bool = False, production_id: str = "",
           max_chars: int = 42, max_lines: int = 2, max_dur: float = 6.0) -> list[Path]:
    """Write the chosen formats as <base>.<ext> (atomic). Never writes an empty transcript or subtitle file."""
    base = Path(base)
    if not text_of(tr).strip():
        raise TranscriptError(EMPTY)
    cl = cues(tr, max_chars, max_lines, max_dur)
    meta = {"timeline": {"positions_rate": SR}, "production_id": production_id or None}
    body = {"txt": lambda: to_txt(tr, txt_timestamps), "srt": lambda: M.srt(meta, cl), "vtt": lambda: M.vtt(meta, cl),
            "csv": lambda: to_csv(tr), "json": lambda: to_json(tr, production_id, base.name)}
    out = []
    for k in formats:
        p = M.target(base, k)
        _atomic(p, body[k]())
        out.append(p)
    return out
