"""Sentence-level inspection report: script vs ASR transcript (with word timestamps)."""
from __future__ import annotations

import json
from pathlib import Path

from ..text import split_sentences
from .align import ERROR_KINDS, NOTE_KINDS, align
from .textnorm import canonical, merge_asr_words, normalize

# 2 (Phase 6I-A): number/money phrasing equivalence, Whisper number pieces merged, compounds/homophones, notes.
INSPECTOR_VERSION = 2

SCOPE_NOTE = ("Measures transcription agreement only: whether the ASR model heard the scripted words. "
              "It does NOT measure pronunciation quality, accent, prosody/emotion or speaker similarity. "
              "ASR can mishear correct speech (false flags) or 'correct' slightly wrong speech (missed issues); "
              "low-confidence words are listed as hints for listening, not as errors.")


def inspect(script: str, transcript: dict, max_sentence_wer: float = 0.0, low_conf: float = 0.5) -> dict:
    sentences = split_sentences(script)
    ref, ref_sent = [], []
    for si, s in enumerate(sentences):
        for tok, _ in canonical(normalize(s)):
            ref.append(tok); ref_sent.append(si)
    words = merge_asr_words(transcript.get("words", []))
    items = []                                   # (token, word index, soft)
    for wi, w in enumerate(words):
        cur = "$" in w["word"]
        for tok, _ in normalize(w["word"]):
            items.append((tok, wi, cur and tok in ("dollars", "dollar", "cents", "cent")))
    items = canonical(items)
    hyp = [x[0] for x in items]
    hyp_meta = [words[x[1]] for x in items]
    hyp_word = [x[1] for x in items]
    al = align(ref, hyp, soft=[x[2] for x in items])

    # attach every op to a sentence (insertions go to the preceding script word's sentence)
    per = [{"index": i, "text": s, "ops": []} for i, s in enumerate(sentences)]
    last = 0
    pending = []
    for o in al.ops:
        if o.ref_idx is not None:
            last = ref_sent[o.ref_idx]
            for p in pending:  # leading insertions before the first script word
                per[last]["ops"].append(p)
            pending = []
            per[last]["ops"].append(o)
        elif any(x["ops"] for x in per):
            per[last]["ops"].append(o)
        else:
            pending.append(o)
    for p in pending:
        per[0]["ops"].append(p) if per else None

    def t(o, key):
        return hyp_meta[o.hyp_idx][key] if o.hyp_idx is not None else None

    def prob(o):
        return round(hyp_meta[o.hyp_idx].get("probability", 1.0), 3) if o.hyp_idx is not None else None

    out_sent = []
    prev_end = 0.0
    for si, s in enumerate(per):
        times = [(t(o, "start"), t(o, "end")) for o in s["ops"] if o.hyp_idx is not None]
        nxt = next((t(o, "start") for x in per[si + 1:] for o in x["ops"] if o.hyp_idx is not None), None)
        start = min(a for a, _ in times) if times else prev_end
        end = max(b for _, b in times) if times else (nxt if nxt is not None else prev_end)
        prev_end = end
        c = {k: 0 for k in ("equal", *ERROR_KINDS, *NOTE_KINDS)}
        errors, notes, uncertain, seen_low = [], [], [], set()
        for o in s["ops"]:
            c[o.kind] += 1
            if o.kind in ERROR_KINDS:
                e = {"kind": o.kind, "expected": o.ref, "heard": o.hyp, "start": t(o, "start"), "end": t(o, "end"),
                     "probability": prob(o)}
                # an extra/repeated word the recogniser itself was unsure about: possibly misheard (still an error)
                if o.kind in ("unexpected", "repeated") and (prob(o) or 1.0) < low_conf:
                    e["asr_suspect"] = True
                errors.append(e)
            elif o.kind in NOTE_KINDS:
                notes.append({"kind": o.kind, "expected": o.ref, "heard": o.hyp, "start": t(o, "start")})
            if o.hyp_idx is not None and hyp_word[o.hyp_idx] not in seen_low \
                    and hyp_meta[o.hyp_idx].get("probability", 1.0) < low_conf:
                seen_low.add(hyp_word[o.hyp_idx])
                uncertain.append({"word": hyp_meta[o.hyp_idx]["word"].strip(), "probability": prob(o),
                                  "start": t(o, "start")})
        n = sum(o.ref_n for o in s["ops"] if o.ref is not None)
        e = sum(c[k] for k in ERROR_KINDS)
        wer = round(e / n, 4) if n else (0.0 if e == 0 else 1.0)
        heard, last_w = [], None               # every heard word once, in order (one word may give several tokens)
        for o in s["ops"]:
            if o.hyp_idx is not None:
                for k in range(o.hyp_idx, o.hyp_idx + o.hyp_n):
                    if hyp_word[k] != last_w:
                        heard.append(words[hyp_word[k]]["word"].strip()); last_w = hyp_word[k]
        out_sent.append({"index": si, "text": s["text"], "heard": " ".join(heard), "start": round(start, 2),
                         "end": round(end, 2), "counts": c, "wer": wer,
                         "status": "ok" if wer <= max_sentence_wer else "review",
                         "errors": errors, "notes": notes, "low_confidence": uncertain})
    total = al.counts()
    return {"version": INSPECTOR_VERSION, "scope": SCOPE_NOTE, "script_sentences": len(sentences), "overall": total,
            "sentences_flagged": [s["index"] for s in out_sent if s["status"] == "review"],
            "asr": {k: transcript.get(k) for k in ("model", "compute_type", "beam_size", "language", "duration")},
            "sentences": out_sent, "alignment": al.to_dicts()}


ERROR_LABEL = {"substitution": "substituted", "missing": "missing", "unexpected": "extra", "repeated": "repeated"}
NOTE_LABEL = {"homophone": "sounds identical (recogniser spelling, not an error)",
              "formatting": "number formatting (recogniser wrote a symbol, not an error)"}


def to_markdown(rep: dict, title: str = "Voice Quality Inspection") -> str:
    o = rep["overall"]
    lines = [f"# {title}", "", f"> {rep['scope']}", "",
             f"**WER {o['wer'] * 100:.1f}%** ({o['errors']} errors / {o['ref_words']} script words): "
             f"substituted {o['substitution']}, missing {o['missing']}, extra {o['unexpected']}, "
             f"repeated {o['repeated']}",
             f"ASR: {rep['asr'].get('model')} ({rep['asr'].get('compute_type')}, beam {rep['asr'].get('beam_size')})"
             f" · inspector v{rep.get('version', 1)}", "",
             "| # | Time | Status | WER | Script | Heard |", "|---|---|---|---|---|---|"]
    for s in rep["sentences"]:
        lines.append(f"| {s['index'] + 1} | {s['start']:.2f}–{s['end']:.2f} s | {s['status']} | {s['wer'] * 100:.0f}% | "
                     f"{s['text']} | {s['heard']} |")
    for s in rep["sentences"]:
        if s["errors"] or s["low_confidence"] or s.get("notes"):
            lines += ["", f"**Sentence {s['index'] + 1}**", f"- expected: {s['text']}", f"- heard: {s['heard']}"]
            for e in s["errors"]:
                at = f" @ {e['start']:.2f} s" if e["start"] is not None else ""
                exp = f"`{e['expected']}`" if e["expected"] else "(nothing)"
                hrd = f"`{e['heard']}`" if e["heard"] else "(nothing)"
                sus = " — recogniser unsure (possible mishearing; listen)" if e.get("asr_suspect") else ""
                lines.append(f"- {ERROR_LABEL.get(e['kind'], e['kind'])}: expected {exp} heard {hrd}{at}{sus}")
            for nt in s.get("notes", []):
                lines.append(f"- note, {NOTE_LABEL[nt['kind']]}: `{nt['expected'] or ''}` ~ `{nt['heard'] or ''}`")
            for u in s["low_confidence"]:
                lines.append(f"- low ASR confidence (listen): `{u['word']}` p={u['probability']} @ {u['start']:.2f} s")
    return "\n".join(lines) + "\n"


def write(rep: dict, out_base: Path, title: str = "Voice Quality Inspection") -> tuple[Path, Path]:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    j, m = out_base.with_suffix(".inspect.json"), out_base.with_suffix(".inspect.md")
    j.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    m.write_text(to_markdown(rep, title), encoding="utf-8")
    return j, m
