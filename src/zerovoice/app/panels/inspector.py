"""Quality Inspector panel: WER and per-sentence errors of the takes in use; clicking an error seeks the playhead to it.

Transcription only (Whisper) — it says nothing about pronunciation, accent or speaker similarity.
Error times come from each take's inspection report (seconds inside the take) and are mapped onto the timeline through
the sentence's clip (id "unit<i>"): position + time - trimmed start. A selection inspection maps from the selection
start instead.

Phase 6I-A: issue types are told apart (missing, extra, repeated, substituted, possibly misheard, low confidence,
notes that are not errors); the selected row shows the expected script next to the detected speech, with Play sentence
and Mark reviewed. A reviewed sentence keeps its errors in the count (never reported as zero), it is only no longer
flagged for regeneration — and only for the exact take that was reviewed.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QPushButton, QTableWidget,
                               QTableWidgetItem, QVBoxLayout, QWidget)

from ...project.model import SR

KIND = {"substitution": "substituted", "missing": "missing", "unexpected": "extra word", "repeated": "repeated",
        "suspect": "possibly misheard", "low": "low confidence", "homophone": "note: sounds identical",
        "formatting": "note: number format", "script": "script check"}
ERROR_KINDS = ("substitution", "missing", "unexpected", "repeated", "suspect")
INFO_KINDS = ("low", "homophone", "formatting", "script")   # listed for attention, never counted as errors


def regen_text(r: dict | None) -> str:
    """Last Regenerate Flagged outcome of a sentence, in words."""
    if not r:
        return ""
    b, a = r.get("before") or {}, r.get("after") or {}
    if r["result"] == "corrected":
        return f"Regenerated: corrected — {r['new_takes']} new take(s), now using {a.get('take')} (0 flagged errors)."
    if r["result"] == "held":
        return ("Regenerated: a better take was made but NOT applied — this sentence is split or trimmed on the "
                "timeline (see below).")
    if r["result"] == "improved":
        return (f"Regenerated: improved but not resolved — {b.get('errors')} → {a.get('errors')} error(s), "
                f"now using {a.get('take')}.")
    if not r["new_takes"]:
        return (f"Regenerated: attempt limit ({r.get('attempt_limit')}) already reached — no new take; still "
                f"{a.get('errors')} error(s). Raise the limit, edit the script, or listen and mark reviewed.")
    same = " The same error came back in every new take" if r.get("same_error_every_take") else ""
    return (f"Regenerated: not corrected — {r['new_takes']} new take(s), none better; kept {a.get('take')} "
            f"({a.get('errors')} error(s)).{same + ' — usually the script text or the recogniser, not the voice.' if same else ''}")


def _read(path: str, cache: dict) -> dict | None:
    """Report JSON, cached per file version (a re-scored report is re-read, never shown stale)."""
    try:
        key = (path, Path(path).stat().st_mtime_ns)
    except OSError:
        return None
    if key not in cache:
        try:
            cache[key] = json.loads(Path(path).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cache[key] = None
    return cache[key]


def _err_text(e: dict) -> str:
    exp, heard = e.get("expected"), e.get("heard")
    if e["kind"] == "substitution":
        return f'"{exp}" → heard "{heard}"'
    if e["kind"] == "missing":
        return f'"{exp}" not heard'
    if e["kind"] == "repeated":
        return f'"{heard}" said twice'
    if e["kind"] in ("homophone", "formatting"):
        return f'"{exp}" ~ "{heard}" (not an error)'
    return f'extra "{heard}"'


def _rows(s: dict, base: dict) -> list[dict]:
    """Issue rows of one report sentence: errors first, then listening hints and notes."""
    rows = []
    for e in s["errors"]:
        kind = "suspect" if e.get("asr_suspect") else e["kind"]
        txt = _err_text(e) + (f" (recogniser {e['probability']:.0%} sure)"
                              if kind == "suspect" and e.get("probability") is not None else "")
        rows.append({**base, "sec": e["start"] if e.get("start") is not None else s["start"], "kind": kind, "text": txt})
    for u in s.get("low_confidence", []):            # tolerant of older / minimal reports
        p = u.get("probability")
        rows.append({**base, "sec": u["start"] if u.get("start") is not None else s["start"], "kind": "low",
                     "text": f'"{u.get("word", "?")}"' + (f" ({p:.0%})" if p is not None else "") + " — listen"})
    for nt in s.get("notes", []):
        rows.append({**base, "sec": nt["start"] if nt.get("start") is not None else s["start"], "kind": nt["kind"],
                     "text": _err_text(nt)})
    return rows


def collect_issues(info: dict | None, project, media: dict, cache: dict | None = None) -> dict:
    """Errors of every unit's take in use, with timeline positions (samples, or None when not on the timeline)."""
    cache = {} if cache is None else cache
    issues, errors, words, low, inspected, total, reviewed_err = [], 0, 0, 0, 0, 0, 0
    mismatch, notes = [], {}
    clips = {c.id: c for c in project.tracks[0].clips} if project.tracks else {}
    for u in (info or {}).get("units") or []:
        t = next((t for t in u["takes"] if t["id"] == u["selected"]), None)
        if t is None:
            continue
        total += 1
        h = u.get("held") or {}
        held = (f"A better take ({h['take']}, {h['errors']} error(s)) exists but was not applied: this sentence was "
                "split or trimmed on the timeline, and replacing it would lose those edits. Still using "
                f"{h['current']} ({h['current_errors']} error(s)) — these results are for the audio you hear. To use "
                "the new take: undo the edits, or delete this sentence's pieces from the timeline and choose the take "
                "in Takes." if h.get("take") else "")
        notes[u["index"]] = {"regen": regen_text(u.get("regen")), "held": held,
                             "script": [p["text"] for p in u.get("script_problems") or []]}
        for sp in u.get("script_problems") or []:
            issues.append({"unit": u["index"], "take": t["id"], "sentence": u.get("text", ""), "heard": "",
                           "reviewed": bool(u.get("reviewed")), "locked": bool(u.get("approved")), "sec": 0.0,
                           "pos": None, "kind": "script", "text": sp["text"]})
        if not t.get("report"):
            continue
        rep = _read(str(Path(info["project"]) / t["report"]), cache)
        if rep is None:
            continue
        inspected += 1
        errors += rep["overall"]["errors"]; words += rep["overall"]["ref_words"]
        if u.get("reviewed"):
            reviewed_err += rep["overall"]["errors"]
        c = clips.get(f"unit{u['index']}")
        m = media.get(t.get("play") or t["wav"]) or media.get(t["wav"])
        on_tl = c is not None and m is not None and c.source == m["key"]
        if c is not None and m is not None and not on_tl:
            mismatch.append(u["index"])       # the timeline plays another take: these results do not describe it
        for s in rep["sentences"]:
            low += len(s["low_confidence"])
            base = {"unit": u["index"], "take": t["id"], "sentence": s["text"], "heard": s.get("heard", ""),
                    "reviewed": bool(u.get("reviewed")), "locked": bool(u.get("approved"))}
            for it in _rows(s, base):
                pos = None
                if on_tl:
                    p = c.position + round(it["sec"] * SR) - c.src_in
                    pos = p if c.position <= p <= c.end else None
                it["pos"] = pos
                issues.append(it)
    for it in issues:                       # sentence-level context for the compare box
        if it["unit"] is not None:
            it["notes"] = notes.get(it["unit"], {})
            it["mismatch"] = it["unit"] in mismatch
    return {"issues": issues, "errors": errors, "words": words, "low": low, "inspected": inspected, "total": total,
            "wer": errors / words if words else None, "reviewed_errors": reviewed_err, "mismatch": mismatch}


def selection_issues(res: dict, start: int) -> dict:
    """Issues of an inspect_file result for a rendered selection starting at timeline sample `start`."""
    issues, low = [], 0
    for s in res["sentences"]:
        low += len(s["low_confidence"])
        base = {"unit": None, "take": None, "sentence": s["text"], "heard": s.get("heard", ""), "reviewed": False,
                "locked": False}
        for it in _rows(s, base):
            it["pos"] = start + round(it["sec"] * SR)
            issues.append(it)
    o = res["overall"]
    return {"issues": issues, "errors": o["errors"], "words": o["ref_words"], "low": low, "inspected": 1, "total": 1,
            "wer": o["wer"], "reviewed_errors": 0}


class InspectorPanel(QWidget):
    inspect_all = Signal()
    regenerate = Signal()
    back = Signal()                     # leave the selection view
    seek = Signal(int, object)          # timeline sample, unit index (or None)
    play_unit = Signal(int)             # play one sentence's clip for manual verification
    review = Signal(int, str, bool)     # unit, take, reviewed (True) / remove review (False)

    def __init__(self):
        super().__init__()
        self.summary = QLabel("Not inspected yet."); self.summary.setWordWrap(True)
        f = self.summary.font(); f.setPointSizeF(f.pointSizeF() * 1.2); f.setBold(True); self.summary.setFont(f)
        self.detail = QLabel(""); self.detail.setObjectName("muted"); self.detail.setWordWrap(True)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["Sentence", "Time", "Issue"])
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.cellClicked.connect(lambda r, _c: self.go(r))
        self.b_inspect = QPushButton("Inspect All"); self.b_inspect.clicked.connect(self.inspect_all.emit)
        self.b_inspect.setToolTip("Transcribe and check every take that has not been inspected yet "
                                  "(the voice model is unloaded first: one large model at a time)")
        self.b_regen = QPushButton("⚠ Regenerate Flagged"); self.b_regen.clicked.connect(self.regenerate.emit)
        self.b_regen.setToolTip("New takes for flagged sentences, within the Regeneration limits in Voice Expert. "
                                "Each new take is inspected; the best one is used. Approved sentences are never "
                                "touched.")
        note = QLabel("Transcription only — it does not judge pronunciation, accent or speaker similarity.")
        note.setObjectName("muted"); note.setWordWrap(True)
        self.b_back = QPushButton("◀ Back to all takes"); self.b_back.clicked.connect(self.back.emit)
        self.b_back.setToolTip("Leave the selection results and show the inspection of every take in use")
        self.b_back.hide()
        # selected sentence: expected vs detected, play, review
        self.compare = QLabel(""); self.compare.setWordWrap(True); self.compare.setTextFormat(Qt.RichText)
        self.compare.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.b_play = QPushButton("▶ Play sentence"); self.b_play.clicked.connect(self._play)
        self.b_play.setToolTip("Play this sentence on the timeline to check it by ear")
        self.b_review = QPushButton("✓ Mark reviewed"); self.b_review.clicked.connect(self._review)
        self.b_review.setToolTip("You listened and the take in use is correct: the sentence is no longer flagged for "
                                 "regeneration. Its errors stay in the report and the count. Applies to this take "
                                 "only; a different take is checked again.")
        row = QHBoxLayout(); row.addWidget(self.b_inspect); row.addWidget(self.b_regen); row.addWidget(self.b_back)
        row.addStretch(1)
        act = QHBoxLayout(); act.addWidget(self.b_play); act.addWidget(self.b_review); act.addStretch(1)
        v = QVBoxLayout(self)
        for w in (self.summary, self.detail):
            v.addWidget(w)
        v.addLayout(row); v.addWidget(self.table, 1); v.addWidget(self.compare); v.addLayout(act); v.addWidget(note)
        self.data: dict | None = None
        self.flagged: list[int] = []
        self.reviewed: list[int] = []
        self._cur: dict | None = None
        self.busy = False
        self.set_busy(False)
        self._show_current(None)

    def set_data(self, data: dict | None, flagged: list[int] | None = None, scope: str = "takes in use",
                 note: str = "", reviewed: list[int] | None = None):
        self.data, self.flagged, self.reviewed = data, list(flagged or []), list(reviewed or [])
        self.scope = scope
        self.b_back.setVisible(scope == "selection")
        self.table.setRowCount(0)
        self._show_current(None)
        if not data or not data["inspected"]:
            self.summary.setText("Not inspected yet.")
            self.detail.setText("Inspect All checks every take in use with the speech recogniser." if data else "")
            self.set_busy(self.busy)
            return
        wer = data["wer"]
        self.summary.setText(f"WER {wer * 100:.1f} % ({data['errors']}/{data['words']} words)" if wer is not None
                             else "WER –")
        parts = [f"{data['inspected']}/{data['total']} {scope} inspected", f"low-confidence words: {data['low']}"]
        if self.flagged:
            parts.append(f"flagged sentences: {', '.join(str(i + 1) for i in self.flagged)}")
        if self.reviewed:
            parts.append(f"reviewed by you: {', '.join(str(i + 1) for i in self.reviewed)} "
                         f"({data.get('reviewed_errors', 0)} error(s) still counted)")
        if data.get("mismatch"):
            parts.append("⚠ timeline plays a different take than inspected for sentence(s) "
                         f"{', '.join(str(i + 1) for i in data['mismatch'])} (split/trimmed clip) — re-place the "
                         "sentence or undo the edit")
        if scope == "selection":
            parts.append("selection results (cleared when the timeline or takes change)")
        self.detail.setText(" · ".join(parts) + (f"\n⚠ {note}" if note else ""))
        self.table.setRowCount(len(data["issues"]))
        for r, it in enumerate(data["issues"]):
            sent = f"S{it['unit'] + 1}" if it["unit"] is not None else "sel."
            mark = "✓" if it.get("reviewed") else "ℹ" if it["kind"] in INFO_KINDS else "⚠"
            tm = _fmt(it["pos"]) if it["pos"] is not None else "not on timeline"
            for c, txt in enumerate((f"{mark} {sent}", tm, f"{KIND.get(it['kind'], it['kind'])}: {it['text']}")):
                cell = QTableWidgetItem(txt)
                cell.setToolTip(f"Expected: {it['sentence']}\nHeard: {it.get('heard', '')}")
                if it["pos"] is None or it["kind"] in INFO_KINDS:
                    cell.setForeground(Qt.gray)
                self.table.setItem(r, c, cell)
        self.table.resizeColumnsToContents()
        self.set_busy(self.busy)

    def set_busy(self, busy: bool):
        self.busy = busy
        self.b_inspect.setEnabled(not busy)
        self.b_regen.setEnabled(not busy and bool(self.flagged))
        it = self._cur
        self.b_play.setEnabled(bool(it) and it.get("pos") is not None)
        self.b_review.setEnabled(not busy and bool(it) and it["unit"] is not None and not it.get("locked")
                                 and (it.get("reviewed") or it["unit"] in self.flagged))

    def _show_current(self, it: dict | None):
        self._cur = it
        if not it:
            self.compare.setText("")
            self.compare.setVisible(False)
        else:
            esc = lambda x: (x or "").replace("&", "&amp;").replace("<", "&lt;")   # noqa: E731
            who = f"Sentence {it['unit'] + 1}" if it["unit"] is not None else "Selection"
            n = it.get("notes") or {}
            extra = "".join(f"<br>⚠ Script check: {esc(x)}" for x in n.get("script") or [])
            if n.get("regen"):
                extra += f"<br>{esc(n['regen'])}"
            if n.get("held"):
                extra += f"<br>⚠ {esc(n['held'])}"
            if it.get("mismatch"):
                extra += "<br>⚠ The timeline plays a different take for this sentence; these results describe " \
                         f"take {esc(it.get('take'))}."
            self.compare.setText(f"<b>{who}</b><br>Expected: {esc(it['sentence'])}<br>"
                                 f"Heard: <i>{esc(it.get('heard'))}</i>{extra}")
            self.compare.setVisible(True)
            self.b_review.setText("✗ Remove review" if it.get("reviewed") else "✓ Mark reviewed")
        self.set_busy(self.busy)

    def go(self, row: int):
        if not self.data or not (0 <= row < len(self.data["issues"])):
            return
        self.table.selectRow(row)
        it = self.data["issues"][row]
        self._show_current(it)
        if it["pos"] is not None:
            self.seek.emit(it["pos"], it["unit"])

    def _play(self):
        if self._cur and self._cur["unit"] is not None:
            self.play_unit.emit(self._cur["unit"])

    def _review(self):
        it = self._cur
        if it and it["unit"] is not None:
            self.review.emit(it["unit"], it["take"], not it.get("reviewed"))

    def step(self, d: int):
        """Next / previous issue (F8 / Shift+F8), wrapping around."""
        n = len(self.data["issues"]) if self.data else 0
        if n:
            cur = self.table.currentRow()
            self.go((cur + d) % n if cur >= 0 else (0 if d > 0 else n - 1))


def _fmt(s: int) -> str:
    t = s / SR
    return f"{int(t // 60)}:{t % 60:06.3f}"
