"""Takes panel: per-unit alternatives with play, loudness-matched A/B, approve / reject / unapprove and New take.
Decisions go to the worker (`decide`), which owns takes.json; approved units are locked there.
"""
from __future__ import annotations

import soundfile as sf
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)


CODEC_HZ = 12.5          # Qwen3-TTS "12Hz" codec frames per second (estimate from the tokenizer; 1 token per frame)
MODEL_MAX_NEW_TOKENS = 8192
TRUNCATION_MARGIN = 0.95  # a take this close to the token limit was probably cut off


def take_limit_s(t: dict) -> float:
    return (t.get("params") or {}).get("max_new_tokens", MODEL_MAX_NEW_TOKENS) / CODEC_HZ


def unit_status(u: dict) -> str:
    if u.get("approved"):
        return "approved"
    if u.get("selected"):
        return "generated"
    if u.get("takes"):
        return "rejected"
    return "pending"


class TakesPanel(QWidget):
    decide = Signal(str, int, object)       # action, unit, take id
    new_take = Signal(list)                 # unit indices
    preview = Signal(str, str, bool)        # unit-take key ("u:take"), wav, loudness-matched
    stop_preview = Signal()
    unit_activated = Signal(int)            # jump to unit on the timeline

    def __init__(self):
        super().__init__()
        self.info: dict | None = None
        self.compare: dict[int, dict[str, str]] = {}     # unit -> take id -> loudness-matched wav
        self.ab_last: str | None = None
        self.units = QTableWidget(0, 3)
        self.units.setHorizontalHeaderLabels(["#", "Sentence", "Status"])
        self.units.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.units.verticalHeader().setVisible(False)
        self.units.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.units.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.units.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.units.itemSelectionChanged.connect(self._unit_changed)
        self.units.cellDoubleClicked.connect(lambda r, _c: self.unit_activated.emit(r))
        self.takes = QTableWidget(0, 5)
        self.takes.setHorizontalHeaderLabels(["Take", "Seed", "Status", "Settings", "In use"])
        self.takes.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.takes.verticalHeader().setVisible(False)
        self.takes.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.takes.setSelectionMode(QAbstractItemView.SingleSelection)
        self.takes.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.takes.itemSelectionChanged.connect(self._update_buttons)
        for tbl in (self.units, self.takes):
            tbl.verticalHeader().setDefaultSectionSize(24)
            tbl.setMinimumHeight(110)
        self.takes.cellDoubleClicked.connect(lambda *_: self._play())
        b = {}
        for k, t, tip in (("play", "▶ Play", "Play this take"),
                          ("ab", "⇄ A/B", "Switch between this take and the one in use, at the same position"),
                          ("stop", "■", "Stop preview"),
                          ("approve", "✔ Approve", "Use this take and lock the sentence"),
                          ("reject", "✖ Reject", "Reject / un-reject this take"),
                          ("unapprove", "Unlock", "Remove the approval (allows new takes)"),
                          ("new", "＋ New take", "Generate another take of the selected sentence(s) with the next seed")):
            btn = QPushButton(t); btn.setToolTip(tip); b[k] = btn
        self.b = b
        self.matched = QCheckBox("Loudness-matched"); self.matched.setChecked(True)
        self.matched.setToolTip("A/B at equal loudness (−16 LUFS copies; originals untouched)")
        b["play"].clicked.connect(self._play)
        b["ab"].clicked.connect(self._ab)
        b["stop"].clicked.connect(self.stop_preview.emit)
        b["approve"].clicked.connect(lambda: self._decide("approve"))
        b["reject"].clicked.connect(lambda: self._decide("unreject" if self._take_status() == "rejected" else "reject"))
        b["unapprove"].clicked.connect(lambda: self._decide("unapprove"))
        b["new"].clicked.connect(lambda: self.new_take.emit(self.selected_units()))
        row = QHBoxLayout()
        for k in ("play", "ab", "stop"):
            row.addWidget(b[k])
        row.addWidget(self.matched); row.addStretch(1)
        for k in ("approve", "reject", "unapprove", "new"):
            row.addWidget(b[k])
        right = QWidget(); rv = QVBoxLayout(right); rv.setContentsMargins(0, 0, 0, 0)
        self.caption = QLabel("No generation yet."); self.caption.setObjectName("muted"); self.caption.setWordWrap(True)
        rv.addWidget(self.caption); rv.addWidget(self.takes, 1); rv.addLayout(row)
        sp = QSplitter(Qt.Horizontal); sp.addWidget(self.units); sp.addWidget(right); sp.setSizes([420, 600])
        QVBoxLayout(self).addWidget(sp)
        self.layout().setContentsMargins(0, 0, 0, 0)
        self.busy = False
        self.current_params: dict = {}
        self._dur: dict[str, float] = {}
        self._update_buttons()

    # ---------- data ----------
    def set_current_params(self, params: dict):
        """Voice Expert settings now in effect: sentences whose take was made differently are marked."""
        self.current_params = dict(params or {})
        self._fill_units()

    def duration(self, wav: str) -> float | None:
        if wav not in self._dur:
            try:
                i = sf.info(wav); self._dur[wav] = i.frames / i.samplerate
            except Exception:
                return None
        return self._dur[wav]

    def truncated(self, t: dict) -> bool:
        d = self.duration(t["wav"])
        return d is not None and d >= TRUNCATION_MARGIN * take_limit_s(t)

    def differs(self, u: dict) -> bool:
        t = next((t for t in u["takes"] if t["id"] == u["selected"]), None)
        return bool(t) and (t.get("params") or {}) != self.current_params

    def set_info(self, info: dict | None):
        self.info = info
        self.compare = {}
        self._fill_units()

    def _fill_units(self):
        keep = self.current_unit()
        units = (self.info or {}).get("units") or []
        self.units.blockSignals(True)
        self.units.setRowCount(len(units))
        for r, u in enumerate(units):
            st = unit_status(u)
            label = {"approved": "✔ approved", "generated": "generated", "rejected": "⚠ all rejected", "pending": "–"}[st]
            tips = []
            sel = next((t for t in u["takes"] if t["id"] == u["selected"]), None)
            if sel and self.truncated(sel):
                label += " · ⚠ may be cut off"
                tips.append("The take in use reached the Max new tokens limit and was probably cut off.")
            if self.differs(u):
                label += " · settings differ"
                tips.append("The take in use was made with different Voice Expert settings than the current ones. "
                            "New take uses the current settings.")
            for c, txt in enumerate((str(u["index"] + 1), u["text"], label)):
                it = QTableWidgetItem(txt)
                if c == 1:
                    it.setToolTip(u["text"])
                if c == 2 and tips:
                    it.setToolTip("\n".join(tips))
                self.units.setItem(r, c, it)
        self.units.blockSignals(False)
        if units:
            self.units.selectRow(min(keep if keep is not None else 0, len(units) - 1))
        self._unit_changed()

    def set_compare(self, unit: int, files: dict[str, str]):
        self.compare[unit] = files

    def current_unit(self) -> int | None:
        rows = sorted({i.row() for i in self.units.selectedIndexes()})
        return rows[0] if rows else None

    def selected_units(self) -> list[int]:
        return sorted({i.row() for i in self.units.selectedIndexes()})

    def _unit(self):
        u = self.current_unit()
        units = (self.info or {}).get("units") or []
        return units[u] if u is not None and u < len(units) else None

    def _take(self):
        u = self._unit()
        r = self.takes.currentRow()
        return u["takes"][r] if u and 0 <= r < len(u["takes"]) else None

    def _take_status(self):
        t = self._take()
        return t["status"] if t else None

    def _unit_changed(self):
        u = self._unit()
        self.takes.setRowCount(0)
        if not u:
            self.caption.setText("No generation yet." if not self.info else "Select a sentence.")
            self._update_buttons()
            return
        self.caption.setText(f"Sentence {u['index'] + 1}: {u['text']}")
        self.takes.setRowCount(len(u["takes"]))
        sel_row = 0
        for r, t in enumerate(u["takes"]):
            inuse = "✔" if t["id"] == u["selected"] else ""
            if inuse:
                sel_row = r
            settings = "custom: " + ", ".join(f"{k}={v}" for k, v in t["params"].items()) if t.get("params") else "model defaults"
            cut = self.truncated(t)
            for c, txt in enumerate((t["id"], str(t["seed"]), t["status"] + (" 🔒" if u["approved"] == t["id"] else "")
                                     + (" · ⚠ may be cut off" if cut else ""), settings, inuse)):
                it = QTableWidgetItem(txt)
                if cut and c == 2:
                    it.setToolTip(f"Length reached {TRUNCATION_MARGIN:.0%} of the Max new tokens limit "
                                  f"({take_limit_s(t):.0f} s): the speech was probably cut off. Raise Max new tokens "
                                  "in Voice Expert and make a new take.")
                self.takes.setItem(r, c, it)
        if u["takes"]:
            self.takes.selectRow(sel_row)
        self._update_buttons()

    def set_busy(self, busy: bool):
        self.busy = busy
        self._update_buttons()

    def _update_buttons(self):
        u, t = self._unit(), self._take()
        locked = bool(u and u["approved"])
        idle = not self.busy
        self.b["play"].setEnabled(bool(t))
        self.b["ab"].setEnabled(bool(t and u and len(u["takes"]) > 1))
        self.b["approve"].setEnabled(idle and bool(t) and t["status"] != "rejected" and u["approved"] != t["id"])
        self.b["reject"].setEnabled(idle and bool(t) and not locked)
        self.b["reject"].setText("Un-reject" if t and t["status"] == "rejected" else "✖ Reject")
        self.b["unapprove"].setEnabled(idle and locked)
        self.b["new"].setEnabled(idle and bool(self.selected_units()) and not all(
            ((self.info or {}).get("units") or [])[i]["approved"] for i in self.selected_units()))

    # ---------- actions ----------
    def _decide(self, action):
        u, t = self._unit(), self._take()
        if u is not None:
            self.decide.emit(action, u["index"], t["id"] if t and action != "unapprove" else None)

    def _wav_for(self, u, t):
        m = self.compare.get(u["index"], {}).get(t["id"]) if self.matched.isChecked() else None
        return (m or t["wav"]), bool(m)

    def _play(self):
        u, t = self._unit(), self._take()
        if t:
            wav, matched = self._wav_for(u, t)
            self.ab_last = t["id"]
            self.preview.emit(f"{u['index']}:{t['id']}", wav, matched)

    def _ab(self):
        """Toggle between the highlighted take and the take in use (or the other take if they are the same)."""
        u, t = self._unit(), self._take()
        if not (u and t):
            return
        other = next((x for x in u["takes"] if x["id"] == u["selected"] and x["id"] != t["id"]), None) or \
            next((x for x in u["takes"] if x["id"] != t["id"]), None)
        nxt = other if self.ab_last == t["id"] else t
        wav, matched = self._wav_for(u, nxt)
        self.ab_last = nxt["id"]
        self.preview.emit(f"{u['index']}:{nxt['id']}:ab", wav, matched)
