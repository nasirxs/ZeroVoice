"""Phase 6C-A: Final Voice Studio — manual adjustments after generation, inspection and mastering.

Edits the Phase 6B post-processing keys (postfx.STUDIO_KEYS); nothing here processes audio. Apply goes through the
undoable set_delivery path, so settings persist in the project and every adjusted take is rebuilt from its unchanged
original (no cumulative processing). Preview renders the pending settings into the same derived file Apply uses.
"""
from __future__ import annotations

import math

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPen
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDial, QDoubleSpinBox, QGridLayout, QHBoxLayout, QLabel,
                               QPushButton, QToolButton, QVBoxLayout, QWidget)

from ... import postfx

TEAL = QColor("#2DD4BF")
KNOBS = ("speed", "gain_db", "pitch_st", "bass_db", "mid_db", "treble_db", "presence_db", "deess")
LABELS = {"speed": "Speed", "gain_db": "Volume", "pitch_st": "Pitch", "bass_db": "Bass", "mid_db": "Mid",
          "treble_db": "Treble", "presence_db": "Presence", "deess": "De-ess"}
STEP = {"speed": 0.01, "gain_db": 0.5, "pitch_st": 0.5}


class Knob(QDial):
    """Rotary knob: 270° arc, Signature Teal value arc from the neutral point, wheel = one step."""
    reset_requested = Signal()

    def __init__(self, neutral: int):
        super().__init__()
        self.neutral = neutral
        self.setNotchesVisible(False)
        self.setWrapping(False)
        self.setFixedSize(46, 46)
        self.setFocusPolicy(Qt.WheelFocus)

    def wheelEvent(self, e):
        n = e.angleDelta().y() / 120
        if n:
            self.setValue(self.value() + round(n * self.singleStep()))
        e.accept()

    def mouseDoubleClickEvent(self, e):
        self.reset_requested.emit()

    def paintEvent(self, _):
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        r = QRectF(5, 5, self.width() - 10, self.height() - 10)
        span = self.maximum() - self.minimum() or 1
        ang = lambda v: 225 - 270 * (v - self.minimum()) / span          # noqa: E731  degrees, Qt: ccw from 3 o'clock
        track = QPen(self.palette().mid().color(), 4, Qt.SolidLine, Qt.RoundCap)
        p.setPen(track)
        p.drawArc(r, -45 * 16, 270 * 16)
        a0, a1 = ang(self.neutral), ang(self.value())
        p.setPen(QPen(TEAL if self.isEnabled() else self.palette().mid().color(), 4, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(r, int(min(a0, a1) * 16), int(abs(a1 - a0) * 16) or 1)
        rad = math.radians(a1)
        c, k = r.center(), r.width() / 2 - 3
        p.setPen(QPen(self.palette().text().color(), 2, Qt.SolidLine, Qt.RoundCap))
        p.drawLine(c, c + type(c)(k * math.cos(rad), -k * math.sin(rad)))
        p.end()


class StudioPanel(QWidget):
    preview_requested = Signal(dict)       # {"post": project-level pending, "unit_post": sentence pending | None}
    ab_requested = Signal()
    apply_requested = Signal(str, dict)    # target "sentence" | "narration", settings (STUDIO_KEYS)
    measure_requested = Signal()

    def __init__(self):
        super().__init__()
        self.setObjectName("studio")
        # value fields have no arrow buttons: the themed spin box must not reserve room for them
        self.setStyleSheet("QDoubleSpinBox { padding: 2px 1px; } QDoubleSpinBox::up-button, "
                           "QDoubleSpinBox::down-button { width: 0px; border: none; }")
        self.dials, self.spins = {}, {}
        v = QVBoxLayout(self); v.setContentsMargins(6, 6, 6, 6); v.setSpacing(4)
        g = QGridLayout(); g.setHorizontalSpacing(4); g.setVerticalSpacing(0)
        for i, k in enumerate(KNOBS):
            label, lo, hi, step, dec, unit, tip = postfx.SPEC[k]
            step = STEP.get(k, step)
            scale = 10 ** dec
            d = Knob(round(postfx.DEFAULTS[k] * scale)); d.setRange(round(lo * scale), round(hi * scale))
            d.setSingleStep(max(1, round(step * scale))); d.setPageStep(max(1, round(step * scale * 5)))
            d.setToolTip(f"{label}: {tip}\nWheel = one step · double-click = reset")
            s = QDoubleSpinBox(); s.setRange(lo, hi); s.setDecimals(dec); s.setSingleStep(step)
            s.setSuffix(f" {unit}" if unit else "")   # arrows hidden by the stylesheet (NoButtons breaks themed layout)
            s.setAlignment(Qt.AlignCenter); s.setFixedWidth(66); s.setToolTip(tip)
            name = QToolButton(); name.setText(LABELS[k]); name.setAutoRaise(True)
            name.setToolTip(f"Reset {label} to neutral ({postfx.DEFAULTS[k]})")
            d.valueChanged.connect(lambda val, k=k, sc=scale: self._from_dial(k, val / sc))
            s.valueChanged.connect(lambda val, k=k: self._from_spin(k, val))
            d.reset_requested.connect(lambda k=k: self.reset(k)); name.clicked.connect(lambda _=False, k=k: self.reset(k))
            self.dials[k], self.spins[k] = d, s
            r, c = divmod(i, 4)
            box = QVBoxLayout(); box.setSpacing(0)
            box.addWidget(name, 0, Qt.AlignHCenter); box.addWidget(d, 0, Qt.AlignHCenter); box.addWidget(s, 0, Qt.AlignHCenter)
            g.addLayout(box, r, c)
        v.addLayout(g)
        self.peak = QCheckBox(f"True-peak protection ({postfx.PEAK_TARGET_DBTP:g} dBTP)"); self.peak.setChecked(True)
        self.peak.setToolTip(postfx.SPEC["peak_protect"][6])
        self.peak.toggled.connect(self._changed)
        v.addWidget(self.peak)
        row = QHBoxLayout(); row.setSpacing(4)
        self.target = QComboBox(); self.target.addItem("Selected sentence", "sentence")
        self.target.addItem("Entire narration", "narration")
        self.target.setToolTip("Apply to the selected clip/sentence only, or to the whole narration.")
        self.target.currentIndexChanged.connect(lambda *_: self._load())
        row.addWidget(QLabel("Apply to")); row.addWidget(self.target, 1)
        v.addLayout(row)
        row = QHBoxLayout(); row.setSpacing(4)
        self.b_preview = QPushButton("Preview"); self.b_preview.setToolTip("Hear the selected sentence with these "
                                                                           "settings (not applied yet).")
        self.b_ab = QPushButton("A/B"); self.b_ab.setToolTip("Switch between the original and the adjusted sentence.")
        self.b_apply = QPushButton("Apply"); self.b_apply.setObjectName("primary")
        self.b_apply.setToolTip("Apply (undoable). Always rendered from the original takes.")
        self.b_reset = QPushButton("Reset All"); self.b_reset.setToolTip("All controls back to neutral (then Apply).")
        for b in (self.b_preview, self.b_ab, self.b_apply, self.b_reset):
            row.addWidget(b)
        v.addLayout(row)
        self.readout = QLabel("—"); self.readout.setObjectName("studio_readout"); self.readout.setWordWrap(True)
        self.b_measure = QToolButton(); self.b_measure.setText("Measure")
        self.b_measure.setToolTip("Measure the timeline mix (what playback and export use): duration, LUFS, true peak.")
        row = QHBoxLayout(); row.addWidget(self.readout, 1); row.addWidget(self.b_measure)
        v.addLayout(row)
        v.addStretch(1)
        self.b_preview.clicked.connect(lambda: self.preview_requested.emit(self.pending()))
        self.b_ab.clicked.connect(self.ab_requested)
        self.b_apply.clicked.connect(lambda: self.apply_requested.emit(self.target.currentData(), self.settings()))
        self.b_reset.clicked.connect(self.reset_all)
        self.b_measure.clicked.connect(self.measure_requested)
        self.info, self.unit = None, None
        self._load()

    # ---------- values ----------
    def _from_dial(self, k, val):
        s = self.spins[k]
        if abs(s.value() - val) > 1e-9:
            s.blockSignals(True); s.setValue(val); s.blockSignals(False)
        self._changed()

    def _from_spin(self, k, val):
        d = self.dials[k]
        sc = 10 ** self.spins[k].decimals()
        d.blockSignals(True); d.setValue(round(val * sc)); d.blockSignals(False); d.update()
        self._changed()

    def _set(self, k, val):
        self.spins[k].setValue(float(val))

    def reset(self, k):
        self._set(k, postfx.DEFAULTS[k])

    def reset_all(self):
        for k in KNOBS:
            self.reset(k)
        self.peak.setChecked(True)

    def settings(self) -> dict:
        """Portable settings (postfx.studio_settings schema) — what a future favourite slot will store."""
        d = {k: round(self.spins[k].value(), 4) for k in KNOBS}
        d["peak_protect"] = self.peak.isChecked()
        return postfx.studio_settings(d)

    def apply_settings(self, d: dict):
        p = postfx.from_studio_settings(d)
        for k in KNOBS:
            self._set(k, p[k])
        self.peak.setChecked(p["peak_protect"])

    def set_values(self, d: dict):
        """Pending values for some controls (a loaded profile); nothing is applied to the project."""
        for k, val in d.items():
            if k == "peak_protect":
                self.peak.setChecked(bool(val))
            elif k in self.spins:
                self._set(k, val)

    def is_neutral(self) -> bool:
        return postfx.is_identity({k: v for k, v in self.settings().items() if k != "schema"})

    def pending(self) -> dict:
        """Preview request: the project post with these settings (narration) or as a sentence override."""
        s = {k: v for k, v in self.settings().items() if k != "schema"}
        base = dict((self.info or {}).get("post") or {})
        if self.target.currentData() == "narration":
            return {"post": {**base, **s}, "unit_post": None}
        base["peak_protect"] = s.pop("peak_protect")
        return {"post": base, "unit_post": {**{k: v for k, v in ((self.unit or {}).get("post") or {}).items()
                                                if k == "pause_after_s"}, **s}}

    # ---------- project state ----------
    def set_project(self, info: dict | None):
        self.info = info
        self._load()

    def set_unit(self, unit: dict | None):
        self.unit = unit
        if self.target.currentData() == "sentence":
            self._load()

    def _load(self):
        """Show what is applied: the project settings, or the selected sentence's effective settings."""
        post = postfx.normalize({k: v for k, v in ((self.info or {}).get("post") or {}).items() if k in postfx.DEFAULTS})
        if self.target.currentData() == "sentence" and self.unit:
            post = {**post, **{k: v for k, v in (self.unit.get("post") or {}).items() if k in post}}
        for k in KNOBS:
            self.spins[k].blockSignals(True); self.spins[k].setValue(float(post[k])); self.spins[k].blockSignals(False)
            self._from_spin(k, post[k])
        self.peak.blockSignals(True); self.peak.setChecked(bool(post["peak_protect"])); self.peak.blockSignals(False)
        self._changed()

    def _changed(self, *_):
        has = bool((self.info or {}).get("units"))
        self.b_apply.setEnabled(has)
        self.b_preview.setEnabled(has and self.unit is not None)
        self.b_ab.setEnabled(has and self.unit is not None)
        self.b_measure.setEnabled(has)

    def show_measure(self, r: dict):
        def t(s):
            return f"{int(s // 60)}:{s % 60:04.1f}"
        dur = f"{t(r['original_s'])} → {t(r['adjusted_s'])}" if r.get("original_s") is not None else t(r["adjusted_s"])
        self.readout.setText(f"Duration {dur} · {r['lufs']:.1f} LUFS · {r['true_peak']:.1f} dBTP")
