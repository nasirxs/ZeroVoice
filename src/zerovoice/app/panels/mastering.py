"""Mastering panel: preset, channels, targets, before/after report and audition of the latest master.
Mastering itself runs in the worker (FFmpeg chain in zerovoice.mastering); the timeline mix is never overwritten."""
from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (QComboBox, QFormLayout, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget)

from ...mastering import load_presets


class MasteringPanel(QWidget):
    master = Signal(str, str)            # preset, channels
    play = Signal()
    stop = Signal()
    raw = Signal()                       # play the unmastered timeline mix
    ab = Signal()                        # switch raw ⇄ mastered at the same position

    def __init__(self):
        super().__init__()
        self.presets = load_presets()
        self.preset = QComboBox()
        for k, p in self.presets.items():
            self.preset.addItem(p["label"], k)
        self.channels = QComboBox(); self.channels.addItem("Stereo", "stereo"); self.channels.addItem("Mono", "mono")
        self.desc = QLabel(); self.desc.setObjectName("muted"); self.desc.setWordWrap(True)
        self.targets = QLabel()
        f = QFormLayout()
        f.addRow("Preset", self.preset); f.addRow("Channels", self.channels); f.addRow("Target", self.targets)
        self.b_master = QPushButton("Master the timeline"); self.b_master.clicked.connect(self._go)
        self.b_play = QPushButton("▶ Play master"); self.b_play.clicked.connect(self.play.emit)
        self.b_stop = QPushButton("■"); self.b_stop.clicked.connect(self.stop.emit)
        self.b_raw = QPushButton("▶ Play raw"); self.b_raw.clicked.connect(self.raw.emit)
        self.b_raw.setToolTip("The unmastered timeline mix")
        self.b_ab = QPushButton("A/B ⇄"); self.b_ab.clicked.connect(self.ab.emit)
        self.b_ab.setToolTip("Switch between raw and mastered at the same position (Ctrl+B). Not loudness-matched: "
                             "you hear what mastering changes.")
        row = QHBoxLayout(); row.addWidget(self.b_master); row.addStretch(1)
        row2 = QHBoxLayout()
        for b in (self.b_play, self.b_raw, self.b_ab, self.b_stop):
            row2.addWidget(b)
        row2.addStretch(1)
        self.report = QLabel("No master yet."); self.report.setWordWrap(True)
        self.state = QLabel(""); self.state.setWordWrap(True)
        note = QLabel("Creates a new 48 kHz / 24-bit master from the timeline mix. Takes, recordings and earlier "
                      "masters are never changed.")
        note.setObjectName("muted"); note.setWordWrap(True)
        v = QVBoxLayout(self)
        v.addLayout(f); v.addWidget(self.desc); v.addLayout(row); v.addLayout(row2); v.addWidget(self.report); v.addWidget(self.state)
        v.addWidget(note); v.addStretch(1)
        self.preset.currentIndexChanged.connect(self._describe)
        self.channels.currentIndexChanged.connect(self._describe)
        self._has_master = False
        self._describe()
        self.set_busy(False)

    def _describe(self, *_):
        p = self.presets.get(self.preset.currentData(), {})
        ch = self.channels.currentData()
        self.desc.setText(p.get("description", ""))
        if p:
            self.targets.setText(f"{p['lufs'][ch]:.0f} LUFS integrated · true peak ≤ {p['true_peak']:.1f} dBTP")

    def _go(self):
        self.master.emit(self.preset.currentData(), self.channels.currentData())

    def set_default(self, mastering: dict | None):
        """The style's own mastering preset (e.g. Podcast Pro → podcast_pro, stereo)."""
        if not mastering:
            return
        i = self.preset.findData(mastering.get("preset"))
        if i >= 0:
            self.preset.setCurrentIndex(i)
        j = self.channels.findData(mastering.get("channels"))
        if j >= 0:
            self.channels.setCurrentIndex(j)

    def set_report(self, r: dict | None):
        self._has_master = bool(r)
        if not r:
            self.report.setText("No master yet.")
        else:
            b, a = r["before"], r["after"]
            ok = "✔ within spec" if r.get("within_spec") else "⚠ outside spec"
            self.report.setText(
                f"<b>{self.presets.get(r['preset'], {}).get('label', r['preset'])}</b> ({r['channels']}) — {ok}<br>"
                f"Before: {b['integrated']:.1f} LUFS, true peak {b['true_peak']:.1f} dBTP<br>"
                f"After: {a['integrated']:.1f} LUFS (target {r['target_lufs']:.1f}), true peak {a['true_peak']:.1f} dBTP "
                f"(ceiling {r['true_peak_ceiling']:.1f})")
        self.set_current(bool(r))
        self.set_busy(False)

    def set_current(self, current: bool):
        if not self._has_master:
            self.state.setText("")
        elif current:
            self.state.setText("The master matches the current timeline.")
            self.state.setObjectName("badge_ok")
        else:
            self.state.setText("The timeline changed since this master: master again before exporting it.")
            self.state.setObjectName("badge_warn")
        self.state.style().polish(self.state)
        self.b_play.setEnabled(self._has_master)
        self.b_ab.setEnabled(self._has_master)

    def set_busy(self, busy: bool):
        self.b_master.setEnabled(not busy)
        self.b_play.setEnabled(self._has_master)
        self.b_ab.setEnabled(self._has_master)
