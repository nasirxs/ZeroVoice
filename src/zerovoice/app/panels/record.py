"""Phase 6N-A: Recording Studio panel (right dock, "Record" tab).

A front end for the editor's existing recorder (record onto the Recording track at the playhead, R key): microphone
choice, unprocessed WASAPI exclusive capture at the verified format, record / pause / resume / stop, input meter with
peak hold and a latched clip indicator, live waveform, dropout / clipping / latency figures, and play or export of the
raw take. Windows and microphone settings are never changed here.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

from PySide6.QtCore import QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (QCheckBox, QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
                               QPushButton, QScrollArea, QSizePolicy, QToolButton, QVBoxLayout, QWidget)

TEAL, AMBER, RED, GREEN = QColor("#2DD4BF"), QColor("#F5A524"), QColor("#F2555A"), QColor("#2FBF71")
FLOOR_DB = -60.0


def to_db(v: float) -> float:
    return 20 * math.log10(v) if v > 1e-6 else -120.0


class Meter(QWidget):
    """Horizontal input meter, -60..0 dBFS: green / amber (> -12) / red (> -3), with a decaying peak hold."""
    clip_reset = Signal()

    def __init__(self):
        super().__init__()
        self.setFixedHeight(14); self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.db, self.hold = -120.0, -120.0

    def set_level(self, v: float):
        db = to_db(v)
        self.db = max(db, self.db - 1.5)                 # smooth fall
        self.hold = db if db >= self.hold else self.hold - 0.4
        self.update()

    def paintEvent(self, _):
        p = QPainter(self); r = self.rect().adjusted(0, 1, 0, -1)
        p.fillRect(r, self.palette().mid().color().darker(150))
        x = lambda db: r.left() + r.width() * (min(0.0, max(FLOOR_DB, db)) - FLOOR_DB) / -FLOOR_DB   # noqa: E731
        for lo, hi, c in ((FLOOR_DB, -12, GREEN), (-12, -3, AMBER), (-3, 0, RED)):
            if self.db > lo:
                p.fillRect(QRectF(x(lo), r.top(), x(min(self.db, hi)) - x(lo), r.height()), c)
        if self.hold > FLOOR_DB:
            p.fillRect(QRectF(x(self.hold) - 1, r.top(), 2, r.height()), self.palette().text().color())
        p.setPen(self.palette().window().color())
        for db in (-48, -36, -24, -12, -6, -3):
            p.drawLine(int(x(db)), r.top(), int(x(db)), r.top() + 3)
        p.end()


class Waveform(QWidget):
    """Live waveform of the take (peak per block, newest at the right), Signature Teal."""

    def __init__(self):
        super().__init__()
        self.setMinimumHeight(56); self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed)
        self.env: list[float] = []

    def set_envelope(self, env: list[float]):
        self.env = env; self.update()

    def paintEvent(self, _):
        p = QPainter(self); r = self.rect()
        p.fillRect(r, self.palette().base().color())
        mid, half = r.center().y(), r.height() / 2 - 2
        p.setPen(self.palette().mid().color()); p.drawLine(r.left(), mid, r.right(), mid)
        n = r.width()
        data = self.env[-n * 2:]
        if data:
            step = max(1, len(data) // n) if len(data) > n else 1
            cols = [max(data[i:i + step]) for i in range(0, len(data), step)][-n:]
            x0 = r.right() - len(cols)
            for i, v in enumerate(cols):
                p.setPen(RED if v >= 0.999 else TEAL)
                h = max(1.0, min(1.0, v) * half)
                p.drawLine(x0 + i, int(mid - h), x0 + i, int(mid + h))
        p.end()


class RecordPanel(QWidget):
    def __init__(self, editor, settings, record_action):
        super().__init__()
        self.ed, self.settings, self.rec_action = editor, settings, record_action
        self._confirmed = None
        inner = QWidget()
        v = QVBoxLayout(inner); v.setContentsMargins(6, 6, 6, 6); v.setSpacing(6)
        g = QGroupBox("Microphone"); gv = QVBoxLayout(g); gv.setSpacing(4)
        self.device = QComboBox()
        self.device.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon); self.device.setMinimumContentsLength(8)
        self.device.setToolTip("Input device. Choose the (Windows WASAPI) entry of your microphone for unprocessed "
                               "exclusive recording.")
        self.b_refresh = QToolButton(); self.b_refresh.setText("↻"); self.b_refresh.setToolTip("Refresh the device list")
        row = QHBoxLayout(); row.addWidget(self.device, 1); row.addWidget(self.b_refresh); gv.addLayout(row)
        self.exclusive = QCheckBox("Unprocessed (WASAPI exclusive)")
        self.exclusive.setToolTip("Captures the microphone's own samples, bypassing Windows/driver effects without "
                                  "changing any setting. Other apps cannot use the microphone while recording. "
                                  "Off = shared mode (Windows processing may apply).")
        self.b_check = QPushButton("Check format")
        self.b_check.setToolTip("Measure the real bit depth with a 1 s capture (kept in memory, nothing saved).")
        gv.addWidget(self.exclusive)
        self.fmt = QLabel("—"); self.fmt.setObjectName("muted"); self.fmt.setWordWrap(True)
        self.fmt.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        row = QHBoxLayout(); row.addWidget(self.fmt, 1); row.addWidget(self.b_check, 0, Qt.AlignTop); gv.addLayout(row)
        v.addWidget(g)

        g = QGroupBox("Recording"); gv = QVBoxLayout(g); gv.setSpacing(4)
        tr = QGridLayout(); tr.setSpacing(4)
        self.b_rec = QPushButton("● Record"); self.b_rec.setObjectName("primary")
        self.b_rec.setToolTip("Record onto the Recording track at the playhead (R)")
        self.b_pause = QPushButton("❚❚ Pause"); self.b_pause.setToolTip("Pause / resume (the device stays open)")
        self.b_stop = QPushButton("■ Stop"); self.b_stop.setToolTip("Stop, keep the raw file and add it to the timeline")
        self.b_append = QPushButton("＋ Append")
        self.b_append.setToolTip("Record a new take that starts right after the last take on the Recording track. "
                                 "The earlier take's raw file is never changed - each take is its own file.")
        for i, b in enumerate((self.b_rec, self.b_append, self.b_pause, self.b_stop)):
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed); tr.addWidget(b, i // 2, i % 2)
        gv.addLayout(tr)
        row = QHBoxLayout()
        self.state = QLabel("Ready"); self.state.setObjectName("muted")
        self.clock = QLabel("00:00.0"); self.clock.setStyleSheet("font-size: 15pt; font-weight: 600;")
        row.addWidget(self.state); row.addStretch(1); row.addWidget(self.clock); gv.addLayout(row)
        row = QHBoxLayout(); row.setSpacing(4)
        self.meter = Meter(); self.meter.setToolTip("Input level, dBFS (−60 … 0). Aim for peaks around −12 to −6.")
        self.clip = QToolButton(); self.clip.setText("CLIP"); self.clip.setCheckable(True); self.clip.setEnabled(False)
        self.clip.setToolTip("Lights when a sample reaches full scale; click to reset.")
        self.clip.setStyleSheet("QToolButton { padding: 0 4px; font-weight: 700; } QToolButton:checked "
                                "{ background: #F2555A; color: white; border: 0; }")
        row.addWidget(self.meter, 1); row.addWidget(self.clip); gv.addLayout(row)
        self.level = QLabel(""); self.level.setObjectName("muted"); gv.addWidget(self.level)
        self.wave = Waveform(); gv.addWidget(self.wave)
        self.stats = QLabel(""); self.stats.setObjectName("muted"); self.stats.setWordWrap(True); gv.addWidget(self.stats)
        v.addWidget(g)

        g = QGroupBox("Last take"); gv = QVBoxLayout(g); gv.setSpacing(4)
        self.last = QLabel("No recording yet."); self.last.setWordWrap(True); gv.addWidget(self.last)
        row = QHBoxLayout()
        self.b_play = QPushButton("▶ Play"); self.b_export = QPushButton("Export WAV…")
        self.b_folder = QPushButton("Folder")
        self.b_export.setToolTip("Save a copy of the raw, unprocessed recording (the original stays where it is).")
        for b in (self.b_play, self.b_export, self.b_folder):
            b.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Fixed); row.addWidget(b)
        gv.addLayout(row)
        note = QLabel("Raw takes are kept unprocessed (never overwritten) with a .recording.json record — "
                      "ready for future voice references. Noise reduction (Cleanup panel) always works on a copy.")
        note.setObjectName("muted"); note.setWordWrap(True); gv.addWidget(note)
        v.addWidget(g)
        v.addStretch(1)
        sa = QScrollArea(); sa.setWidgetResizable(True); sa.setWidget(inner)       # natural heights; scroll if short
        sa.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); sa.setFrameShape(QScrollArea.NoFrame)
        outer = QVBoxLayout(self); outer.setContentsMargins(0, 0, 0, 0); outer.addWidget(sa)

        self.b_refresh.clicked.connect(self.fill_devices)
        self.device.currentIndexChanged.connect(self._device_changed)
        self.exclusive.toggled.connect(lambda on: (self.settings.set("audio/input_exclusive", bool(on)), self._show_format()))
        self.b_check.clicked.connect(self.check_format)
        self.b_rec.clicked.connect(self._record)
        self.b_append.clicked.connect(self._append)
        self.ed.recording_placed.connect(self._update_append)
        self.ed.project_changed.connect(self._update_append)
        self.b_stop.clicked.connect(self._stop)
        self.b_pause.clicked.connect(self.ed.pause_recording)
        self.clip.clicked.connect(lambda: (self.clip.setChecked(False), self.clip.setEnabled(False)))
        self.b_play.clicked.connect(self.play_last)
        self.b_export.clicked.connect(self.export_last)
        self.b_folder.clicked.connect(self._open_folder)
        self.ed.record_state.connect(self._state)
        self.ed.record_paused.connect(lambda p: self._state(True))
        self._t = QTimer(self, interval=40, timeout=self._tick)
        self.exclusive.setChecked(bool(self.settings.get("audio/input_exclusive")))
        self.fill_devices()
        self._state(False)

    # ---------- devices / format ----------
    def fill_devices(self):
        from ..audio.recorder import input_devices
        keep = self.settings.get("audio/input_device")
        self.device.blockSignals(True); self.device.clear()
        self.device.addItem("System default", "")
        devs = sorted(input_devices(), key=lambda d: (not d[1].endswith("(Windows WASAPI)"), d[1].lower()))
        for _, label in devs:
            self.device.addItem(label, label)
        self.device.setCurrentIndex(max(0, self.device.findData(keep)))
        self.device.blockSignals(False)
        self._show_format()

    def _device_changed(self, *_):
        self.settings.set("audio/input_device", self.device.currentData() or "")
        self._show_format()

    def _show_format(self):
        label = self.settings.get("audio/input_device")
        v = json.loads(self.settings.get("audio/input_bits") or "{}").get(label)
        bits = v.get("bits") if isinstance(v, dict) else v
        ch = f" · {v['channels']} ch" if isinstance(v, dict) and v.get("channels") else ""
        src = f" (confirmed by {v['source']})" if isinstance(v, dict) and v.get("source") else ""
        if not self.exclusive.isChecked():
            self.fmt.setText("Shared mode: Windows mixer format (48 kHz, 32-bit float); system/driver effects may apply.")
        elif not label or not label.endswith("(Windows WASAPI)"):
            self.fmt.setText("Exclusive mode needs a “(Windows WASAPI)” device; otherwise shared mode is used.")
        elif bits:
            self.fmt.setText(f"Verified: {bits}-bit · 48 kHz{ch} · unprocessed exclusive capture{src}")
        else:
            self.fmt.setText("Format not verified yet — Check format (or it is checked when you start recording).")

    def check_format(self):
        from ..audio.recorder import measure_bits, plan_exclusive, resolve_input
        label = self.device.currentData()
        dev = resolve_input(label)
        if dev is None or not label.endswith("(Windows WASAPI)"):
            self._show_format(); return
        try:
            bits = measure_bits(dev)
        except Exception as e:
            self.fmt.setText(f"Exclusive check failed: {e}. Shared mode will be used."); return
        plan = plan_exclusive(dev, bits)
        self._remember(label, {"bits": bits, "rate": 48000, "channels": plan["channels"] if plan else None,
                               "source": "format check"})

    def _remember(self, label, entry):
        cache = json.loads(self.settings.get("audio/input_bits") or "{}"); cache[label] = entry
        self.settings.set("audio/input_bits", json.dumps(cache))
        self._show_format()

    def _confirm_from(self, res):
        """A successful exclusive recording proves the format: update the verified status automatically."""
        label = self.settings.get("audio/input_device")
        if not label:
            return
        if res.get("exclusive"):
            self._remember(label, {"bits": res.get("bits"), "rate": res["rate"], "channels": res["channels"],
                                   "source": "last recording"})
        else:
            note = getattr(self.ed, "rec_note", "") or "shared mode"
            self._show_format()
            self.fmt.setText(f"Last take used {note}. {self.fmt.text()}")

    # ---------- transport ----------
    def _recording(self):
        r = self.ed.recorder
        return r is not None and r.recording

    def _record(self):
        if not self._recording():
            self.clip.setChecked(False); self.clip.setEnabled(False)
            self.rec_action.trigger()

    def _append(self):
        if not self._recording() and self.ed.append_point() is not None:
            self.clip.setChecked(False); self.clip.setEnabled(False)
            self.ed.append_recording()

    def _update_append(self, *_):
        self.b_append.setEnabled(not self._recording() and self.ed.append_point() is not None)

    def _stop(self):
        if self._recording():
            self.rec_action.trigger()

    def _state(self, on: bool):
        r = self.ed.recorder
        paused = bool(on and r is not None and r.paused)
        self.b_rec.setEnabled(not on); self.b_pause.setEnabled(on); self.b_stop.setEnabled(on)
        self._update_append()
        self.b_pause.setText("▶ Resume" if paused else "❚❚ Pause")
        self.device.setEnabled(not on); self.exclusive.setEnabled(not on); self.b_check.setEnabled(not on)
        self.state.setText("● REC" if on and not paused else "❚❚ PAUSED" if paused else "Ready")
        self.state.setStyleSheet("color: #F2555A; font-weight: 700;" if on and not paused else
                                 "color: #F5A524; font-weight: 700;" if paused else "")
        if on:
            self._t.start()
        else:
            self._t.stop(); self._tick(); self.meter.set_level(0.0); self._show_last()

    def _tick(self):
        r = self.ed.recorder
        if r is None:
            return
        if r.recording:
            lv = r.level_for("studio")
            self.meter.set_level(lv)
            self.level.setText(f"Level {to_db(lv):6.1f} dBFS · peak {to_db(r.peak):6.1f} dBFS")
            if r.clipped:
                self.clip.setEnabled(True); self.clip.setChecked(True)
            t = r.elapsed()
            self.clock.setText(f"{int(t // 60):02d}:{t % 60:04.1f}")
            self.wave.set_envelope(r.envelope)
            mode = "exclusive" if r.format.get("exclusive") else "shared"
            lat = f" · latency {r.latency * 1000:.0f} ms" if isinstance(r.latency, (int, float)) else ""
            self.stats.setText(f"{r.rate} Hz · {r.format.get('bits')}-bit · {r.channels} ch · {mode}{lat} · "
                               f"dropouts {r.dropouts} · clipped samples {r.clipped}")

    # ---------- last take ----------
    def _show_last(self):
        res = getattr(self.ed, "last_recording", None)
        has = bool(res) and Path(res["path"]).is_file()
        for b in (self.b_play, self.b_export, self.b_folder):
            b.setEnabled(has)
        if not has:
            return
        if res is not self._confirmed:
            self._confirmed = res
            self._confirm_from(res)
        clip = f"CLIPPED ({res.get('clipped', 0)} samples)" if res["peak"] >= 0.999 else "no clipping"
        mode = "exclusive (unprocessed)" if res.get("exclusive") else "shared"
        self.last.setText(f"{Path(res['path']).name} — {res['frames'] / res['rate']:.1f} s, {res['rate']} Hz, "
                          f"{res.get('bits') or 32}-bit, {res['channels']} ch, {mode}; peak "
                          f"{to_db(res['peak']):.1f} dBFS, {clip}, {res['dropouts']} dropouts"
                          + (f", {len(res.get('pauses') or [])} pause(s)" if res.get("pauses") else "") + ".")

    def play_last(self):
        res = self.ed.last_recording
        key = self.ed.sources.prepare(res["path"])
        self.ed.preview("rec:last", key, self.ed.sources.frames(key))

    def export_last(self):
        src = Path(self.ed.last_recording["path"])
        dst, _ = QFileDialog.getSaveFileName(self, "Export recording (raw WAV)", str(Path.home() / src.name),
                                             "WAV (*.wav)")
        if not dst:
            return
        if Path(dst).resolve() == src.resolve():
            self.ed.log.emit("Export: choose another file — the original recording is never overwritten.")
            return
        shutil.copy2(src, dst)
        self.ed.log.emit(f"Exported raw recording → {dst}")

    def _open_folder(self):
        import os
        os.startfile(Path(self.ed.last_recording["path"]).parent)       # noqa: S606 (Windows Explorer)
