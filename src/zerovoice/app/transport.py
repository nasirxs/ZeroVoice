"""Transport display: large playback clock and stereo dBFS meters with peak hold and a clip indicator.

The meters show real signal levels only: the peak of every block the player sends to the audio device (timeline or
preview playback) or, while recording, the input level. Nothing is simulated; with no audio they rest at the floor.
"""
from __future__ import annotations

import math
import time

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter
from PySide6.QtWidgets import QSizePolicy, QWidget

from . import theme

FLOOR_DB = -60.0
HOLD_S = 1.5
DECAY_DB_PER_S = 24.0          # bar fall-back speed (ballistics only; values come from the signal)
CLIP = 0.999                   # ~0 dBFS


def to_db(v: float) -> float:
    return 20 * math.log10(v) if v > 1e-6 else -120.0


class LevelMeter(QWidget):
    """Two horizontal bars (L, R), -60…0 dBFS, peak-hold ticks; red CLIP box latches until clicked."""

    def __init__(self, theme_name):
        super().__init__()
        self.theme_name = theme_name
        self.bar = [FLOOR_DB, FLOOR_DB]
        self.hold = [FLOOR_DB, FLOOR_DB]
        self.hold_t = [0.0, 0.0]
        self.clipped = False
        self._t = time.perf_counter()
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Fixed)
        self.setToolTip("Output level (dBFS), left / right. Ticks = peak hold. CLIP lights at 0 dBFS — click to reset.\n"
                        "While recording: the input level.")

    def sizeHint(self):
        return QSize(240, 36)

    def feed(self, peaks: tuple[float, float] | None):
        now = time.perf_counter()
        dt, self._t = now - self._t, now
        for ch in (0, 1):
            v = peaks[ch] if peaks else 0.0
            db = max(FLOOR_DB, to_db(v))
            self.bar[ch] = db if db >= self.bar[ch] else max(db, self.bar[ch] - DECAY_DB_PER_S * dt)
            if db >= self.hold[ch] or now - self.hold_t[ch] > HOLD_S:
                self.hold[ch], self.hold_t[ch] = db, now
            if v >= CLIP:
                self.clipped = True
        self.update()

    def mousePressEvent(self, _):
        self.clipped = False
        self.hold = [FLOOR_DB, FLOOR_DB]
        self.update()

    def _x(self, db, x0, w):
        return x0 + (db - FLOOR_DB) / -FLOOR_DB * w

    def paintEvent(self, _):
        c = theme.colors(self.theme_name())
        p = QPainter(self)
        W, H = self.width(), self.height()
        clip_w = 30
        x0, w = 14, W - 14 - clip_w - 4
        bh = (H - 13) / 2
        p.setFont(QFont("Segoe UI", 7))
        for ch, lab in ((0, "L"), (1, "R")):
            y = 1 + ch * (bh + 2)
            p.setPen(QColor(c["text2"]))
            p.drawText(QRectF(0, y, 12, bh), Qt.AlignCenter, lab)
            p.fillRect(QRectF(x0, y, w, bh), QColor(c["sunken"]))
            xb = self._x(self.bar[ch], x0, w)
            for lo, hi, col in ((FLOOR_DB, -18.0, "meter_lo"), (-18.0, -6.0, "meter_mid"), (-6.0, 0.0, "meter_hi")):
                a, b = self._x(lo, x0, w), min(self._x(hi, x0, w), xb)
                if b > a:
                    p.fillRect(QRectF(a, y, b - a, bh), QColor(c[col]))
            if self.hold[ch] > FLOOR_DB:
                xh = self._x(self.hold[ch], x0, w)
                p.fillRect(QRectF(xh - 1, y, 2, bh), QColor(c["text"]))
        # scale
        p.setPen(QColor(c["text2"]))
        ys = H - 11
        for db in (-48, -36, -24, -18, -12, -6, -3, 0):
            x = self._x(db, x0, w)
            p.drawLine(int(x), int(ys), int(x), int(ys + 2))
            if db in (-48, -36, -24, -12, -6, 0):
                p.drawText(QRectF(x - 12, ys + 1, 24, 10), Qt.AlignCenter, str(db))
        r = QRectF(W - clip_w, 1, clip_w - 1, 2 * bh + 2)
        p.fillRect(r, QColor(c["meter_hi"] if self.clipped else c["sunken"]))
        p.setPen(QColor(c["on_accent"] if self.clipped else c["disabled"]))
        p.drawText(r, Qt.AlignCenter, "CLIP")
        p.end()
