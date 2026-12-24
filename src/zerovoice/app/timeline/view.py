"""Timeline: ruler, track lanes with headers (mute / solo / gain / pan), clips with waveforms (peak pyramid),
selection and playhead. Custom QPainter widget.

Coordinates: x = header + (sample - x0) / spp. Mouse: click = seek (and place the cursor on that track), drag =
select a time range across the tracks dragged over, double-click a clip = select it, click the ruler = seek.
Ctrl+wheel zooms time about the mouse, Ctrl+Shift+wheel changes track height (vertical zoom); wheel or Shift+wheel
scrolls. Track header: M / S buttons, drag the gain / pan bars (double-click resets), click elsewhere = select track.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import QFrame, QHBoxLayout, QScrollArea, QScrollBar, QVBoxLayout, QWidget

from ...project.model import SR, Project
from .. import theme

HEADER = 176
RULER = 28
LANE = 104                 # default track height; vertical zoom changes TimelineCanvas.lane
GAP = 4
MIN_LANE, MAX_LANE = 56, 320
MIN_SPP, MAX_SPP = 1.0, 48000.0 * 30   # 30 s per pixel: an 8-hour project fits 1000 px
GAIN_MIN, GAIN_MAX = -24.0, 12.0
CLIP_HEAD = 15


@dataclass
class Selection:
    a: int = 0
    b: int = 0
    tracks: tuple[str, ...] = ()

    @property
    def empty(self) -> bool:
        return self.b <= self.a


def fmt_time(s: int) -> str:
    t = s / SR
    return f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}"


def fmt_pan(v: float) -> str:
    return "C" if abs(v) < 0.005 else f"{'L' if v < 0 else 'R'}{abs(v) * 100:.0f}"


class TimelineCanvas(QWidget):
    seek_requested = Signal(int)
    scrub = Signal(int, bool)                 # playhead dragged: (sample, final) — never moves clips or selects
    selection_changed = Signal(object)
    view_changed = Signal()
    track_mix = Signal(str, object, bool)     # track id, {field: value}, final (False = live preview while dragging)

    def __init__(self, theme_name, peaks):
        super().__init__()
        self.theme_name = theme_name           # callable -> current theme name
        self.peaks = peaks                     # callable(key) -> Peaks | None (None = still analysing)
        self.project: Project | None = None
        self.spp = 400.0                       # samples per pixel
        self.x0 = 0.0                          # first visible sample
        self.lane = LANE                       # track height (vertical zoom)
        self.sel = Selection()
        self.cursor_pos = 0
        self.playhead: int | None = None
        self._drag = None
        self._knob = None                      # (track id, "gain_db" | "pan") while dragging a header bar
        self._scrub = None                     # [press x, moved] while dragging the playhead
        self.setMouseTracking(False)
        self.setFocusPolicy(Qt.ClickFocus)
        self.setMinimumHeight(RULER + 2 * (self.lane + GAP))

    # ---------- geometry ----------
    def x_of(self, s: float) -> float:
        return HEADER + (s - self.x0) / self.spp

    def s_of(self, x: float) -> int:
        return max(0, int(round(self.x0 + (x - HEADER) * self.spp)))

    def lane_rect(self, i: int) -> QRectF:
        return QRectF(HEADER, RULER + i * (self.lane + GAP), max(0, self.width() - HEADER), self.lane)

    def track_at(self, y: float) -> int | None:
        if self.project is None or y < RULER:
            return None
        i = int((y - RULER) // (self.lane + GAP))
        return i if 0 <= i < len(self.project.tracks) else None

    def header_parts(self, i: int) -> dict:
        """Hit areas of a track header (also used by tests)."""
        top = RULER + i * (self.lane + GAP)
        d = {"mute": QRectF(8, top + 26, 24, 19), "solo": QRectF(36, top + 26, 24, 19)}
        if self.lane >= 84:
            d["gain_db"] = QRectF(8, top + 54, HEADER - 64, 12)
            d["pan"] = QRectF(8, top + 74, HEADER - 64, 12)
        return d

    @property
    def visible_samples(self) -> float:
        return max(1, self.width() - HEADER) * self.spp

    def total_samples(self) -> int:
        return max(self.project.length if self.project else 0, 30 * SR)

    # ---------- view control ----------
    def _resize_h(self):
        n = len(self.project.tracks) if self.project else 2
        self.setMinimumHeight(RULER + n * (self.lane + GAP))

    def set_project(self, p: Project):
        self.project = p
        self._resize_h()
        self.view_changed.emit()
        self.update()

    def zoom(self, factor: float, about_x: float | None = None):
        about_x = HEADER + (self.width() - HEADER) / 2 if about_x is None else about_x
        anchor = self.x0 + (about_x - HEADER) * self.spp
        self.spp = float(np.clip(self.spp / factor, MIN_SPP, MAX_SPP))
        self.x0 = max(0.0, anchor - (about_x - HEADER) * self.spp)
        self.view_changed.emit()
        self.update()

    def vzoom(self, factor: float):
        self.lane = int(np.clip(round(self.lane * factor), MIN_LANE, MAX_LANE))
        self._resize_h()
        self.view_changed.emit()
        self.update()

    def fit(self):
        length = max(self.project.length if self.project else 0, SR)
        self.spp = float(np.clip(length / max(1, self.width() - HEADER - 20), MIN_SPP, MAX_SPP))
        self.x0 = 0.0
        self.view_changed.emit()
        self.update()

    def scroll_to(self, x0: float):
        self.x0 = max(0.0, float(x0))
        self.view_changed.emit()
        self.update()

    def set_playhead(self, s: int | None, follow: bool = True):
        self.playhead = s
        if s is not None and follow and not (self.x0 <= s < self.x0 + self.visible_samples * 0.95):
            self.scroll_to(max(0, s - self.visible_samples * 0.05))   # page so the playhead stays visible
        self.update()

    def set_selection(self, sel: Selection):
        self.sel = sel
        self.selection_changed.emit(sel)
        self.update()

    # ---------- track header controls ----------
    def _knob_value(self, kind: str, r: QRectF, x: float) -> float:
        f = float(np.clip((x - r.left()) / r.width(), 0.0, 1.0))
        if kind == "pan":
            v = round(f * 2 - 1, 2)
            return 0.0 if abs(v) < 0.04 else v                 # snap to centre
        v = round(GAIN_MIN + f * (GAIN_MAX - GAIN_MIN), 1)
        return 0.0 if abs(v) < 0.4 else v                      # snap to 0 dB

    def _header_press(self, x, y, double=False) -> bool:
        i = self.track_at(y)
        if i is None:
            return False
        tr = self.project.tracks[i]
        for kind, r in self.header_parts(i).items():
            if not r.adjusted(-2, -3, 2, 3).contains(QPointF(x, y)):
                continue
            if kind in ("mute", "solo"):
                if not double:
                    self.track_mix.emit(tr.id, {kind: not getattr(tr, kind)}, True)
            elif double:
                self.track_mix.emit(tr.id, {kind: 0.0}, True)
            else:
                self._knob = (tr.id, kind, r)
                self.track_mix.emit(tr.id, {kind: self._knob_value(kind, r, x)}, False)
            return True
        return False

    # ---------- input ----------
    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton or self.project is None:
            return
        x, y = e.position().x(), e.position().y()
        if x < HEADER:
            if self._header_press(x, y):
                return
            i = self.track_at(y)
            if i is not None:   # click a track header: select the whole track
                tr = self.project.tracks[i]
                self.set_selection(Selection(0, max(tr.end, 1), (tr.id,)))
            return
        s = self.s_of(x)
        on_line = self.playhead is not None and abs(x - self.x_of(self.playhead)) <= 6
        if y < RULER or on_line:        # ruler click = position (as before); the line / handle or ruler can be dragged
            if y < RULER:
                self.seek_requested.emit(s)
            self._scrub = [x, False]
            self.setCursor(Qt.SizeHorCursor)
            return
        i = self.track_at(y)
        self._drag = (s, i if i is not None else 0, x)

    def mouseMoveEvent(self, e):
        if self._knob is not None:
            tid, kind, r = self._knob
            self.track_mix.emit(tid, {kind: self._knob_value(kind, r, e.position().x())}, False)
            return
        if self._scrub is not None:
            x = e.position().x()
            if self._scrub[1] or abs(x - self._scrub[0]) >= 3:
                self._scrub[1] = True
                self.scrub.emit(max(0, self.s_of(x)), False)
            return
        if not self._drag or self.project is None:
            return
        s0, i0, _ = self._drag
        x, y = e.position().x(), e.position().y()
        s1 = self.s_of(x)
        i1 = self.track_at(max(RULER, y))
        i1 = i0 if i1 is None else i1
        lo, hi = sorted((i0, i1))
        a, b = sorted((s0, s1))
        self.set_selection(Selection(a, b, tuple(t.id for t in self.project.tracks[lo:hi + 1])))

    def mouseReleaseEvent(self, e):
        if self._knob is not None:
            tid, kind, r = self._knob
            self._knob = None
            self.track_mix.emit(tid, {kind: self._knob_value(kind, r, e.position().x())}, True)
            return
        if self._scrub is not None:
            moved, self._scrub = self._scrub[1], None
            self.unsetCursor()
            if moved:
                self.scrub.emit(max(0, self.s_of(e.position().x())), True)
            return
        if not self._drag or self.project is None:
            return
        s0, i0, x0 = self._drag
        self._drag = None
        if abs(e.position().x() - x0) < 3:         # a click, not a drag
            self.cursor_pos = s0
            self.set_selection(Selection(s0, s0, (self.project.tracks[i0].id,)))
            self.seek_requested.emit(s0)

    def mouseDoubleClickEvent(self, e):
        if self.project is None:
            return
        x, y = e.position().x(), e.position().y()
        if x < HEADER:
            self._header_press(x, y, double=True)
            return
        i = self.track_at(y)
        if i is None:
            return
        s = self.s_of(x)
        tr = self.project.tracks[i]
        c = next((c for c in tr.clips if c.position <= s < c.end), None)
        if c:
            self.set_selection(Selection(c.position, c.end, (tr.id,)))

    def wheelEvent(self, e):
        d = e.angleDelta().y() or e.angleDelta().x()
        m = e.modifiers()
        if m & Qt.ControlModifier and m & Qt.ShiftModifier:
            self.vzoom(1.15 if d > 0 else 1 / 1.15)
        elif m & Qt.ControlModifier:
            self.zoom(1.25 if d > 0 else 0.8, e.position().x())
        else:
            self.scroll_to(self.x0 - d / 120 * self.visible_samples * 0.1)
        e.accept()

    # ---------- painting ----------
    def paintEvent(self, _):
        c = theme.colors(self.theme_name())
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing, False)
        w, h = self.width(), self.height()
        p.fillRect(self.rect(), QColor(c["wave_bg"]))
        if self.project is not None:
            for i, tr in enumerate(self.project.tracks):
                self._paint_lane(p, c, i, tr)
        self._paint_selection(p, c)
        self._paint_ruler(p, c, w)
        if self.playhead is not None:
            x = self.x_of(self.playhead)
            if x >= HEADER:
                p.setPen(QPen(QColor(c["playhead"]), 1.5))
                p.drawLine(QPointF(x, RULER), QPointF(x, h))
                p.setRenderHint(QPainter.Antialiasing, True)
                p.setPen(Qt.NoPen); p.setBrush(QColor(c["playhead"]))
                p.drawPolygon(QPolygonF([QPointF(x - 6, RULER - 10), QPointF(x + 6, RULER - 10), QPointF(x, RULER)]))
        p.end()

    def _paint_selection(self, p, c):
        if not self.sel.tracks or self.project is None:
            return
        ids = [t.id for t in self.project.tracks]
        xa, xb = self.x_of(self.sel.a), self.x_of(self.sel.b)
        edge = QColor(c["selection"])
        for tid in self.sel.tracks:
            if tid not in ids:
                continue
            r = self.lane_rect(ids.index(tid))
            if not self.sel.empty:
                sc = QColor(c["selection"]); sc.setAlpha(55)
                left = max(xa, HEADER)
                p.fillRect(QRectF(left, r.top(), max(0, xb - left), r.height()), sc)
                p.setPen(QPen(edge, 1))
                for x in (xa, xb):
                    if x >= HEADER:
                        p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            elif xa >= HEADER:
                p.setPen(QPen(QColor(c["text"]), 1, Qt.DashLine))
                p.drawLine(QPointF(xa, r.top()), QPointF(xa, r.bottom()))

    def _paint_ruler(self, p, c, w):
        p.fillRect(QRectF(0, 0, w, RULER), QColor(c["sunken"]))
        p.setPen(QColor(c["border"]))
        p.drawLine(QPointF(0, RULER - 0.5), QPointF(w, RULER - 0.5))
        if not self.sel.empty:                                  # selection band on the ruler
            xa, xb = max(self.x_of(self.sel.a), HEADER), self.x_of(self.sel.b)
            if xb > xa:
                sc = QColor(c["selection"]); sc.setAlpha(90)
                p.fillRect(QRectF(xa, RULER - 6, xb - xa, 6), sc)
        p.setFont(QFont("Cascadia Mono", 8))
        span_s = self.visible_samples / SR
        step = next((s for s in (0.01, 0.05, 0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600)
                     if span_s / s <= max(4, (w - HEADER) / 100)), 1200)
        t = np.floor(self.x0 / SR / step) * step
        while True:
            x = self.x_of(t * SR)
            if x > w:
                break
            if x >= HEADER:
                p.setPen(QColor(c["text2"]))
                p.drawLine(QPointF(x, RULER - 12), QPointF(x, RULER))
                if step < 1:
                    lab = f"{int(t // 60)}:{t % 60:05.2f}"
                else:
                    lab = f"{int(t // 3600)}:{int(t % 3600 // 60):02d}:{int(t % 60):02d}" if t >= 3600 else \
                        f"{int(t // 60)}:{int(round(t % 60)):02d}"
                p.setPen(QColor(c["text"]))
                p.drawText(QPointF(x + 3, RULER - 14), lab)
                p.setPen(QColor(c["text2"]))
                for k in range(1, 10):
                    xm = self.x_of((t + step * k / 10) * SR)
                    p.drawLine(QPointF(xm, RULER - (6 if k == 5 else 3)), QPointF(xm, RULER))
            t += step
        p.fillRect(QRectF(0, 0, HEADER, RULER), QColor(c["panel"]))
        p.setPen(QColor(c["border"]))
        p.drawLine(QPointF(HEADER - 0.5, 0), QPointF(HEADER - 0.5, RULER))
        p.setPen(QColor(c["text2"]))
        p.drawText(QRectF(10, 0, HEADER - 16, RULER), Qt.AlignVCenter | Qt.AlignLeft, fmt_time(int(self.x0))[3:])

    def _paint_header(self, p, c, i, tr, top):
        p.fillRect(QRectF(0, top, HEADER - 1, self.lane), QColor(c["panel"]))
        p.fillRect(QRectF(0, top, 3, self.lane), QColor(c["accent"] if i == 0 else c["border"]))
        p.setPen(QColor(c["border"]))
        p.drawLine(QPointF(HEADER - 0.5, top), QPointF(HEADER - 0.5, top + self.lane))
        f = QFont("Segoe UI", 9); f.setBold(True)
        p.setFont(f)
        p.setPen(QColor(c["text"]))
        fm = p.fontMetrics()
        p.drawText(QRectF(10, top + 4, HEADER - 16, 18), Qt.AlignVCenter | Qt.AlignLeft,
                   fm.elidedText(tr.name, Qt.ElideRight, HEADER - 20))
        parts = self.header_parts(i)
        p.setFont(QFont("Segoe UI", 8, QFont.Bold))
        p.setRenderHint(QPainter.Antialiasing, True)
        for kind, label, on_col in (("mute", "M", c["warn"]), ("solo", "S", c["accent"])):
            r = parts[kind]
            on = getattr(tr, kind)
            p.setPen(QPen(QColor(on_col if on else c["border"]), 1))
            p.setBrush(QColor(on_col) if on else QColor(c["raised"]))
            p.drawRoundedRect(r, 3, 3)
            p.setPen(QColor(c["on_accent"] if on else c["text2"]))
            p.drawText(r, Qt.AlignCenter, label)
        p.setPen(QColor(c["text2"])); p.setFont(QFont("Segoe UI", 8))
        p.drawText(QRectF(66, top + 26, HEADER - 70, 19), Qt.AlignVCenter | Qt.AlignLeft,
                   f"{len(tr.clips)} clip{'s' if len(tr.clips) != 1 else ''}")
        for kind in ("gain_db", "pan"):
            if kind not in parts:
                continue
            r = parts[kind]
            v = getattr(tr, kind)
            if kind == "gain_db":
                f = (v - GAIN_MIN) / (GAIN_MAX - GAIN_MIN); zero = (0 - GAIN_MIN) / (GAIN_MAX - GAIN_MIN)
                txt = f"{v:+.1f} dB"
            else:
                f = (v + 1) / 2; zero = 0.5
                txt = fmt_pan(v)
            p.setPen(Qt.NoPen); p.setBrush(QColor(c["sunken"]))
            p.drawRoundedRect(QRectF(r.left(), r.center().y() - 2, r.width(), 4), 2, 2)
            xz, xv = r.left() + zero * r.width(), r.left() + f * r.width()
            p.setBrush(QColor(c["accent"]))
            p.drawRect(QRectF(min(xz, xv), r.center().y() - 2, abs(xv - xz), 4))
            p.setPen(QPen(QColor(c["border"]), 1))
            p.drawLine(QPointF(xz, r.top() + 1), QPointF(xz, r.bottom() - 1))
            p.setPen(Qt.NoPen); p.setBrush(QColor(c["text"]))
            p.drawEllipse(QPointF(xv, r.center().y()), 5, 5)
            p.setPen(QColor(c["text2"]))
            p.drawText(QRectF(r.right() + 6, r.top() - 3, HEADER - r.right() - 8, r.height() + 6),
                       Qt.AlignVCenter | Qt.AlignLeft, txt)
        p.setRenderHint(QPainter.Antialiasing, False)

    def _paint_lane(self, p, c, i, tr):
        r = self.lane_rect(i)
        self._paint_header(p, c, i, tr, r.top())
        p.fillRect(r, QColor(c["lane"] if i % 2 == 0 else c["lane_alt"]))
        silent = tr.mute or (any(t.solo for t in self.project.tracks) and not tr.solo)
        if not tr.clips:
            p.setPen(QColor(c["text2"]))
            p.setFont(QFont("Segoe UI", 9))
            p.drawText(r.adjusted(14, 0, 0, 0), Qt.AlignVCenter,
                       "Generated sentences appear here" if i == 0 else
                       "Empty — Record (R) or File › Import Audio…" if i == 1 else "Empty track")
            return
        vis_a, vis_b = self.x0, self.x0 + self.visible_samples
        for cl in tr.clips:
            if cl.end <= vis_a or cl.position >= vis_b:
                continue
            x1, x2 = max(self.x_of(cl.position), HEADER), min(self.x_of(cl.end), self.width())
            cr = QRectF(x1, r.top() + 1, max(1.0, x2 - x1), r.height() - 2)
            p.fillRect(cr, QColor(c["panel"]))
            head = QRectF(cr.left(), cr.top(), cr.width(), CLIP_HEAD)
            p.fillRect(head, QColor(c["clip_head"]))
            body = cr.adjusted(0, CLIP_HEAD, 0, 0)
            self._paint_wave(p, c, cl, body, silent)
            p.setBrush(Qt.NoBrush)
            p.setPen(QPen(QColor(c["border"]), 1))
            p.drawRect(cr)
            if cl.label and cr.width() > 28:
                p.setFont(QFont("Segoe UI", 8))
                fm = p.fontMetrics()
                p.setPen(QColor(c["text"]))
                p.drawText(head.adjusted(5, 0, -4, 0), Qt.AlignVCenter | Qt.AlignLeft,
                           fm.elidedText(cl.label, Qt.ElideRight, int(head.width()) - 10))

    def _paint_wave(self, p, c, cl, cr, silent=False):
        mid, half = cr.center().y(), cr.height() / 2 - 3
        pk = self.peaks(cl.source)
        guide = QColor(c["border"])
        p.setPen(QPen(guide, 1, Qt.DotLine))                     # -6 dBFS guides
        for g in (0.5012, -0.5012):
            p.drawLine(QPointF(cr.left(), mid - g * half), QPointF(cr.right(), mid - g * half))
        if pk is None:
            p.setPen(QPen(QColor(c["text2"]), 1))
            p.drawLine(QPointF(cr.left(), mid), QPointF(cr.right(), mid))
            p.drawText(cr.adjusted(6, 0, 0, -4), Qt.AlignBottom | Qt.AlignLeft, "analysing…")
            return
        width = int(cr.width())
        if width <= 0:
            return
        s0 = cl.src_in + max(0.0, self.x0 + (cr.left() - HEADER) * self.spp - cl.position)
        mn, mx = pk.envelope(s0, self.spp, width)
        end_px = int(min(width, (cl.src_out - s0) / self.spp))      # don't draw past the clip's src_out
        mn, mx = mn[:end_px] * cl.gain, mx[:end_px] * cl.gain
        if not len(mn):
            return
        xs = cr.left() + np.arange(len(mn)) + 0.5
        top = [QPointF(x, mid - min(1.0, v) * half) for x, v in zip(xs, mx)]
        bot = [QPointF(x, mid - max(-1.0, v) * half) for x, v in zip(xs[::-1], mn[::-1])]
        fill = QColor(c["disabled"] if silent else c["wave"])
        p.setRenderHint(QPainter.Antialiasing, True)
        p.setPen(QPen(QColor(c["disabled"] if silent else c["wave_edge"]), 0.6))
        p.setBrush(fill)
        p.drawPolygon(QPolygonF(top + bot))
        p.setRenderHint(QPainter.Antialiasing, False)
        p.setPen(QPen(fill, 1))
        p.drawLine(QPointF(cr.left(), mid), QPointF(cr.left() + len(mn), mid))


class TimelineView(QWidget):
    """Canvas + horizontal scrollbar, kept in sync."""

    def __init__(self, theme_name, peaks):
        super().__init__()
        self.canvas = TimelineCanvas(theme_name, peaks)
        self.hbar = QScrollBar(Qt.Horizontal)
        v = QVBoxLayout(self); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
        self.area = QScrollArea()                 # vertical scrolling when tracks are taller than the window
        self.area.setWidget(self.canvas); self.area.setWidgetResizable(True)
        self.area.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); self.area.setFrameShape(QFrame.NoFrame)
        v.addWidget(self.area, 1)
        row = QHBoxLayout(); row.setContentsMargins(HEADER, 0, 0, 0); row.addWidget(self.hbar)
        v.addLayout(row)
        self._sync = False
        self.canvas.view_changed.connect(self._update_bar)
        self.hbar.valueChanged.connect(self._bar_moved)

    def _update_bar(self):
        cv = self.canvas
        self._sync = True
        page = int(cv.visible_samples / cv.spp)
        total = int(max(cv.total_samples(), cv.x0 + cv.visible_samples) / cv.spp)
        self.hbar.setRange(0, max(0, total - page))
        self.hbar.setPageStep(page)
        self.hbar.setSingleStep(max(1, page // 20))
        self.hbar.setValue(int(cv.x0 / cv.spp))
        self._sync = False

    def _bar_moved(self, v):
        if not self._sync:
            self.canvas.scroll_to(v * self.canvas.spp)

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self._update_bar()
