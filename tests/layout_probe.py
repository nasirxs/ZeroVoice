"""Render the real main window at a given window size and Windows display scale and report layout problems.

Usage (one process per scale factor, because Qt reads QT_SCALE_FACTOR at start):
    envs\\app\\Scripts\\python.exe -I tests\\layout_probe.py WIDTH HEIGHT SCALE OUT_JSON [SHOT.png] [beginner]
WIDTH x HEIGHT is the window size in physical pixels (e.g. a maximised window on a 1366x768 screen ~ 1366x728).
"""
import json
import os
import sys
from pathlib import Path

W, H, SCALE, OUT = int(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
SHOT = Path(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] != "-" else None
MODE = sys.argv[6] if len(sys.argv) > 6 else "expert"
os.environ["QT_SCALE_FACTOR"] = str(SCALE)
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QGuiApplication  # noqa: E402

QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
from PySide6.QtWidgets import QApplication, QToolBar, QToolButton  # noqa: E402

app = QApplication([])
from zerovoice.app.mainwindow import MainWindow  # noqa: E402
from zerovoice.app.session import Session  # noqa: E402
from zerovoice.app.settings import AppSettings  # noqa: E402
from zerovoice.project.model import Clip  # noqa: E402

Session.confirm_discard = lambda self, what: True
tmp = ROOT / "cache" / "tmp" / "layout"
tmp.mkdir(parents=True, exist_ok=True)
ini = tmp / f"s_{W}x{H}_{SCALE}.ini"
ini.unlink(missing_ok=True)
s = AppSettings(ini); s.set("paths/projects", str(tmp / "p")); s.set("ui/mode", MODE)
w = MainWindow(s, start_worker=False)
w.editor.sources.folder = tmp / "tl"
lw, lh = round(W / SCALE), round(H / SCALE)
w.resize(lw, lh); w.show()
t = np.arange(48000 * 4) / 48000
k = w.editor.sources.add_array(np.stack([np.sin(2 * np.pi * 2 * t) * 0.4] * 2, 1).astype(np.float32))
p = w.editor.project
w.editor.set_project(p.with_track(p.tracks[0].with_clips([Clip(k, 0, 48000 * 4, 0, label="Sentence 1", id="unit0")])))
w.script.setPlainText("Welcome back to the show. Today we keep it short and useful, with three quick ideas.")
for _ in range(60):
    app.processEvents()

ESSENTIAL = ["play", "stop_play", "record", "skip_start", "skip_end", "gen_all", "stop", "insp_all", "master_now",
             "export", "undo", "redo", "save", "open", "import"]
hidden = []
for k in ESSENTIAL:
    a = w.a[k]
    ok = False
    for tb in w.findChildren(QToolBar):
        if not tb.isVisible():
            continue
        btn = tb.widgetForAction(a) if a in tb.actions() else None
        if btn is None:                         # placed as a widget (production buttons)
            btn = next((b for b in tb.findChildren(QToolButton) if b.defaultAction() is a), None)
        if btn is not None and btn.isVisible():
            r = btn.geometry()
            ok = ok or (r.right() <= tb.width() and r.left() >= 0)
    if not ok:
        hidden.append(k)
ext = [tb.objectName() for tb in w.findChildren(QToolBar)
       if any(b.objectName() == "qt_toolbar_ext_button" and b.isVisible() for b in tb.findChildren(QToolButton))]
sa = w.expert.findChild(type(w.expert.layout().itemAt(0).widget()))
expert_hscroll = sa.horizontalScrollBar().isVisible() if sa else None
inner = sa.widget() if sa else None
rep = {
    "window_logical": [w.width(), w.height()], "scale": SCALE, "mode": MODE,
    "hidden_essential": hidden, "toolbars_overflowing": ext,
    "expert_hscroll": expert_hscroll,
    "expert_inner_vs_viewport": [inner.width(), sa.viewport().width()] if sa else None,
    "timeline_h": w.editor.view.height(), "script_h": w.script.height(),
    "bottom_h": w.dock_bottom.height() if w.dock_bottom.isVisible() else 0,
    "min_window": [w.minimumSizeHint().width(), w.minimumSizeHint().height()],
    "min_docks": {d.objectName(): [d.minimumSizeHint().width(), d.minimumSizeHint().height()]
                  for d in (w.dock_voice, w.dock_right, w.dock_bottom)},
    "min_central": [w.centralWidget().minimumSizeHint().width(), w.centralWidget().minimumSizeHint().height()],
    "toolbar_rows": sorted({tb.y() for tb in w.findChildren(QToolBar) if tb.isVisible()}),
}
OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
if SHOT:
    w.grab().save(str(SHOT))
w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close()
