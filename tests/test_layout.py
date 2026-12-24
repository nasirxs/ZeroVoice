"""Rendered-layout checks: the real main window at common screen sizes and Windows display scales.

Each size/scale runs tests/layout_probe.py in its own process (Qt reads QT_SCALE_FACTOR at start-up) and checks that
every essential control is on screen, no toolbar overflows into a ">>" menu and Voice Expert never scrolls sideways.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "cache" / "tmp" / "layout"

CASES = [  # window size in physical pixels (maximised, taskbar excluded), Windows scale, mode
    (1366, 728, 1.0, "expert"), (1366, 728, 1.25, "expert"), (1366, 728, 1.0, "beginner"),
    (1920, 1032, 1.0, "expert"), (1920, 1032, 1.25, "expert"), (1920, 1032, 1.5, "expert"),
    (2560, 1392, 1.5, "expert"), (2560, 1392, 1.25, "expert"),
]


@pytest.mark.parametrize("w,h,scale,mode", CASES, ids=[f"{c[0]}x{c[1]}@{c[2]}-{c[3]}" for c in CASES])
def test_rendered_layout_fits(w, h, scale, mode):
    OUT.mkdir(parents=True, exist_ok=True)
    js = OUT / f"t_{w}x{h}_{scale}_{mode}.json"
    shot = OUT / f"t_{w}x{h}_{scale}_{mode}.png"
    r = subprocess.run([sys.executable, "-I", str(ROOT / "tests" / "layout_probe.py"), str(w), str(h), str(scale),
                        str(js), str(shot), mode], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    rep = json.loads(js.read_text(encoding="utf-8"))
    lw, lh = round(w / scale), round(h / scale)
    if rep["window_logical"] != [lw, lh]:
        pytest.skip(f"this monitor cannot show a {lw}x{lh} logical window (got {rep['window_logical']})")
    assert rep["min_window"][0] <= lw and rep["min_window"][1] <= lh, rep      # the window fits the screen
    assert rep["hidden_essential"] == [], rep
    assert rep["toolbars_overflowing"] == [], rep
    assert rep["expert_hscroll"] is False, rep
    assert rep["timeline_h"] >= 200 and rep["script_h"] >= 100, rep
    assert len(rep["toolbar_rows"]) <= (3 if mode == "beginner" else 2), rep


def test_bottom_collapse_side_toggles_and_layout_memory(qtbot, tmp_path):
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.settings import AppSettings
    from PySide6.QtWidgets import QStackedWidget

    s = AppSettings(tmp_path / "s.ini"); s.set("paths/projects", str(tmp_path / "p"))
    w = MainWindow(s, start_worker=False); qtbot.addWidget(w); w.resize(1366, 728); w.show()
    qtbot.waitExposed(w)
    stack = w.bottom_tabs.findChild(QStackedWidget)
    assert w.dock_bottom.height() <= 170                                        # compact by default
    w.b_collapse.click(); qtbot.wait(50)
    assert w._bottom_collapsed and not stack.isVisible() and w.dock_bottom.height() < 90
    assert w.bottom_tabs.tabBar().isVisible() and "Expand" in w.b_collapse.text()
    tl_collapsed = w.editor.view.height()
    w.bottom_tabs.tabBarClicked.emit(1); qtbot.wait(50)                         # clicking a tab expands
    assert not w._bottom_collapsed and stack.isVisible()
    w.b_collapse.click(); qtbot.wait(50)
    # visible side-panel toggles in the toolbar, with shortcuts
    for d in (w.dock_voice, w.dock_right, w.dock_bottom):
        act = d.toggleViewAction()
        assert any(act in tb.actions() for tb in w.findChildren(type(w.steps_bar))), d.objectName()
        assert not act.icon().isNull() and act.shortcut().toString()
    w.dock_voice.toggleViewAction().trigger(); qtbot.wait(20)
    assert not w.dock_voice.isVisible()
    w.dock_voice.toggleViewAction().trigger(); qtbot.wait(20)
    assert w.dock_voice.isVisible()
    # collapsed state is remembered; reset layout expands it again
    w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close()
    w2 = MainWindow(s, start_worker=False); qtbot.addWidget(w2); w2.resize(1366, 728); w2.show(); qtbot.wait(50)
    assert w2._bottom_collapsed
    w2.a["reset_layout"].trigger(); qtbot.wait(50)
    assert not w2._bottom_collapsed
    assert tl_collapsed > 0
    w2.editor.undo.setClean(); w2.bridge._expect_exit = True; w2.close()
