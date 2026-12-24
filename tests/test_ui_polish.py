"""Phase 6K-B usability checks: small displays, shortcuts, master-project protection, global progress meter."""
import shutil
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def win(qtbot):
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.settings import AppSettings
    d = ROOT / "cache" / "tmp" / "ui_polish"
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    s = AppSettings(d / "s.ini"); s.set("paths/projects", str(d / "projects"))
    w = MainWindow(s, start_worker=False); qtbot.addWidget(w)
    yield w
    w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close()


def test_fits_small_scaled_displays_and_no_shortcut_conflicts(win):
    from PySide6.QtGui import QAction
    from PySide6.QtWidgets import QScrollArea
    m = win.minimumSizeHint()
    assert m.width() <= 1093 and m.height() <= 614          # 1366x768 at 125 % (and 1920x1080 at 175 %)
    for name in ("Final Studio", "Mastering", "Speech to Text"):
        tab = win.right_tabs.widget([win.right_tabs.tabText(i) for i in range(win.right_tabs.count())].index(name))
        assert isinstance(tab, QScrollArea)                  # scrolls vertically instead of overflowing
    keys = Counter(k.toString() for a in win.findChildren(QAction) for k in a.shortcuts() if not k.isEmpty()
                   for _ in [a] if a.text())
    owners = {}
    for a in win.findChildren(QAction):
        for k in a.shortcuts():
            owners.setdefault(k.toString(), set()).add(a.text().replace("&", ""))
    assert not {k: v for k, v in owners.items() if k and len(v) > 1}, owners
    assert keys


def test_master_project_is_protected_from_regeneration(win, monkeypatch):
    import dataclasses
    from PySide6.QtWidgets import QMessageBox
    from zerovoice.project.model import Section
    calls, asked = [], []
    monkeypatch.setattr(win.gen, "generate", lambda *a, **k: calls.append("generate"))
    monkeypatch.setattr(win.gen, "new_take", lambda *a, **k: calls.append("new_take"))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    win.script.setPlainText("Hello there.")
    monkeypatch.setattr(win.generate_btn, "isEnabled", lambda: True)
    win.generate(); win._new_take([0])
    assert calls == ["generate", "new_take"]                 # ordinary projects: unchanged behaviour
    win.editor.set_project(dataclasses.replace(win.editor.project, sections=(Section("SEC001", "Intro"),)))
    monkeypatch.setattr(QMessageBox, "exec", lambda self: asked.append(self.text()))     # closed: Cancel
    calls.clear(); win.generate(); win._new_take([0])
    assert not calls and len(asked) == 2 and "assembled master project with 1 section" in asked[0]

    def replace(self):
        asked.append(self.text())
        next(b for b in self.buttons() if b.text() == "Replace sections").click()
    monkeypatch.setattr(QMessageBox, "exec", replace)
    win.generate(); assert calls == ["generate"]             # only after explicit confirmation


def test_new_jobs_use_the_global_progress_meter(win):
    win.show(); p = win.stt_panel
    p._busy(True, "Preparing the audio…")
    assert win.gen_progress.isVisible() and win.gen_progress.format().startswith("Speech to Text: Preparing")
    win._busy_meter(True, "Speech to Text: Transcribing… 40%")
    assert "40%" in win.gen_progress.format()                 # running text updates
    p._busy(False, "done")
    assert not win.gen_progress.isVisible()
