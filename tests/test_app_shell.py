"""M2 app shell tests (pytest + pytest-qt, envs\\app). Uses the real engine worker; no model is loaded.

Run: envs\\app\\Scripts\\python.exe -I -m pytest tests\\test_app_shell.py -q
"""
import subprocess
import sys
import time
from pathlib import Path

import psutil
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zerovoice.app.mainwindow import MainWindow  # noqa: E402
from zerovoice.app.settings import AppSettings  # noqa: E402


@pytest.fixture
def settings(tmp_path):
    s = AppSettings(tmp_path / "zv.ini")
    s.set("paths/projects", str(tmp_path / "projects"))   # never record or export into the real projects folder
    return s


@pytest.fixture
def win(qtbot, settings):
    w = MainWindow(settings, start_worker=False)
    qtbot.addWidget(w)
    w.show()
    yield w
    w.bridge._expect_exit = True
    w.close()


def tree_alive(pid):
    try:
        p = psutil.Process(pid)
        return [p, *p.children(recursive=True)]
    except psutil.NoSuchProcess:
        return []


def test_no_torch_in_ui_process(win):
    assert "torch" not in sys.modules


def test_menus_and_later_features_disabled(win):
    titles = [a.text().replace("&", "") for a in win.menuBar().actions()]
    assert titles == ["File", "Edit", "View", "Generate", "Audio", "Inspect", "Tracks", "Tools", "Help"]
    assert not win.a["gen_all"].isEnabled() and "Engine" in win.generate_btn.toolTip()   # no worker yet
    assert win.a["open"].isEnabled() and win.a["save"].isEnabled()                    # M6: real
    assert not win.a["insp_all"].isEnabled() and not win.a["regen"].isEnabled()      # nothing to inspect yet
    # Phase 6A: unavailable actions are disabled (empty timeline: nothing to play, master, export or compare)
    for k in ("export", "play", "master_now", "ab", "rm_track"):
        assert not win.a[k].isEnabled(), k
    assert win.a["add_track"].isEnabled() and win.a["import"].isEnabled() and win.a["record"].isEnabled()
    assert win.a["prefs"].isEnabled() and win.a["restart"].isEnabled()
    assert not win.generate_btn.isEnabled()


def test_theme_switch_persists(win, settings):
    win.set_theme("light")
    assert settings.get("ui/theme") == "light" and win.a["theme_light"].isChecked()
    from PySide6.QtWidgets import QApplication
    from PySide6.QtGui import QPalette
    from zerovoice.app import theme
    assert QApplication.instance().palette().color(QPalette.Window).name().upper() == theme.THEMES["light"]["window"]
    win.set_theme("dark")
    assert QApplication.instance().palette().color(QPalette.Window).name().upper() == theme.THEMES["dark"]["window"]


def test_beginner_mode_hides_expert_ui(win, settings):
    win.set_mode("beginner")
    assert settings.get("ui/mode") == "beginner"
    assert not win.right_tabs.isTabVisible(0) and not win.a["split"].isVisible()
    assert win.steps_action.isVisible()
    win.set_mode("expert")
    assert win.right_tabs.isTabVisible(0) and win.a["split"].isVisible() and not win.steps_action.isVisible()


def test_settings_defaults_and_types(settings):
    assert settings.get("engine/idle_unload_min") == 10 and settings.get("engine/stock_fallback") is False
    settings.set("engine/stock_fallback", True)
    assert settings.get("engine/stock_fallback") is True
    with pytest.raises(KeyError):
        settings.set("nope", 1)


def test_layout_state_restored(qtbot, settings):
    w = MainWindow(settings, start_worker=False); qtbot.addWidget(w); w.show()
    w.dock_right.hide(); w.close()
    w2 = MainWindow(settings, start_worker=False); qtbot.addWidget(w2); w2.show()
    assert not w2.dock_right.isVisible()
    w2.reset_layout()
    assert w2.dock_right.isVisible()
    w2.close()


def test_worker_lifecycle(qtbot, settings):
    """Real worker: starts contained, voices/presets arrive, UI stays responsive, hard cancel restarts,
    shutdown leaves no process behind."""
    w = MainWindow(settings, start_worker=True); qtbot.addWidget(w); w.show()
    from conftest import HAVE_PRIVATE_VOICE as private
    qtbot.waitUntil(lambda: bool((w.voices or not private) and w.presets), timeout=60000)
    hello = w.bridge.hello
    assert hello["contained"] is True and hello["protocol"] == 1
    ids = [v["id"] for v in w.voices]
    # Protected identities must be present; the approved library may grow (6L-6M), so no exact total count.
    assert len(ids) == len(set(ids)), ids
    if private:
        assert "owner/owner_signature" in ids and all(i.startswith("owner/") for i in ids), ids
        assert set(w.presets) == {"signature_podcast_pro", "signature_viral_hook"}
        assert w.voice_combo.currentData() == "owner/owner_signature" and "consent" in w.consent_label.text()
    else:                                       # public checkout: factory presets, no voice until one is created
        assert set(w.presets) == {"podcast_pro", "viral_hook"}
    assert w.bridge.state == "idle" and "ready" in w.monitor.engine.text()
    assert w.queue.rowCount() >= 2
    qtbot.waitUntil(lambda: w.monitor.vram.text() != "VRAM –", timeout=15000)   # heartbeat reached the status bar
    assert w.max_latency_ms < 150, w.max_latency_ms

    pid1 = hello["pid"]
    w.bridge.hard_cancel()
    qtbot.waitUntil(lambda: w.bridge.hello is not None and w.bridge.hello["pid"] != pid1, timeout=60000)
    assert not tree_alive(pid1)
    pid2 = w.bridge.hello["pid"]
    w.close()
    time.sleep(0.5)
    assert not tree_alive(pid2)


def test_unexpected_worker_exit_shows_crashed(qtbot, settings):
    w = MainWindow(settings, start_worker=True); qtbot.addWidget(w); w.show()
    qtbot.waitUntil(lambda: w.bridge.hello is not None, timeout=60000)
    psutil.Process(w.bridge.hello["pid"]).kill()
    qtbot.waitUntil(lambda: w.bridge.state == "crashed", timeout=15000)
    assert "unexpectedly" in w.monitor.engine.text()
    w.restart_engine()
    qtbot.waitUntil(lambda: w.bridge.state == "idle", timeout=60000)
    w.close()


def test_launcher_no_console_smoke(tmp_path):
    """The shortcut target (pythonw + zero_voice.pyw) starts the app, reaches the worker, and exits cleanly."""
    out = tmp_path / "smoke.json"
    pyw = ROOT / "envs" / "app" / "Scripts" / "pythonw.exe"
    r = subprocess.run([str(pyw), "-I", str(ROOT / "scripts" / "zero_voice.pyw"), "--smoke-test", str(out),
                        "--settings", str(tmp_path / "s.ini")], timeout=120)
    import json
    rep = json.loads(out.read_text(encoding="utf-8"))
    assert r.returncode == 0 and "error" not in rep, rep
    assert rep["hello"]["contained"] and rep["window_shown_s"] < 5 and rep["worker_ready_s"] < 30
    time.sleep(0.5)
    assert not tree_alive(rep["hello"]["pid"])


def zv_workers():
    return [p for p in psutil.process_iter(["cmdline"]) if any("zv_worker" in (c or "") for c in (p.info["cmdline"] or []))]


def test_rapid_restarts_leave_one_worker(qtbot, settings):
    """Review fix: restarts while a start is still pending must not leave untracked workers behind."""
    w = MainWindow(settings, start_worker=True); qtbot.addWidget(w); w.show()
    stale = []
    t = time.perf_counter()
    for _ in range(3):
        w.bridge.restart()
    assert time.perf_counter() - t < 0.2          # GUI thread never waits for kills/starts
    qtbot.waitUntil(lambda: w.bridge.state == "idle", timeout=60000)
    qtbot.wait(3000)                              # let retired clients finish aborting
    pid = w.bridge.hello["pid"]
    live = {p.pid for p in zv_workers()}
    assert pid in live and len(live) <= 2, live   # venv launcher + interpreter of the current worker only
    assert live <= {pid, psutil.Process(pid).ppid()}, live   # the interpreter and its venv launcher
    w.close()
    qtbot.wait(500)
    assert not zv_workers()


def test_close_during_job_is_immediate(qtbot, settings):
    """Review fix: closing while a job runs hides at once and kills the tree without a multi-second freeze."""
    w = MainWindow(settings, start_worker=True); qtbot.addWidget(w); w.show()
    qtbot.waitUntil(lambda: w.bridge.ready, timeout=60000)
    w.bridge.submit("load")
    qtbot.waitUntil(lambda: w.bridge.state == "loading", timeout=15000)
    t = time.perf_counter(); w.close(); dt = time.perf_counter() - t
    assert dt < 1.0, dt
    qtbot.wait(500)
    assert not zv_workers()


def test_close_idle_is_graceful(qtbot, settings):
    w = MainWindow(settings, start_worker=True); qtbot.addWidget(w); w.show()
    from conftest import HAVE_PRIVATE_VOICE as private
    qtbot.waitUntil(lambda: bool((w.voices or not private) and w.presets), timeout=60000)
    c = w.bridge.client
    t = time.perf_counter(); w.close(); dt = time.perf_counter() - t
    assert dt < 2.5 and c.p.returncode == 0, (dt, c.p.returncode)   # shutdown op honoured, no kill needed
    assert not zv_workers()


def test_regeneration_limits_are_remembered(qtbot, settings):
    from zerovoice.app.mainwindow import MainWindow
    w = MainWindow(settings, start_worker=False); qtbot.addWidget(w)
    assert w.expert.regen_bounds() == {"max_attempts": 3, "max_total": 8, "max_errors": 0}
    w.expert.regen["max_total"].setValue(5); w.expert.regen["max_errors"].setValue(1)
    w.bridge._expect_exit = True; w.close()
    w2 = MainWindow(settings, start_worker=False); qtbot.addWidget(w2)
    assert w2.expert.regen_bounds() == {"max_attempts": 3, "max_total": 5, "max_errors": 1}
    w2.bridge._expect_exit = True; w2.close()


def test_beginner_steps_guide_and_mode_switch_keeps_project(qtbot, win):
    import numpy as np
    from zerovoice.app.audio.recorder import Recorder
    from zerovoice.app.panels.steps import HELP
    from zerovoice.project.model import Clip
    from test_recording import FakeInput
    w = win
    w.set_mode("beginner")
    qtbot.waitUntil(lambda: w.steps.hint.text() == HELP[0], timeout=3000)      # no voice yet (engine not started)
    assert w.steps_action.isVisible() and not w.right_tabs.isTabVisible(0)
    assert not w.a["export"].isEnabled() and not w.mastering.b_master.isEnabled()   # gated until earlier steps
    w.voices = [{"id": "v", "name": "V", "default": True, "consent": True}]
    w.voice_combo.addItem("V", "v"); w.voice_combo.setCurrentIndex(w.voice_combo.count() - 1)
    w.script.setPlainText("Hello.")
    qtbot.waitUntil(lambda: w.steps.current == 2 and w.steps.hint.text() == HELP[2], timeout=3000)
    assert w.steps.done[:2] == [True, True]
    # review fix: imported/recorded audio without generation can be mastered (steps 1-4 not required)
    k = w.editor.sources.add_array(np.full((4800, 2), 0.1, np.float32))
    w.editor.set_project(w.editor.project.with_track(
        w.editor.project.tracks[1].with_clips([Clip(k, 0, 4800, 0, id="imp")])))
    qtbot.waitUntil(lambda: w.steps.current == 4 and w.mastering.b_master.isEnabled(), timeout=3000)
    # review fix: the step bar never re-enables Master / Export while recording
    FakeInput.seconds = 30.0
    try:
        w.editor.recorder = Recorder(stream_factory=FakeInput, prober=lambda d, rate: (48000, 1))
        w.editor.record_folder = lambda: Path(w.settings.get("paths/projects")) / "Recordings"
        w.a["record"].trigger()
        qtbot.wait(900)                                                  # > 2 step-bar refreshes
        assert not w.mastering.b_master.isEnabled() and not w.a["export"].isEnabled()
        w.a["record"].trigger()
    finally:
        FakeInput.seconds = 10.0
    qtbot.waitUntil(lambda: len(w.editor.project.tracks[1].clips) == 2, timeout=20000)
    qtbot.waitUntil(lambda: w.mastering.b_master.isEnabled(), timeout=3000)
    p = w.editor.project
    w.set_mode("expert")
    assert not w.steps_action.isVisible() and w.right_tabs.isTabVisible(0) and w.a["export"].isEnabled()
    assert w.editor.project is p                                                 # mode switch never changes it



def test_phase6a_icons_transport_meters_and_tracks(qtbot, win):
    """Phase 6A: every toolbar action has a theme icon and a tooltip naming its shortcut; the clock and meters show
    real values; track mute/solo/gain/pan are real, undoable mix changes; vertical zoom; add/remove track."""
    import numpy as np
    from zerovoice.app.timeline.view import HEADER
    from zerovoice.project.mix import render
    from zerovoice.project.model import Clip
    from PySide6.QtCore import QPoint, Qt
    w = win
    for t in w.findChildren(type(w.addToolBar("x"))):
        for act in t.actions():
            if act.text() and not act.isSeparator() and act in w.a.values():
                assert not act.icon().isNull(), act.text()
    assert w.a["play"].toolTip().endswith("(Space)") and w.a["record"].toolTip().endswith("(R)")
    # put audio on the Recording track
    k = w.editor.sources.add_array(np.full((48000, 2), 0.25, np.float32))
    p0 = w.editor.project.with_track(w.editor.project.tracks[1].with_clips([Clip(k, 0, 48000, 0, id="imp")]))
    w.editor.set_project(p0)
    assert w.a["play"].isEnabled() and w.a["export"].isEnabled() and w.a["master_now"].isEnabled()
    mix0 = render(w.editor.project, 0, 48000, w.editor.sources.audio)
    cv = w.editor.canvas
    parts = cv.header_parts(1)
    # mute via the header button: silent mix, one undo step
    qtbot.mouseClick(cv, Qt.LeftButton, pos=parts["mute"].center().toPoint())
    assert w.editor.project.tracks[1].mute and not render(w.editor.project, 0, 48000, w.editor.sources.audio).any()
    assert "Mute" in w.a["undo"].text()
    w.editor.undo.undo()
    assert not w.editor.project.tracks[1].mute
    # gain: drag the bar to the left end = -24 dB (released = one undo step)
    g = parts["gain_db"]
    qtbot.mousePress(cv, Qt.LeftButton, pos=QPoint(int(g.left() + 2), int(g.center().y())))
    qtbot.mouseRelease(cv, Qt.LeftButton, pos=QPoint(int(g.left()), int(g.center().y())))
    tr = w.editor.project.tracks[1]
    assert tr.gain_db == -24.0
    got = render(w.editor.project, 0, 48000, w.editor.sources.audio)
    assert np.allclose(got, mix0 * 10 ** (-24 / 20), atol=1e-6)
    w.editor.undo.undo()
    # pan hard right via double-click reset then drag: left channel silent
    pn = parts["pan"]
    qtbot.mousePress(cv, Qt.LeftButton, pos=QPoint(int(pn.right()), int(pn.center().y())))
    qtbot.mouseRelease(cv, Qt.LeftButton, pos=QPoint(int(pn.right()), int(pn.center().y())))
    got = render(w.editor.project, 0, 48000, w.editor.sources.audio)
    assert w.editor.project.tracks[1].pan == 1.0 and not got[:, 0].any() and np.allclose(got[:, 1], mix0[:, 1])
    qtbot.mouseDClick(cv, Qt.LeftButton, pos=pn.center().toPoint())
    assert w.editor.project.tracks[1].pan == 0.0
    # defaults render bit-identically to the plain sum (approved audio unaffected)
    assert np.array_equal(render(w.editor.project, 0, 48000, w.editor.sources.audio), mix0)
    # solo the (empty) Voice track -> the Recording track is silent
    qtbot.mouseClick(cv, Qt.LeftButton, pos=cv.header_parts(0)["solo"].center().toPoint())
    assert not render(w.editor.project, 0, 48000, w.editor.sources.audio).any()
    w.editor.undo.undo()
    # vertical zoom and add / remove track
    h0 = cv.lane
    w.a["vzoom_in"].trigger()
    assert cv.lane > h0
    w.a["add_track"].trigger()
    assert len(w.editor.project.tracks) == 3
    cv.set_selection(type(cv.sel)(0, 0, (w.editor.project.tracks[2].id,)))
    assert w.a["rm_track"].isEnabled()
    w.a["rm_track"].trigger()
    assert len(w.editor.project.tracks) == 2
    cv.set_selection(type(cv.sel)(0, 0, (w.editor.project.tracks[0].id,)))
    assert not w.a["rm_track"].isEnabled()                       # Voice track is fixed
    # clock follows the play cursor; meters rest at the floor without audio (nothing simulated)
    w.editor.seek(48000 + 24000)
    qtbot.waitUntil(lambda: w.clock.text() == "00:00:01.500", timeout=2000)
    assert w.meter.bar == [-60.0, -60.0] and not w.meter.clipped
    w.meter.feed((1.0, 0.1))
    assert w.meter.clipped and w.meter.bar[0] == 0.0 and w.meter.bar[1] == -20.0


def test_phase6a_script_stats_expert_sliders_and_light_theme(qtbot, win):
    w = win
    w.script.setPlainText("One two three four five. Six seven eight nine ten.")
    assert w.script_stats.text().startswith("10 words · 2 sentences · ≈ 0:04 (estimate")
    # Voice Expert: slider and spin box stay in sync; reset restores the preset default exactly
    sl, sp = w.expert.sliders["temperature"], w.expert.w["temperature"]
    sl.setValue(sl.maximum())
    assert sp.value() == sp.maximum() and w.expert.params()
    w.expert.reset()
    assert not w.expert.params() and sl.value() == round(sp.value() * 100)
    # model controls vs post-processing are separate: the style's mastering preset is shown, not editable here
    w.expert.set_style({"name": "Podcast Pro", "unit": "sentence", "pause_s": 0.3, "seed": 1234,
                        "mastering": {"preset": "podcast_pro", "channels": "stereo"}})
    assert "podcast_pro" in w.expert.post_info.text()
    # both themes render the timeline and icons
    for t in ("light", "dark"):
        w.set_theme(t)
        img = w.editor.view.grab()
        assert not img.isNull() and not w.a["play"].icon().isNull()
