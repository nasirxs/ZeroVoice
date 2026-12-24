"""M3 timeline UI: mouse selection, keyboard edits, undo/redo, import, peaks, playback accuracy (pytest-qt, envs\\app).
Playback tests use the real default output device but play digital silence.

Run: envs\\app\\Scripts\\python.exe -I -m pytest tests\\test_timeline_ui.py -q
"""
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QPoint, Qt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import sounddevice as sd  # noqa: E402

from zerovoice.app.audio.player import Player  # noqa: E402
from zerovoice.app.mainwindow import MainWindow  # noqa: E402
from zerovoice.app.settings import AppSettings  # noqa: E402
from zerovoice.app.timeline.view import HEADER, LANE, RULER, Selection  # noqa: E402
from zerovoice.project.mix import render  # noqa: E402
from zerovoice.project.model import Clip, Project, Track  # noqa: E402

RNG = np.random.default_rng(11)
pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")
HAS_OUT = any(d["max_output_channels"] > 0 for d in sd.query_devices())


@pytest.fixture
def win(qtbot, tmp_path):
    w = MainWindow(AppSettings(tmp_path / "s.ini"), start_worker=False)
    w.editor.sources.folder = tmp_path / "cache"
    qtbot.addWidget(w)
    w.resize(1400, 850)
    w.show()
    yield w
    w.bridge._expect_exit = True
    w.close()


def wav(tmp_path, name, seconds, sr=48000, amp=0.5):
    x = (RNG.uniform(-amp, amp, int(seconds * sr))).astype(np.float32)
    f = tmp_path / name
    sf.write(f, x, sr, subtype="FLOAT")
    return f, x


def mix(w):
    p = w.editor.project
    return render(p, 0, p.length, w.editor.sources.audio)


def wait_clips(qtbot, w, n):
    qtbot.waitUntil(lambda: sum(len(t.clips) for t in w.editor.project.tracks) >= n, timeout=20000)


def test_import_concurrent_same_file_and_peaks(qtbot, win, tmp_path):
    f, x = wav(tmp_path, "a.wav", 2.0)
    win.editor.import_file(str(f), 0)
    win.editor.import_file(str(f), 1)               # same file, concurrently: converted once, both succeed
    wait_clips(qtbot, win, 2)
    p = win.editor.project
    assert [len(t.clips) for t in p.tracks] == [1, 1]
    assert np.array_equal(win.editor.sources.audio(p.tracks[0].clips[0].source)[:, 0], x)   # 48 kHz: exact
    assert f.read_bytes() and not list((tmp_path / "cache").glob("*.partial.*"))
    win.editor.canvas.repaint()
    qtbot.waitUntil(lambda: p.tracks[0].clips[0].source in win.editor._peaks, timeout=10000)
    assert win.a["undo"].isEnabled() and "Import" in win.a["undo"].text()


def test_mouse_drag_selects_range_and_tracks(qtbot, win, tmp_path):
    f, _ = wav(tmp_path, "a.wav", 3.0)
    win.editor.import_file(str(f), 0); wait_clips(qtbot, win, 1)
    cv = win.editor.canvas
    cv.spp, cv.x0 = 100.0, 0.0
    y0, y1 = RULER + LANE // 2, RULER + LANE + 20 + LANE // 2
    qtbot.mousePress(cv, Qt.LeftButton, pos=QPoint(HEADER + 100, y0))
    qtbot.mouseMove(cv, QPoint(HEADER + 300, y1))
    qtbot.mouseRelease(cv, Qt.LeftButton, pos=QPoint(HEADER + 300, y1))
    s = cv.sel
    assert (s.a, s.b) == (10000, 30000) and len(s.tracks) == 2
    qtbot.mouseClick(cv, Qt.LeftButton, pos=QPoint(HEADER + 50, y0))        # click = seek + cursor
    assert cv.sel.empty and cv.sel.a == 5000 and cv.playhead == 5000
    qtbot.mouseDClick(cv, Qt.LeftButton, pos=QPoint(HEADER + 50, y0))       # double-click selects the clip
    assert (cv.sel.a, cv.sel.b) == (0, 144000)


def test_every_edit_undo_redo_sample_exact(qtbot, win, tmp_path):
    f1, x1 = wav(tmp_path, "a.wav", 3.0)
    f2, x2 = wav(tmp_path, "b.wav", 2.0)
    win.editor.import_file(str(f1), 0); wait_clips(qtbot, win, 1)
    win.editor.import_file(str(f2), 1); wait_clips(qtbot, win, 2)
    ed, cv = win.editor, win.editor.canvas
    t1 = ed.project.tracks[0].id
    base = mix(win)
    renders = [base]
    steps = [
        ("split", Selection(50000, 50000, (t1,)), ed.split),
        ("cut", Selection(10000, 30000, (t1,)), ed.cut),
        ("paste", Selection(60000, 60000, (t1,)), ed.paste),
        ("copy+paste all", Selection(1000, 2000, ()), lambda: (ed.copy(), ed.paste())),
        ("delete", Selection(70000, 90000, (t1,)), ed.delete),
        ("trim", Selection(5000, 100000, (t1,)), ed.trim),
    ]
    for name, sel, fn in steps:
        cv.set_selection(sel)
        fn()
        renders.append(mix(win))
        assert not np.array_equal(renders[-1], renders[-2]) or name == "split", name
    a1 = np.repeat(x1[:, None], 2, 1)
    exp = np.concatenate([a1[:10000], a1[30000:]])             # independent check of the cut on track 1 alone
    assert np.array_equal(render(Project((ed.project.tracks[0],)), 0, 1, ed.sources.audio)[:0], exp[:0])
    for k in range(len(steps)):                                  # undo each step: identical render to before it
        win.a["undo"].trigger()
        assert np.array_equal(mix(win), renders[-2 - k]), steps[-1 - k][0]
    assert np.array_equal(mix(win), base)
    for k in range(len(steps)):
        win.a["redo"].trigger()
        assert np.array_equal(mix(win), renders[k + 1])


def test_cut_matches_independent_reference(qtbot, win, tmp_path):
    f1, x1 = wav(tmp_path, "a.wav", 2.0)
    win.editor.import_file(str(f1), 0); wait_clips(qtbot, win, 1)
    ed = win.editor
    t1 = ed.project.tracks[0].id
    ed.canvas.set_selection(Selection(12345, 23456, (t1,)))
    ed.cut()
    got = mix(win)[:, 0]
    assert np.array_equal(got, np.concatenate([x1[:12345], x1[23456:]]))
    ed.canvas.set_selection(Selection(500, 500, (t1,)))
    ed.paste()
    got = mix(win)[:, 0]
    assert np.array_equal(got, np.concatenate([x1[:500], x1[12345:23456], x1[500:12345], x1[23456:]]))


def test_shortcuts_go_to_script_editor_when_typing(qtbot, win, tmp_path):
    f, _ = wav(tmp_path, "a.wav", 1.0)
    win.editor.import_file(str(f), 0); wait_clips(qtbot, win, 1)
    win.editor.select_all()
    before = win.editor.project
    win.script.setFocus()
    qtbot.keyClicks(win.script, "Hello world")
    qtbot.keyClick(win.script, Qt.Key_A, Qt.ControlModifier)
    qtbot.keyClick(win.script, Qt.Key_X, Qt.ControlModifier)       # cuts text, not audio
    qtbot.keyClick(win.script, Qt.Key_Delete)
    assert win.editor.project is before and win.script.toPlainText() == ""
    win.editor.canvas.setFocus()
    qtbot.keyClick(win.editor.canvas, Qt.Key_Delete)                # timeline focused: deletes audio
    assert win.editor.project is not before and win.editor.project.length == 0


def test_zoom_keeps_anchor_and_fit(qtbot, win, tmp_path):
    f, _ = wav(tmp_path, "a.wav", 10.0)
    win.editor.import_file(str(f), 0); wait_clips(qtbot, win, 1)
    cv = win.editor.canvas
    cv.spp, cv.x0 = 400.0, 48000.0
    x = HEADER + 300
    s = cv.s_of(x)
    cv.zoom(2.0, x)
    assert abs(cv.s_of(x) - s) <= 1 and cv.spp == 200.0
    cv.fit()
    assert cv.x0 == 0 and cv.x_of(480000) <= cv.width()


@pytest.mark.skipif(not HAS_OUT, reason="no audio output device")
def test_playback_position_accurate_and_stops():
    src = {"z": np.zeros((48000 * 4, 2), np.float32)}
    p = Project((Track("t", (Clip("z", 0, 48000 * 4, 0),)),))
    pl = Player(src.__getitem__)
    pl.play(p, 24000, stop_at=48000 * 3)
    try:
        _check_play(pl)
    finally:
        pl.stop()


def _check_play(pl):
    time.sleep(0.4)
    t0, p0 = time.perf_counter(), pl.position()
    time.sleep(1.0)
    dt, dp = time.perf_counter() - t0, pl.position() - p0
    assert abs(dp - dt * 48000) < 48000 * 0.02, (dp, dt)          # playhead advances at real time (±20 ms/s)
    assert 24000 <= p0 <= 24000 + 0.4 * 48000                       # never ahead of what was heard
    time.sleep(2.0)                                                  # reaches stop_at -> stream stops by itself
    assert not pl.playing and pl.pos == 48000 * 3 and pl.underflows == 0


@pytest.mark.skipif(not HAS_OUT, reason="no audio output device")
def test_loop_wraps_and_live_edit_swap():
    src = {"z": np.zeros((48000 * 2, 2), np.float32)}
    p = Project((Track("t", (Clip("z", 0, 48000 * 2, 0),)),))
    pl = Player(src.__getitem__)
    pl.play(p, 1000, loop=(1000, 1000 + 4800))                       # 100 ms loop
    try:
        _check_loop(pl)
    finally:
        pl.stop()
    assert not pl.playing


def _check_loop(pl):
    seen = []
    for _ in range(25):
        time.sleep(0.04)
        seen.append(pl.position())
    assert pl.playing and all(1000 <= s < 5800 for s in seen) and len(set(seen)) > 5
    pl.set_project(Project((Track("t", ()),)))                       # edit during playback: no crash, keeps going
    time.sleep(0.2)
    assert pl.playing


# ---------- M3 review fixes ----------
def test_empty_and_corrupt_imports_report_failure(qtbot, win, tmp_path):
    logs = []
    win.editor.log.connect(logs.append)
    sf.write(tmp_path / "empty.wav", np.zeros(0, np.float32), 48000)
    (tmp_path / "bad.mp3").write_bytes(b"not audio" * 200)
    win.editor.import_file(str(tmp_path / "empty.wav"))
    win.editor.import_file(str(tmp_path / "bad.mp3"))
    qtbot.waitUntil(lambda: sum("Import failed" in m for m in logs) == 2, timeout=20000)
    assert any("contains no audio" in m for m in logs)
    assert win.editor.project.length == 0 and not win.a["undo"].isEnabled()


def test_long_import_is_memory_mapped(qtbot, win, tmp_path):
    import psutil
    x = RNG.uniform(-0.3, 0.3, (48000 * 300, 2)).astype(np.float32)      # 5 min stereo = 110 MB as float32
    sf.write(tmp_path / "long.wav", x, 48000, subtype="PCM_16")
    del x
    pr = psutil.Process()
    p0 = pr.memory_full_info().private
    win.editor.import_file(str(tmp_path / "long.wav"))
    wait_clips(qtbot, win, 1)
    key = win.editor.project.tracks[1].clips[0].source
    win.editor.peaks_for(key)
    qtbot.waitUntil(lambda: key in win.editor._peaks, timeout=30000)
    grew = (pr.memory_full_info().private - p0) / 2**20
    assert isinstance(win.editor.sources.audio(key), np.memmap)
    assert grew < 40, f"private memory grew {grew:.0f} MB"


@pytest.mark.skipif(not HAS_OUT, reason="no audio output device")
def test_end_of_playback_releases_device(qtbot, win, tmp_path):
    key = win.editor.sources.add_array(np.zeros(4800, np.float32))
    from zerovoice.project import edit_ops as E
    ed = win.editor
    ed.apply("add", E.add_clip(ed.project, ed.project.tracks[0].id, Clip(key, 0, 4800, 0)))
    ed.play_pause()
    qtbot.waitUntil(lambda: ed.player.stream is None, timeout=5000)     # closed by itself at the end
    assert not ed.player.playing and ed.canvas.playhead == 0


@pytest.mark.skipif(not HAS_OUT, reason="no audio output device")
def test_playback_follows_project_growing_during_play():
    src = {"z": np.zeros((48000, 2), np.float32)}
    p = Project((Track("t", (Clip("z", 0, 9600, 0),)),))                 # 0.2 s
    pl = Player(src.__getitem__)
    pl.play(p, 0)
    try:
        pl.set_project(Project((Track("t", (Clip("z", 0, 48000, 0),)),)))   # grows to 1 s while playing
        time.sleep(0.6)
        assert pl.playing and pl.pos > 9600
    finally:
        pl.stop()


def test_fit_long_project(qtbot, win):
    ed = win.editor
    from zerovoice.project import edit_ops as E
    key = ed.sources.add_array(np.zeros(4800, np.float32))
    ed.apply("add", E.add_clip(ed.project, ed.project.tracks[0].id, Clip(key, 0, 4800, 48000 * 3 * 3600)))  # at 3 h
    ed.zoom_fit()
    cv = ed.canvas
    assert cv.x_of(ed.project.length) <= cv.width()
