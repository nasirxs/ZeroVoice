"""Phase 6K-A: draggable playhead and script <-> timeline sentence sync (widget-level, no worker / GPU)."""
from types import SimpleNamespace as NS

from PySide6.QtCore import QPoint, Qt

from zerovoice.app.editor import Editor
from zerovoice.app.mainwindow import MainWindow
from zerovoice.app.panels.script import ScriptEdit, norm
from zerovoice.app.timeline.view import HEADER, RULER, Selection, TimelineCanvas
from zerovoice.project.model import Clip, empty_project

SCRIPT = "First sentence here,\nit continues.\n\nSecond sentence is longer than the first one. Third!"


def canvas(qtbot):
    cv = TimelineCanvas(lambda: "dark", lambda k: None); qtbot.addWidget(cv)
    p = empty_project(); tid = p.tracks[0].id
    p = p.with_track(p.tracks[0].with_clips([Clip("A", 0, 48000, 0, id="unit0"), Clip("B", 0, 48000, 60000, id="unit1")]))
    cv.resize(900, 300); cv.set_project(p); cv.spp = 200.0; cv.set_playhead(20000)
    seeks, scr, sels = [], [], []
    cv.seek_requested.connect(seeks.append); cv.scrub.connect(lambda s, f: scr.append((s, f)))
    cv.selection_changed.connect(sels.append)
    return cv, p, seeks, scr, sels


def test_drag_playhead_line_scrubs_without_moving_clips_or_selecting(qtbot):
    cv, p, seeks, scr, sels = canvas(qtbot)
    x, y = int(cv.x_of(20000)), RULER + 40
    qtbot.mousePress(cv, Qt.LeftButton, pos=QPoint(x + 3, y))            # grab the line (±6 px)
    for dx in (20, 60, 120):
        qtbot.mouseMove(cv, QPoint(x + dx, y))
    qtbot.mouseRelease(cv, Qt.LeftButton, pos=QPoint(x + 120, y))
    assert [f for _, f in scr] == [False, False, False, True]
    assert scr[-1][0] == cv.s_of(x + 120) and scr[1][0] < scr[2][0]
    assert cv.project == p and sels == [] and seeks == []                 # clips untouched, no selection range


def test_drag_triangle_handle_in_ruler_and_click_to_position_kept(qtbot):
    cv, p, seeks, scr, sels = canvas(qtbot)
    x = int(cv.x_of(20000))
    qtbot.mousePress(cv, Qt.LeftButton, pos=QPoint(x, RULER - 5))       # the handle
    qtbot.mouseMove(cv, QPoint(x + 50, RULER - 5)); qtbot.mouseRelease(cv, Qt.LeftButton, pos=QPoint(x + 50, RULER - 5))
    assert scr[-1] == (cv.s_of(x + 50), True)
    seeks.clear(); scr.clear()
    qtbot.mouseClick(cv, Qt.LeftButton, pos=QPoint(x + 300, RULER - 5))  # plain ruler click: position, no scrub
    assert seeks == [cv.s_of(x + 300)] and scr == []
    qtbot.mouseClick(cv, Qt.LeftButton, pos=QPoint(x + 300, RULER + 40))  # click in a lane (away from the line)
    assert seeks[-1] == cv.s_of(x + 300) and sels[-1].empty and cv.project == p


def test_editor_scrub_updates_timestamp_and_seeks_once_at_the_end():
    seeks, heads = [], []
    ed = NS(scrub_pos=None, play_from=0, player=NS(playing=True, position=lambda: 999, loop=False), previewing=None,
            canvas=NS(set_playhead=lambda s, follow=True: heads.append(s)), seek=seeks.append)
    Editor.scrub(ed, 5000, False)
    assert Editor.position(ed) == 5000 and heads == [5000] and seeks == []   # clock shows the dragged time
    Editor._tick(ed); assert heads == [5000]                                  # playback tick does not fight the drag
    Editor.scrub(ed, 7000, True)
    assert seeks == [7000] and ed.scrub_pos is None and Editor.position(ed) == 999
    ed.player.playing = False
    Editor.scrub(ed, 3000, False); assert ed.play_from == 3000


def test_show_sentence_highlights_and_never_changes_text(qtbot):
    e = ScriptEdit(); qtbot.addWidget(e); e.setPlainText(SCRIPT + "\n" * 80 + "Far away sentence.")
    e.resize(400, 150); e.show()
    undo = e.document().availableUndoSteps(); cur = e.textCursor().position()
    assert e.show_sentence(norm("Far away sentence."))
    sel = e.extraSelections()
    assert len(sel) == 1 and sel[0].cursor.selectedText() == "Far away sentence."
    assert sel[0].format.background().color().name() == "#2dd4bf" and sel[0].format.foreground().color().name() == "#101820"
    assert sel[0].format.background().color().alpha() == 255 and "#5A6B80" in e.styleSheet()   # solid; selection differs
    assert e.verticalScrollBar().value() > 0                              # scrolled into view
    assert e.toPlainText().endswith("Far away sentence.") and e.document().availableUndoSteps() == undo
    assert e.textCursor().position() == cur
    assert e.show_sentence(norm("First sentence here, it continues."))      # spans a line break
    assert not e.show_sentence(None) and e.extraSelections() == []


def test_single_click_in_script_emits_sentence_and_still_edits(qtbot):
    e = ScriptEdit(); qtbot.addWidget(e); e.setPlainText(SCRIPT); e.resize(500, 200); e.show()
    got = []; e.sentence_clicked.connect(got.append)
    c = e.textCursor(); c.setPosition(SCRIPT.index("longer")); r = e.cursorRect(c)
    qtbot.mouseClick(e.viewport(), Qt.LeftButton, pos=r.center())
    assert got == ["Second sentence is longer than the first one."]
    qtbot.keyClicks(e, "X")                                               # typing works where clicked
    assert e.toPlainText().replace("X", "", 1) == SCRIPT and "X" in e.toPlainText()


def fake_win(qtbot, playing=False):
    info = {"units": [{"index": i, "text": t, "takes": [{"id": f"u{i}_a0", "wav": f"w{i}", "play": None}]}
                      for i, t in enumerate(["First sentence here, it continues.",
                                             "Second sentence is longer than the first one.", "Third!"])]}
    p = empty_project()
    p = p.with_track(p.tracks[0].with_clips([Clip("K0", 0, 1000, 0, id="unit0"),
                                             Clip("K1", 0, 500, 1100, id="xa"), Clip("K1", 500, 1000, 1700, id="xb"),
                                             Clip("K2", 0, 1000, 2900, id="unit2")]))        # sentence 2 split
    seeks = []
    e = ScriptEdit(); qtbot.addWidget(e); e.setPlainText(SCRIPT)
    w = NS(gen=NS(info=info, media={f"w{i}": {"key": f"K{i}"} for i in range(3)}), script=e, _norm=norm,
           _hl_unit=None, _k2u=(None, {}),
           editor=NS(project=p, player=NS(playing=playing), position=lambda: 0, seek=seeks.append,
                     canvas=NS(x0=0, visible_samples=10 ** 6, scroll_to=lambda s: None)))
    for name in ("_unit_at", "_sync_script", "_locate_sentence"):
        setattr(w, name, getattr(MainWindow, name).__get__(w))
    return w, seeks


def test_timeline_position_maps_to_sentence_including_split_clips(qtbot):
    w, _ = fake_win(qtbot)
    assert [w._unit_at(s) for s in (10, 1050, 1200, 1800, 3000, 9999)] == [0, None, 1, 1, 2, None]
    w._sync_script(1800)                                                  # clicked / playing in a split piece
    assert w.script.extraSelections()[0].cursor.selectedText() == "Second sentence is longer than the first one."
    w._sync_script(10)
    assert w.script.extraSelections()[0].cursor.selectedText().startswith("First sentence here,")
    w._sync_script(1050)                                                  # pause between sentences: no highlight
    assert w.script.extraSelections() == [] and w.script.toPlainText() == SCRIPT


def test_clicking_a_sentence_locates_its_clip(qtbot):
    w, seeks = fake_win(qtbot)
    w._locate_sentence("Second sentence is longer than the first one.")
    assert seeks == [1100] and w._hl_unit == 1
    w, seeks = fake_win(qtbot, playing=True)                              # while playing: no jump in playback
    w._locate_sentence("Third!")
    assert seeks == []
