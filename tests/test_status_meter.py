"""Phase 6I-B: global production status meter (built from existing job / engine / busy state; no worker)."""
from types import SimpleNamespace as NS

import pytest

from zerovoice.app.panels import status as S
from zerovoice.app.panels.status import ProductionStatus


def make(qtbot):
    win = NS(bridge=NS(jobs={}), gen=NS(busy=False, _pending_media=set()), prod=NS(busy=False), _auto_stage=None,
             batch=NS(running=False))
    m = ProductionStatus(win); qtbot.addWidget(m)
    return win, m


def job(win, m, jid, op, state="running", progress=None, error=None):
    win.bridge.jobs[jid] = {"op": op, "state": state, "progress": progress, "error": error}
    m.on_job(jid)


def test_ready_only_when_everything_is_finished(qtbot):
    win, m = make(qtbot)
    m.refresh()
    assert m.snapshot()["ready"] and m.label.text() == "● Ready" and m.pct.text() == "" and m.bar.isHidden()
    for k, v in (("gen", "busy"), ("prod", "busy"), ("batch", "running")):
        setattr(getattr(win, k), v, True); assert not m.snapshot()["ready"]; setattr(getattr(win, k), v, False)
    win._auto_stage = "generated"; assert not m.snapshot()["ready"]; win._auto_stage = None
    win.gen._pending_media.add("x"); assert not m.snapshot()["ready"]; win.gen._pending_media.clear()
    m.on_engine("loading"); s = m.snapshot()
    assert not s["ready"] and s["text"] == "Loading model" and s["indeterminate"]
    m.on_engine("loaded")
    job(win, m, "1", "master", "queued"); assert not m.snapshot()["ready"]
    job(win, m, "1", "master", "done"); assert m.snapshot()["ready"]


def test_measured_progress_and_no_fabricated_percent(qtbot):
    win, m = make(qtbot)
    job(win, m, "1", "check", progress={"stage": "inspect"})           # no done/total: animated, no number
    s = m.snapshot(); m.refresh()
    assert s["percent"] is None and s["indeterminate"] and m.pct.text() == "" and "%" not in m.detail.text()
    assert (m.bar.minimum(), m.bar.maximum()) == (0, 0) and m.label.text().startswith("Inspecting")
    job(win, m, "2", "project_new", progress={"stage": "generate", "done": 3, "total": 12})
    s = m.snapshot()
    assert "1 pending" in s["text"]                                    # the second running/queued job
    job(win, m, "1", "check", "done")
    s = m.snapshot(); m.refresh()
    assert s["percent"] == 25 and "3 / 12 sentences" in s["text"] and "left" not in s["text"]
    assert m.label.text() == "Generating" and m.pct.text() == "25%" and m.bar.value() == 25
    assert m.detail.text().startswith("3 / 12 sentences") or "3 / 12 sentences" in m.detail.text()
    job(win, m, "3", "master", progress={"stage": "master"})            # next operation takes over the panel
    job(win, m, "2", "project_new", "done"); m.refresh()
    assert m.label.text() == "Mastering" and m.pct.text() == "" and m.bar.maximum() == 0


def test_remaining_time_only_from_measured_rate(qtbot, monkeypatch):
    win, m = make(qtbot)
    t = [100.0]; monkeypatch.setattr(S.time, "monotonic", lambda: t[0])
    job(win, m, "1", "project_new", progress={"stage": "generate", "done": 0, "total": 10})
    m.snapshot()
    win.bridge.jobs["1"]["progress"] = {"stage": "generate", "done": 1, "total": 10}; t[0] = 110
    assert "left" not in m.snapshot()["text"]                          # one item is not a rate
    win.bridge.jobs["1"]["progress"] = {"stage": "generate", "done": 2, "total": 10}; t[0] = 120
    s = m.snapshot()["text"]
    assert s.endswith("2 / 10 sentences · 0:20 elapsed · ~1:20 left")  # 10 s/sentence x 8; elapsed 20 s
    win.bridge.jobs["1"]["progress"] = {"stage": "inspect", "done": 1, "total": 10}; t[0] = 125
    assert "left" not in m.snapshot()["text"]                          # new stage: rate restarts


@pytest.mark.parametrize("state,mark", [("done", "✓ Exporting finished"), ("failed", "✗ Exporting failed: disk full"),
                                        ("cancelled", "■ Exporting cancelled")])
def test_final_status(qtbot, state, mark):
    win, m = make(qtbot)
    job(win, m, "1", "export")
    job(win, m, "1", "export", state, error="disk full")
    m.refresh()
    assert m.snapshot()["ready"] and m.label.text().startswith("● Ready") and mark in m.label.text()
    assert m.pct.text() == "" and m.detail.isHidden()


def test_two_row_layout_with_teal_bar(qtbot):
    win, m = make(qtbot)
    g = m.layout()
    assert g.getItemPosition(g.indexOf(m.label))[:2] == (0, 0) and g.getItemPosition(g.indexOf(m.bar))[:2] == (1, 0)
    assert g.getItemPosition(g.indexOf(m.detail))[:2] == (2, 0) and g.getItemPosition(g.indexOf(m.pct))[1] == 1
    assert "palette(highlight)" in m.styleSheet() and "prod_bar::chunk" in m.styleSheet()
    from PySide6.QtWidgets import QSizePolicy
    assert (m.sizeHint().width(), m.minimumWidth(), m.maximumWidth()) == (340, 280, 400)
    assert m.sizePolicy().horizontalPolicy() == QSizePolicy.Preferred
    need = m.label.sizeHint().height() + m.detail.fontMetrics().height() + 6
    assert m.height() >= need + 8 and m.minimumHeight() == m.maximumHeight()   # padding kept, nothing clipped


def test_regenerate_shows_round_and_stage(qtbot):
    win, m = make(qtbot)
    job(win, m, "1", "regenerate", progress={"stage": "regenerate_round", "done": 2, "total": 3})
    s = m.snapshot(); assert s["text"].startswith("Regenerating · round 2") and s["percent"] is None
    job(win, m, "1", "regenerate", progress={"stage": "take", "done": 1, "total": 4})
    assert m.snapshot()["text"].startswith("Regenerating · generating") and m.snapshot()["percent"] == 25
    job(win, m, "2", "export", progress={"stage": "encode"})
    job(win, m, "1", "regenerate", "done")
    assert m.snapshot()["text"].startswith("Exporting · encoding")
    job(win, m, "3", "project_new", progress={"stage": "load"})
    job(win, m, "2", "export", "done")
    assert m.snapshot()["text"].startswith("Generating · loading model")


def test_main_window_has_the_meter():
    import inspect
    from zerovoice.app import mainwindow
    src = inspect.getsource(mainwindow)
    assert "ProductionStatus(self)" in src and "prod_status.on_job" in src and "prod_status.on_engine" in src
