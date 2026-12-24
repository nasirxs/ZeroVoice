"""M5 acceptance tests through the UI (GPU, real worker, ~5 min): inspect + seek to errors, bounded Regenerate Flagged,
mastering, export (WAV/MP3 verified with ffprobe), stems / Audacity package. Acceptance tests 5, 6, 7, 8 and 14.

To get a known error, the test changes one word of sentence 3's TEXT in its own throw-away project (the audio is
untouched): the recogniser then reports "rabbit" -> heard "habit" at a known time.
All data stays under cache\\tmp\\qa_ui (git-ignored).

Run: envs\\app\\Scripts\\python.exe -I -m pytest tests\\test_qa_ui.py -q -s
"""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QMessageBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zerovoice.app.dialogs import ExportDialog  # noqa: E402
from zerovoice.app.mainwindow import MainWindow  # noqa: E402
from zerovoice.app.settings import AppSettings  # noqa: E402
from zerovoice.app.timeline.view import Selection  # noqa: E402
from zerovoice.export import probe  # noqa: E402
from zerovoice.mastering import measure  # noqa: E402
from zerovoice.project.mix import render  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")
STYLES = (Path(__file__).resolve().parents[1] / "voice_samples" / "owner" / "signature" / "styles")
POD = json.loads((STYLES / "signature_podcast_pro.json").read_text(encoding="utf-8"))["takes"][0]
POD_TEXT, POD_REF = POD["text"], STYLES / POD["native_file"]
WORK = ROOT / "cache" / "tmp" / "qa_ui"
SR = 48000


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def all_take_hashes(info):
    return {t["id"] + f"@{u['index']}": sha(t["wav"]) for u in info["units"] for t in u["takes"]}


@pytest.fixture(scope="module")
def win(qapp):
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    s = AppSettings(WORK / "s.ini")
    s.set("paths/projects", str(WORK / "projects"))
    w = MainWindow(s, start_worker=True)
    w.editor.sources.folder = WORK / "timeline"
    w.resize(1400, 860)
    w.show()
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
    yield w
    w.close()


def wait(qtbot, pred, timeout_s):
    qtbot.waitUntil(pred, timeout=int(timeout_s * 1000))


def settle(qtbot, w, t=900):
    wait(qtbot, lambda: not w.gen.busy and not w.gen._pending_media and not w.prod.busy, t)


def call(qtbot, w, op, timeout_s=300, **params):
    got = {}
    jid = w.bridge.submit(op, **params)
    w.bridge.event.connect(lambda ev: got.update(ev=ev) if ev.get("id") == jid and ev["type"] in
                           ("result", "error", "cancelled") else None)
    wait(qtbot, lambda: "ev" in got, timeout_s)
    assert got["ev"]["type"] == "result", got["ev"]
    return got["ev"]["result"]


def test_inspect_seek_and_bounded_regenerate(qtbot, win):
    w = win
    wait(qtbot, lambda: bool(w.voices and w.presets), 90)
    w.voice_combo.setCurrentIndex(w.voice_combo.findData("owner/owner_signature"))
    w.style_combo.setCurrentIndex(w.style_combo.findData("signature_podcast_pro"))
    w.expert.reset()
    w.script.setPlainText(POD_TEXT)
    w.generate_btn.click()
    settle(qtbot, w)
    info = w.gen.info
    assert not w.a["insp_all"].isEnabled() or info["units"]             # enabled once there is a project
    # approve sentence 1 (locked: regeneration must never touch it)
    w.gen.decide("approve", 0, info["units"][0]["selected"])
    settle(qtbot, w)
    locked = [t["id"] for t in w.gen.info["units"][0]["takes"]]
    # known error: sentence 3's text says "rabbit"; the audio says "habit"
    tj = Path(info["project"]) / "takes.json"
    d = json.loads(tj.read_text(encoding="utf-8"))
    assert "habit" in d["units"][2]["text"]
    d["units"][2]["text"] = d["units"][2]["text"].replace("habit", "rabbit")
    tj.write_text(json.dumps(d, indent=2), encoding="utf-8")
    w.gen.refresh(); settle(qtbot, w)
    hashes = all_take_hashes(w.gen.info)
    spans = call(qtbot, w, "assemble", project=info["project"], master=False)["spans_s"]

    assert w.a["insp_all"].isEnabled()
    w.inspector.b_inspect.click()
    assert w.gen.busy and w.right_tabs.currentWidget() is w.inspector
    settle(qtbot, w)
    info = w.gen.info
    assert 2 in info["flagged"]
    data = w.inspector.data
    assert data["inspected"] == data["total"] == len(info["units"]) and data["wer"] > 0
    assert w.inspector.summary.text().startswith("WER ")
    rows = [i for i, it in enumerate(data["issues"]) if it["unit"] == 2 and it["kind"] == "substitution"
            and "rabbit" in it["text"] and "habit" in it["text"]]
    assert rows, data["issues"]
    r = rows[0]
    # independent expected position: worker assembly span of sentence 3 + the error time inside its take
    t2 = next(t for t in info["units"][2]["takes"] if t["id"] == info["units"][2]["selected"])
    rep = json.loads((Path(info["project"]) / t2["report"]).read_text(encoding="utf-8"))
    e = next(e for s in rep["sentences"] for e in s["errors"] if e["expected"] == "rabbit")
    expected = round(spans[2][0] * SR) + round(e["start"] * SR)
    tbl = w.inspector.table
    qtbot.mouseClick(tbl.viewport(), Qt.LeftButton, pos=tbl.visualItemRect(tbl.item(r, 2)).center())
    assert abs(w.editor.play_from - expected) <= SR * 0.050, (w.editor.play_from, expected)     # ±50 ms
    assert w.takes_panel.current_unit() == 2
    w.a["next_issue"].trigger()
    assert 0 <= tbl.currentRow() < tbl.rowCount()
    # Inspect Selection over exactly sentence 3: the same error, positioned from the selection start
    c2 = next(c for c in w.editor.project.tracks[0].clips if c.id == "unit2")
    w.editor.canvas.set_selection(Selection(c2.position, c2.end, (w.editor.project.tracks[0].id,)))
    got = []
    w.prod.selection_inspected.connect(got.append)
    w.a["insp_sel"].trigger()
    wait(qtbot, lambda: bool(got) and not w.prod.busy, 300)
    qtbot.wait(100)
    assert w.inspector.scope == "selection" and not w.inspector.b_back.isHidden()
    assert "cuts sentence" not in w.inspector.detail.text()
    sel = [it for it in w.inspector.data["issues"] if "rabbit" in it["text"]]
    assert sel and abs(sel[0]["pos"] - expected) <= SR * 0.050
    # any edit (or takes change) clears the selection view: positions would be stale
    tid = w.editor.project.tracks[0].id
    w.editor.canvas.set_selection(Selection(0, 2400, (tid,)))
    w.editor.delete()
    assert w.inspector.scope == "takes in use" and w.inspector.b_back.isHidden()
    w.a["undo"].trigger()

    # Regenerate Flagged within bounds: 1 round, at most 1 new take
    before_n = sum(len(u["takes"]) for u in info["units"])
    w.expert.regen["max_attempts"].setValue(1); w.expert.regen["max_total"].setValue(1)
    w.expert.regen["max_errors"].setValue(0)
    assert w.inspector.b_regen.isEnabled() and w.a["regen"].isEnabled()
    w.inspector.b_regen.click()
    settle(qtbot, w)
    info = w.gen.info
    assert sum(len(u["takes"]) for u in info["units"]) - before_n == 1       # bounds respected
    assert [t["id"] for t in info["units"][0]["takes"]] == locked and info["units"][0]["approved"]
    new = all_take_hashes(info)
    assert all(new[k] == v for k, v in hashes.items())                     # no existing take changed
    assert len(w.editor.project.tracks[0].clips) == len(info["units"])


def test_master_export_stems(qtbot, win):
    w = win
    settle(qtbot, w)
    info = w.gen.info
    hashes = {**all_take_hashes(info), "ref": sha(POD_REF)}
    # the style's mastering preset is the default
    assert w.mastering.preset.currentData() == "podcast_pro" and w.mastering.channels.currentData() == "stereo"
    w.a["master"].trigger()
    assert w.right_tabs.currentWidget().widget() is w.mastering    # Mastering tab (panel inside its scroll area, 6K-B)
    w.mastering.b_master.click()
    wait(qtbot, lambda: w.prod.master_info is not None and not w.prod.busy, 300)
    m = w.prod.master_info
    loud = measure(m["output"])
    assert abs(loud.integrated - (-16.0)) <= 0.5 and loud.true_peak <= -1.0, loud      # acceptance 7
    assert w.prod.master_current() and "matches" in w.mastering.state.text()
    assert "within spec" in w.mastering.report.text()
    n = w.editor.project.length
    # export dialog: mastered source offered, defaults 48 kHz stereo
    dlg = ExportDialog(w, WORK / "exports" / "pod.wav", False, m, True, title="pod")
    o = dlg.options(n, None)
    assert o["source"] == "mastered" and o["sample_rate"] == 48000 and o["channels"] == 2 and o["range"] == (0, n)
    got = []
    w.prod.exported.connect(got.append)
    for fmt in ("wav24", "mp3_320"):
        w.prod.export({**o, "codec": None, "format": fmt, "dst": str(WORK / "exports" / f"pod_{fmt}")})
    wait(qtbot, lambda: len(got) == 2 and not w.prod.busy, 300)
    for r in got:                                                                    # acceptance 8 (ffprobe)
        p = probe(r["output"])
        assert p["sample_rate"] == 48000 and p["channels"] == 2, p
        assert abs(p["duration"] - n / SR) <= 0.010, (r["format"], p["duration"], n / SR)
    assert probe(got[0]["output"])["codec"] == "pcm_s24le" and probe(got[1]["output"])["codec"] == "mp3"
    # unmastered selection export
    got.clear()
    w.prod.export({**o, "source": "mix", "range": (SR, 3 * SR), "codec": None, "format": "wav24", "dst": str(WORK / "exports" / "sel")})
    wait(qtbot, lambda: len(got) == 1 and not w.prod.busy, 120)
    assert abs(probe(got[0]["output"])["duration"] - 2.0) <= 0.010
    # stems / Audacity package (acceptance 14)
    done = []
    w.prod.stems_done.connect(done.append)
    w.prod.stems(WORK / "stems", "pod", "FLOAT", True, False)
    wait(qtbot, lambda: bool(done) and not w.prod.busy, 120)
    res = done[0]
    stems = [sf.read(f, dtype="float32", always_2d=True)[0] for f in res["stems"]]
    assert stems and all(len(s) == n for s in stems)
    mix = render(w.editor.project, 0, n, w.editor.sources.audio)
    assert 20 * np.log10(np.max(np.abs(sum(stems) - mix)) + 1e-12) < -90
    lines = Path(res["labels"]).read_text(encoding="utf-8").splitlines()
    clips = sorted(w.editor.project.tracks[0].clips, key=lambda c: c.position)
    assert len(lines) == len(clips)
    for ln, c in zip(lines, clips):
        a, b, _ = ln.split("\t")
        assert abs(float(a) - c.position / SR) < 1e-5 and abs(float(b) - c.end / SR) < 1e-5
    lof = Path(res["lof"]).read_text(encoding="utf-8")
    assert all(f'file "{f}"' in lof for f in res["stems"])
    # an edit makes the master stale; exporting it is refused
    tid = w.editor.project.tracks[0].id
    w.editor.canvas.set_selection(Selection(0, 4800, (tid,)))
    w.editor.delete()
    assert not w.prod.master_current() and "changed" in w.mastering.state.text()
    got.clear()
    w.prod.export({**o, "codec": None, "format": "wav24", "dst": str(WORK / "exports" / "stale")})
    qtbot.wait(500)
    assert not got and not w.prod.busy
    w.a["undo"].trigger()
    assert w.prod.master_current()
    # nothing original was modified
    assert {**all_take_hashes(info), "ref": sha(POD_REF)} == hashes
