"""M4 exit test (GPU, real worker, ~4 min): approved presets generated FROM THE UI are bit-identical.

Also: clips stream onto the Voice track while generating, the layout matches the worker's assembly sample-exactly,
Generate is one undo step, Takes panel new take / approve / lock / A/B, Voice Expert custom settings recorded,
soft Stop keeps finished takes, Stop now on a single-pass clip restarts the engine and frees VRAM.
All project data stays under cache\\tmp\\gen_ui (git-ignored).

Run: envs\\app\\Scripts\\python.exe -I -m pytest tests\\test_generation_ui.py -q -s
"""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QMessageBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zerovoice.app.mainwindow import MainWindow  # noqa: E402
from zerovoice.app.settings import AppSettings  # noqa: E402
from zerovoice.text import split_sentences  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")
STYLES = (Path(__file__).resolve().parents[1] / "voice_samples" / "owner" / "signature" / "styles")
POD = json.loads((STYLES / "signature_podcast_pro.json").read_text(encoding="utf-8"))["takes"][0]
POD_TEXT, POD_REF = POD["text"], STYLES / POD["native_file"]
HOOK_TEXT = (ROOT / "benchmarks" / "scripts" / "07_hook.txt").read_text(encoding="utf-8").strip()
HOOK_REF = STYLES / "signature_viral_hook_s1234.native.wav"
WORK = ROOT / "cache" / "tmp" / "gen_ui"


def vram_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return float(out.split()[0])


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
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)    # confirm "replace Voice track"
    yield w
    w.close()


def wait(qtbot, pred, timeout_s):
    qtbot.waitUntil(pred, timeout=int(timeout_s * 1000))


def call(qtbot, w, op, timeout_s=300, **params):
    got = {}
    jid = w.bridge.submit(op, **params)
    w.bridge.event.connect(lambda ev: got.update(ev=ev) if ev.get("id") == jid and ev["type"] in
                           ("result", "error", "cancelled") else None)
    wait(qtbot, lambda: "ev" in got, timeout_s)
    assert got["ev"]["type"] == "result", got["ev"]
    return got["ev"]["result"]


def same(a, b):
    x, _ = sf.read(a, dtype="float32"); y, _ = sf.read(b, dtype="float32")
    return len(x) == len(y) and np.array_equal(x, y)


def settle(qtbot, w):
    wait(qtbot, lambda: not w.gen.busy and not w.gen._pending_media, 600)


def choose(w, preset):
    w.voice_combo.setCurrentIndex(w.voice_combo.findData("owner/owner_signature"))
    w.style_combo.setCurrentIndex(w.style_combo.findData(preset))


def test_podcast_from_ui_bit_identical_and_streams(qtbot, win):
    w = win
    wait(qtbot, lambda: bool(w.voices and w.presets), 90)
    assert w.style_combo.currentData() and w.voice_combo.currentData() == "owner/owner_signature"   # usable defaults
    choose(w, "signature_podcast_pro")
    w.expert.reset()
    assert w.expert.params() == {}
    w.script.setPlainText(POD_TEXT)
    assert w.generate_btn.isEnabled()
    streamed = []
    w.editor.canvas.view_changed.connect(lambda: streamed.append(len(w.editor.project.tracks[0].clips))
                                         if w.gen.busy else None)
    w.generate_btn.click()
    assert w.gen.busy and not w.generate_btn.isEnabled() and w.a["stop"].isEnabled()
    settle(qtbot, w)
    info = w.gen.info
    n = len(split_sentences(POD_TEXT))
    assert len(info["units"]) == n and all(u["selected"] for u in info["units"])
    assert max(streamed or [0]) >= 1 and min(x for x in streamed if x) < n, "clips must appear while generating"
    clips = w.editor.project.tracks[0].clips
    assert len(clips) == n
    res = call(qtbot, w, "assemble", project=info["project"], master=False)
    assert same(res["native"], POD_REF), "Podcast Pro via the UI is not bit-identical"
    for c, (a, b) in zip(clips, res["spans_s"]):                 # timeline layout == worker assembly
        assert c.position == round(a * 48000), (c.label, c.position, a)
        assert abs(c.length - round((b - a) * 48000)) <= 1
    assert "Generate" in w.a["undo"].text()
    w.a["undo"].trigger()
    assert not w.editor.project.tracks[0].clips
    w.a["redo"].trigger()
    assert len(w.editor.project.tracks[0].clips) == n


def test_takes_new_take_approve_lock_ab_and_custom_settings(qtbot, win):
    w, tp = win, win.takes_panel
    tp.units.selectRow(0)
    first = w.gen.info["units"][0]["selected"]
    old_key = w.editor.project.tracks[0].clips[0].source
    w.expert.w["temperature"].setValue(0.7)
    assert w.expert.params() == {"temperature": 0.7}
    tp.b["new"].click()
    settle(qtbot, w)
    u0 = w.gen.info["units"][0]
    assert len(u0["takes"]) == 2 and u0["selected"] == first        # a new take never replaces the one in use
    assert u0["takes"][1]["params"] == {"temperature": 0.7} and u0["takes"][1]["seed"] == 1234 + 1000
    w.expert.reset()
    # the user edits the Voice track (ripple-delete 0.25 s inside the last sentence) BEFORE a take decision
    from zerovoice.app.timeline.view import Selection
    tid = w.editor.project.tracks[0].id
    c4 = next(c for c in w.editor.project.tracks[0].clips if c.id == "unit4")
    w.editor.canvas.set_selection(Selection(c4.position + 4800, c4.position + 16800, (tid,)))
    w.editor.delete()
    edited = w.editor.project
    old0 = next(c for c in edited.tracks[0].clips if c.id == "unit0")
    tp.units.selectRow(0)
    tp.takes.selectRow(1)
    tp.b["approve"].click()
    settle(qtbot, w)
    u0 = w.gen.info["units"][0]
    assert u0["approved"] == u0["takes"][1]["id"] == u0["selected"]
    wait(qtbot, lambda: w.editor.project.tracks[0].clips[0].source != old_key, 30)   # timeline swapped the take
    after = w.editor.project
    new0 = next(c for c in after.tracks[0].clips if c.id == "unit0")
    assert new0.source != old0.source and new0.position == 0
    assert after.length == edited.length + new0.length - old0.length          # only that sentence changed
    assert sum(c.source == c4.source for c in after.tracks[0].clips) == 2      # the user's cut survived
    # one undo step restores the timeline AND the decision record; redo re-applies both
    assert "Approve" in w.a["undo"].text()
    w.a["undo"].trigger()
    assert w.editor.project == edited
    def on_disk():
        """takes.json unit 0, or {} while the worker is atomically replacing the file (Windows denies access for
        that instant; polling must retry, not fail)."""
        try:
            return json.loads((Path(w.gen.info["project"]) / "takes.json").read_text(encoding="utf-8"))["units"][0]
        except (PermissionError, ValueError):
            return {}
    wait(qtbot, lambda: (d := on_disk()) and d["approved"] is None and d["selected"] == first, 30)
    wait(qtbot, lambda: w.gen.info["units"][0]["approved"] is None, 30)
    w.a["redo"].trigger()
    assert w.editor.project == after
    wait(qtbot, lambda: (d := on_disk()) and d["approved"] == d["selected"] == u0["takes"][1]["id"], 30)
    wait(qtbot, lambda: w.gen.info["units"][0]["approved"] == u0["takes"][1]["id"], 30)
    tp.units.selectRow(0)
    assert not tp.b["new"].isEnabled() and tp.b["unapprove"].isEnabled()      # locked
    got = {}
    w.gen.compare_ready.connect(lambda u, f: got.update({u: f}))
    w._maybe_compare()
    wait(qtbot, lambda: 0 in got, 60)
    assert set(got[0]) == {t["id"] for t in u0["takes"]}
    tp.takes.selectRow(0)
    tp.b["play"].click()
    wait(qtbot, lambda: bool(w.editor.previewing), 20)
    tp.b["ab"].click()
    wait(qtbot, lambda: w.editor.previewing and w.editor.previewing.endswith(":ab"), 20)
    tp.b["stop"].click()
    assert not w.editor.previewing


def test_hook_single_pass_bit_identical(qtbot, win):
    w = win
    choose(w, "signature_viral_hook")
    w.script.setPlainText(HOOK_TEXT)
    w.generate_btn.click()
    settle(qtbot, w)
    info = w.gen.info
    assert info["unit"] == "clip" and len(info["units"]) == 1 and len(w.editor.project.tracks[0].clips) == 1
    res = call(qtbot, w, "assemble", project=info["project"], master=False)
    assert same(res["native"], HOOK_REF), "Viral Hook via the UI is not bit-identical"


def test_soft_stop_keeps_finished_takes(qtbot, win):
    w = win
    choose(w, "signature_podcast_pro")
    w.script.setPlainText(POD_TEXT)
    w.generate_btn.click()
    wait(qtbot, lambda: len(w.gen._streamed) >= 1, 120)
    w.a["stop"].trigger()
    t0 = time.time()
    wait(qtbot, lambda: not w.gen.busy, 60)
    assert time.time() - t0 < 15
    wait(qtbot, lambda: bool(w.gen.info and w.gen.info.get("units")), 30)
    done = [u for u in w.gen.info["units"] if u["selected"]]
    assert 1 <= len(done) < len(w.gen.info["units"])
    wait(qtbot, lambda: len(w.editor.project.tracks[0].clips) == len(done), 30)
    assert w.bridge.ready and w.bridge.state in ("loaded", "idle")      # worker stayed alive


def test_stop_now_single_pass_restarts_and_frees_vram(qtbot, win):
    w = win
    base = vram_mb()
    choose(w, "signature_viral_hook")
    w.script.setPlainText(HOOK_TEXT + " " + HOOK_TEXT)
    w.generate_btn.click()
    wait(qtbot, lambda: w.bridge.state == "loaded", 120)
    qtbot.wait(3000)                                                  # mid single-pass render
    w.a["stop"].trigger()
    assert w.a["stop_now"].isEnabled()                                # single pass: offered at once
    pid = w.bridge.hello["pid"]
    w.a["stop_now"].trigger()
    wait(qtbot, lambda: w.bridge.ready and w.bridge.hello["pid"] != pid, 60)
    assert not w.gen.busy
    wait(qtbot, lambda: vram_mb() < base - 1000 or vram_mb() < 2000, 30)   # the model's VRAM was released
    wait(qtbot, lambda: w.gen.info is not None and "units" in w.gen.info, 30)   # project reloaded after restart
    u = w.gen.info["units"][0]
    assert not u["takes"]                                             # the interrupted clip left no take
    wait(qtbot, lambda: w.generate_btn.isEnabled(), 30)               # usable again once voices/presets reload
    assert w.style_combo.currentData() == "signature_viral_hook"     # the user's choices survived the restart


def test_missing_project_reload_stops(qtbot, win):
    """A project folder that vanished is reported once; the app never loops on reloads."""
    w = win
    settle(qtbot, w)
    seen, logs = set(), []
    w.bridge.job_changed.connect(lambda j: seen.add(j) if w.bridge.jobs[j]["op"] == "project_info" else None)
    w.gen.log.connect(logs.append)
    w.gen.info = {"project": str(WORK / "projects" / "does_not_exist.zvproj")}
    w.gen.refresh()
    wait(qtbot, lambda: w.gen.info is None, 20)
    qtbot.wait(3000)
    assert len(seen) == 1 and not w.gen.busy
    assert any("Project not found" in m for m in logs)
