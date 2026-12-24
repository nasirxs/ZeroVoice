"""Phase 6B end to end (GPU, real worker, a few minutes). Data under cache\\tmp\\voice_expert.

Signature Podcast Pro from the UI, then: voice post-processing applied (non-destructive, undo/redo), alternatives,
an EXPERIMENTAL accent take (added, never selected), a voice test — and, back at defaults, the assembled takes are
bit-identical to the approved preset."""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest
import soundfile as sf
from PySide6.QtWidgets import QInputDialog, QMessageBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice.app.mainwindow import MainWindow  # noqa: E402
from zerovoice.paths import OUTPUT  # noqa: E402  (installed copies: the configured output folder)
from zerovoice.app.settings import AppSettings  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")
STYLES = (Path(__file__).resolve().parents[1] / "voice_samples" / "owner" / "signature" / "styles")
POD = json.loads((STYLES / "signature_podcast_pro.json").read_text(encoding="utf-8"))["takes"][0]
WORK = ROOT / "cache" / "tmp" / "voice_expert"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def win(qapp):
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True)
    s = AppSettings(WORK / "s.ini"); s.set("paths/projects", str(WORK / "projects"))
    w = MainWindow(s, start_worker=True)
    w.editor.sources.folder = WORK / "timeline"
    w.resize(1400, 860); w.show()
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
    yield w
    w.editor.undo.setClean(); w.close()


def idle(w):
    return bool(not w.gen.busy and not w.gen._pending_media and w.gen._before is None)


def assemble(qtbot, w):
    res = {}
    jid = w.bridge.submit("assemble", project=w.gen.info["project"], master=False)
    w.bridge.event.connect(lambda ev: res.update(ev=ev) if ev.get("id") == jid and ev["type"] in
                           ("result", "error") else None)
    qtbot.waitUntil(lambda: "ev" in res, timeout=120000)
    assert res["ev"]["type"] == "result", res["ev"]
    return sf.read(res["ev"]["result"]["native"], dtype="float32")[0]


def test_voice_expert_end_to_end(qtbot, win):
    w = win
    qtbot.waitUntil(lambda: bool(w.voices and w.presets), timeout=120000)
    w.voice_combo.setCurrentIndex(w.voice_combo.findData("owner/owner_signature"))
    w.style_combo.setCurrentIndex(w.style_combo.findData("signature_podcast_pro"))
    w.expert.reset_original()
    w.script.setPlainText(POD["text"])
    qtbot.waitUntil(lambda: w.generate_btn.isEnabled(), timeout=60000)
    w.generate_btn.click()
    qtbot.waitUntil(lambda: bool(w.gen.info and "units" in w.gen.info and idle(w)), timeout=900000)
    units = w.gen.info["units"]
    proj = Path(w.gen.info["project"])
    raw = {f: sha(f) for f in proj.glob("takes/*.wav")}
    tr0 = w.editor.project.tracks[0]
    before = w.editor.project
    c0, c1 = tr0.clips[0], tr0.clips[1]
    assert c1.position - c0.end == 15360                                        # 0.32 s preset pause (24k -> 48k)

    # ---- voice post-processing: speed 1.10, sentence pause 0.60 s ----
    w.expert.pw["speed"].setValue(1.1); w.expert.pw["sentence_pause_s"].setValue(0.6)
    assert w.expert.b_post_apply.isEnabled()
    w.expert.b_post_apply.click()
    qtbot.waitUntil(lambda: idle(w) and w.editor.undo.undoText() == "Voice Processing", timeout=300000)
    tr = w.editor.project.tracks[0]
    assert len(tr.clips) == len(units)
    assert abs(tr.clips[0].length / c0.length - 1 / 1.1) < 0.03                  # faster, real audio
    assert tr.clips[1].position - tr.clips[0].end == 28800                       # 0.60 s
    assert all("\\fx\\" in t["play"] for u in w.gen.info["units"] for t in u["takes"])
    assert {f: sha(f) for f in raw} == raw                                       # originals untouched
    assert "post" in json.loads((proj / "takes.json").read_text(encoding="utf-8"))
    w.takes_panel.units.selectRow(0)
    w.ab_processed(); w.ab_processed()                                           # original ⇄ processed preview
    w.editor.stop_preview()
    # undo / redo restore timeline and settings together
    w.a["undo"].trigger()
    assert w.editor.project == before
    qtbot.waitUntil(lambda: "post" not in json.loads((proj / "takes.json").read_text(encoding="utf-8")), timeout=60000)
    after_undo = w.editor.project
    w.a["redo"].trigger()
    assert w.editor.project != after_undo and w.editor.project.tracks[0].clips[0].length == tr.clips[0].length
    qtbot.waitUntil(lambda: w.gen.info.get("post", {}).get("speed") == 1.1, timeout=60000)

    # ---- alternatives: 2 new takes for sentence 1, the take in use is unchanged ----
    sel0 = w.gen.info["units"][0]["selected"]
    w.takes_panel.units.selectRow(0)
    w.expert.alt_count.setValue(2); w.expert.b_alt.click()
    qtbot.waitUntil(lambda: idle(w) and len(w.gen.info["units"][0]["takes"]) == 3, timeout=300000)
    u0 = w.gen.info["units"][0]
    assert u0["selected"] == sel0 and [t["attempt"] for t in u0["takes"]] == [0, 1, 2]
    assert all(Path(t["play"]).is_file() for t in u0["takes"])

    # ---- experimental accent take for sentence 2: added, never selected ----
    clip1 = w.editor.project.tracks[0].clips[1]
    w.takes_panel.units.selectRow(1)
    w.expert.set_accent("us")
    assert w.expert.b_accent.isEnabled()
    w.expert.b_accent.click()
    qtbot.waitUntil(lambda: idle(w) and any(t.get("accent") == "us" for t in w.gen.info["units"][1]["takes"]),
                    timeout=900000)
    u1 = w.gen.info["units"][1]
    acc = next(t for t in u1["takes"] if t.get("accent") == "us")
    assert u1["selected"] != acc["id"] and acc["id"] == "u01_us1"
    info = sf.info(acc["wav"])
    assert info.samplerate == 24000 and info.duration > 0.5
    assert w.editor.project.tracks[0].clips[1] == clip1                          # timeline unchanged

    # ---- voice test (Base model reloads after the accent models) ----
    QInputDialog.getText = staticmethod(lambda *a, **k: ("This is a short voice test.", True))
    n = len(list((OUTPUT / "voice_tests").rglob("*.wav"))) if (OUTPUT / "voice_tests").exists() else 0
    w.test_voice()
    qtbot.waitUntil(lambda: len(list((OUTPUT / "voice_tests").rglob("*.wav"))) > n and not w._pending,
                    timeout=300000)

    # ---- back to defaults: the approved preset, bit-identical ----
    w.expert.reset_original()
    w.expert.b_post_apply.click()
    qtbot.waitUntil(lambda: idle(w) and not w.gen.info.get("post", {}).get("speed", 1.0) != 1.0 and
                    all(t["play"] == t["wav"] for u in w.gen.info["units"] for t in u["takes"]), timeout=300000)
    a = assemble(qtbot, w)
    b, _ = sf.read(STYLES / POD["native_file"], dtype="float32")
    assert a.shape == b.shape and (a == b).all()
    assert {f: sha(f) for f in raw} == raw
