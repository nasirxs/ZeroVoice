"""Phase 6A production workflow (GPU, real worker, ~1 min): Generate → Inspect → Master runs automatically when
enabled; the timeline is fitted to the window; the generated takes are bit-identical to the approved preset and never
changed by mastering; raw ⇄ mastered comparison switches at the same position. Data under cache\\tmp\\workflow."""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import hashlib
import json
import shutil
import sys
from pathlib import Path

import pytest
import soundfile as sf
from PySide6.QtWidgets import QMessageBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice.app.mainwindow import MainWindow  # noqa: E402
from zerovoice.app.settings import AppSettings  # noqa: E402
from zerovoice.project.model import SR  # noqa: E402

pytestmark = [pytest.mark.auto_workflow,
              pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")]
STYLES = (Path(__file__).resolve().parents[1] / "voice_samples" / "owner" / "signature" / "styles")
POD = json.loads((STYLES / "signature_podcast_pro.json").read_text(encoding="utf-8"))["takes"][0]
WORK = ROOT / "cache" / "tmp" / "workflow"


@pytest.fixture(scope="module")
def win(qapp):
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True)
    s = AppSettings(WORK / "s.ini"); s.set("paths/projects", str(WORK / "projects"))
    s.set("workflow/auto_inspect", True)
    w = MainWindow(s, start_worker=True)
    w.editor.sources.folder = WORK / "timeline"
    w.resize(1400, 860); w.show()
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
    yield w
    w.editor.undo.setClean(); w.close()


def test_generate_inspect_master_automatically_and_ab(qtbot, win):
    w = win
    assert w.cb_auto_master.isChecked() and w.cb_auto_inspect.isChecked()      # master on by default; inspect set
    qtbot.waitUntil(lambda: bool(w.voices and w.presets), timeout=120000)
    w.voice_combo.setCurrentIndex(w.voice_combo.findData("owner/owner_signature"))
    w.style_combo.setCurrentIndex(w.style_combo.findData("signature_podcast_pro"))
    w.expert.reset()
    w.script.setPlainText(POD["text"])
    qtbot.waitUntil(lambda: w.generate_btn.isEnabled(), timeout=60000)
    seen = []
    w.gen_progress.valueChanged.connect(lambda v: seen.append((v, w.gen_progress.maximum())))
    w.generate_btn.click()
    qtbot.waitUntil(lambda: w.prod.master_info is not None and not w.prod.busy and not w.gen.busy, timeout=900000)
    units = w.gen.info["units"]
    assert seen and seen[-1][1] == len(units)                                       # progress counted sentences
    assert w.inspector.data and w.inspector.data["inspected"] == len(units)         # inspected automatically
    r = w.prod.master_info
    assert r["report"]["preset"] == "podcast_pro" and r["report"]["within_spec"]                        # mastered with the style preset
    cv = w.editor.canvas
    assert cv.x0 == 0 and cv.x_of(w.editor.project.length) <= cv.width()           # fitted to width
    # takes untouched and identical to the approved preset
    proj = Path(w.gen.info["project"])
    res = {}
    jid = w.bridge.submit("assemble", project=str(proj), master=False)
    w.bridge.event.connect(lambda ev: res.update(ev=ev) if ev.get("id") == jid and ev["type"] in
                           ("result", "error") else None)
    qtbot.waitUntil(lambda: "ev" in res, timeout=120000)
    a, _ = sf.read(res["ev"]["result"]["native"], dtype="float32")
    b, _ = sf.read(STYLES / POD["native_file"], dtype="float32")
    assert a.shape == b.shape and (a == b).all()
    # master is aligned with the timeline (same length within 10 ms), so A/B keeps the position
    assert abs(sf.info(r["output"]).frames - w.editor.project.length) <= SR // 100
    w.editor.seek(SR * 3)
    w.a["ab"].trigger()
    qtbot.waitUntil(lambda: w.editor.previewing == "master" and w.editor.player.playing, timeout=20000)
    qtbot.wait(300)
    p1 = w.editor.player.position()
    assert SR * 3 <= p1 < SR * 5
    w.a["ab"].trigger()                                                               # back to raw, same place
    assert w.editor.previewing is None and w.editor.player.playing
    assert abs(w.editor.position() - p1) < SR // 2
    qtbot.wait(200)
    assert max(w.editor.player.meter) > 0.001                                          # meters see real audio
    w.editor.stop()
