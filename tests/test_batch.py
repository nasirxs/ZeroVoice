"""M6 batch generation (GPU, real worker, ~1-2 min): 2 scripts -> 2 projects, each inspected, mastered and exported
(WAV 24-bit / 48 kHz, ffprobe-checked, loudness within spec); a bad item fails without stopping the batch and Retry
completes it; existing outputs are never replaced. Data under cache\\tmp\\batch (git-ignored)."""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import shutil
import sys
from pathlib import Path

import pytest
from PySide6.QtWidgets import QMessageBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice.app.mainwindow import MainWindow  # noqa: E402
from zerovoice.app.settings import AppSettings  # noqa: E402
from zerovoice.export import probe  # noqa: E402
from zerovoice.mastering import measure  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")
WORK = ROOT / "cache" / "tmp" / "batch"


@pytest.fixture(scope="module")
def win(qapp):
    shutil.rmtree(WORK, ignore_errors=True); (WORK / "scripts").mkdir(parents=True)
    s = AppSettings(WORK / "s.ini"); s.set("paths/projects", str(WORK / "projects"))
    w = MainWindow(s, start_worker=True)
    w.editor.sources.folder = WORK / "timeline"
    w.show()
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
    yield w
    w.editor.undo.setClean(); w.close()


def test_batch_two_scripts_with_failure_and_retry(qtbot, win):
    w = win
    qtbot.waitUntil(lambda: bool(w.voices and w.presets), timeout=120000)
    w.voice_combo.setCurrentIndex(w.voice_combo.findData("owner/owner_signature"))
    w.style_combo.setCurrentIndex(w.style_combo.findData("signature_podcast_pro"))
    a = WORK / "scripts" / "one.txt"; b = WORK / "scripts" / "two.txt"
    a.write_text("Welcome back to the show. Today we keep it short.", encoding="utf-8")
    b.write_text("   ", encoding="utf-8")                                    # empty: must fail, not stop the batch
    out = WORK / "out"
    (out).mkdir(parents=True)
    (out / "keep_me.wav").write_bytes(b"not audio")
    w.a["batch"].trigger()
    assert w.bottom_tabs.currentWidget() is w.batch_panel
    w.batch_panel.out = out
    w.batch_panel.add([str(a), str(b)])
    w.batch_panel.b_start.click()
    bt = w.batch
    qtbot.waitUntil(lambda: not bt.running, timeout=900000)
    one, two = bt.items
    assert one["state"] == "done" and two["state"] == "failed" and "empty" in two["error"]
    assert w.batch_panel.table.cellWidget(1, 4).text() == "Retry"
    b.write_text("And honestly, the answer is simpler than you might think.", encoding="utf-8")
    w.batch_panel.table.cellWidget(1, 4).click()
    qtbot.waitUntil(lambda: not bt.running and bt.items[1]["state"] in ("done", "failed"), timeout=900000)
    assert bt.items[1]["state"] == "done", bt.items[1]
    for it in bt.items:
        p = probe(it["output"])
        assert Path(it["output"]).parent == out and p["sample_rate"] == 48000 and p["codec"] == "pcm_s24le"
        loud = measure(it["output"])
        assert abs(loud.integrated - (-16.0)) <= 0.5 and loud.true_peak <= -1.0, loud      # podcast_pro stereo
        assert (Path(it["project"]) / "takes.json").is_file()
    assert (out / "keep_me.wav").read_bytes() == b"not audio"
    # same project names again -> numbered outputs, nothing replaced
    first = Path(bt.items[0]["output"])
    from zerovoice.app.batch import free_name
    assert free_name(out, first.stem) == out / f"{first.stem}_2.wav"


def test_batch_survives_engine_restart(qtbot, win):
    """Review fix: an engine restart (Stop now / engine switch / crash) repeats the interrupted step instead of failing
    the item (or hanging the batch)."""
    w = win
    bt = w.batch
    c = WORK / "scripts" / "three.txt"
    c.write_text("We restart the engine in the middle of this one.", encoding="utf-8")
    n = len(bt.items)
    w.batch_panel.add([str(c)])
    w.batch_panel.b_start.click()
    qtbot.waitUntil(lambda: bt.job is not None and w.bridge.jobs.get(bt.job, {}).get("state") == "running",
                    timeout=120000)
    w.bridge.restart()                                       # engine goes away under the running step
    qtbot.waitUntil(lambda: not bt.running, timeout=900000)
    it = bt.items[n]
    assert it["state"] == "done" and it["restarts"] == 1, it
    assert probe(it["output"])["sample_rate"] == 48000
