"""Phase 6L-F: one minimal end-to-end mixed-performance generation in the running application (GPU, real worker,
real Qwen3-TTS, real MainWindow; no Whisper). Throw-away project in cache\\tmp\\perf_app (git-ignored).

Two sentences with the default Owner Signature Voice; then sentence 2 gets "Signature Dramatic Reveal" through the
Performance row (cursor in sentence 2 -> Sentences). Checks: only sentence 2 is re-rendered, with that profile, and its
new take is selected and on the timeline; sentence 1 (take, clip) is untouched; a section pause appears between the
profiles; the assignment survives reopening the project; Undo restores the previous profile record.

Run: envs\\app\\Scripts\\python.exe -I -m pytest tests\\test_performance_profiles_gpu.py -q -s
"""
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
from zerovoice.worker.jobs import project_info  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")
WORK = ROOT / "cache" / "tmp" / "perf_app"
TEXT = "The hook comes first, and it is short. Then the reveal changes everything."
PERF = "owner/signature_dramatic_reveal"


@pytest.fixture(scope="module")
def win(qapp):
    shutil.rmtree(WORK, ignore_errors=True)
    WORK.mkdir(parents=True)
    s = AppSettings(WORK / "s.ini")
    s.set("paths/projects", str(WORK / "projects"))
    w = MainWindow(s, start_worker=True)
    w.editor.sources.folder = WORK / "timeline"
    w.resize(1400, 860); w.show()
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
    yield w
    w.close()
    shutil.rmtree(WORK, ignore_errors=True)


def settle(qtbot, w, t=600):
    qtbot.waitUntil(lambda: bool(not w.gen.busy and not w.gen._pending_media and not w.prod.busy),
                    timeout=int(t * 1000))


def clip(w, u):
    return next(c for c in w.editor.project.tracks[0].clips if c.id == f"unit{u}")


def test_mixed_performance_in_the_app(qtbot, win):
    w = win
    qtbot.waitUntil(lambda: bool(w.voices and w.presets), timeout=90000)
    assert w.voice_combo.currentData() == "owner/owner_signature"               # original stays the default
    assert w.perf_combo.findData(PERF) > 0
    w.style_combo.setCurrentIndex(w.style_combo.findData("signature_podcast_pro"))
    w.expert.reset()
    w.cb_auto_inspect.setChecked(False)
    w.script.setPlainText(TEXT)
    w.generate_btn.click(); settle(qtbot, w)
    info = w.gen.info
    assert [u["voice_effective"] for u in info["units"]] == ["owner/owner_signature"] * 2
    s0 = (info["units"][0]["selected"], clip(w, 0).source, clip(w, 0).position)

    w.gen.set_delivery(post={"section_pause_s": 0.8}, label="Voice Processing"); settle(qtbot, w)
    c = w.script.textCursor(); c.setPosition(TEXT.index("reveal")); w.script.setTextCursor(c)
    w.perf_combo.setCurrentIndex(w.perf_combo.findData(PERF))
    w.b_perf_sel.click()
    qtbot.waitUntil(lambda: bool(w.gen.info["units"][1].get("voice") == PERF), timeout=120000)
    qtbot.waitUntil(lambda: bool(len(w.gen.info["units"][1]["takes"]) == 2), timeout=600000)
    settle(qtbot, w)
    u0, u1 = w.gen.info["units"]
    new = next(t for t in u1["takes"] if t["id"] == "u01_a1")
    assert new["voice"] == PERF and u1["selected"] == "u01_a1"                  # rendered with the profile, selected
    assert len(u0["takes"]) == 1 and (u0["selected"], clip(w, 0).source, clip(w, 0).position) == s0
    assert clip(w, 1).source == w.gen.media[new.get("play") or new["wav"]]["key"]      # timeline plays the new take
    assert u0["pause_after_s"] == 0.8 and clip(w, 1).position - clip(w, 0).end == round(0.8 * 48000)
    assert "Dramatic Reveal" in w.perf_label.text()
    again = project_info(w.gen.info["project"])                                  # save / load
    assert again["units"][1]["voice"] == PERF and again["units"][1]["selected"] == "u01_a1"

    for _ in range(2):                                                           # undo New Take, then the profile
        w.a["undo"].trigger(); settle(qtbot, w)
    qtbot.waitUntil(lambda: bool(project_info(w.gen.info["project"])["units"][1]["voice"] is None), timeout=60000)
    assert project_info(w.gen.info["project"])["units"][1]["selected"] == "u01_a0"
