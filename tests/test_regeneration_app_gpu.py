"""Phase 6I-A follow-up: the complete Regenerate Flagged workflow in the running application (GPU, real worker, real
Qwen3-TTS + Whisper, real MainWindow) — not only backend functions.

Throw-away project (cache\\tmp\\regen_app, git-ignored): two clean Signature Podcast Pro sentences + the owner's
malformed sentence ("everydaFirst", text left exactly as written). A correctable error is injected into sentence 2 the
way an older/incorrect result would look (its saved transcript misses a word; audio untouched). After Regenerate
Flagged the test checks: the new take is inspected and selected, the timeline clip and the audio that playback renders
are the new take, the Inspector/WER no longer show the resolved error, the existing master is refreshed, and the
malformed sentence is reported as NOT corrected with the script problem named — the script itself unchanged.

Run: envs\\app\\Scripts\\python.exe -I -m pytest tests\\test_regeneration_app_gpu.py -q -s
"""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest
from PySide6.QtWidgets import QMessageBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from zerovoice.app.mainwindow import MainWindow  # noqa: E402
from zerovoice.app.panels.inspector import ERROR_KINDS  # noqa: E402
from zerovoice.app.settings import AppSettings  # noqa: E402
from zerovoice.project.mix import render  # noqa: E402
from zerovoice.text import split_sentences  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")
STYLES = (Path(__file__).resolve().parents[1] / "voice_samples" / "owner" / "signature" / "styles")
POD_TEXT = json.loads((STYLES / "signature_podcast_pro.json").read_text(encoding="utf-8"))["takes"][0]["text"]
BAD = "Along the busy streets of everydaFirst stop: Harbour Market."
WORK = ROOT / "cache" / "tmp" / "regen_app"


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
    shutil.rmtree(WORK, ignore_errors=True)


def settle(qtbot, w, t=900):
    qtbot.waitUntil(lambda: bool(not w.gen.busy and not w.gen._pending_media and not w.prod.busy),
                    timeout=int(t * 1000))


def clip(w, u):
    return next(c for c in w.editor.project.tracks[0].clips if c.id == f"unit{u}")


def sel_take(info, u):
    un = info["units"][u]
    return next(t for t in un["takes"] if t["id"] == un["selected"])


def test_regenerate_flagged_end_to_end_in_the_app(qtbot, win):
    w = win
    logs = []
    w.gen.log.connect(logs.append)
    qtbot.waitUntil(lambda: bool(w.voices and w.presets), timeout=90000)
    w.voice_combo.setCurrentIndex(w.voice_combo.findData("owner/owner_signature"))
    w.style_combo.setCurrentIndex(w.style_combo.findData("signature_podcast_pro"))
    w.expert.reset()
    script = " ".join(split_sentences(POD_TEXT)[:2] + [BAD])
    w.script.setPlainText(script)
    w.generate_btn.click()
    settle(qtbot, w)
    if not w.inspector.data or not w.inspector.data["inspected"]:
        w.inspector.b_inspect.click(); settle(qtbot, w)
    info = w.gen.info
    assert len(info["units"]) == 3
    assert info["units"][2]["script_problems"][0]["kind"] == "joined"         # named before any regeneration
    assert 2 in info["flagged"], "the malformed sentence should be flagged by the recogniser"

    # an existing master (must be refreshed after regeneration, never played stale)
    w.master_now(); settle(qtbot, w)
    assert w.prod.master_current()
    master_before = w.prod.master_info["output"]

    # inject a correctable error on sentence 2: its saved transcript misses one word (an outdated/incorrect result)
    proj = Path(info["project"])
    t1 = sel_take(info, 1)
    asr_p = proj / "asr" / (Path(t1["wav"]).name + ".asr.json")
    a = json.loads(asr_p.read_text(encoding="utf-8"))
    dropped = a["words"].pop(2)["word"].strip()
    asr_p.write_text(json.dumps(a), encoding="utf-8")
    d = json.loads((proj / "takes.json").read_text(encoding="utf-8"))
    d["units"][1]["takes"][0]["inspection"]["version"] = 1                 # makes the app re-score from that file
    (proj / "takes.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
    w.gen.refresh(); settle(qtbot, w)
    info = w.gen.info
    assert 1 in info["flagged"] and sel_take(info, 1)["errors"] >= 1
    assert any(it["unit"] == 1 and it["kind"] in ERROR_KINDS for it in w.inspector.data["issues"])
    old_key = clip(w, 1).source
    errors_before = w.inspector.data["errors"]

    # Regenerate Flagged through the UI (one round: one new take per flagged sentence)
    w.expert.regen["max_attempts"].setValue(1); w.expert.regen["max_total"].setValue(8)
    w.expert.regen["max_errors"].setValue(0)
    w.inspector.b_regen.click()
    settle(qtbot, w)
    qtbot.waitUntil(lambda: bool(w._auto_stage is None and not w.prod.busy), timeout=300000)
    settle(qtbot, w)
    info = w.gen.info

    # 1) the new take was inspected and selected (existing policy), the resolved sentence is no longer flagged
    t_new = sel_take(info, 1)
    assert t_new["id"] == "u01_a1" and t_new["errors"] == 0, t_new
    assert 1 not in info["flagged"] and info["units"][1]["regen"]["result"] == "corrected"
    assert info["units"][0]["selected"] == "u00_a0"                         # unaffected sentence untouched

    # 2) the timeline clip and what playback renders are the NEW take's audio
    c = clip(w, 1)
    m = w.gen.media[t_new.get("play") or t_new["wav"]]
    assert c.source == m["key"] and c.source != old_key
    src = w.editor.sources.audio(c.source)
    mix = render(w.editor.project, c.position, c.end - c.position, w.editor.sources.audio)
    seg = src[c.src_in:c.src_in + (c.end - c.position)]
    seg = seg if seg.ndim == 2 else seg[:, None]
    assert np.allclose(mix[:, 0], seg[:, 0], atol=1e-4)
    w._play_unit(1)
    assert w.editor.player.project is w.editor.project                       # playback uses the updated timeline
    w.editor.player.stop(); w.editor.timer.stop()

    # 3) Inspector, WER and report refreshed: no error left for sentence 2, nothing shown as stale
    data = w.inspector.data
    assert not any(it["unit"] == 1 and it["kind"] in ERROR_KINDS for it in data["issues"])
    assert data["errors"] < errors_before and not data["mismatch"]
    assert w.inspector.summary.text().startswith("WER ")

    # 4) the master was refreshed from the new timeline
    assert w.prod.master_current() and w.prod.master_info["output"] != master_before

    # 5) the malformed sentence: bounded, NOT corrected, reported with the script problem; script unchanged
    if 2 in info["flagged"]:
        assert info["units"][2]["regen"]["result"] in ("unchanged", "improved")
        assert any("NOT corrected" in x for x in logs) and any("Sentence 3:" in x and "everydaFirst" in x for x in logs)
        row = next(r for r, it in enumerate(data["issues"]) if it["unit"] == 2 and it["kind"] in ERROR_KINDS)
        w.inspector.go(row)
        txt = w.inspector.compare.text()
        assert "Script check" in txt and "everydaFirst" in txt and "Regenerated:" in txt
    assert len(info["units"][2]["takes"]) <= 2                               # attempt limit respected
    assert "everydaFirst" in w.script.toPlainText() and info["units"][2]["text"] == BAD
    print(f"\n[regen-app] dropped word {dropped!r}; sentence 3 outcome: {info['units'][2].get('regen')}")


def test_split_sentence_keeps_its_audio_and_matching_inspection(qtbot, win):
    """A sentence split on the timeline: Regenerate Flagged must not leave old audio playing while the Inspector
    reports on a new take. The audio and edits stay; the inspection is for that audio; the better take is named."""
    w = win
    qtbot.waitUntil(lambda: bool(w.voices and w.presets), timeout=90000)
    settle(qtbot, w)
    w.voice_combo.setCurrentIndex(w.voice_combo.findData("owner/owner_signature"))
    w.style_combo.setCurrentIndex(w.style_combo.findData("signature_podcast_pro"))
    w.expert.reset()
    w.script.setPlainText(" ".join(split_sentences(POD_TEXT)[:2]))
    w.generate_btn.click()
    settle(qtbot, w)
    if not w.inspector.data or not w.inspector.data["inspected"]:
        w.inspector.b_inspect.click(); settle(qtbot, w)
    info = w.gen.info
    proj = Path(info["project"])
    t1 = sel_take(info, 1)                                      # inject a correctable error on sentence 2
    asr_p = proj / "asr" / (Path(t1["wav"]).name + ".asr.json")
    a = json.loads(asr_p.read_text(encoding="utf-8")); a["words"].pop(2)
    asr_p.write_text(json.dumps(a), encoding="utf-8")
    d = json.loads((proj / "takes.json").read_text(encoding="utf-8"))
    d["units"][1]["takes"][0]["inspection"]["version"] = 1
    (proj / "takes.json").write_text(json.dumps(d, indent=2), encoding="utf-8")
    w.gen.refresh(); settle(qtbot, w)
    assert 1 in w.gen.info["flagged"]
    c = clip(w, 1)
    from zerovoice.app.timeline.view import Selection
    mid = c.position + c.length // 2
    w.editor.canvas.set_selection(Selection(mid, mid, (w.editor.project.tracks[0].id,)))   # click = cursor
    w.a["split"].trigger()                                      # the user's edit: sentence 2 in two pieces
    pieces = [x for x in w.editor.project.tracks[0].clips if x.source == c.source]
    assert len(pieces) == 2 and w.gen.edited_units() == {1: "u01_a0"}
    before = w.editor.project.tracks[0].clips

    w.expert.regen["max_attempts"].setValue(1); w.expert.regen["max_total"].setValue(8)
    w.expert.regen["max_errors"].setValue(0)
    w.inspector.b_regen.click()
    settle(qtbot, w)
    qtbot.waitUntil(lambda: bool(w._auto_stage is None and not w.gen.busy), timeout=300000)
    info = w.gen.info
    u = info["units"][1]
    assert any(t["id"] == "u01_a1" for t in u["takes"])         # the new take was made and inspected
    assert u["selected"] == "u01_a0"                            # ...but the timeline audio is still a0: kept
    assert w.editor.project.tracks[0].clips == before           # edits and audio untouched
    assert u["held"]["take"] == "u01_a1" and u["held"]["current"] == "u01_a0"
    data = w.inspector.data                                     # Inspector reports the audio really on the timeline
    rows = [i for i, it in enumerate(data["issues"]) if it["unit"] == 1 and it["kind"] in ERROR_KINDS]
    assert rows and all(data["issues"][r]["take"] == "u01_a0" for r in rows) and not data["mismatch"]
    w.inspector.go(rows[0])
    assert "not applied" in w.inspector.compare.text() and "split or trimmed" in w.inspector.compare.text()
    w.a["undo"].trigger(); settle(qtbot, w)                     # undo Regenerate: still consistent, no loop
    assert not w.gen.busy
