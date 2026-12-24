"""v0.1 acceptance run, part 2 (GPU, real worker, ~4 min). Covers the acceptance tests not exercised elsewhere:
 3  UI responsive while generating (worst timer latency < 100 ms)
 10 generated project: Save -> close -> reopen = identical render, identical takes, undo-free and clean
 11 peak VRAM < 6 GB; idle unload frees the model; Whisper runs only after Qwen is unloaded
 12 the stock-engine fallback toggle renders Podcast Pro bit-identically
 15 privacy: the whole session runs with networking blocked (dead proxy) and the worker's offline flags set, and
    leaves `git status` unchanged
Other acceptance tests: 1 test_app_shell (launcher), 2/4 test_generation_ui, 5-8/14 test_qa_ui, 9 test_timeline_ui /
test_project_edit, 13 test_recording, 16 the existing engine suites. Data under cache\\tmp\\acceptance (git-ignored).
"""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import json
import os
import shutil
import subprocess
import sys
import threading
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
from zerovoice.project.mix import render  # noqa: E402

pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")
STYLES = (Path(__file__).resolve().parents[1] / "voice_samples" / "owner" / "signature" / "styles")
POD = json.loads((STYLES / "signature_podcast_pro.json").read_text(encoding="utf-8"))["takes"][0]
POD_TEXT, POD_REF = POD["text"], STYLES / POD["native_file"]
WORK = ROOT / "cache" / "tmp" / "acceptance"
DEAD = "http://127.0.0.1:9"          # discard port: any network attempt fails


def git_status():
    return subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, capture_output=True,
                          text=True).stdout.splitlines()


def vram_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return float(out.split()[0])


class VramSampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True); self.peak = 0.0; self.stop_ev = threading.Event()

    def run(self):
        while not self.stop_ev.is_set():
            self.peak = max(self.peak, vram_mb()); time.sleep(0.25)


@pytest.fixture(scope="module")
def win(qapp):
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True)
    before = git_status()
    saved = {k: os.environ.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "NO_PROXY")}
    os.environ.update(HTTP_PROXY=DEAD, HTTPS_PROXY=DEAD, ALL_PROXY=DEAD, NO_PROXY="")   # inherited by the worker
    s = AppSettings(WORK / "s.ini"); s.set("paths/projects", str(WORK / "projects"))
    w = MainWindow(s, start_worker=True)
    w.editor.sources.folder = WORK / "timeline"
    w.resize(1400, 860); w.show()
    QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
    yield w, before
    w.editor.undo.setClean(); w.close()
    for k, v in saved.items():
        os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


def wait(qtbot, pred, t):
    qtbot.waitUntil(pred, timeout=int(t * 1000))


def settle(qtbot, w, t=900):
    wait(qtbot, lambda: not w.gen.busy and not w.gen._pending_media and not w.prod.busy and not w.session.loading, t)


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


def generate_podcast(qtbot, w):
    w.voice_combo.setCurrentIndex(w.voice_combo.findData("owner/owner_signature"))
    w.style_combo.setCurrentIndex(w.style_combo.findData("signature_podcast_pro"))
    w.expert.reset()
    w.script.setPlainText(POD_TEXT)
    wait(qtbot, lambda: w.generate_btn.isEnabled(), 60)
    w.generate_btn.click()
    settle(qtbot, w)


def test_responsive_vram_idle_unload_whisper_order(qtbot, win):
    w, _ = win
    wait(qtbot, lambda: bool(w.voices and w.presets), 120)
    assert w.bridge.hello["offline"], "worker must run with the offline flags set"
    timeline = []
    w.bridge.engine_state.connect(lambda s: timeline.append(("state", s)))
    w.bridge.event.connect(lambda ev: timeline.append(("inspect", ev.get("done")))
                           if ev.get("type") == "progress" and ev.get("stage") == "inspect" else None)
    sampler = VramSampler(); sampler.start()
    w.max_latency_ms = 0.0
    generate_podcast(qtbot, w)
    gen_latency = w.max_latency_ms
    assert gen_latency < 100, f"worst UI timer latency while generating: {gen_latency:.0f} ms"       # acceptance 3
    res = call(qtbot, w, "assemble", project=w.gen.info["project"], master=False)
    assert same(res["native"], POD_REF)                                                 # with networking blocked
    # Whisper only after Qwen is unloaded: Qwen is LOADED when Inspect All starts (acceptance 11)
    assert w.bridge.state == "loaded", w.bridge.state
    loaded_mb = vram_mb()
    mark = len(timeline)
    w.inspect_all()
    settle(qtbot, w)
    ev = timeline[mark:]
    first = next(i for i, e in enumerate(ev) if e[0] == "inspect")
    before = [e[1] for e in ev[:first] if e[0] == "state"]
    assert "idle" in before and "loaded" not in before, ev[:first + 1]    # unloaded before transcription began
    assert w.inspector.data and w.inspector.data["inspected"] == len(w.gen.info["units"])
    # idle unload: load Qwen again, then let the idle timeout unload it
    call(qtbot, w, "load")
    wait(qtbot, lambda: w.bridge.state == "loaded", 120)
    loaded_mb = max(loaded_mb, vram_mb())
    w.bridge.immediate("set_idle_timeout", seconds=3)
    wait(qtbot, lambda: w.bridge.state == "idle", 60)
    qtbot.wait(1500)
    idle_mb = vram_mb()
    assert idle_mb < loaded_mb - 2000, (loaded_mb, idle_mb)
    w.bridge.immediate("set_idle_timeout", seconds=600)
    sampler.stop_ev.set(); sampler.join()
    assert sampler.peak < 6144, f"peak VRAM {sampler.peak:.0f} MB"                                  # < 6 GB
    print(f"\n[acceptance] worst UI latency {gen_latency:.0f} ms, peak VRAM {sampler.peak:.0f} MB, "
          f"loaded {loaded_mb:.0f} MB -> idle {idle_mb:.0f} MB; states before Whisper: {before}")


def test_save_close_reopen_generated_project(qtbot, win):
    w, _ = win
    settle(qtbot, w)
    # since 6P an untitled generation is saved as ONE .zvproj file (Save > Save as)
    from zerovoice.project import container
    folder = Path(w.gen.info["project"])
    takes = (folder / "takes.json").read_bytes()
    mix = render(w.editor.project, 0, w.editor.project.length, w.editor.sources.audio)
    clips = w.editor.project.tracks[0].clips
    out = WORK / "projects" / "Acceptance.zvproj"
    out.parent.mkdir(parents=True, exist_ok=True)
    assert w.session.save_as(str(out)) and out.is_file() and not w.session.dirty
    assert {"project.json", "takes.json"} <= {e["path"] for e in container.verify(out)["files"]}
    assert w.session.close() and not w.editor.project.length and w.gen.info is None
    w.session.open(str(out))
    settle(qtbot, w)
    wait(qtbot, lambda: bool(w.gen.info and w.gen.info.get("units")), 60)
    settle(qtbot, w)
    got = render(w.editor.project, 0, w.editor.project.length, w.editor.sources.audio)
    assert got.shape == mix.shape and np.array_equal(got, mix)                       # identical render
    assert w.session.file == out
    assert (w.session.folder / "takes.json").read_bytes() == takes                   # identical takes
    assert w.editor.project.tracks[0].clips == clips                                 # not re-laid out
    assert w.editor.undo.count() == 0 and not w.session.dirty                        # undo-free, clean
    assert w.script.toPlainText() == POD_TEXT and w.style_combo.currentData() == "signature_podcast_pro"
    assert w.inspector.data and w.inspector.data["inspected"] == len(w.gen.info["units"])   # inspection restored


def test_stock_fallback_bit_identical(qtbot, win):
    w, _ = win
    settle(qtbot, w)
    old_pid = w.bridge.hello["pid"]
    w.a["stock"].trigger()                                       # Tools › Use Stock Engine
    wait(qtbot, lambda: w.bridge.ready and w.bridge.hello["pid"] != old_pid, 120)
    assert w.bridge.hello["mode"] == "stock" and w.bridge.hello["offline"]
    wait(qtbot, lambda: bool(w.voices and w.presets), 60)
    generate_podcast(qtbot, w)
    res = call(qtbot, w, "assemble", project=w.gen.info["project"], master=False)
    assert same(res["native"], POD_REF), "stock fallback is not bit-identical"
    w.a["stock"].trigger()
    wait(qtbot, lambda: w.bridge.ready and w.bridge.hello["mode"] == "fast", 120)


def test_privacy_git_status_unchanged(qtbot, win):
    w, before = win
    settle(qtbot, w)
    assert git_status() == before, "the session created files Git would see"
