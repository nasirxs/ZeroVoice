"""Phase 6Q Speech-to-Text Studio — CPU tests (Whisper replaced by recorded results / a stub process)."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from zerovoice import metadata as M
from zerovoice import stt

SR = 48000
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def work():
    d = ROOT / "cache" / "tmp" / "stt_test"
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    yield d


def W(word, a, b):
    return {"word": word, "start": a, "end": b, "probability": 0.9}


ASR = {"language": "en", "language_probability": 0.99, "task": "transcribe", "duration": 6.0, "device": "cuda",
       "words": [W(" Hello", 0.5, 0.8), W(" there.", 0.85, 1.2), W(" This", 1.5, 1.7), W(" is", 1.75, 1.85),
                 W(" a", 1.9, 1.95), W(" test!", 2.0, 2.4), W(" After", 4.5, 4.8), W(" a", 4.85, 4.9),
                 W(" pause", 4.95, 5.4)],
       "segments": [{"start": 0.5, "end": 2.4, "text": " Hello there. This is a test!"},
                    {"start": 4.5, "end": 5.4, "text": " After a pause"}]}


def test_sentences_cache_stale_and_exports(work):
    tr = stt.from_asr(ASR, {"kind": "file", "path": "C:/x/Talk.wav", "fingerprint": "sha256:aa"}, {"vad": True})
    assert [s["text"] for s in tr["sentences"]] == ["Hello there.", "This is a test!", "After a pause"]
    assert tr["sentences"][1]["start"] == 1.5 and tr["sentences"][1]["end"] == 2.4 and tr["name"] == "Talk"
    ur = stt.sentences({"words": [W(" یہ", 0, .3), W(" ٹیسٹ", .35, .8), W(" ہے۔", .85, 1.1), W(" کیا؟", 1.3, 1.6)]})
    assert [s["text"] for s in ur] == ["یہ ٹیسٹ ہے۔", "کیا؟"]                           # Urdu full stop / question
    zh = stt.sentences({"words": [W("你好", 0, .4), W("世界。", .4, .9), W("再见", 1, 1.3)]})
    assert zh[0]["text"] == "你好世界。" and stt.word_count("你好世界。") == 4                 # no spaces added
    run_on = [W(f" w{i}", i * .3 + (.5 if i == 14 else 0), i * .3 + .25) for i in range(80)]   # no punctuation
    rs = stt.sentences({"words": run_on})
    assert [len(s["words"]) for s in rs][0] == 14 and all(s["end"] - s["start"] <= 15 for s in rs)
    seg = stt.sentences({"segments": ASR["segments"]})                                   # word timestamps off
    assert [(s["start"], s["timing"]) for s in seg] == [(0.5, "segment"), (4.5, "segment")]
    k = stt.cache_key("sha256:aa", {"language": "auto"})
    assert k == stt.cache_key("sha256:aa", {"language": "auto", "device": "cpu"})          # device: same result
    assert len({k, stt.cache_key("sha256:ab", {}), stt.cache_key("sha256:aa", {"task": "translate"}),
                stt.cache_key("sha256:aa", {"language": "ur"}), stt.cache_key("sha256:aa", {"vad": True})}) == 5
    stt.cache_save(work / "c", k, tr); assert stt.cache_load(work / "c", k)["sentences"] == tr["sentences"]
    assert not stt.is_stale(tr, "sha256:aa") and stt.is_stale(tr, "sha256:bb") and stt.is_stale(tr, None)
    assert stt.at(tr, 2.0) == 1 and stt.at(tr, 3.0) == -1
    tr["sentences"][1]["text"] = "This is an edited test!"
    assert stt.stats(tr) == {"words": 10, "sentences": 3, "edited": 1, "duration": 6.0}
    files = stt.export(tr, work / "out" / "Mein Hörbuch", production_id="Folge 1")
    assert [p.name for p in files] == [f"Mein Hörbuch.{e}" for e in stt.FORMATS]
    srt = (work / "out" / "Mein Hörbuch.srt").read_text(encoding="utf-8")
    assert srt.startswith("1\n00:00:00,500 --> 00:00:01,200\nHello there.\n\n2\n00:00:01,500 --> 00:00:02,400\n"
                          "This is an edited test!")                                # edited text, measured span
    assert (work / "out" / "Mein Hörbuch.vtt").read_text(encoding="utf-8").startswith("WEBVTT")
    assert (work / "out" / "Mein Hörbuch.txt").read_text(encoding="utf-8").splitlines()[1] == "This is an edited test!"
    rows = (work / "out" / "Mein Hörbuch.csv").read_text(encoding="utf-8").splitlines()
    assert rows[0].startswith("index,start,end") and ",True,This is an edited test!,This is a test!" in rows[2]
    j = json.loads((work / "out" / "Mein Hörbuch.json").read_text(encoding="utf-8"))
    assert j["production_id"] == "Folge 1" and j["production_key"] == "Folge_1" and j["source"]["file"] == "Talk.wav"
    assert "path" not in j["source"] and j["sentences"][1]["edited"] and j["sentences"][1]["measured"] == "This is a test!"
    stt.export(tr, work / "out" / "T", ["txt"], txt_timestamps=True)
    assert (work / "out" / "T.txt").read_text(encoding="utf-8").startswith("[00:00:00.500 --> 00:00:01.200] Hello there.")
    for s in tr["sentences"]:
        s["text"] = " "
    with pytest.raises(stt.TranscriptError, match="empty"):
        stt.export(tr, work / "out" / "E")
    assert not list((work / "out").glob("E.*"))


FAKE = r'''
import json, sys, time
from pathlib import Path
a = sys.argv[1:]
out = Path(a[a.index("--out-dir") + 1]); audio = Path(a[0])
print("[load] faster-whisper-large-v3 cpu int8 in 0.1s", flush=True)
if "--slow" in a or audio.stem == "slow":
    time.sleep(30)
for e in (1.0, 2.5, 4.0):
    print(f"[progress] {e} 4.0", flush=True)
(out / (audio.name + ".asr.json")).write_text(json.dumps({"args": a, "words": [], "segments": []}))
'''


def test_worker_job_passes_settings_reports_progress_and_cancels(work, monkeypatch):
    from zerovoice.worker import jobs
    (work / "fake.py").write_text(FAKE, encoding="utf-8")
    monkeypatch.setattr(jobs, "WHISPER_PY", Path(sys.executable)); monkeypatch.setattr(jobs, "TRANSCRIBE_SCRIPT", work / "fake.py")
    ev, unloaded = [], []
    mgr = type("M", (), {"unload": lambda self: unloaded.append(1)})()
    r = jobs.job_transcribe(mgr, jobs.Context(ev.append), audio=str(work / "a.wav"), out_dir=str(work / "asr"),
                            language="ur", task="translate", words=False, vad=True, beam=1, device="auto")
    assert unloaded and r["args"][r["args"].index("--language") + 1] == "ur"           # GPU freed first
    for flag in ("--no-words", "--vad", "--progress"):
        assert flag in r["args"]
    assert r["args"][r["args"].index("--task") + 1] == "translate" and r["args"][r["args"].index("--device") + 1] == "auto"
    prog = [(e["done"], e["total"]) for e in ev if e.get("done") is not None]
    assert prog == [(1.0, 4.0), (2.5, 4.0), (4.0, 4.0)] and any("loaded" in e for e in ev)
    import time
    t0 = time.time()
    with pytest.raises(jobs.Cancelled):
        jobs.job_transcribe(mgr, jobs.Context(is_cancelled=lambda: time.time() - t0 > 1), audio=str(work / "slow.wav"),
                            out_dir=str(work / "asr"))
    assert time.time() - t0 < 10 and not (work / "asr" / "slow.wav.asr.json").exists()


def _tone(path: Path, secs: float, sr: int = 44100):
    t = np.arange(int(secs * sr)) / sr
    sf.write(str(path), (0.3 * np.sin(2 * np.pi * 300 * t)).astype("float32"), sr)
    return path


def test_studio_sources_progress_edit_export_persist(work, qtbot, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from zerovoice.app import mainwindow as mwmod
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.panels import stt as P
    from zerovoice.app.settings import AppSettings
    from zerovoice.project.model import Clip, Project, Track
    monkeypatch.setattr(P, "CACHE", work / "cache")
    s = AppSettings(work / "s.ini"); s.set("paths/projects", str(work / "projects"))
    w = MainWindow(s, start_worker=False); qtbot.addWidget(w)
    pan = w.stt_panel
    monkeypatch.setattr(type(w.bridge), "ready", property(lambda self: True))
    subs, cancels = [], []
    monkeypatch.setattr(w.bridge, "submit", lambda op, **kw: subs.append((op, kw)) or f"j{len(subs)}")
    monkeypatch.setattr(w.bridge, "cancel", cancels.append)
    emit = w.bridge.event.emit

    def run(kind, result=ASR, **opt):
        pan.source.setCurrentIndex([k for k, _ in P.SOURCES].index(kind))
        n = len(subs); pan.start()
        qtbot.waitUntil(lambda: len(subs) > n or pan.job is None, timeout=30000)
        if len(subs) == n:
            return None
        jid = f"j{len(subs)}"
        if result is not None:
            emit({"id": jid, "type": "result", "result": result})
        return subs[-1][1]

    # 1. imported audio (44.1 kHz) -> 16 kHz mono for Whisper; settings passed; source untouched
    src = _tone(work / "talk.wav", 6.0); before = src.read_bytes()
    pan.file = str(src); pan.lang.setCurrentIndex(pan.lang.findData("ur")); pan.task.setCurrentIndex(1)
    pan.vad.setChecked(True); pan.quality.setCurrentIndex(1)
    kw = run("file", result=None)
    assert subs[-1][0] == "transcribe" and (kw["language"], kw["task"], kw["vad"], kw["beam"], kw["device"]) == \
        ("ur", "translate", True, 1, "auto")
    info = sf.info(kw["audio"]); assert (info.samplerate, info.channels) == (16000, 1) and abs(info.duration - 6) < .01
    # progress: percent always, ETA only once measurable
    emit({"id": "j1", "type": "progress", "stage": "transcribe", "done": 1.0, "total": 4.0})
    assert "25%" in pan.status.text() and "left" not in pan.status.text()
    pan.job["first"] = (pan.job["clock"].elapsed() - 5000, 0.0)
    emit({"id": "j1", "type": "progress", "stage": "transcribe", "done": 2.0, "total": 4.0})
    assert "50%" in pan.status.text() and "about 5 s left" in pan.status.text()
    emit({"id": "j1", "type": "result", "result": ASR})
    assert pan.table.rowCount() == 3 and pan.table.item(1, 2).text() == "This is a test!"
    assert "9 words" in pan.info.text() and src.read_bytes() == before
    # same audio + settings -> cached result reused, no new job
    run("file", result=None); assert len(subs) == 1 and "Reused" in pan.status.text() and len(pan.items) == 2
    # 2. video file (FFmpeg extracts the audio stream)
    vid = work / "clip.mp4"
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=300:sample_rate=48000", "-t", "2", "-c:v", "mpeg4",
                    "-c:a", "aac", "-shortest", str(vid)], check=True)
    pan.file = str(vid); pan.lang.setCurrentIndex(0); pan.task.setCurrentIndex(0)
    kw = run("file"); assert abs(sf.info(kw["audio"]).duration - 2) < .1 and kw["language"] == "auto"
    # 3. microphone recording (read only)
    rec = _tone(work / "rec_test.wav", 3.0, 48000); w.editor.last_recording = {"path": str(rec)}
    kw = run("recording"); assert abs(sf.info(kw["audio"]).duration - 3) < .01
    # 4. timeline: whole, range, clip — measured from the final mix; 6J-A subtitle reuse
    key = w.editor.sources.prepare(src); L = w.editor.sources.frames(key)
    c1, c2 = Clip(key, 0, L, 0), Clip(key, 0, SR, L + SR)
    w.editor.set_project(Project((Track("Voice", (c1, c2)), Track("Recording / Import")), sources=((key, str(src)),)))
    kw = run("timeline"); assert abs(sf.info(kw["audio"]).frames - (L + 2 * SR)) <= 1
    assert w._transcript["project"] is w.editor.project and w._transcript["asr"]["timeline"]
    from zerovoice.app.timeline.view import Selection
    w.editor.canvas.set_selection(Selection(SR, 3 * SR, ()))
    kw = run("range"); assert sf.info(kw["audio"]).frames == 2 * SR
    w.editor.canvas.set_selection(Selection(L + SR + 10, L + SR + 10, ()))
    kw = run("clip"); assert sf.info(kw["audio"]).frames == SR and pan.tr["source"]["offset"] == L + SR
    seeks = []; monkeypatch.setattr(w.editor, "seek", seeks.append)
    pan.seek_row(1); assert seeks == [L + SR + round(1.5 * SR)]                        # sentence -> audio position
    # 5. editing: undo / redo, search & replace, copy, send to script
    pan.table.item(0, 2).setText("Hello, world.")
    assert pan.tr["sentences"][0]["text"] == "Hello, world." and "1 edited" in pan.info.text()
    pan.undo.undo(); assert pan.table.item(0, 2).text() == "Hello there."
    pan.undo.redo(); assert pan.tr["sentences"][0]["text"] == "Hello, world."
    pan.find.setText("TEST"); pan.repl.setText("demo"); pan.replace_all()
    assert pan.tr["sentences"][1]["text"] == "This is a demo!"; pan.undo.undo()
    assert pan.tr["sentences"][1]["text"] == "This is a test!"
    pan.find_next(); assert pan.table.currentRow() == 1
    pan.copy_all()
    from PySide6.QtWidgets import QApplication
    assert QApplication.clipboard().text().splitlines()[0] == "Hello, world."
    w.script.setPlainText("My own script")
    monkeypatch.setattr(P, "ask_script", lambda parent: None); pan.send_to_script()
    assert w.script.toPlainText() == "My own script"                                   # never overwritten silently
    monkeypatch.setattr(P, "ask_script", lambda parent: "append"); pan.send_to_script()
    assert w.script.toPlainText().startswith("My own script\n\nHello, world.\nThis is a test!")
    # 6. export: user's name, optional Production ID, overwrite protection
    monkeypatch.setattr(P.ExportDialog, "options", lambda self: {"name": "Interview: Teil 1", "production_id": "",
                                                                 "formats": list(stt.FORMATS), "txt_timestamps": True})
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(work / "ex" / "Interview_ Teil 1"), "")))
    pan.export()
    for e in stt.FORMATS:
        assert (work / "ex" / f"Interview_ Teil 1.{e}").stat().st_size > 20
    (work / "ex" / "Interview_ Teil 1.srt").write_text("keep", encoding="utf-8")
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    pan.export(); assert (work / "ex" / "Interview_ Teil 1.srt").read_text(encoding="utf-8") == "keep"
    # 7. saved with the project; stale when the audio changes
    st = json.loads(json.dumps(w.ui_state()))
    assert len(st["transcripts"]) == 7 and st["transcripts"][-1]["sentences"][0]["text"] == "Hello, world."
    w2 = MainWindow(s, start_worker=False); qtbot.addWidget(w2)
    w2.editor.set_project(w.editor.project); w2.apply_ui_state(st)
    assert w2.stt_panel.saved.count() == 7 and w2.stt_panel.table.item(0, 2).text() == "Hello, world."
    assert "⚠" not in w2.stt_panel.info.text()
    w2.stt_panel.saved.setCurrentIndex(0); assert "⚠" not in w2.stt_panel.info.text()
    _tone(src, 5.0); w2.stt_panel._pick(); assert "⚠" in w2.stt_panel.info.text()      # file changed -> stale
    # 8. cancel: nothing saved; empty result: no empty export
    n = len(pan.items)
    pan.words.setChecked(False)                                                       # new settings: not cached
    run("timeline", result=None); pan.cancel()
    assert cancels == [f"j{len(subs)}"] and pan.job is None and len(pan.items) == n
    emit({"id": f"j{len(subs)}", "type": "cancelled"}); assert len(pan.items) == n
    w.editor.set_project(Project((Track("Voice", (Clip(key, 0, SR, 0),)), Track("Recording / Import")),
                                 sources=((key, str(src)),)))
    run("timeline", result={"language": "en", "words": [], "segments": []})
    warned = []; monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warned.append(a[2])))
    pan.export(); assert warned and "empty" in warned[-1]
    for x in (w, w2):
        x.editor.undo.setClean(); x.bridge._expect_exit = True; x.stt_panel.items = []; x.script.setPlainText("")
        x.close()
