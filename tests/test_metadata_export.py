"""Phase 6J-A: timeline metadata + subtitles (CPU; synthetic audio and takes under cache\\tmp\\metadata).

Timings are checked against the ACTUAL rendered audio: tone bursts are placed where the metadata says, in the
48 kHz render and in an FFmpeg 44.1 kHz conversion (the export path's resampler)."""
import csv
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from zerovoice import metadata as M
from zerovoice.project.mix import render
from zerovoice.project.model import Clip, Project, Track

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "cache" / "tmp" / "metadata"
SR = 48000
pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")


@pytest.fixture
def work():
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True)
    yield WORK
    shutil.rmtree(WORK, ignore_errors=True)


def burst(n, f=440.0, amp=0.3):
    t = np.arange(n) / SR
    x = (amp * np.cos(2 * np.pi * f * t)).astype(np.float32)          # full level at sample 0
    return np.stack([x, x], 1)


def asr_json(path: Path, words, dur):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"duration": dur, "words": [{"word": " " + w, "start": s, "end": e, "probability": .9}
                                                           for w, s, e in words]}), encoding="utf-8")
    return str(path)


def scenario(work):
    """3 sentences. S1: take a1 (regenerated; a0 unused), moved, whole, inspected OK, words measured.
    S2: split in two pieces + trimmed, words measured. S3: Final Studio speed (processed copy), inspected OK.
    S4: deleted from the timeline. Music overlaps S1; a muted track; a recording; gaps between clips."""
    L = {"u0a0": SR, "u0a1": SR, "u1a0": 2 * SR, "u2a0": SR, "u2fx": int(0.8 * SR), "u3a0": SR, "music": 3 * SR,
         "muted": SR, "rec": SR // 2}
    audio = {k: burst(n, 300 + 40 * i) for i, (k, n) in enumerate(L.items())}
    info = {"script": "Hello there. This is two. Third one here. Fourth.", "voice": "owner/owner_signature",
            "preset": "signature_podcast_pro", "unit": "sentence", "units": [
                {"index": 0, "text": "Hello there.", "selected": "u00_a1", "approved": None, "takes": [
                    {"id": "u00_a0", "wav": "takes/u00_a0.wav", "inspection": {"errors": 2, "wer": .5}},
                    {"id": "u00_a1", "wav": "takes/u00_a1.wav", "inspection": {"errors": 0, "wer": 0.0,
                                                                               "low_confidence": 0}}]},
                {"index": 1, "text": "This is two.", "selected": "u01_a0", "approved": None, "takes": [
                    {"id": "u01_a0", "wav": "takes/u01_a0.wav", "inspection": {"errors": 0, "wer": 0.0}}]},
                {"index": 2, "text": "Third one here.", "selected": "u02_a0", "approved": None, "voice": "owner/x",
                 "takes": [{"id": "u02_a0", "wav": "takes/u02_a0.wav", "play": "takes/fx/u02_a0.fx.wav",
                            "inspection": {"errors": 0, "wer": 0.0}}]},
                {"index": 3, "text": "Fourth.", "selected": "u03_a0", "approved": None, "takes": [
                    {"id": "u03_a0", "wav": "takes/u03_a0.wav", "inspection": None}]}]}
    a = work / "asr"
    km = {"u0a0": {"unit": 0, "take": "u00_a0", "frames": L["u0a0"], "native_s": 1.0},
          "u0a1": {"unit": 0, "take": "u00_a1", "frames": L["u0a1"], "native_s": 1.0,
                   "asr": asr_json(a / "u00_a1.wav.asr.json", [("Hello", .1, .4), ("there.", .45, .9)], 1.0)},
          "u1a0": {"unit": 1, "take": "u01_a0", "frames": L["u1a0"], "native_s": 2.0,
                   "asr": asr_json(a / "u01_a0.wav.asr.json", [("This", .1, .3), ("is", .35, .5), ("two.", 1.2, 1.6)],
                                   2.0)},
          "u2fx": {"unit": 2, "take": "u02_a0", "frames": L["u2fx"], "native_s": .8, "processed": True,
                   "asr": asr_json(a / "u02_a0.wav.asr.json", [("Third", .1, .5)], 1.0)},
          "u3a0": {"unit": 3, "take": "u03_a0", "frames": L["u3a0"], "native_s": 1.0}}
    voice = Track("Voice", (Clip("u0a1", 0, SR, SR // 2, label="S1"),                        # moved to 0.5 s
                            Clip("u1a0", 0, SR // 2, 2 * SR, label="S2 a"),                    # split piece 1
                            Clip("u1a0", SR, int(1.7 * SR), 3 * SR, label="S2 b"),             # split + trimmed
                            Clip("u2fx", 0, L["u2fx"], 4 * SR, label="S3")))                  # speed-adjusted
    music = Track("Music", (Clip("music", 0, L["music"], SR, gain=0.5),))                     # overlaps S1..S2
    muted = Track("Muted", (Clip("muted", 0, SR, 0),), mute=True)
    rec = Track("Recording", (Clip("rec", 0, L["rec"], int(5.5 * SR)),))
    p = Project((voice, music, muted, rec), sources=tuple((k, f"C:/x/{k}.wav") for k in L))
    return p, audio, info, km


def test_segments_follow_the_edited_timeline(work):
    p, audio, info, km = scenario(work)
    m = M.build(p, info=info, key_map=km, kinds={"rec": "recording", "music": "import"}, production_id="VIDEO_003_S01")
    segs = m["segments"]
    assert [s["timeline_start_48k"] for s in segs] == [SR // 2, SR, 2 * SR, 3 * SR, 4 * SR, int(5.5 * SR)]
    s1, mus, s2a, s2b, s3, rec = segs
    assert m["excluded"]["muted_or_not_soloed_tracks"] == ["Muted"] and all(s["track"] != "Muted" for s in segs)
    # regenerated: the played take (a1), not the flagged a0; whole + inspected OK -> verified script text + words
    assert s1["take"] == "u00_a1" and s1["text"] == "Hello there." and s1["text_status"] == "verified"
    assert [w["word"] for w in s1["words"]] == ["Hello", "there."] and s1["word_status"] == "verified"
    assert s1["words"][0]["start"] == SR // 2 + round(.1 * SR)                               # moved: shifted words
    # split / trimmed: script text NOT claimed; text only from words inside each piece
    assert s2a["coverage"] == s2b["coverage"] == "partial" and not s2a["script_text_audible"]
    assert s2a["text"] == "This is" and s2a["text_status"] == "derived"
    assert s2b["text"] == "two." and s2b["words"][0]["start"] == 3 * SR + round(1.2 * SR) - SR
    # speed-adjusted copy: words of the unprocessed take are not reused
    assert s3["processed"] and s3["words"] == [] and s3["word_status"] == "unavailable"
    assert s3["text_status"] == "derived" and s3["voice"] == "owner/x" and s3["end"] - s3["start"] == int(0.8 * SR)
    assert rec["kind"] == "recording" and rec["text_status"] == "unavailable" and rec["text"] == ""
    # overlaps, gaps, deleted sentence, warnings
    assert mus["id"] in s1["overlaps"] and s1["id"] in mus["overlaps"]
    assert m["gaps"][0] == {"start": 0, "end": SR // 2, "duration_s": .5}
    assert {"start": int(4.8 * SR), "end": int(5.5 * SR), "duration_s": .7} in m["gaps"]
    s4 = m["sentences"][3]
    assert not s4["on_timeline"] and s4["status"] == "not in the exported audio"
    w = " ".join(m["warnings"])
    assert "S004" in w and "overlap" in w and "no transcription" in w and "without an audio fingerprint" in w
    assert m["production_id"] == "VIDEO_003_S01"
    free = M.build(p, info=info, key_map=km, production_id="Vidéo 3 / Teil 1")       # any text, never refused
    assert free["production_id"] == "Vidéo 3 / Teil 1" and free["production_key"] == "Video_3_Teil_1"
    assert M.build(p, info=info, key_map=km)["production_key"] == "zerovoice"
    assert M.build(p, project_name="Mein Hörbuch")["production_key"] == "Mein_Horbuch"
    assert M.build(p, project_name="中文")["production_key"].startswith("ZV_")              # always machine-readable
    assert m["production_key"] == "VIDEO_003_S01"                                        # a valid ID is kept as is


def test_user_filenames_are_kept_and_made_safe(work, qtbot, monkeypatch):
    assert M.safe_filename("My Vidéo – Part 1 (final)") == "My Vidéo – Part 1 (final)"     # spaces, Unicode kept
    assert M.safe_filename('a<b>:c"d/e\\f|g?h*') == "a_b__c_d_e_f_g_h_"
    assert M.safe_filename("name. ") == "name" and M.safe_filename("CON") == "CON_" and M.safe_filename("") == "Untitled"
    assert M.target(Path("x") / "Mein Hörbuch", "chapters").name == "Mein Hörbuch.chapters.txt"
    # overwrite protection: declining keeps every existing file; consistent names for all formats
    from PySide6.QtWidgets import QMessageBox
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.metadata_export import MetadataDialog, base_for
    from zerovoice.app.settings import AppSettings
    s = AppSettings(work / "s.ini"); s.set("paths/projects", str(work / "projects"))
    w = MainWindow(s, start_worker=False); qtbot.addWidget(w)
    p, audio, info, km = scenario(work)
    w.editor.set_project(p)
    monkeypatch.setattr(w.metadata, "run", w.metadata.run)
    ex = {"output": str(work / "exp" / "Mein Hörbuch.wav"), "project": p, "range": (0, p.length)}
    assert base_for(w, ex, {"name": "Teil: 1?"}) == work / "exp" / "Teil_ 1_"
    assert base_for(w, ex, {}) == work / "exp" / "Mein Hörbuch"                           # same name as the WAV
    d = MetadataDialog(w, "", settings=s, name="Mein Hörbuch"); qtbot.addWidget(d)
    assert d.options()["name"] == "Mein Hörbuch" and "Mein_Horbuch" in d.key.text()
    d.pid.setText("SHORT_005"); assert "SHORT_005" in d.key.text()
    assert MetadataDialog(w, "", settings=s).options()["name"] is None                  # audio export: WAV name
    (work / "exp").mkdir(); old = work / "exp" / "Mein Hörbuch.srt"; old.write_text("keep", encoding="utf-8")
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    got = []; w.metadata.done.connect(got.append)
    w.metadata.run({"formats": ["srt", "json"], "max_chars": 42, "max_lines": 2, "max_dur": 6.0}, None,
                   work / "exp" / "Mein Hörbuch")
    assert old.read_text(encoding="utf-8") == "keep" and not (work / "exp" / "Mein Hörbuch.json").exists() and not got
    w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close()


def onsets(x: np.ndarray, sr: int, thr=0.02) -> list[int]:
    on = np.abs(x).max(axis=1) > thr
    return [int(i) for i in np.flatnonzero(on[1:] & ~on[:-1]) + 1] + ([0] if on[0] else [])


@pytest.mark.parametrize("rate", [48000, 44100])
def test_timings_match_the_rendered_and_resampled_audio(work, rate):
    """Solo the voice track; render; (resample with FFmpeg); every segment start is an audio onset, durations match."""
    p, audio, info, km = scenario(work)
    p = Project(tuple(t if t.name != "Voice" else Track(t.name, t.clips, t.id, solo=True) for t in p.tracks),
                p.sources)
    a, b = SR // 4, int(4.9 * SR)                                   # an export range cutting the timeline
    from zerovoice.app.production import write_mix                 # the app's final audio renderer
    f48 = write_mix(p, lambda k: audio[k], a, b, work / "mix48.wav")
    f = f48
    if rate != SR:
        f = work / "mix441.wav"
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(f48), "-ar", str(rate), "-c:a", "pcm_s24le", str(f)],
                       check=True)
    pr = M.probe(f)
    ex = {"file": f.name, "sha256": M.file_sha256(f), "sample_rate": pr["sample_rate"], "channels": 2,
          "frames": pr["frames"], "format": "wav", "source": "mix"}
    m = M.build(p, a=a, b=b, info=info, key_map=km, export=ex)
    assert [s["track"] for s in m["segments"]] == ["Voice"] * 4                              # solo honoured
    assert abs(pr["frames"] - round((b - a) * rate / SR)) <= 1 and not any("frames" in w for w in m["warnings"])
    x, sr = sf.read(f, dtype="float32", always_2d=True)
    got = onsets(x, sr, 0.02 if rate == SR else 0.1)
    tol = 0 if rate == SR else 3
    for s in m["segments"]:
        assert any(abs(o - s["start"]) <= tol for o in got), (s["id"], s["start"], got)
        assert s["timing_status"] == ("verified" if rate == SR else "derived")
    s3 = m["segments"][-1]
    assert s3["end"] == round((4 * SR + int(.8 * SR) - a) * rate / SR)
    cut = M.build(p, a=int(.75 * SR), b=b, info=info, key_map=km, export=ex)["segments"][0]   # range cuts S1
    assert cut["start"] == 0 and cut["coverage"] == "partial" and cut["text"] == "there." and \
        cut["text_status"] == "derived" and not cut["script_text_audible"]
    assert m["audio"]["duration_s"] == round(round((b - a) * rate / SR) / rate, 6)


def test_writers_srt_vtt_csv_json_txt(work):
    p, audio, info, km = scenario(work)
    mix = render(p, 0, p.length, lambda k: audio[k])
    f = work / "Final.wav"; sf.write(f, mix, SR, subtype="PCM_24")
    ex = {"file": f.name, "sha256": M.file_sha256(f), **M.probe(f), "format": "wav", "source": "mix"}
    m = M.build(p, info=info, key_map=km, export=ex, production_id="SHORT_005", silence=M.measure_silence(f))
    files = M.write_all(m, work / "Final", max_chars=20, max_lines=1)
    assert sorted(x.name for x in files) == ["Final.chapters.txt", "Final.csv", "Final.json", "Final.srt", "Final.txt",
                                             "Final.vtt"]
    j = json.loads((work / "Final.json").read_text(encoding="utf-8"))
    assert j["schema"] == M.SCHEMA and j["version"] == 1 and j["audio"]["file"] == "Final.wav"
    assert j["audio"]["sha256"] == hashlib.sha256(f.read_bytes()).hexdigest()
    assert "C:/x" not in (work / "Final.json").read_text(encoding="utf-8")                  # no absolute paths
    assert j["silences"] and j["silences"][0]["start"] == 0                                  # measured, leading gap
    srt = (work / "Final.srt").read_text(encoding="utf-8")
    assert srt.startswith("1\n00:00:00,600 --> 00:00:01,400\nHello there.\n")               # word timing, moved
    assert "This is two." not in srt                                                         # split: never script
    vtt = (work / "Final.vtt").read_text(encoding="utf-8")
    assert vtt.startswith("WEBVTT") and "00:00:00.600 --> 00:00:01.400" in vtt
    rows = list(csv.DictReader((work / "Final.csv").read_text(encoding="utf-8-sig").splitlines()))
    assert len(rows) == len(m["segments"]) and rows[0]["sentence_id"] == "S001" and rows[0]["take"] == "u00_a1"
    assert (work / "Final.txt").read_text(encoding="utf-8").splitlines() == [
        "Hello there.", "This is", "two.", "Third one here."]
    for line in srt.split("\n"):
        assert len(line) <= 29                                                              # max_chars (+ timecodes)


def test_cues_without_words_are_marked_estimated_and_final_transcription(work):
    long = "One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen."
    info = {"units": [{"index": 0, "text": long, "selected": "t", "takes": [
        {"id": "t", "wav": "t.wav", "inspection": {"errors": 0}}]}]}
    p = Project((Track("Voice", (Clip("k", 0, 10 * SR, 0),)), Track("Rec", (Clip("r", 0, SR, 11 * SR),))))
    km = {"k": {"unit": 0, "take": "t", "frames": 10 * SR, "native_s": 10.0}}
    m = M.build(p, info=info, key_map=km, kinds={"r": "recording"})
    cl = M.cues(m, max_chars=30, max_lines=2, max_dur=6.0)
    assert len(cl) >= 2 and {c["timing"] for c in cl} == {"estimated"}
    assert cl[0]["start"] == 0 and cl[-1]["end"] == 10 * SR and all(c["end"] - c["start"] <= 6 * SR for c in cl)
    assert all(len(line) <= 30 for c in cl for line in c["lines"]) and m["segments"][0]["words"] == []
    final = {"words": [{"word": " Testing", "start": 11.1, "end": 11.5, "probability": .8}]}
    m2 = M.build(p, info=info, key_map=km, kinds={"r": "recording"}, final_asr=final)
    rec = m2["segments"][1]
    assert rec["text"] == "Testing" and rec["text_status"] == "derived" and rec["word_status"] == "verified"
    assert rec["words"][0]["start"] == round(11.1 * SR) and m2["final_transcription"]


def test_ui_actions_and_timeline_only_export_generate_nothing(work, qtbot, monkeypatch):
    from PySide6.QtWidgets import QDialog, QFileDialog, QMessageBox
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.settings import AppSettings
    s = AppSettings(work / "s.ini"); s.set("paths/projects", str(work / "projects"))
    w = MainWindow(s, start_worker=False); qtbot.addWidget(w)
    w.editor.sources.folder = work / "timeline"
    calls = []
    for n in ("generate", "new_take", "set_delivery", "regenerate"):
        if hasattr(w.gen, n):
            monkeypatch.setattr(w.gen, n, lambda *a, n=n, **k: calls.append(n))
    assert w.a["export_subs"].text() == "&Generate Subtitles…" and "export_meta" in w.a
    rec = work / "projects" / "Recordings" / "rec_1.wav"; rec.parent.mkdir(parents=True)
    sf.write(rec, burst(SR), SR, subtype="PCM_24")
    w.editor.import_file(str(rec), 1)
    qtbot.waitUntil(lambda: bool(w.editor.project.length), timeout=30000)
    before = w.editor.project
    assert "production_id" not in w.ui_state()                       # old projects stay clean on open
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(work / "out" / "T"), "")))
    info_msgs = []
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: info_msgs.append(a[2])))
    got = []
    w.metadata.done.connect(got.append)
    from zerovoice.app import metadata_export
    from zerovoice.app.metadata_export import MetadataDialog
    monkeypatch.setattr(MetadataDialog, "options", lambda self: {"production_id": "VIDEO_007", "formats": ["json", "srt"],
                                                                 "max_chars": 42, "max_lines": 2, "max_dur": 6.0,
                                                                 "transcribe": False})
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *a, **k: warned.append(a[2])))
    metadata_export.start(w, ("json",))
    qtbot.waitUntil(lambda: bool(got), timeout=30000)
    # an imported recording has no known text: subtitles are refused, never written empty
    assert "error" in got[0] and "No subtitle text" in warned[-1] and not (work / "out").exists()
    got.clear()
    monkeypatch.setattr(MetadataDialog, "options", lambda self: {"production_id": "VIDEO_007", "formats": ["json"],
                                                                 "max_chars": 42, "max_lines": 2, "max_dur": 6.0,
                                                                 "transcribe": False})
    metadata_export.start(w, ("json",))
    qtbot.waitUntil(lambda: bool(got), timeout=30000)
    assert "files" in got[0] and (work / "out" / "T.json").is_file() and not (work / "out" / "T.srt").exists()
    j = json.loads((work / "out" / "T.json").read_text(encoding="utf-8"))
    assert j["audio"] is None and j["segments"][0]["kind"] == "recording" and j["production_id"] == "VIDEO_007"
    assert info_msgs and "no transcription" in info_msgs[-1]
    assert w.ui_state()["production_id"] == "VIDEO_007" and w.session.dirty
    assert not calls and w.editor.project is before                  # nothing generated or changed
    # Generate Subtitles: missing text -> transcription of the final audio (stubbed Whisper result) -> preview -> export
    from zerovoice.app.metadata_export import PreviewDialog
    st = w.editor.project.tracks[1].clips[0].position / SR
    asr = {"timeline": True, "duration": w.editor.project.length / SR,
           "words": [{"word": " Hello", "start": st + .1, "end": st + .3, "probability": .9},
                     {"word": " world.", "start": st + .4, "end": st + .8, "probability": .9}]}
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.Yes))
    monkeypatch.setattr(w.metadata, "transcribe_timeline", lambda on_done: (setattr(
        w, "_transcript", {"project": w.editor.project, "asr": asr}), on_done(asr)))
    shown = []
    monkeypatch.setattr(PreviewDialog, "exec", lambda self: (shown.append(self.cues), setattr(self, "action", "export")))
    monkeypatch.setattr(MetadataDialog, "options", lambda self: {"production_id": "", "formats": list(M.FORMATS),
                                                                 "max_chars": 42, "max_lines": 2, "max_dur": 6.0,
                                                                 "transcribe": False})
    monkeypatch.setattr(QFileDialog, "getSaveFileName", staticmethod(lambda *a, **k: (str(work / "out" / "G"), "")))
    got.clear()
    w.a["export_subs"].trigger()
    qtbot.waitUntil(lambda: bool(got), timeout=30000)
    assert shown and shown[0][0]["text"] == "Hello world." and "files" in got[0]
    srt = (work / "out" / "G.srt").read_text(encoding="utf-8")
    assert srt.startswith(f"1\n{M._ts(round((st + .1) * SR), SR, ',')} --> {M._ts(round((st + .8) * SR), SR, ',')}")
    assert (work / "out" / "G.txt").read_text(encoding="utf-8") == "Hello world.\n"
    for ext in ("srt", "vtt", "csv", "json"):
        assert (work / "out" / f"G.{ext}").stat().st_size > 20, ext
    assert not calls and w.editor.project is before
    w.editor.undo.setClean(); w.production_id = ""; w.bridge._expect_exit = True; w.close()


def test_timeline_transcript_fills_only_missing_text_and_csv_is_sentence_level(work):
    p, audio, info, km = scenario(work)
    rec0 = 5.5                                                      # the recording clip starts at 5.5 s
    asr = {"timeline": True, "words": [
        {"word": " Bogus", "start": .6, "end": .8, "probability": .5},                       # over S1 (has words)
        {"word": " One", "start": rec0 + .05, "end": rec0 + .1, "probability": .9},
        {"word": " two.", "start": rec0 + .12, "end": rec0 + .2, "probability": .9},
        {"word": " Three!", "start": rec0 + .3, "end": rec0 + .45, "probability": .9}]}
    m = M.build(p, a=SR // 4, info=info, key_map=km, kinds={"rec": "recording"}, final_asr=asr,
                export={"sample_rate": 44100, "channels": 2, "frames": None, "file": "x.wav"})
    s1, rec = m["segments"][0], m["segments"][-1]
    assert [w_["word"] for w_ in s1["words"]] == ["Hello", "there."]                       # verified words kept
    assert rec["text"] == "One two. Three!" and rec["word_status"] == "verified"
    assert rec["words"][0]["start"] == round((round((rec0 + .05) * SR) - SR // 4) * 44100 / SR)   # range + rate
    rows = list(csv.DictReader(M.to_csv(m).splitlines()))
    tr = [r for r in rows if r["kind"] == "recording"]
    assert [r["text"] for r in tr] == ["One two.", "Three!"] and tr[0]["sentence_id"].endswith(".T001")
    assert M.needs_transcription(m) == [r["id"] for r in m["segments"] if r["text_status"] == "unavailable"]
    empty = M.build(p, kinds={"rec": "recording"})                                       # no text at all
    with pytest.raises(M.MetadataError, match="No subtitle text"):
        M.write_all(empty, work / "e" / "E", ["srt", "json"])
    assert not (work / "e" / "E.json").exists() and not (work / "e" / "E.srt").exists()
