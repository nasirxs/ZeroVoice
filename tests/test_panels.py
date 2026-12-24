"""M4 panels without the engine: wrapped-sentence colouring, settings-differ / cut-off marks, timeline-cache cleanup."""
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from PySide6.QtGui import QTextCharFormat  # noqa: E402
from PySide6.QtWidgets import QPlainTextEdit  # noqa: E402

from zerovoice.app.panels.script import ScriptEdit, SentenceHighlighter, sentence_spans  # noqa: E402
from zerovoice.app.panels.takes import TakesPanel  # noqa: E402
from zerovoice.project.sources import SourceCache  # noqa: E402

WORK = ROOT / "cache" / "tmp" / "panels"
INFO_TEXT = ["Welcome back to the show.", "Today we talk about habits that actually stick."]


def formats_by_line(ed):
    out, b = [], ed.document().firstBlock()
    while b.isValid():
        out.append([(f.start, f.length, f.format.underlineStyle() == QTextCharFormat.WaveUnderline,
                     f.format.background().style() != 0) for f in b.layout().formats()])
        b = b.next()
    return out


def test_sentence_spanning_lines_is_recognised(qtbot):
    text = "Welcome back to the show. Today we talk\nabout habits that actually stick. A brand new line."
    assert [s for *_, s in sentence_spans(text)] == [*INFO_TEXT, "A brand new line."]
    ed = ScriptEdit(); qtbot.addWidget(ed); ed.setPlainText(text)
    hl = SentenceHighlighter(ed.document(), lambda: "dark")
    info = {"unit": "sentence", "units": [{"index": i, "text": t, "selected": f"u{i}", "approved": None,
                                           "takes": [{"id": f"u{i}"}]} for i, t in enumerate(INFO_TEXT)]}
    hl.set_info(info)
    line1, line2 = formats_by_line(ed)
    assert all(bg and not wavy for _s, _l, wavy, bg in line1)            # both sentences on line 1: generated
    assert line2[0][:2] == (0, len("about habits that actually stick.")) and line2[0][3] and not line2[0][2]
    assert line2[1][2]                                                  # the new sentence: edited/new underline
    got = []
    ed.sentence_activated.connect(got.append)
    assert [s for a, b, s in sentence_spans(ed.toPlainText()) if a <= 45 <= b] == [INFO_TEXT[1]]


def _wav(name, seconds):
    WORK.mkdir(parents=True, exist_ok=True)
    p = WORK / name
    sf.write(p, np.zeros(int(seconds * 24000), np.float32), 24000, subtype="PCM_24")
    return str(p)


def test_takes_marks_cut_off_and_settings_differ(qtbot):
    tp = TakesPanel(); qtbot.addWidget(tp)
    short, long_ = _wav("short.wav", 3.0), _wav("long.wav", 20.3)    # 256 tokens / 12.5 Hz = 20.48 s
    info = {"unit": "sentence", "units": [
        {"index": 0, "text": "A.", "selected": "a0", "approved": None,
         "takes": [{"id": "a0", "seed": 1, "status": "candidate", "wav": short, "params": None}]},
        {"index": 1, "text": "B.", "selected": "b0", "approved": None,
         "takes": [{"id": "b0", "seed": 2, "status": "candidate", "wav": long_, "params": {"max_new_tokens": 256}}]}]}
    tp.set_info(info)
    status = lambda r: tp.units.item(r, 2).text()
    assert "cut off" not in status(0) and "cut off" in status(1)
    assert "settings differ" not in status(0) and "settings differ" in status(1)   # unit 1 used custom settings
    tp.units.selectRow(1)
    assert "cut off" in tp.takes.item(0, 2).text() and "Max new tokens" in tp.takes.item(0, 2).toolTip()
    tp.set_current_params({"max_new_tokens": 256})
    assert "settings differ" in status(0) and "settings differ" not in status(1)
    assert tp.current_unit() == 1                                       # selection kept while re-marking


def test_timeline_cache_cleanup_keeps_what_is_used():
    c = SourceCache(WORK / "timeline_cache")
    k1 = c.add_array(np.ones((4800, 2), np.float32))
    k2 = c.add_array(np.full((4800, 2), 0.5, np.float32))
    c.audio(k2)                                       # mapped copy: cleanup must release it first
    files, size = c.unused({k1})
    assert [f.name for f in files] == [f"{k2}.48k.f32"] and size == 4800 * 8
    assert c.remove(files) == 1
    assert not c.path(k2).exists() and c.path(k1).exists()
    assert c.remove([ROOT / "README.md"]) == 0        # never deletes anything outside the cache


def test_issue_positions_follow_the_timeline(tmp_path=None):
    """Error time inside a take -> timeline sample through the sentence's clip (moved and trimmed clips too)."""
    import json as _json
    from zerovoice.app.panels.inspector import collect_issues, selection_issues
    from zerovoice.project.model import Clip, empty_project
    proj = WORK / "issues.zvproj"; (proj / "reports").mkdir(parents=True, exist_ok=True)
    rep = {"overall": {"errors": 1, "ref_words": 5, "wer": 0.2},
           "sentences": [{"text": "Hello there my good friend.", "start": 0.0, "end": 2.0, "low_confidence": [{}],
                          "errors": [{"kind": "substitution", "expected": "good", "heard": "food",
                                      "start": 1.25, "end": 1.5}]}]}
    (proj / "reports" / "u00_a0.inspect.json").write_text(_json.dumps(rep), encoding="utf-8")
    info = {"project": str(proj), "units": [{"index": 0, "selected": "u00_a0", "takes": [
        {"id": "u00_a0", "wav": "w0.wav", "report": "reports/u00_a0.inspect.json"}]}]}
    media = {"w0.wav": {"key": "K0"}}
    p = empty_project()
    tr = p.tracks[0]
    # clip moved to 10 s and trimmed by 0.5 s at its start
    p = p.with_track(tr.with_clips([Clip("K0", 24000, 96000, 480000, id="unit0")]))
    d = collect_issues(info, p, media)
    assert d["wer"] == 0.2 and d["low"] == 1 and d["inspected"] == d["total"] == 1
    assert d["issues"][0]["pos"] == 480000 + 60000 - 24000 and "good" in d["issues"][0]["text"]
    # a different take on the timeline: not positioned (never seeks to the wrong audio)
    assert collect_issues(info, p, {"w0.wav": {"key": "OTHER"}})["issues"][0]["pos"] is None
    s = selection_issues({"overall": {"errors": 1, "ref_words": 5, "wer": 0.2}, "sentences": rep["sentences"]}, 96000)
    assert s["issues"][0]["pos"] == 96000 + 60000


def test_stems_equal_length_sum_labels_lof():
    from zerovoice.app.production import export_stems
    from zerovoice.project.mix import render
    from zerovoice.project.model import Clip, empty_project
    c = SourceCache(WORK / "stems_cache")
    rng = np.random.default_rng(1)
    k1 = c.add_array(rng.uniform(-0.5, 0.5, (48000, 2)).astype(np.float32))
    k2 = c.add_array(rng.uniform(-0.5, 0.5, (30000, 2)).astype(np.float32))
    p = empty_project()
    v, r = p.tracks[0], p.tracks[1]
    p = p.with_track(v.with_clips([Clip(k1, 0, 24000, 0, label="S1", id="unit0"),
                                   Clip(k1, 24000, 48000, 40000, label="S2", id="unit1")]))
    p = p.with_track(r.with_clips([Clip(k2, 0, 30000, 50000, gain=0.5, label="rec")]))
    import shutil as _sh; _sh.rmtree(WORK / "stems", ignore_errors=True)     # a fresh folder (no overwrite)
    res = export_stems(p, c.audio, WORK / "stems", "t", "FLOAT", True)
    stems = [sf.read(f, dtype="float32", always_2d=True)[0] for f in res["stems"]]
    assert len(stems) == 2 and all(len(x) == p.length == 80000 for x in stems)
    mix = render(p, 0, p.length, c.audio)
    assert np.max(np.abs(stems[0] + stems[1] - mix)) < 10 ** (-90 / 20)
    assert Path(res["labels"]).read_text(encoding="utf-8").splitlines() == [
        "0.000000\t0.500000\tS1", f"{40000 / 48000:.6f}\t{64000 / 48000:.6f}\tS2"]
    assert Path(res["lof"]).read_text(encoding="utf-8").count("file ") == 2


def test_export_dialog_guards_the_master(qtbot):
    from zerovoice.app.dialogs import ExportDialog
    d = ExportDialog(None, WORK / "x.wav", False, None, False); qtbot.addWidget(d)
    assert d.source.currentData() == "mix" and not d.source.model().item(0).isEnabled()
    d.fmt.setCurrentIndex(d.fmt.findData("mp3"))
    d.quality.setCurrentIndex(d.quality.findData(0))                     # VBR V0 turns the CBR bitrate off
    o = d.options(48000, None)
    assert o["dst"].endswith(".mp3") and o["range"] == (0, 48000) and o["format"] == "mp3"
    assert o["codec"] == {"quality": 0}
    rep = {"channels": "mono", "after": {"integrated": -19.0, "true_peak": -1.2}}
    d2 = ExportDialog(None, WORK / "y.wav", True, {"report": rep}, True); qtbot.addWidget(d2)
    assert d2.source.currentData() == "mastered" and d2.ch.currentData() == 1 and "-19.0 LUFS" in d2.loud.text()
    d2.range.setCurrentIndex(1)
    assert d2.options(48000, (100, 200))["range"] == (100, 200)


def test_export_never_overwrites_originals_or_unconfirmed_files():
    """Review fix: an export may not replace voice data / project files, nor any file without confirmation."""
    import hashlib
    import pytest as _pt
    from zerovoice.export import ExportError, export, protected_reason
    assert protected_reason(ROOT / "voice_samples" / "owner" / "x.wav")
    assert protected_reason(ROOT / "models" / "a.wav")
    assert protected_reason(WORK / "p.zvproj" / "takes" / "u00_a0.wav")
    assert protected_reason(WORK / "Untitled.renders" / "master.wav")
    assert protected_reason(WORK / "exports" / "ok.wav") is None
    src = WORK / "exp_src.wav"; sf.write(src, np.zeros((4800, 2), np.float32), 48000, subtype="PCM_24")
    mine = WORK / "exp_existing.wav"
    sf.write(mine, np.full((48000, 2), 0.1, np.float32), 48000, subtype="PCM_24")
    h = hashlib.sha256(mine.read_bytes()).hexdigest()
    with _pt.raises(ExportError, match="already exists"):
        export(src, mine, "wav24")
    assert hashlib.sha256(mine.read_bytes()).hexdigest() == h            # untouched
    with _pt.raises(ExportError, match="never written"):
        export(src, ROOT / "voice_samples" / "zz_must_not_exist.wav", "wav24", overwrite=True)
    assert not (ROOT / "voice_samples" / "zz_must_not_exist.wav").exists()
    assert export(src, mine, "wav24", overwrite=True)["sample_rate"] == 48000   # replaced only when confirmed


def test_stems_refuse_existing_and_protected():
    import pytest as _pt
    from zerovoice.app.production import export_stems
    from zerovoice.export import ExportError
    from zerovoice.project.model import Clip, empty_project
    c = SourceCache(WORK / "stems_cache")
    k = c.add_array(np.full((4800, 2), 0.2, np.float32))
    p = empty_project(); p = p.with_track(p.tracks[0].with_clips([Clip(k, 0, 4800, 0, id="unit0")]))
    d = WORK / "stems_guard"
    import shutil as _sh; _sh.rmtree(d, ignore_errors=True)
    export_stems(p, c.audio, d, "g")
    with _pt.raises(ExportError, match="already exists"):
        export_stems(p, c.audio, d, "g")
    export_stems(p, c.audio, d, "g", overwrite=True)
    with _pt.raises(ExportError):
        export_stems(p, c.audio, WORK / "x.zvproj" / "stems", "g")


def test_long_mix_render_memory_is_flat():
    """Review fix: a 20-minute mix renders in chunks (was +922 MB peak) and is sample-identical to a one-shot render."""
    import tracemalloc
    from zerovoice.app.production import write_mix
    from zerovoice.project.mix import render
    from zerovoice.project.model import Clip, empty_project
    c = SourceCache(WORK / "long_cache")
    k = c.add_array(np.random.default_rng(1).uniform(-.3, .3, (48000 * 60, 2)).astype(np.float32))
    p = empty_project()
    p = p.with_track(p.tracks[0].with_clips([Clip(k, 0, 48000 * 60, i * 48000 * 60 + 7, id=f"c{i}")
                                             for i in range(20)]))
    tracemalloc.start()
    out = write_mix(p, c.audio, 0, p.length, WORK / "long_mix.wav")
    peak = tracemalloc.get_traced_memory()[1]; tracemalloc.stop()
    assert peak < 60e6, f"peak {peak / 1e6:.0f} MB"
    data, sr = sf.read(out, dtype="float32", start=48000 * 600, stop=48000 * 600 + 48000 * 15)
    ref = render(p, 48000 * 600, 48000 * 15, c.audio)
    assert sr == 48000 and np.max(np.abs(data - ref)) <= 2 ** -23 * 1.01     # 24-bit quantisation only
    assert sf.info(out).frames == p.length


def test_inspector_selection_view_has_back(qtbot):
    from zerovoice.app.panels.inspector import InspectorPanel
    ip = InspectorPanel(); qtbot.addWidget(ip)
    d = {"issues": [], "errors": 0, "words": 3, "low": 0, "inspected": 1, "total": 1, "wer": 0.0}
    ip.set_data(d, [], scope="selection", note="The selection cuts sentence(s) 2")
    assert not ip.b_back.isHidden() and "cuts sentence" in ip.detail.text()
    ip.set_data(d, [])
    assert ip.b_back.isHidden()
