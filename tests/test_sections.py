"""Phase 6J-A sections: full-video narration from separately made parts (CPU; synthetic audio in cache\\tmp\\sections).

Section projects are real saved projects (project.json + takes.json + ASR words); the master is assembled, reordered,
corrected and rendered with the app's own renderer, and every timing is checked against that WAV."""
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from zerovoice import metadata as M
from zerovoice.project import container, sections as S, store
from zerovoice.project.model import SR, Clip, Project, Section, Track
from zerovoice.project.sources import SourceCache

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "cache" / "tmp" / "sections"
pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")


class Settings(dict):
    def get(self, k, d=None):
        return super().get(k, d)


@pytest.fixture
def env():
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True)
    yield SourceCache(WORK / "cache"), Settings({"paths/workspace": str(WORK / "ws")})
    shutil.rmtree(WORK, ignore_errors=True)


def tone(path: Path, secs: float, f: float, sr: int = 24000):
    path.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(secs * sr)) / sr
    sf.write(path, (0.3 * np.cos(2 * np.pi * f * t)).astype(np.float32), sr, subtype="PCM_24")
    return path


def make_section(folder: Path, cache, n: int, f0: float, pause: float, speed_unit: int | None = None,
                 split_unit: int | None = None) -> Path:
    """A generated section project: n sentences (1 s takes, words at 0.1-0.4 / 0.5-0.9 s), `pause` between them;
    optionally one sentence played from a Final Studio speed copy (0.8 s) and one split into two pieces."""
    units, clips, srcs, pos = [], [], [], 0
    for i in range(n):
        wav = tone(folder / "takes" / f"u{i:02d}_a0.wav", 1.0, f0 + 37 * i)
        (folder / "asr").mkdir(parents=True, exist_ok=True)
        (folder / "asr" / f"u{i:02d}_a0.wav.asr.json").write_text(json.dumps({"duration": 1.0, "words": [
            {"word": f" W{i}a", "start": .1, "end": .4, "probability": .9},
            {"word": f" W{i}b.", "start": .5, "end": .9, "probability": .9}]}), encoding="utf-8")
        play = wav if i != speed_unit else tone(folder / "takes" / "fx" / f"u{i:02d}_a0.fx1.wav", .8, f0 + 37 * i + 5)
        key = cache.prepare(play); L = cache.frames(key)
        srcs.append((key, str(play)))
        if i == split_unit:
            clips += [Clip(key, 0, L // 2, pos), Clip(key, L // 2, L, pos + L // 2 + SR // 4)]   # split + gap
            pos += SR // 4
        else:
            clips.append(Clip(key, 0, L, pos, label=f"S{i + 1}"))
        pos += L + round(pause * SR)
        units.append({"index": i, "text": f"Sentence {i} of {folder.stem}.", "selected": f"u{i:02d}_a0",
                      "approved": None, "takes": [{"id": f"u{i:02d}_a0", "wav": f"takes/u{i:02d}_a0.wav",
                                                   "inspection": {"errors": 0, "wer": 0.0}}]})
    (folder / "takes.json").write_text(json.dumps({"script": " ".join(u["text"] for u in units), "units": units,
                                                   "voice": "owner/owner_signature", "unit": "sentence"}),
                                       encoding="utf-8")
    part = Project((Track("Voice", tuple(clips)), Track("Recording / Import")), sources=tuple(srcs))
    store.save(folder, part, dict(srcs))
    return folder


def onsets(x, thr=0.02):
    on = np.abs(x).max(axis=1) > thr
    return set((np.flatnonzero(on[1:] & ~on[:-1]) + 1).tolist()) | ({0} if on[0] else set())


def test_sections_assemble_reorder_correct_and_time_against_rendered_wav(env):
    from zerovoice.app.panels.sections import load_part
    from zerovoice.app.production import write_mix
    cache, settings = env
    a = make_section(WORK / "Intro", cache, 2, 300, pause=0.5)
    b = make_section(WORK / "Middle", cache, 3, 500, pause=0.8, speed_unit=1)
    c = make_section(WORK / "Outro", cache, 2, 700, pause=0.3, split_unit=0)
    bfile = WORK / "files" / "Middle.zvproj"; container.pack(b, bfile)          # a single-file section project
    master = Project((Track("Voice"), Track("Recording / Import")))
    for path, gap in ((a, SR), (bfile, 2 * SR), (c, SR // 2)):
        part, snap, title = load_part(path, settings, cache)
        master = S.append(master, part, Section(S.next_id(master), title, meta=json.dumps(snap)), gap)
    sp = S.spans(master)
    assert [s.title for s, _, _ in sp] == ["Intro", "Middle", "Outro"] and sp[0][1] == 0
    assert sp[1][1] == sp[0][2] + 2 * SR and sp[2][1] == sp[1][2] + SR // 2                 # gaps kept
    len_c = sp[2][2] - sp[2][1]
    # reorder: Outro first (internal layout and the gap after each part move with it)
    master = S.reorder(master, ["SEC003", "SEC001", "SEC002"])
    sp2 = {s.id: (x, y) for s, x, y in S.spans(master)}
    assert sp2["SEC003"] == (0, len_c) and sp2["SEC001"][0] == len_c + SR // 2
    # chapters on two sections + a correction of Intro (one extra sentence) without touching the others
    master = S.edit(master, "SEC003", chapter=True, chapter_title="Cold open")
    master = S.edit(master, "SEC002", chapter=True)
    master = S.edit(master, "SEC001", chapter=True, chapter_title="Intro")
    before = {s.id: (x, y) for s, x, y in S.spans(master)}
    a2 = make_section(WORK / "Intro_v2", cache, 3, 300, pause=0.5)
    part, snap, _ = load_part(a2, settings, cache)
    master = S.replace_section(master, "SEC001", part, Section("x", "x", meta=json.dumps(snap)))
    after = {s.id: (x, y) for s, x, y in S.spans(master)}
    d = (after["SEC001"][1] - after["SEC001"][0]) - (before["SEC001"][1] - before["SEC001"][0])
    assert d == SR + SR // 2 and after["SEC001"][0] == before["SEC001"][0]                 # +1 s take +0.5 s pause
    assert after["SEC002"] == (before["SEC002"][0] + d, before["SEC002"][1] + d) and after["SEC003"] == before["SEC003"]
    assert next(s for s in master.sections if s.id == "SEC001").title == "Intro"           # title / chapter kept
    # Project JSON round trip keeps sections
    assert Project.from_dict(json.loads(json.dumps(master.to_dict()))) == master
    # render the final WAV with the app's renderer and time everything against it
    wav = write_mix(master, cache.audio, 0, master.length, WORK / "final.wav")
    ex = {"file": wav.name, "sha256": M.file_sha256(wav), **M.probe(wav), "format": "wav", "source": "mix"}
    m = M.build(master, export=ex, production_id="VIDEO_003_S01")
    x, _ = sf.read(wav, dtype="float32", always_2d=True)
    ons = onsets(x)
    nar = [s for s in m["segments"] if s["kind"] == "narration"]
    assert len(nar) == 2 + 1 + 3 + 3 and all(s["start"] in ons for s in nar)               # split = 2 rows
    assert ex["frames"] == master.length and m["audio"]["sha256"] == ex["sha256"]
    assert [s["section"] for s in nar][:2] == ["SEC003", "SEC003"]
    ids = [s["sentence_id"] for s in nar]
    assert ids[0] == ids[1] == "SEC003.S001" and "SEC001.S003" in ids and "SEC002.S002" in ids
    s_fast = next(s for s in nar if s["sentence_id"] == "SEC002.S002")
    assert s_fast["processed"] and s_fast["words"] == [] and s_fast["duration_s"] == 0.8      # speed-adjusted
    s_ok = next(s for s in nar if s["sentence_id"] == "SEC001.S001")
    assert s_ok["text_status"] == "verified" and s_ok["speech_start"] == s_ok["start"] + round(.1 * SR)
    assert s_ok["words"][0]["start"] in range(s_ok["start"], s_ok["end"])
    split = [s for s in nar if s["sentence_id"] == "SEC003.S001"]
    assert all(s["coverage"] == "partial" and not s["script_text_audible"] for s in split)
    # chapters from the final audio, in the new order
    ch = m["chapters"]
    assert [c["title"] for c in ch] == ["Cold open", "Intro", "Middle"]
    assert ch[0]["timestamp"] == "0:00" and ch[1]["start"] == after["SEC001"][0]
    assert ch[2]["timestamp"] == M.yt_time(after["SEC002"][0] // SR, False)
    assert any("at least 10 s" in w for w in m["warnings"])                               # short test chapters
    files = M.write_all(m, WORK / "out" / "final", ["chapters", "srt", "json"])
    assert (WORK / "out" / "final.chapters.txt").read_text(encoding="utf-8").splitlines()[0] == "0:00 Cold open"
    j = (WORK / "out" / "final.json").read_text(encoding="utf-8")
    assert str(WORK) not in j and str(WORK).replace("\\", "\\\\") not in j                 # no absolute paths
    assert len(files) == 3


def test_stale_section_and_exported_audio_section(env):
    from zerovoice.app.metadata_export import stale_sections
    from zerovoice.app.panels.sections import load_part
    from zerovoice.app.production import write_mix
    cache, settings = env
    a = make_section(WORK / "A", cache, 2, 300, pause=0.5)
    afile = WORK / "A.zvproj"; container.pack(a, afile)
    part, snap, t = load_part(afile, settings, cache)
    sec_master = S.append(Project((Track("Voice"),)), part, Section("SEC001", t, meta=json.dumps(snap)))
    # export section A's audio + its metadata, then use that audio as a section of another video
    wav = write_mix(sec_master, cache.audio, 0, sec_master.length, WORK / "exp" / "A_final.wav")
    ex = {"file": wav.name, "sha256": M.file_sha256(wav), **M.probe(wav), "format": "wav", "source": "mix"}
    M.write_all(M.build(sec_master, export=ex), wav.with_suffix(""), ["json"])
    part2, snap2, _ = load_part(wav, settings, cache)
    assert snap2["origin"]["metadata"] and snap2["key_map"]
    video = S.append(Project((Track("Voice"),)), part2, Section("SEC001", "A audio", meta=json.dumps(snap2)), at=SR)
    seg = M.build(video)["segments"][0]
    assert seg["text_status"] == "derived" and [w["word"] for w in seg["words"]][:2] == ["W0a", "W0b."]
    assert seg["words"][0]["start"] == SR + round(.1 * SR)
    # without matching metadata: no text, no words, transcription suggested
    sf.write(wav, sf.read(wav)[0] * 0.5, SR, subtype="PCM_24")                             # file changed
    part3, snap3, _ = load_part(wav, settings, cache)
    v3 = S.append(Project((Track("Voice"),)), part3, Section("SEC001", "x", meta=json.dumps(snap3)))
    s3 = M.build(v3)["segments"][0]
    assert not snap3["key_map"] and s3["text_status"] == "unavailable" and s3["words"] == []
    # stale: the section's project file changed after it was added
    assert stale_sections(sec_master) == {}
    container.pack(make_section(WORK / "A2", cache, 3, 300, pause=0.5), afile)
    st = stale_sections(sec_master)
    assert "SEC001" in st and any("changed after it was added" in w for w in
                                  M.build(sec_master, sections=M.section_dicts(sec_master, st))["warnings"])


def test_remove_and_youtube_chapter_rules(env):
    cache, settings = env
    p = Project((Track("Voice"),))
    for i, n in enumerate((20, 30, 40)):
        f = tone(WORK / f"p{i}.wav", 1.0, 200 + 50 * i)
        k = cache.prepare(f)
        part = Project((Track("Voice", (Clip(k, 0, cache.frames(k), 0),)),), sources=((k, str(f)),))
        p = S.append(p, part, Section(S.next_id(p), f"P{i}", chapter=True), gap=(n - 1) * SR)
    sp = S.spans(p)
    q = S.remove(p, "SEC002")
    assert [s.id for s, _, _ in S.spans(q)] == ["SEC001", "SEC003"] and S.spans(q)[1][1] == sp[1][1]   # closed up
    rows = [{"id": s.id, "title": s.title, "chapter": True, "chapter_title": s.title, "start": a + SR}
            for s, a, _ in sp]
    ch, w = M.chapters(rows, 2 * 3600 * SR, SR)
    assert ch[0]["timestamp"] == "0:00:00" and ch[1]["timestamp"] == "0:00:31" and not any("10 s" in x for x in w)
    assert any("must start at 0:00" in x for x in w)
    ch, w = M.chapters(rows[:2], 100 * SR, SR)
    assert ch[1]["timestamp"] == "0:31" and any("at least 3" in x for x in w)
    assert M.chapters([dict(r, chapter=False) for r in rows], 100 * SR, SR) == ([], [])   # never automatic


def test_sections_dialog_adds_section_undoably(env, qtbot, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.panels.sections import SectionsDialog
    from zerovoice.app.settings import AppSettings
    cache, _ = env
    s = AppSettings(WORK / "s.ini"); s.set("paths/projects", str(WORK / "projects"))
    s.set("paths/workspace", str(WORK / "ws"))
    w = MainWindow(s, start_worker=False); qtbot.addWidget(w)
    w.editor.sources.folder = WORK / "cache"
    a = make_section(WORK / "Part One", cache, 2, 300, pause=0.5)
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *x, **k: pytest.fail(str(x))))
    dlg = SectionsDialog(w); qtbot.addWidget(dlg)
    dlg.load(str(a))
    qtbot.waitUntil(lambda: bool(w.editor.project.sections), timeout=30000)
    assert dlg.table.rowCount() == 1 and dlg.table.item(0, 0).text() == "Part One" and w.editor.project.length
    from PySide6.QtCore import Qt
    dlg.table.item(0, 3).setCheckState(Qt.Checked)                              # mark as a chapter
    assert w.editor.project.sections[0].chapter and "0:00 Part One" in dlg.preview.text()
    w.editor.undo.undo(); w.editor.undo.undo()
    assert not w.editor.project.sections and not w.editor.project.length        # one undo step each
    w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close()
