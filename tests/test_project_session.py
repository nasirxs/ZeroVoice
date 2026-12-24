"""M6 save / open / close (acceptance 10, timeline part): Save -> close -> reopen gives a sample-identical render and an
undo-free, clean state; imported audio is copied into the project (originals untouched); unsaved-changes prompts.
No engine needed. Data under cache\\tmp\\session (git-ignored)."""
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QMessageBox

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice.app.mainwindow import MainWindow  # noqa: E402
from zerovoice.app.settings import AppSettings  # noqa: E402
from zerovoice.app.timeline.view import Selection  # noqa: E402
from zerovoice.project.mix import render  # noqa: E402

WORK = ROOT / "cache" / "tmp" / "session"
pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")


@pytest.fixture
def env(qtbot):
    shutil.rmtree(WORK, ignore_errors=True)
    (WORK / "outside").mkdir(parents=True)
    rng = np.random.default_rng(3)
    a = WORK / "outside" / "voice_take.wav"; b = WORK / "outside" / "music.flac"
    sf.write(a, rng.uniform(-.4, .4, (36000, 1)).astype(np.float32), 24000, subtype="PCM_24")   # resampled
    sf.write(b, rng.uniform(-.2, .2, (96000, 2)).astype(np.float32), 48000, subtype="PCM_24")
    s = AppSettings(WORK / "s.ini"); s.set("paths/projects", str(WORK / "projects"))
    s.set("paths/workspace", str(WORK / "workspace"))
    wins = []

    def make():
        w = MainWindow(s, start_worker=False); qtbot.addWidget(w)
        w.editor.sources.folder = WORK / "timeline"
        wins.append(w)
        return w
    yield make, a, b
    for w in wins:
        w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close()


def build(qtbot, w, a, b):
    w.editor.import_file(str(a), 0); w.editor.import_file(str(b), 1)
    qtbot.waitUntil(lambda: sum(len(t.clips) for t in w.editor.project.tracks) == 2, timeout=30000)
    tid = w.editor.project.tracks[1].id
    w.editor.canvas.set_selection(Selection(24000, 30000, (tid,)))
    w.editor.delete()                                       # an edit: splits the music clip
    w.script.setPlainText("Hello there. This is a saved script.")
    return render(w.editor.project, 0, w.editor.project.length, w.editor.sources.audio)


def test_save_close_reopen_identical(qtbot, env):
    make, a, b = env
    h = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (a, b)}
    w = make()
    mix = build(qtbot, w, a, b)
    assert w.session.dirty and w.windowTitle().endswith("*")
    folder = WORK / "projects" / "Session Test.zvproj"              # 6P: ONE file
    assert w.session.save_as(str(folder.with_suffix("")))          # extension added
    assert folder.is_file() and zipfile.is_zipfile(folder)
    assert not w.session.dirty and "Session Test" in w.windowTitle() and not w.windowTitle().endswith("*")
    with zipfile.ZipFile(folder) as z:
        d = json.loads(z.read("project.json"))
        members = sorted(n for n in z.namelist() if n.startswith("audio/"))
    assert set(d["timeline"]["sources"].values()) == {"audio/voice_take.wav", "audio/music.flac"}   # copied in
    assert {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (a, b)} == h                    # originals intact
    assert w.session.close() and not w.editor.project.length
    # reopen in a NEW window (like restarting the app), from the recent list
    w2 = make()
    assert w2.session.recent()[0] == str(folder)
    shutil.rmtree(WORK / "outside")                            # the project no longer needs the originals
    w2.session.open(w2.session.recent()[0])
    qtbot.waitUntil(lambda: bool(w2.editor.project.length) and not w2.session.loading, timeout=30000)
    got = render(w2.editor.project, 0, w2.editor.project.length, w2.editor.sources.audio)
    assert got.shape == mix.shape and np.array_equal(got, mix)                  # sample-identical
    assert w2.editor.undo.count() == 0 and not w2.session.dirty                 # undo-free, clean
    assert w2.script.toPlainText() == "Hello there. This is a saved script."
    # save again: nothing is duplicated, only project.json changes
    assert w2.session.save()
    with zipfile.ZipFile(folder) as z:
        assert sorted(n for n in z.namelist() if n.startswith("audio/")) == members


def test_damaged_or_changed_project_is_refused(qtbot, env, monkeypatch):
    make, a, b = env
    w = make()
    build(qtbot, w, a, b)
    pfile = WORK / "projects" / "P.zvproj"
    assert w.session.save_as(str(pfile))
    warned = []
    monkeypatch.setattr(QMessageBox, "warning", staticmethod(lambda *x, **k: warned.append(x[2])))
    w2 = make()
    folder = WORK / "projects" / "Legacy.zvproj"                   # an older folder project (pre-6P layout)
    from zerovoice.project import container
    container.extract(pfile, folder)
    sf.write(folder / "audio" / "music.flac", np.zeros((96000, 2), np.float32), 48000, subtype="PCM_24")
    w2.session.open(str(folder))
    qtbot.waitUntil(lambda: not w2.session.loading, timeout=30000)
    assert warned and "changed since" in warned[-1] and not w2.editor.project.length    # never shows other audio
    (folder / "project.json").write_text("{broken", encoding="utf-8")
    w2.session.open(str(folder))
    assert "damaged" in warned[-1]
    assert not w2.session.save_as(str(folder))               # never overwrites an existing project folder
    assert "never overwritten" in warned[-1]
    raw = pfile.read_bytes()                                 # a damaged / truncated project FILE is refused
    pfile.write_bytes(raw[: len(raw) // 2])
    w2.session.open(str(pfile))
    assert "damaged" in warned[-1] or "not a Zero Voice project" in warned[-1]


@pytest.mark.real_prompts
def test_unsaved_changes_prompt(qtbot, env, monkeypatch):
    make, a, b = env
    w = make()
    build(qtbot, w, a, b)
    answers = [QMessageBox.Cancel]
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *x, **k: answers[0]))
    assert not w.session.close() and w.editor.project.length                  # Cancel keeps everything
    w.a["new"].trigger()
    assert w.editor.project.length
    answers[0] = QMessageBox.Discard
    assert w.session.close() and not w.editor.project.length                  # Discard clears


def test_script_and_settings_count_as_unsaved(qtbot, env):
    make, a, b = env
    w = make()
    assert not w.session.dirty
    w.script.setPlainText("A long script I typed.")
    assert w.session.dirty and w.windowTitle().count("*") == 1        # nothing on the timeline, still unsaved
    assert w.session.save_as(str(WORK / "projects" / "Typed"))
    assert (WORK / "projects" / "Typed.zvproj").is_file()
    assert not w.session.dirty
    k = next(iter(w.expert.w))
    w.expert._set(k, w.expert.defaults[k] if isinstance(w.expert.defaults[k], bool) and False else
                  (not w.expert.defaults[k]) if isinstance(w.expert.defaults[k], bool) else w.expert.w[k].maximum())
    assert w.session.dirty
    w.expert.reset()
    assert not w.session.dirty
    # Save As inside the current project is refused (would copy the folder into itself)
    warned = []
    from PySide6.QtWidgets import QMessageBox as MB
    orig = MB.warning
    MB.warning = staticmethod(lambda *a_, **k_: warned.append(a_[2]))
    try:
        assert not w.session.save_as(str(WORK / "projects" / "Typed.zvproj" / "inner"))
    finally:
        MB.warning = orig
    assert warned and "outside the current project" in warned[0]


def test_remap_is_path_aware():
    from zerovoice.app.generation import remap_path
    old, new = r"D:\x\A.zvproj", r"D:\y\B.zvproj"
    assert remap_path(r"D:\x\A.zvproj2\t.wav", old, new) == r"D:\x\A.zvproj2\t.wav"
    assert Path(remap_path(r"D:\x\A.zvproj\takes\t.wav", old, new)) == Path(new) / "takes" / "t.wav"


def test_open_generated_project_without_project_json_before_engine_ready(qtbot, env):
    make, a, b = env
    w = make()
    f = WORK / "projects" / "old_generated.zvproj"; f.mkdir(parents=True)
    (f / "takes.json").write_text(json.dumps({"format": 1, "preset": "signature_podcast_pro", "unit": "sentence",
                                              "voice": "owner/owner_signature", "script": "Made before v0.1.",
                                              "units": []}), encoding="utf-8")
    logs = []
    w.gen.log.connect(logs.append)
    w.session.open(str(f))
    assert w.session.folder == f and w.script.toPlainText() == "Made before v0.1."
    assert w.gen.info["project"] == str(f) and w.gen._full and not w.gen._adopt    # takes laid out when loaded
    assert any("as soon as the engine is ready" in m for m in logs)               # retried, not dropped
    assert w._pending_ui == {"voice": "owner/owner_signature", "style": "signature_podcast_pro"}
    w._set_voices([{"id": "x/other", "name": "Other", "default": True, "consent": True},
                   {"id": "owner/owner_signature", "name": "Owner", "default": False, "consent": True}])
    assert w.voice_combo.currentData() == "owner/owner_signature"                 # restored once the list arrives
    assert not w.session.dirty


@pytest.mark.real_prompts
def test_recording_and_late_imports_on_close(qtbot, env, monkeypatch):
    from zerovoice.app.audio.recorder import Recorder
    from test_recording import FakeInput
    make, a, b = env
    w = make()
    # a recording still running when the project is closed is put on the timeline first, then the prompt covers it
    FakeInput.seconds = 30.0
    try:
        w.editor.recorder = Recorder(stream_factory=FakeInput, prober=lambda d, rate: (48000, 1))
        w.a["record"].trigger(); qtbot.wait(300)
        monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a_, **k_: QMessageBox.Cancel))
        assert not w.session.close()
    finally:
        FakeInput.seconds = 10.0
    assert not w.editor.recorder.recording and len(w.editor.project.tracks[1].clips) == 1 and w.session.dirty
    # an import still converting when the project is closed never lands in the next project
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a_, **k_: QMessageBox.Discard))
    logs = []
    w.editor.log.connect(logs.append)
    w.editor.import_file(str(b), 1)
    assert w.session.close()
    qtbot.waitUntil(lambda: any("was not added" in m for m in logs), timeout=20000)
    assert not any(t.clips for t in w.editor.project.tracks)
