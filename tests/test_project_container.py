"""Phase 6P: single-file .zvproj container (CPU only; synthetic audio under cache\\tmp\\container)."""
import hashlib
import json
import os
import shutil
import tracemalloc
import zipfile
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtWidgets import QMessageBox

from zerovoice.app import workspace as ws
from zerovoice.project import container as C
from zerovoice.project import store
from zerovoice.project.mix import render
from zerovoice.project.model import Clip, Project, Track

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "cache" / "tmp" / "container"
SR = 48000
pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tree(folder: Path) -> dict:
    return {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def tone(path: Path, seconds=2.0, f=220.0, ch=1, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    x = 0.2 * np.sin(2 * np.pi * f * t) + 0.003 * rng.standard_normal(len(t))
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.repeat(x[:, None], ch, 1).astype(np.float32), SR, subtype="PCM_24")
    return path


@pytest.fixture(autouse=True)
def clean():
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True, exist_ok=True)
    yield
    shutil.rmtree(WORK, ignore_errors=True)


def legacy_folder(folder: Path) -> Path:
    """A saved folder project as made before 6P: project.json + takes.json + takes + reports + audio."""
    a = tone(folder / "takes" / "u00_a0.wav", 1.5)
    tone(folder / "takes" / "u01_a0.wav", 1.0, 330)
    (folder / "reports").mkdir(); (folder / "reports" / "u00_a0.inspect.json").write_text('{"ok": true}')
    (folder / "takes.json").write_text(json.dumps({"units": [{"index": 0, "selected": "u00_a0"}],
                                                   "voice": "owner/owner_signature", "script": "Hi."}))
    from zerovoice.project.sources import file_key
    k = file_key(a)
    p = Project((Track("Voice", (Clip(k, 0, 72000, 0),)), Track("Recording / Import")))
    store.save(folder, p, {k: str(a)}, {"script": "Hi.", "voice": "owner/owner_signature"})
    return folder


# ---------- container core ----------
def test_pack_verify_extract_identical_and_exclusions():
    f = legacy_folder(WORK / "Legacy.zvproj")
    for junk in ("model.pt", "cache/x.bin", "voice_samples/ref.wav", ".zv_session.json", "takes/x.partial.wav",
                 "emb.npy"):
        (f / junk).parent.mkdir(parents=True, exist_ok=True); (f / junk).write_bytes(b"private")
    before = tree(f)
    dst = WORK / "out" / "P.zvproj"
    man = C.pack(f, dst)
    names = {e["path"] for e in man["files"]}
    assert {"project.json", "takes.json", "takes/u00_a0.wav", "reports/u00_a0.inspect.json"} <= names
    assert not names & {"model.pt", "cache/x.bin", "voice_samples/ref.wav", ".zv_session.json",
                        "takes/x.partial.wav", "emb.npy"}
    with zipfile.ZipFile(dst) as z:                                   # audio stored, not recompressed
        assert z.getinfo("takes/u00_a0.wav").compress_type == zipfile.ZIP_STORED
        assert z.getinfo("project.json").compress_type == zipfile.ZIP_DEFLATED
    assert tree(f) == before                                          # the source folder is untouched
    C.extract(dst, WORK / "x" / "P.zvproj")
    got = tree(WORK / "x" / "P.zvproj")
    assert got == {k: v for k, v in before.items() if k in names}     # byte-identical, relative layout


def test_interrupted_save_keeps_last_valid_file(monkeypatch):
    f = legacy_folder(WORK / "A.zvproj")
    dst = WORK / "P.zvproj"
    C.pack(f, dst); good = dst.read_bytes()
    tone(f / "takes" / "u02_a0.wav", 3.0)
    real = C._hash_copy
    calls = [0]

    def boom(src, dst_=None, progress=None):
        calls[0] += 1
        if calls[0] == 3:
            raise OSError("disk full (simulated)")
        return real(src, dst_, progress)
    monkeypatch.setattr(C, "_hash_copy", boom)
    with pytest.raises(OSError):
        C.pack(f, dst)
    assert dst.read_bytes() == good and not list(WORK.glob(".P.zvproj.saving-*"))   # old file intact, no leftovers
    monkeypatch.setattr(C, "verify", lambda p: (_ for _ in ()).throw(C.ContainerError("bad")))
    with pytest.raises(C.ContainerError):                              # validation failure: never replaced
        C.pack(f, dst)
    assert dst.read_bytes() == good


def _zip(path, members: dict, manifest: dict | None):
    with zipfile.ZipFile(path, "w") as z:
        for n, b in members.items():
            z.writestr(n, b)
        if manifest is not None:
            z.writestr(C.MANIFEST, json.dumps(manifest))
    return path


def _man(files, **kw):
    return {"format": C.FORMAT, "version": 1, "files": [{"path": n, "size": len(b),
                                                         "sha256": hashlib.sha256(b).hexdigest()} for n, b in files.items()], **kw}


@pytest.mark.parametrize("case", ["not_zip", "truncated", "no_manifest", "newer", "foreign", "traversal", "absolute",
                                  "backslash", "drive", "unlisted", "checksum", "no_timeline", "case_clash"])
def test_corrupt_unsupported_and_unsafe_files_are_refused(case):
    pj = {"project.json": b"{}"}
    p = WORK / f"{case}.zvproj"
    if case == "not_zip":
        p.write_bytes(b"hello")
    elif case == "truncated":
        legacy_folder(WORK / "T.zvproj"); C.pack(WORK / "T.zvproj", p); b = p.read_bytes(); p.write_bytes(b[:len(b) // 3])
    elif case == "no_manifest":
        _zip(p, pj, None)
    elif case == "newer":
        _zip(p, pj, _man(pj, version=99))
    elif case == "foreign":
        _zip(p, pj, {**_man(pj), "format": "other"})
    elif case in ("traversal", "absolute", "backslash", "drive"):
        n = {"traversal": "../evil.txt", "absolute": "/evil.txt", "backslash": "..\\evil.txt", "drive": "C:/evil.txt"}[case]
        fs = {**pj, n: b"x"}
        _zip(p, fs, _man(fs))
    elif case == "unlisted":
        _zip(p, {**pj, "extra.txt": b"x"}, _man(pj))
    elif case == "checksum":
        m = _man(pj); m["files"][0]["sha256"] = "0" * 64
        _zip(p, pj, m)
    elif case == "no_timeline":
        fs = {"a.txt": b"x"}
        _zip(p, fs, _man(fs))
    elif case == "case_clash":
        fs = {**pj, "A.wav": b"1", "a.wav": b"2"}
        _zip(p, fs, _man(fs))
    dest = WORK / "dest" / "X.zvproj"
    with pytest.raises(C.ContainerError):
        C.extract(p, dest)
    assert not dest.exists() and not (WORK / "evil.txt").exists() and not (WORK / "dest" / "evil.txt").exists()
    assert not list((WORK / "dest").glob("*.opening")) if (WORK / "dest").exists() else True


def test_large_project_streams_with_bounded_memory():
    f = WORK / "Big.zvproj"; f.mkdir()
    n = SR * 60 * 14                                              # 14 min mono float = 161 MB, written in chunks
    with sf.SoundFile(f / "long.wav", "w", SR, 1, subtype="FLOAT") as o:
        for i in range(0, n, SR * 60):
            o.write(np.full(min(SR * 60, n - i), 0.1, np.float32))
    (f / "project.json").write_text("{}")
    size = (f / "long.wav").stat().st_size
    tracemalloc.start()
    C.pack(f, WORK / "Big_file.zvproj")
    C.extract(WORK / "Big_file.zvproj", WORK / "o" / "Big.zvproj")
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert size > 150e6 and peak < 16e6, peak                     # memory does not grow with project size
    assert sha(WORK / "o" / "Big.zvproj" / "long.wav") == sha(f / "long.wav")


# ---------- app level ----------
@pytest.fixture
def app_env(qtbot):
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.settings import AppSettings
    s = AppSettings(WORK / "s.ini")
    s.set("paths/projects", str(WORK / "projects")); s.set("paths/workspace", str(WORK / "workspace"))
    wins = []

    def make():
        w = MainWindow(s, start_worker=False); qtbot.addWidget(w)
        w.editor.sources.folder = WORK / "timeline"
        wins.append(w)
        return w
    yield make, s
    for w in wins:
        w.editor.undo.setClean(); w.session._recovered = False; w.bridge._expect_exit = True; w.close()


def _imp(w, qtbot, path, track, pos):
    n = sum(len(t.clips) for t in w.editor.project.tracks)
    w.editor.import_file(str(path), track, pos)
    qtbot.waitUntil(lambda: sum(len(t.clips) for t in w.editor.project.tracks) == n + 1, timeout=30000)


def _opened(w, qtbot):
    qtbot.waitUntil(lambda: bool(w.editor.project.length) and not w.session.loading, timeout=60000)


def test_full_project_round_trip_and_portability(qtbot, app_env):
    make, s = app_env
    from zerovoice.app.timeline.view import Selection
    w = make()
    gen = ws.new_folder(s, "Narration")                          # an untitled generation in the private workspace
    legacy_folder(gen); (gen / "project.json").unlink()
    w.session.folder = gen
    rec = tone(WORK / "projects" / "Recordings" / "rec_1.wav", 3.0, 180, ch=2, seed=1)   # microphone recording
    imp = tone(WORK / "outside" / "music.wav", 4.0, 440, ch=2, seed=2)                   # imported audio
    _imp(w, qtbot, gen / "takes" / "u00_a0.wav", 0, 0)            # generated narration (selected take)
    _imp(w, qtbot, rec, 1, 0)
    _imp(w, qtbot, imp, 1, 4 * SR)
    t1 = w.editor.project.tracks[1].id
    w.editor.canvas.set_selection(Selection(5 * SR, 6 * SR, (t1,))); w.editor.delete()     # an edited clip
    p = w.cleanup_panel                                           # cleaned audio on the recording
    w.editor.canvas.set_selection(Selection(0, 3 * SR, (t1,)))
    p.mode.setCurrentIndex(p.mode.findData("light")); p.apply()
    qtbot.waitUntil(lambda: not p.busy, timeout=60000)
    assert any(c.raw_source for c in w.editor.project.tracks[1].clips)
    w.script.setPlainText("Hi.")
    mix = render(w.editor.project, 0, w.editor.project.length, w.editor.sources.audio)
    clips = [(t.name, [(c.position, c.src_in, c.src_out, c.raw_source != "", c.clean) for c in t.clips])
             for t in w.editor.project.tracks]
    originals = {q: sha(q) for q in (rec, imp, gen / "takes.json")}
    out = WORK / "projects" / "Show.zvproj"
    assert w.session.save_as(str(out)) and out.is_file() and not w.session.dirty
    man = C.verify(out)
    assert {"takes.json", "takes/u00_a0.wav", "reports/u00_a0.inspect.json"} <= {e["path"] for e in man["files"]}
    assert sum(1 for e in man["files"] if e["path"].startswith("audio/")) >= 3        # recording, import, cleaned
    assert all(sha(q) == h for q, h in originals.items())        # originals never modified
    assert w.session.close()
    # portability: move the file elsewhere, remove every original audio path
    moved = WORK / "elsewhere" / "Show.zvproj"; moved.parent.mkdir(); shutil.move(out, moved)
    assert not gen.exists()                                      # saved: the private working copy was removed
    shutil.rmtree(WORK / "outside"); shutil.rmtree(WORK / "projects")
    w2 = make()
    w2.editor.sources.folder = WORK / "timeline2"                # a fresh audio cache: nothing reused from before
    w2.session.open(str(moved)); _opened(w2, qtbot)
    got = render(w2.editor.project, 0, w2.editor.project.length, w2.editor.sources.audio)
    assert got.shape == mix.shape and np.array_equal(got, mix)    # sample-identical, incl. cleaned audio
    assert [(t.name, [(c.position, c.src_in, c.src_out, c.raw_source != "", c.clean) for c in t.clips])
            for t in w2.editor.project.tracks] == clips
    assert w2.script.toPlainText() == "Hi." and not w2.session.dirty and w2.session.file == moved
    work = w2.session.folder
    assert ws.inside(s, work) and sha(work / "takes.json") == originals[gen / "takes.json"]   # selected takes kept
    assert w2.session.recent()[0] == str(moved) and s.get("paths/last_project_dir") == str(moved.parent)
    assert w2.windowTitle().endswith("Show")
    assert w2.session.close() and not work.exists()              # the private copy is removed; the file stays
    assert moved.is_file()


def test_legacy_folder_opens_and_save_as_migrates_without_touching_it(qtbot, app_env):
    make, s = app_env
    f = legacy_folder(WORK / "projects" / "Old.zvproj")
    before = tree(f)
    w = make()
    w.session.open(str(f)); _opened(w, qtbot)
    assert w.session.file is None and w.session.folder == f
    out = WORK / "projects" / "Old migrated.zvproj"
    assert w.session.save_as(str(out)) and out.is_file()
    assert tree(f) == before                                     # original folder untouched
    assert ws.inside(s, w.session.folder) and w.session.file == out
    assert w.session.save() and tree(f) == before                # later saves go to the file only
    with zipfile.ZipFile(out) as z:
        assert z.read("takes.json") == (f / "takes.json").read_bytes()


def test_autosave_crash_recovery_and_decline(qtbot, app_env, monkeypatch):
    make, s = app_env
    w = make()
    _imp(w, qtbot, tone(WORK / "outside" / "a.wav"), 1, 0)
    w.script.setPlainText("Unsaved work.")
    assert w.session.autosave()
    work = w.session.folder
    lock = ws.read_lock(work)
    assert ws.inside(s, work) and (work / "project.json").is_file() and lock["autosaved"]
    assert not ws.orphans(s)                                     # our own live session is not an orphan
    lock["pid"] = 4_000_000                                      # simulate a crash (process gone)
    (work / ws.LOCK).write_text(json.dumps(lock))
    w.session.folder = None
    w2 = make()
    (found, d), = ws.orphans(s)
    assert found == work
    w2.session.recover(found, d); _opened(w2, qtbot)
    assert w2.script.toPlainText() == "Unsaved work." and w2.session.dirty and w2.windowTitle().endswith("*")
    assert ws.read_lock(work)["pid"] != 4_000_000
    # declining keeps the data but stops asking
    lock = ws.read_lock(work); lock["pid"] = 4_000_000; (work / ws.LOCK).write_text(json.dumps(lock))
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    w3 = make()
    assert not w3.session.check_recovery() and not ws.orphans(s) and (work / "project.json").is_file()


def test_main_accepts_a_project_file_argument(monkeypatch):
    import zerovoice.app.main as m
    import inspect
    assert '"project", nargs="?"' in inspect.getsource(m.main)
    reg = (ROOT / "scripts" / "register_zvproj.ps1").read_text(encoding="utf-8")
    assert "HKCU:\\Software\\Classes" in reg and "ZeroVoice.ico" in reg and "-Unregister" in reg


def test_file_times_survive_save_and_open(tmp_path):
    """Phase 7 fix: inspection results are tied to size + modification time of each take (audio_sig); opening a
    saved .zvproj must restore the times or every inspection is discarded as stale."""
    from zerovoice.worker.jobs import audio_sig
    f = tmp_path / "p"
    (f / "takes").mkdir(parents=True)
    (f / "project.json").write_text("{}", encoding="utf-8")
    wav = f / "takes" / "u00_a0.wav"
    wav.write_bytes(b"RIFF" + b"\0" * 100)
    os.utime(wav, ns=(1_700_000_000_123_456_789, 1_700_000_000_123_456_789))
    sig = audio_sig(wav)
    C.pack(f, tmp_path / "p.zvproj")
    C.extract(tmp_path / "p.zvproj", tmp_path / "open")
    assert audio_sig(tmp_path / "open" / "takes" / "u00_a0.wav") == sig
