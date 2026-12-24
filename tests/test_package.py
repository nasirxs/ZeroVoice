"""Phase 6J-B Video Production Package — CPU tests (no Whisper, no GPU)."""
import dataclasses
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import soundfile as sf

from zerovoice import metadata as M
from zerovoice import package as PK
from zerovoice.project.model import Section

from test_metadata_export import scenario

SR = 48000
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def work():
    d = ROOT / "cache" / "tmp" / "package_test"
    shutil.rmtree(d, ignore_errors=True); d.mkdir(parents=True)
    yield d


def setup(work):
    p, audio, info, km = scenario(work)
    p = dataclasses.replace(p, sections=(Section("SEC001", "Intro", ("u0a1", "u1a0"), chapter=True),
                                         Section("SEC002", "Rest", ("u2fx", "rec"), chapter=True)))
    return p, (lambda k: audio[k]), info, km


def kw(info, km, **x):
    return {"info": info, "key_map": km, "kinds": {"rec": "recording"}, **x}


def test_package_matches_the_exact_wav_and_validates(work):
    p, audio, info, km = setup(work)
    out = work / "pk" / "Mein Video"
    man = PK.build(p, audio, name="Mein Video", out=out, production_id="Folge 7", sections=M.section_dicts(p),
                   **kw(info, km))
    wav = out / "audio" / "Mein Video.wav"
    i = sf.info(str(wav))
    assert (i.frames, i.samplerate, i.channels, i.subtype) == (p.length, 48000, 2, "PCM_24")
    assert man["audio"]["frames"] == p.length and man["audio"]["sha256"] == M.file_sha256(wav)
    assert man["production_key"] == "Folge_7" and man["sections"]["count"] == 2 and man["kind"] == "long"
    assert isinstance(man["quality"]["integrated_lufs"], float) and "true_peak_dbtp" in man["quality"]
    assert man["inspection"]["status"] in ("ok", "warnings") and man["subtitles"]["cues"] > 0
    roles = {f["role"] for f in man["files"]}
    assert roles == {"narration", "subtitles_srt", "subtitles_vtt", "transcript", "chapters", "sentences", "timeline",
                     "sections", "report", "report_text"}
    t = json.loads((out / "data" / "Mein Video.json").read_text(encoding="utf-8"))
    assert t["audio"]["sha256"] == man["audio"]["sha256"] and t["timeline"]["frames_48k"] == p.length
    sec = json.loads((out / "data" / "Mein Video.sections.json").read_text(encoding="utf-8"))
    assert [s["id"] for s in sec["sections"]] == ["SEC001", "SEC002"] and sec["audio_sha256"] == man["audio"]["sha256"]
    assert PK.validate(out)["name"] == "Mein Video" and not list(out.parent.glob(".*partial*"))
    # tampering is detected
    (out / "text" / "Mein Video.txt").write_text("changed", encoding="utf-8")
    with pytest.raises(PK.PackageError, match="mismatch"):
        PK.validate(out)
    # mono 16-bit: converted once, same sample count; a compliant master is copied, not reprocessed
    m16 = PK.build(p, audio, name="M", out=work / "pk" / "m16", channels=1, bits=16, include=("json",), **kw(info, km))
    assert sf.info(str(work / "pk" / "m16" / "audio" / "M.wav")).subtype == "PCM_16" and m16["audio"]["frames"] == p.length
    from zerovoice.app.production import write_mix
    master = write_mix(p, audio, 0, p.length, work / "master.wav")
    mm = PK.build(p, audio, name="X", out=work / "pk" / "mast", source="mastered", master=master,
                  master_preset="youtube_ready", include=("json",), **kw(info, km))
    assert "not reprocessed" in mm["audio"]["processing"] and mm["audio"]["sha256"] == M.file_sha256(master)
    assert mm["audio"]["mastering_preset"] == "youtube_ready"
    short = write_mix(p, audio, 0, p.length - 10, work / "short.wav")
    with pytest.raises(PK.PackageError, match="length"):
        PK.build(p, audio, name="X", out=work / "pk" / "bad", source="mastered", master=short, **kw(info, km))


def test_zip_is_portable_and_readable_without_zero_voice(work):
    p, audio, info, km = setup(work)
    z = work / "pk" / "Short 1.zip"
    PK.build(p, audio, name="Short 1", out=z, zip_=True, kind="short", **kw(info, km))
    iso = work / "isolated"; iso.mkdir()
    shutil.copy(z, iso / "pkg.zip")
    code = r'''
import hashlib, json, sys, zipfile, wave
from pathlib import Path
d = Path(sys.argv[1]); zipfile.ZipFile(d / "pkg.zip").extractall(d / "x")
m = json.loads((d / "x" / "manifest.json").read_text(encoding="utf-8"))
assert m["schema"] == "zerovoice.production-package" and m["kind"] == "short"
for f in m["files"]:
    b = (d / "x" / f["path"]).read_bytes()
    assert hashlib.sha256(b).hexdigest() == f["sha256"] and len(b) == f["bytes"], f["path"]
w = wave.open(str(d / "x" / m["audio"]["file"]))
assert (w.getnframes(), w.getframerate(), w.getsampwidth() * 8) == (m["audio"]["frames"], 48000, m["audio"]["bit_depth"])
print("portable ok", len(m["files"]))
'''
    r = subprocess.run([sys.executable, "-I", "-c", code, str(iso)], capture_output=True, text=True, cwd=iso)
    assert r.returncode == 0 and "portable ok" in r.stdout, r.stderr                # stdlib only, isolated folder
    assert PK.open_package(iso / "pkg.zip", iso / "y")["name"] == "Short 1"


def test_missing_text_stale_errors_cancel_and_overwrite(work):
    p, audio, info, km = setup(work)
    # no text at all (recording only): subtitles refused, nothing written; JSON + report still possible
    rec_only = dataclasses.replace(p, tracks=tuple(dataclasses.replace(t, clips=tuple(c for c in t.clips if c.source == "rec"))
                                                   for t in p.tracks), sections=())
    out = work / "pk" / "R"
    with pytest.raises(PK.PackageError, match="No subtitle text"):
        PK.build(rec_only, audio, name="R", out=out, **kw(info, km))
    assert not out.exists() and not list((work / "pk").glob(".*"))
    man = PK.build(rec_only, audio, name="R", out=out, include=("json", "report"), **kw(info, km))
    assert any("no known text" in w for w in man["warnings"]) and man["subtitles"]["ratio"] == 0.0
    # stale section + unresolved speech errors are reported
    info2 = json.loads(json.dumps(info)); info2["units"][0]["takes"][1]["inspection"]["errors"] = 3
    m2 = PK.build(p, audio, name="S", out=work / "pk" / "S", sections=M.section_dicts(p, {"SEC001": "source project changed"}),
                  include=("json", "report"), **kw(info2, km))
    assert m2["inspection"]["status"] == "errors" and m2["inspection"]["stale"]
    assert any("Unresolved speech errors" in w for w in m2["warnings"])
    md = (work / "pk" / "S" / "report" / "S.report.md").read_text(encoding="utf-8")
    assert "unresolved errors" in md and "source project changed" in md
    # cancellation: nothing left behind
    n = {"k": 0}

    def cancel():
        n["k"] += 1
        return n["k"] > 2
    with pytest.raises(PK.Cancelled):
        PK.build(p, audio, name="C", out=work / "pk" / "C", cancel=cancel, **kw(info, km))
    assert not (work / "pk" / "C").exists() and not list((work / "pk").glob(".C*"))
    # overwrite: an existing package survives a failed build; a successful one replaces it
    PK.build(p, audio, name="O", out=work / "pk" / "O", include=("json",), **kw(info, km))
    old = M.file_sha256(work / "pk" / "O" / "manifest.json")
    with pytest.raises(PK.PackageError):
        PK.build(rec_only, audio, name="O", out=work / "pk" / "O", **kw(info, km))
    assert M.file_sha256(work / "pk" / "O" / "manifest.json") == old
    PK.build(p, audio, name="O", out=work / "pk" / "O", include=("json", "srt"), **kw(info, km))
    assert (work / "pk" / "O" / "subtitles" / "O.srt").is_file() and not list((work / "pk").glob(".O*"))


def test_menu_dialog_overwrite_confirmation_and_ui_build(work, qtbot, monkeypatch):
    from PySide6.QtWidgets import QFileDialog, QMessageBox
    from zerovoice.app import package_export as PE
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.settings import AppSettings
    s = AppSettings(work / "s.ini"); s.set("paths/projects", str(work / "projects"))
    w = MainWindow(s, start_worker=False); qtbot.addWidget(w)
    assert w.a["export_package"].text() == "Export &Video Production Package…"
    p, audio, info, km = setup(work)
    w.editor.set_project(p)
    monkeypatch.setattr(PE, "gather", lambda gen, project: (info, km, {"rec": "recording"}))
    monkeypatch.setattr(w.editor.sources, "audio", audio)
    monkeypatch.setattr(w.metadata, "preview_meta", lambda opts, final_asr=None: (M.build(
        p, info=info, key_map=km, kinds={"rec": "recording"}, sections=M.section_dicts(p)), None))
    shown = []

    def opts(self):
        shown.append(self.preview.text())
        return {"name": "Folge 1", "production_id": "", "kind": "long", "source": "mix", "channels": 2, "bits": 24,
                "include": list(PK.SUPPLEMENTS), "zip": False}
    monkeypatch.setattr(PE.PackageDialog, "options", opts)
    monkeypatch.setattr(QFileDialog, "getExistingDirectory", staticmethod(lambda *a, **k: str(work / "out")))
    infos = []; monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: infos.append(a[2])))
    (work / "out").mkdir()
    got = []
    w.export_package(); w.packager.done.connect(got.append)
    qtbot.waitUntil(lambda: bool(got), timeout=60000)
    assert "manifest" in got[0] and PK.validate(work / "out" / "Folge 1")["files"]
    assert "audio/zero_voice.wav" in shown[0] and "manifest.json" in shown[0] and "at least 3" in shown[0]  # preview + warnings
    d = PE.PackageDialog(w, w.metadata.preview_meta({})[0], None); qtbot.addWidget(d)
    assert not d.source.model().item(0).isEnabled() and d.source.currentData() == "mix"        # no current master
    d.kind.setCurrentIndex(1); assert not d.inc["chapters"].isChecked()                        # Shorts: no chapters
    assert "written and validated" in infos[-1]
    # existing package + declined replacement -> untouched, no build
    old = M.file_sha256(work / "out" / "Folge 1" / "manifest.json")
    monkeypatch.setattr(QMessageBox, "question", staticmethod(lambda *a, **k: QMessageBox.No))
    got.clear(); w.export_package()
    assert not got and M.file_sha256(work / "out" / "Folge 1" / "manifest.json") == old
    w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close()
