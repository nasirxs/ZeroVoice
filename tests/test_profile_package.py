"""Phase 6M-C: portable .zvprofile import / export (CPU; isolated stores and a synthetic voice root, no private data)."""
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

import pytest
from PySide6.QtWidgets import QDialog, QMessageBox

from zerovoice import profile_package as pkg
from zerovoice import voices as V
from zerovoice.user_presets import FIELDS, SLOTS, UserPresets

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "cache" / "tmp" / "profile_package"


@pytest.fixture
def work():
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True)
    yield WORK
    shutil.rmtree(WORK, ignore_errors=True)


def fake_voice(root: Path, speaker: str, name: str, payload: bytes = b"synthetic prompt") -> str:
    sig = root / speaker / "signature"; sig.mkdir(parents=True, exist_ok=True)
    (root / speaker / V.CONSENT_FILE).write_text("# Voice consent record\n- Speaker: test\n", encoding="utf-8")
    (sig / f"{name}.prompt.pt").write_bytes(payload)
    (root / speaker / "reference").mkdir(exist_ok=True)
    (root / speaker / "reference" / "private_take.wav").write_bytes(b"RIFF private recording")
    (sig / f"{name}_reference.wav").write_bytes(b"RIFF private reference")
    (sig / f"{name}.json").write_text(json.dumps({
        "name": name.title(), "engine": pkg.ENGINE, "prompt_file": f"{name}.prompt.pt",
        "prompt_sha256": hashlib.sha256(payload).hexdigest(), "tone_reference": [f"signature/{name}_reference.wav"],
        "original_recordings": ["x/reference/private_take.wav"], "prompt_source_audio": "x"}), encoding="utf-8")
    return f"{speaker}/{name}"


def settings(store, voice=None, **kw) -> dict:
    base = next(iter(store.factory))
    d = {"base": base, "voice": voice, "params": {"temperature": 0.7, "top_p": 0.9}, "accent": "signature",
         "seed": 4321, "mastering": {"preset": "podcast_pro", "channels": "mono"},
         "post": {"sentence_pause_s": 0.4, "paragraph_pause_s": 0.9, "section_pause_s": 1.2, "speed": 1.05,
                  "gain_db": 1.5, "pitch_st": -0.5, "bass_db": 2.0, "presence_db": 2.5, "deess": 0.3,
                  "peak_protect": False},
         "cleanup": {"mode": "medium", "hum": 50, "highpass": 80}}
    return {**d, **kw}


def values(d: dict) -> dict:
    return {k: d.get(k) for k in FIELDS if k != "name"}


def test_round_trip_into_isolated_store_and_favourites_opt_in(work):
    vroot = work / "voices_a"; vid = fake_voice(vroot, "alex", "alex_voice")
    a = UserPresets(work / "a" / "p.json")
    p1 = a.create("Doc Warm", settings(a, vid)); p2 = a.create("Trailer", settings(a, None, seed=7, cleanup=None))
    a.set_favorite(0, p1); a.set_favorite(3, next(iter(a.factory))); a.set_favorite(5, "voice:" + vid)
    assert a.items[p1]["cleanup"]                                       # cleanup really stored
    f = work / "out" / "two"
    man = pkg.export(a, [p1, p2], f, favorites=True, voices_root=vroot)
    f = f.with_suffix(pkg.EXT)
    with zipfile.ZipFile(f) as z:
        assert z.namelist() == [pkg.MANIFEST]                           # nothing private by default
    assert not man["voice_assets"] and man["favorites"][0] == p1
    b = UserPresets(work / "b" / "p.json")                              # another install, own directory
    b.set_favorite(0, next(iter(b.factory))); fav_before = list(b.favorites)
    pv = pkg.preview(b, f, work / "voices_b")
    assert [p["name"] for p in pv["profiles"]] == ["Doc Warm", "Trailer"] and pv["profiles"][0]["action"] == "import"
    assert any("not installed" in w for w in pv["profiles"][0]["warnings"])       # missing voice reference
    rep = pkg.import_(b, f, voices_root=work / "voices_b")
    assert rep["added"] == ["Doc Warm", "Trailer"] and b.favorites == fav_before   # favourites kept unless chosen
    again = UserPresets(work / "b" / "p.json")                          # persisted
    for src, name in ((p1, "Doc Warm"), (p2, "Trailer")):
        dst = next(k for k, d in again.items.items() if d["name"] == name)
        assert values(again.items[dst]) == values(a.items[src])         # exact settings
    b2 = UserPresets(work / "c" / "p.json")
    rep = pkg.import_(b2, f, favorites=True, voices_root=work / "voices_b")
    assert b2.favorites[0] == rep["map"][p1] and b2.favorites[3] == a.favorites[3]
    assert b2.favorites[5] == "voice:" + vid and b2.favorites[1] is None and len(b2.favorites) == SLOTS


def test_duplicates_rename_replace_skip_and_protected_names(work):
    st = UserPresets(work / "p.json")
    pid = st.create("Doc Warm", settings(st))
    f = work / "x.zvprofile"; pkg.export(st, [pid], f)
    st.update(pid, settings(st, seed=99))
    pv = pkg.preview(st, f)
    assert pv["profiles"][0]["duplicate_of"] == pid and pv["profiles"][0]["action"] == "rename"
    rep = pkg.import_(st, f, {0: "skip"})
    assert rep["skipped"] == ["Doc Warm"] and len(st.items) == 1 and st.items[pid]["seed"] == 99
    rep = pkg.import_(st, f)                                            # default: Rename, original kept
    assert rep["added"] == ["Doc Warm (imported)"] and st.items[pid]["seed"] == 99 and len(st.items) == 2
    rep = pkg.import_(st, f, {0: "replace"})                            # explicit Replace
    assert rep["replaced"] == ["Doc Warm"] and st.items[pid]["seed"] == 4321 and len(st.items) == 2
    # a factory/approved name can never be replaced
    fname = next(iter(st.factory))                                    # reserved: factory preset ids
    other = UserPresets(work / "o.json"); q = other.create("tmp", settings(other))
    other.items[q]["name"] = fname
    g = work / "f.zvprofile"; pkg.export(other, [q], g)
    pv = pkg.preview(st, g)
    assert pv["profiles"][0]["protected_name"] and pv["profiles"][0]["action"] == "rename"
    rep = pkg.import_(st, g, {0: "replace"})
    assert rep["added"] and rep["added"][0] != fname and any("protected" in w for w in rep["warnings"])


def test_voice_assets_need_consent_exclude_recordings_and_never_overwrite(work):
    vroot = work / "voices"; vid = fake_voice(vroot, "alex", "alex_voice")
    sig = fake_voice(vroot, "owner", "owner_signature", b"owner prompt")
    st = UserPresets(work / "p.json")
    p1 = st.create("Alex", settings(st, vid)); p2 = st.create("Mine", settings(st, sig))
    with pytest.raises(pkg.PackageError, match="consent"):
        pkg.export(st, [p1], work / "a.zvprofile", voice_assets=True, voices_root=vroot)
    pkg.export(st, [p1, p2], work / "a.zvprofile", voice_assets=True, consent_confirmed=True, voices_root=vroot)
    with zipfile.ZipFile(work / "a.zvprofile") as z:
        names = set(z.namelist())
    assert {"voices/alex/consent.md", "voices/alex/signature/alex_voice.json",
            "voices/alex/signature/alex_voice.prompt.pt"} <= names
    assert not [n for n in names if n.endswith(".wav") or "/reference/" in n]       # recordings never exported
    # import elsewhere: new voice installed and usable; an existing (Signature) voice is never overwritten
    dst = work / "voices2"; fake_voice(dst, "owner", "owner_signature", b"DIFFERENT owner prompt")
    before = {p: p.read_bytes() for p in (dst / "owner").rglob("*") if p.is_file()}
    st2 = UserPresets(work / "p2.json")
    pv = pkg.preview(st2, work / "a.zvprofile", dst)
    assert pv["voice_assets"] == ["alex/alex_voice", "owner/owner_signature"]
    rep = pkg.import_(st2, work / "a.zvprofile", voice_assets=True, voices_root=dst)
    assert rep["voices"] == ["alex/alex_voice"] and any("already installed" in w for w in rep["warnings"])
    assert {p: p.read_bytes() for p in (dst / "owner").rglob("*") if p.is_file()} == before
    info = V.resolve("alex/alex_voice", dst)
    assert "original_recordings" not in info and "tone_reference" not in info and info["kind"] == "custom"
    assert not list((dst / "alex").rglob("*.wav"))
    # without opting in, no voice files are written
    st3 = UserPresets(work / "p3.json"); dst3 = work / "voices3"
    pkg.import_(st3, work / "a.zvprofile", voices_root=dst3)
    assert not dst3.exists()


def _zip(p, members: dict, man):
    with zipfile.ZipFile(p, "w") as z:
        for n, b in members.items():
            z.writestr(n, b)
        if man is not None:
            z.writestr(pkg.MANIFEST, json.dumps(man) if isinstance(man, dict) else man)
    return p


@pytest.mark.parametrize("case", ["not_zip", "truncated", "no_manifest", "bad_json", "foreign", "newer", "empty",
                                  "traversal", "unlisted", "checksum", "bad_favs"])
def test_corrupt_or_unsafe_files_are_refused_and_change_nothing(work, case):
    st = UserPresets(work / "p.json"); pid = st.create("Keep", settings(st))
    good = work / "good.zvprofile"; pkg.export(st, [pid], good)
    man = json.loads(zipfile.ZipFile(good).read(pkg.MANIFEST))
    p = work / f"{case}.zvprofile"
    if case == "not_zip":
        p.write_bytes(b"hello")
    elif case == "truncated":
        b = good.read_bytes(); p.write_bytes(b[: len(b) // 2])
    elif case == "no_manifest":
        _zip(p, {"x.txt": b"x"}, None)
    elif case == "bad_json":
        _zip(p, {}, "{broken")
    elif case == "foreign":
        _zip(p, {}, {**man, "format": "other"})
    elif case == "newer":
        _zip(p, {}, {**man, "version": 99})
    elif case == "empty":
        _zip(p, {}, {**man, "profiles": []})
    elif case == "traversal":
        _zip(p, {"../evil.txt": b"x"}, {**man, "files": [{"path": "../evil.txt", "size": 1,
                                                           "sha256": hashlib.sha256(b"x").hexdigest()}]})
    elif case == "unlisted":
        _zip(p, {"voices/a/consent.md": b"x"}, man)
    elif case == "checksum":
        _zip(p, {"voices/a/consent.md": b"x"}, {**man, "files": [{"path": "voices/a/consent.md", "size": 1,
                                                                   "sha256": "0" * 64}]})
    elif case == "bad_favs":
        _zip(p, {}, {**man, "favorites": ["x"]})
    snap = (work / "p.json").read_bytes()
    with pytest.raises(pkg.PackageError):
        pkg.import_(st, p)
    assert (work / "p.json").read_bytes() == snap and not (WORK.parent / "evil.txt").exists()


def test_profile_manager_buttons_import_changes_no_audio(work, qtbot, monkeypatch):
    import zerovoice.user_presets as up
    monkeypatch.setattr(up.UserPresets.__init__, "__defaults__", (work / "p.json", None))
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.panels import profile_transfer as pt
    from zerovoice.app.panels.profiles import ProfileManager
    from zerovoice.app.settings import AppSettings
    w = MainWindow(AppSettings(work / "s.ini"), start_worker=False); qtbot.addWidget(w)
    calls = []
    for n in ("generate", "new_take", "set_delivery", "regenerate"):
        if hasattr(w.gen, n):
            monkeypatch.setattr(w.gen, n, lambda *a, n=n, **k: calls.append(n))
    src = UserPresets(work / "src.json"); pid = src.create("Imported One", settings(src))
    f = work / "one.zvprofile"; pkg.export(src, [pid], f)
    st = w.expert.store
    dlg = ProfileManager(st, [], w, w.settings); qtbot.addWidget(dlg)
    assert dlg.b["import"].text() == "Import…" and dlg.b["export"].text() == "Export…"
    monkeypatch.setattr(QDialog, "exec", lambda self: QDialog.Accepted)
    monkeypatch.setattr(QMessageBox, "information", staticmethod(lambda *a, **k: None))
    project_before = w.editor.project
    post_before = dict(w.expert.values()) if hasattr(w.expert, "values") else None
    rep = pt.import_profiles(dlg, st, w.settings, str(f))
    assert rep["added"] == ["Imported One"] and any(d["name"] == "Imported One" for d in st.items.values())
    assert not calls and w.editor.project is project_before                    # nothing generated, no audio touched
    if post_before is not None:
        assert dict(w.expert.values()) == post_before                          # current settings not loaded
    assert w.settings.get("paths/last_profile_dir") == str(work)
    # export through the dialog writes one file
    out = work / "exp.zvprofile"
    man = pt.export_profiles(dlg, st, w.settings, next(iter(st.items)), str(out))
    assert out.is_file() and len(man["profiles"]) == len(st.items)
    w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close()
