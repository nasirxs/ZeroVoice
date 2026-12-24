"""Phase 6H-B: Components & Updates — validated combinations only, staged updates with validation and rollback,
model updates that never write shared (hard-linked) files, application updates, FFmpeg, relocation, dialog.
Everything runs on an isolated core installation in build\\it\\pytest\\upd (offline from cache\\uv; no AI models)."""
import hashlib
import http.server
import json
import os
import shutil
import sys
import threading
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice import components as C  # noqa: E402
from zerovoice.install import downloader as D, engine as E, ffmpeg as F, hardware as H, updates as U  # noqa: E402

BUNDLE = ROOT / "build" / "dist" / "ZeroVoice-Setup" / "payload"
IT = ROOT / "build" / "it" / "pytest" / "upd"
UVCACHE = ROOT / "cache" / "uv"
PINNED_ZIP_DIR = ROOT / "build" / "it" / "ffmpeg_dl"
need_bundle = pytest.mark.skipif(not (BUNDLE / "app" / "payload_manifest.json").is_file(), reason="build the bundle first")
REF_HW = {"windows": "w", "build": 26300, "arch": "AMD64", "cpu": "c", "cores": 8, "ram_gb": 32.0, "ffmpeg": [],
          "nvidia": [{"name": "NVIDIA GeForce RTX 3080", "vram_gb": 10.0, "driver": "621.01"}], "other_gpus": []}


@pytest.fixture(scope="module")
def inst():
    if IT.exists():
        shutil.rmtree(IT)
    o = E.Options(app=IT / "App", cache=IT / "Cache", projects=IT / "Data" / "Projects", voices=IT / "Data" / "Voices",
                  recordings=IT / "Data" / "Recordings", exports=IT / "Data" / "Exports", config=IT / "Data" / "Settings",
                  components=["core"], offline=True, package_cache=UVCACHE, shortcut_root=IT / "shortcuts",
                  associate=False, uninstall_key="ZeroVoiceSetupTest_upd", smoke_test=False)
    assert E.Installer(o, E.Payload.at(BUNDLE)).install()["ok"]
    (o.voices / "owner").mkdir(parents=True, exist_ok=True)
    (o.voices / "owner" / "consent.json").write_text('{"consent": true}', encoding="utf-8")
    (o.projects / "p.zvproj").write_bytes(b"user project")
    yield o
    E.uninstall(o.app)
    assert (o.projects / "p.zvproj").read_bytes() == b"user project" and (o.voices / "owner" / "consent.json").is_file()


def _lock():
    return [l.strip() for l in (ROOT / "deps" / "app.runtime.lock.txt").read_text("utf-8-sig").splitlines()
            if l.strip() and not l.startswith("#")]


# ------------------------------------------------------------------ catalogue, feeds, channels (no installation)
def test_combos_are_pinned_and_public_presets_are_generic(monkeypatch, tmp_path):
    cs = json.loads((ROOT / "deps" / "combos.json").read_text("utf-8"))["combos"]
    assert {c["component"] for c in cs} >= {"core", "tts", "whisper"}
    for c in cs:
        assert (ROOT / "deps" / c["lock"]).is_file() and c["channel"] in ("stable", "experimental") and c["validated"]
        assert all("==" in p for p in (ROOT / "deps" / c["lock"]).read_text("utf-8-sig").splitlines() if p and not p.startswith("#"))
    lean = next(c for c in cs if c["lock"] == "qwen3tts.no-gradio.txt")
    assert lean["channel"] == "experimental" and lean["warnings"]       # Gradio-free stays optional
    from zerovoice import presets as P
    if P.PRESETS_FILE.is_file():                                                              # personal copy unchanged
        assert set(P.load_style_presets()) == {"signature_podcast_pro", "signature_viral_hook"}
    monkeypatch.setattr(P, "PRESETS_FILE", tmp_path / "none.json")                            # a public installation
    fac = P.load_style_presets()
    assert set(fac) == {"podcast_pro", "viral_hook"} and not any("voice" in v for v in fac.values())
    assert "owner" not in P.FACTORY_FILE.read_text("utf-8").lower()
    if BUNDLE.is_dir():
        man = json.loads((BUNDLE / "app" / "payload_manifest.json").read_text("utf-8"))
        assert "src/zerovoice/style_presets.json" not in man and "src/zerovoice/factory_presets.json" in man
        assert "deps/combos.json" in man and "deps/qwen3tts.no-gradio.txt" in man


def _fake_install(tmp_path, comps):
    app = tmp_path / "app"
    (app / "deps").mkdir(parents=True)
    shutil.copy(ROOT / "deps" / "combos.json", app / "deps")
    st = {"version": E.VERSION, "components": comps, "options": {"app": str(app)}, "models": {}}
    (app / C.STATE_NAME).write_text(json.dumps(st), encoding="utf-8")
    return app


def test_channels_feeds_and_upstream_are_separate(tmp_path, monkeypatch):
    app = _fake_install(tmp_path, ["core", "gpu", "tts", "whisper"])
    assert U.check_updates(app, "stable") == []                       # nothing newer than the validated sets
    exp = U.check_updates(app, "experimental")
    assert [u["to"] for u in exp] == ["tts-2026.12-lean"] and exp[0]["warnings"]
    feed_dir = tmp_path / "feed"
    feed_dir.mkdir()
    feed = {"schema": "zerovoice.release-feed/1",
            "combos": [{"id": "core-2027.01", "component": "core", "channel": "stable", "lock": "app.runtime.lock.txt",
                        "validated": "test", "changelog": "c"},
                       {"id": "whisper-next", "component": "whisper", "channel": "experimental", "lock": "whisper.lock.txt",
                        "validated": "", "warnings": ["untested"]}],
            "app": {"version": "0.7.0", "channel": "stable", "url": "zv.zip", "size": 1, "sha256": "0" * 64, "changelog": "x"}}
    (feed_dir / "feed.json").write_text(json.dumps(feed), encoding="utf-8")
    f = U.load_feed(str(feed_dir))
    assert f["_base"] == str(feed_dir)
    st = U.check_updates(app, "stable", f)
    assert {(u["kind"], u["to"]) for u in st} == {("dependency", "core-2027.01"), ("app", "0.7.0")}
    assert {u["to"] for u in U.check_updates(app, "experimental", f)} >= {"whisper-next", "tts-2026.12-lean"}
    assert U.load_feed("https://example.invalid/feed.json", offline=True) == {}
    (feed_dir / "bad.json").write_text('{"schema": "other"}', encoding="utf-8")
    with pytest.raises(U.UpdateError):
        U.load_feed(str(feed_dir / "bad.json"))
    assert U.upstream([{"id": "tts", "version": {"torch": "1"}, "models": {}}], offline=True) == {"offline": True}
    urls = []
    monkeypatch.setattr(U, "_get_json", lambda u, timeout=20: urls.append(u) or {"info": {"version": "9"}, "sha": "a" * 40})
    up = U.upstream([{"id": "tts", "version": {"torch": "2.11.0", "zero-voice": "x"},
                      "models": {"Qwen3-TTS-12Hz-1.7B-Base": "abc"}}])
    assert up == {"tts": {"torch": "9", "Qwen3-TTS-12Hz-1.7B-Base": "a" * 12}}
    # requests carry only public package / model names - no user, path or machine data
    assert urls == ["https://pypi.org/pypi/torch/json", "https://huggingface.co/api/models/Qwen/Qwen3-TTS-12Hz-1.7B-Base"]
    assert U.UA["User-Agent"].startswith("ZeroVoiceSetup")


# ------------------------------------------------------------------ dependency updates (staged environment)
@need_bundle
def test_dependency_update_staging_rollback_cancel(inst, monkeypatch):
    app, env = inst.app, inst.envs / "app"
    mark = env / "ZV_MARK"
    mark.write_text("active env", encoding="utf-8")
    combo = {"id": "core-test", "component": "core", "channel": "stable", "pins": _lock()}

    def untouched():
        assert mark.is_file() and not (inst.envs / "app.staged").exists() and not (inst.envs / "app.rollback").exists()
        assert "combos" not in C.install_state(app)
    bad = {**combo, "id": "core-bad", "pins": _lock() + ["zv-does-not-exist==9.9.9"]}
    with pytest.raises(U.UpdateError, match="previous version is active"):          # staging fails offline
        U.apply_dependency(app, bad, log=lambda m: None)
    untouched()
    ev = threading.Event()
    with pytest.raises(D.Cancelled):
        U.apply_dependency(app, combo, cancel=ev, log=lambda m: ev.set() if m.startswith("uv pip") else None)
    untouched()
    monkeypatch.setenv("ZV_SETUP_FAIL_AT", "activate")                              # activated, then validation fails
    logs = []
    with pytest.raises(U.UpdateError):
        U.apply_dependency(app, combo, log=logs.append)
    untouched()
    assert any("rolled back" in l for l in logs)
    monkeypatch.delenv("ZV_SETUP_FAIL_AT")
    monkeypatch.setattr(H, "detect", lambda: {**REF_HW, "nvidia": [], "other_gpus": ["AMD Radeon"]})
    with pytest.raises(U.UpdateError, match="NVIDIA|not supported"):                # hardware re-checked first
        U.apply_dependency(app, {**combo, "id": "tts-x", "component": "tts"}, log=lambda m: None)
    monkeypatch.undo()
    res = U.apply_dependency(app, combo, log=lambda m: None)
    assert res["ok"] and not mark.exists()                                           # the new environment is active
    st = C.install_state(app)
    assert st["combos"]["core"] == "core-test" and st["pins"]["core"] == _lock()
    (env / "ZV_MARK2").write_text("x", encoding="utf-8")
    assert E.verify_install(app)["problems"] == []
    E.repair(app, E.Payload.at(BUNDLE), log=lambda m: None)                         # keeps the activated combination
    assert (env / "ZV_MARK2").is_file() and C.install_state(app)["combos"]["core"] == "core-test"


# ------------------------------------------------------------------ model updates
class _Files(http.server.BaseHTTPRequestHandler):
    files: dict = {}

    def log_message(self, *a):
        pass

    def do_GET(self):
        body = self.files.get(self.path.lstrip("/"))
        if body is None:
            self.send_response(404); self.end_headers(); return
        self.send_response(200); self.send_header("Content-Length", str(len(body))); self.end_headers()
        self.wfile.write(body)


@pytest.fixture
def files_server():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Files)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}", _Files.files
    srv.shutdown()


def _entry(base, files, rev, served, serve=None):
    for rel, b in (serve or files).items():
        served[f"{rev}/{rel}"] = b
    return {"repo": "test/model", "revision": rev, "license": "test", "url": base + "/{rev}/{file}",
            "files": {rel: {"size": len(b), "sha256": hashlib.sha256(b).hexdigest()} for rel, b in files.items()}}


@need_bundle
def test_model_update_never_writes_shared_files(inst, files_server, monkeypatch, tmp_path):
    base, served = files_server
    app, mdir = inst.app, inst.models / "TestModel"
    A, B1, B2 = os.urandom(300_000), os.urandom(200_000), os.urandom(250_000)
    v1 = _entry(base, {"a.bin": A, "sub/b.bin": B1}, "1" * 40, served)
    assert U.apply_model(app, "TestModel", v1, log=lambda m: None)["ok"]
    shared_a, shared_b = tmp_path / "shared_a.bin", tmp_path / "shared_b.bin"      # e.g. the owner's model folder
    os.link(mdir / "a.bin", shared_a); os.link(mdir / "sub" / "b.bin", shared_b)
    v2 = _entry(base, {"a.bin": A, "sub/b.bin": B2}, "2" * 40, served)

    def still_v1():
        assert (mdir / "sub" / "b.bin").read_bytes() == B1 and json.loads((mdir / "ZV_SOURCE.json").read_text("utf-8"))["revision"] == "1" * 40
        assert not (inst.models / "TestModel.staged").exists() and not (inst.models / "TestModel.rollback").exists()
    monkeypatch.setattr(H, "free_gb", lambda p: 0.0)
    with pytest.raises(U.UpdateError, match="Not enough space"):
        U.apply_model(app, "TestModel", v2)
    still_v1()
    monkeypatch.undo()
    corrupt = _entry(base, {"a.bin": A, "sub/b.bin": B2}, "3" * 40, served, serve={"a.bin": A, "sub/b.bin": B1 + b"x"})
    with pytest.raises(U.UpdateError):
        U.apply_model(app, "TestModel", corrupt, log=lambda m: None)
    still_v1()
    ev = threading.Event(); ev.set()
    with pytest.raises(D.Cancelled):
        U.apply_model(app, "TestModel", v2, cancel=ev)
    still_v1()
    monkeypatch.setenv("ZV_SETUP_FAIL_AT", "activate")
    with pytest.raises(U.UpdateError):
        U.apply_model(app, "TestModel", v2, log=lambda m: None)
    still_v1()
    monkeypatch.delenv("ZV_SETUP_FAIL_AT")
    assert U.apply_model(app, "TestModel", v2, log=lambda m: None)["revision"] == "2" * 40
    assert (mdir / "sub" / "b.bin").read_bytes() == B2
    assert shared_b.read_bytes() == B1 and shared_a.read_bytes() == A                 # shared files never written
    assert os.stat(mdir / "a.bin").st_ino == os.stat(shared_a).st_ino               # unchanged file reused, not copied
    assert C.model_manifest(app)["TestModel"]["revision"] == "2" * 40               # state override used by Repair
    shutil.rmtree(mdir)


# ------------------------------------------------------------------ application update
@need_bundle
def test_app_update_staged_validated_rolled_back(inst, monkeypatch, tmp_path):
    app = inst.app
    man = json.loads((app / "payload_manifest.json").read_text("utf-8"))
    before = {r: hashlib.sha256((app / r).read_bytes()).hexdigest() for r in man}
    new = dict(man); new["RELEASE.txt"] = hashlib.sha256(b"0.6.1\n").hexdigest()
    z = tmp_path / "zv-0.6.1.zip"
    with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zz:
        for r in man:
            zz.write(app / r, r)
        zz.writestr("RELEASE.txt", b"0.6.1\n")
        zz.writestr("payload_manifest.json", json.dumps(new))
    entry = {"version": "0.6.1", "url": z.name, "size": z.stat().st_size, "sha256": hashlib.sha256(z.read_bytes()).hexdigest()}

    def unchanged():
        assert not (app / "RELEASE.txt").exists() and not (app / ".update-staged").exists()
        assert {r: hashlib.sha256((app / r).read_bytes()).hexdigest() for r in man} == before
        assert E.verify_install(app)["problems"] == []
    with pytest.raises(U.UpdateError, match="checksum"):
        U.apply_app(app, {**entry, "sha256": "0" * 64}, base=str(tmp_path), smoke=False)
    unchanged()
    monkeypatch.setenv("ZV_SETUP_FAIL_AT", "activate")
    with pytest.raises(U.UpdateError, match="previous version is active"):
        U.apply_app(app, entry, base=str(tmp_path), smoke=False, log=lambda m: None)
    unchanged()
    monkeypatch.delenv("ZV_SETUP_FAIL_AT")
    res = U.apply_app(app, entry, base=str(tmp_path), smoke=True, log=lambda m: None)   # started before activation counts
    assert res["ok"] and (app / "RELEASE.txt").read_bytes() == b"0.6.1\n"
    assert C.install_state(app)["version"] == "0.6.1" and E.verify_install(app)["problems"] == []


# ------------------------------------------------------------------ FFmpeg
@need_bundle
def test_ffmpeg_existing_and_pinned(inst, tmp_path):
    with pytest.raises(U.UpdateError):
        U.use_ffmpeg(inst.app, tmp_path)                                        # no ffmpeg.exe there
    ex = next(iter(H.ffmpeg_candidates()), None)
    if ex:
        assert U.use_ffmpeg(inst.app, ex)["ok"]
        assert json.loads((inst.app / "zerovoice.layout.json").read_text("utf-8"))["ffmpeg"] == str(ex)
    if (PINNED_ZIP_DIR / Path(F.PIN["url"]).name).is_file():                     # verified earlier download: offline reuse
        b = F.install(IT / "ffmpeg", PINNED_ZIP_DIR)
        assert F.check(b)["ok"] and b.parent.name.startswith("ffmpeg-n9.1")
        assert F.install(IT / "ffmpeg", PINNED_ZIP_DIR) == b                    # already verified: reused as is


# ------------------------------------------------------------------ dialog
@need_bundle
def test_components_dialog(inst, qtbot, tmp_path, monkeypatch):
    from PySide6.QtWidgets import QMessageBox
    from zerovoice.app.components_dialog import ComponentsDialog
    monkeypatch.setattr(QMessageBox, "question", lambda *a, **k: QMessageBox.Yes)
    calls = []
    d = ComponentsDialog(app=inst.app, config=tmp_path / "cfg", hw=REF_HW,
                         before_change=lambda: calls.append("stop"), after_change=lambda: calls.append("start"))
    qtbot.addWidget(d)
    ids = [r["id"] for r in d.st["rows"]]
    assert d.managed and ids == C.ORDER + ["ffmpeg"] and d.table.rowCount() == 7
    d.table.selectRow(0)
    assert not d.b["install"].isEnabled() and not d.b["remove"].isEnabled() and d.b["verify"].isEnabled()
    d.table.selectRow(ids.index("whisper"))
    assert d.b["install"].isEnabled() and "Whisper" in d.details.toPlainText()
    assert d.table.item(ids.index("tts"), 5).text() == "tested"
    d.do_verify()
    qtbot.waitUntil(lambda: d.task is None, timeout=300_000)
    assert "No problems found" in d.status.text()
    d.offline.setChecked(True)
    d.check_updates()
    qtbot.waitUntil(lambda: d.task is None, timeout=60_000)
    assert "validated update(s) available" in d.status.text() and d.upstream == {"offline": True}
    assert json.loads((tmp_path / "cfg" / "updates.json").read_text("utf-8"))["offline"] is True
    ex = next(iter(H.ffmpeg_candidates()), None)
    if ex:
        monkeypatch.setattr("zerovoice.app.components_dialog.QFileDialog.getExistingDirectory", lambda *a, **k: str(ex))
        d.table.selectRow(ids.index("ffmpeg"))
        d.do_ff_use()
        qtbot.waitUntil(lambda: d.task is None, timeout=60_000)
        assert calls == ["stop", "start"] and "done" in d.status.text()
    dev = ComponentsDialog(app=ROOT, config=tmp_path / "cfg2", hw=REF_HW)   # the working checkout: read-only
    qtbot.addWidget(dev)
    assert not dev.managed and "not installed by Zero Voice Setup" in dev.banner.text()
    for i in range(7):
        dev.table.selectRow(i)
        assert not any(b.isEnabled() for b in dev.b.values())


# ------------------------------------------------------------------ relocation (last: changes the layout)
@need_bundle
def test_relocate_envs_checked_and_reversible(inst, monkeypatch):
    app, new = inst.app, IT / "Moved Envs ü"
    real_run = U.subprocess.run
    monkeypatch.setattr(U.subprocess, "run", lambda *a, **k: type("R", (), {"returncode": 1})())
    with pytest.raises(U.UpdateError, match="Nothing was moved"):
        U.relocate(app, "envs", new, log=lambda m: None)
    assert (inst.envs / "app" / "Scripts" / "python.exe").is_file() and not (new / "app").exists()
    monkeypatch.setattr(U.subprocess, "run", real_run)
    res = U.relocate(app, "envs", new, log=lambda m: None)
    assert res["moved"] == ["app"] and res["restart"]
    lay = json.loads((app / "zerovoice.layout.json").read_text("utf-8"))
    assert lay["envs"] == str(new) and C.install_state(app)["options"]["envs"] == str(new)
    assert real_run([str(new / "app" / "Scripts" / "python.exe"), "-I", "-c", E.PROBES["app"]]).returncode == 0
    inst.envs = new                                                                  # fixture teardown uninstalls from here


# ------------------------------------------------------------------ archive safety (Phase 7F)
def test_archives_with_unsafe_paths_are_refused(tmp_path, monkeypatch):
    evil = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil, "w") as z:
        z.writestr("ffmpeg-x/bin/ffmpeg.exe", b"x")
        z.writestr("../../escaped.txt", b"owned")
    data = evil.read_bytes()
    monkeypatch.setattr(F, "PIN", {**F.PIN, "url": "https://example.invalid/evil.zip", "size": len(data),
                                   "sha256": hashlib.sha256(data).hexdigest()})
    dl = tmp_path / "dl"; dl.mkdir()
    shutil.copy(evil, dl / "evil.zip")                     # already "downloaded" and checksum-verified
    with pytest.raises(D.IntegrityError, match="unsafe path"):
        F.install(tmp_path / "ff", dl)
    assert not (tmp_path / "escaped.txt").exists() and not (tmp_path / "ff").exists()
    app = _fake_install(tmp_path / "inst", ["core"])
    (app / "payload_manifest.json").write_text("{}", encoding="utf-8")
    st = json.loads((app / C.STATE_NAME).read_text("utf-8")); st["options"]["cache"] = str(tmp_path / "c")
    (app / C.STATE_NAME).write_text(json.dumps(st), encoding="utf-8")
    entry = {"version": "9.9.9", "url": "evil.zip", "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    with pytest.raises(U.UpdateError, match="Unsafe path"):
        U.apply_app(app, entry, base=str(dl), smoke=False)
    assert not (tmp_path / "inst" / "escaped.txt").exists() and not (app / ".update-staged").exists()