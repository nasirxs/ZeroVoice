"""Phase 6H-A: Zero Voice Setup — component service, compatibility rules, verified downloads, transactional
install / rollback / cancel / offline / uninstall. Engine tests install the core into build\\it\\pytest\\ from the
Setup bundle (build it first: scripts\\dev\\build_setup.py bundle), offline from cache\\uv; no models, no GPU."""
import hashlib
import http.server
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice import components as C  # noqa: E402
from zerovoice.install import downloader as D, engine as E, hardware as H  # noqa: E402

BUNDLE = ROOT / "build" / "dist" / "ZeroVoice-Setup" / "payload"
IT = ROOT / "build" / "it" / "pytest"
UVCACHE = ROOT / "cache" / "uv"


# ---------------------------------------------------------------- component service
def test_resolve_and_dependents():
    assert C.resolve(["openvoice"]) == ["core", "gpu", "tts", "openvoice"]
    assert C.resolve(["whisper"]) == ["core", "whisper"]           # CPU transcription needs no GPU component
    assert set(C.dependents("tts")) == {"voicedesign", "openvoice"}
    assert C.missing_for("generate_units", {"tts": False}) == ["tts"]
    assert C.missing_for("master", {}) == []                       # pure audio work: core only
    assert "Modify" in C.missing_message(["whisper"])
    mm = C.model_manifest()
    assert set(mm) == {"faster-whisper-large-v3", "OpenVoiceV2", "Qwen3-TTS-12Hz-1.7B-Base",
                       "Qwen3-TTS-12Hz-1.7B-VoiceDesign", "WavMark"}
    assert all(len(f["sha256"]) == 64 and f["size"] > 0 for m in mm.values() for f in m["files"].values())
    assert all(len(m["revision"]) == 40 for m in mm.values())    # pinned commits, never "main"


def _hw(nvidia=(), build=26300, arch="AMD64", ram=32.0, other=()):
    return {"windows": "w", "build": build, "arch": arch, "cpu": "c", "cores": 8, "ram_gb": ram,
            "nvidia": list(nvidia), "other_gpus": list(other), "ffmpeg": []}


def test_assessment_never_overclaims():
    ref = H.assess(_hw([{"name": "NVIDIA GeForce RTX 3080", "vram_gb": 10.0, "driver": "621.01"}]))
    assert {c: ref[c]["status"] for c in ("core", "gpu", "tts", "whisper")} == dict.fromkeys(
        ("core", "gpu", "tts", "whisper"), "tested")
    other = H.assess(_hw([{"name": "NVIDIA GeForce RTX 4070", "vram_gb": 12.0, "driver": "600.10"}]))
    assert other["tts"]["status"] == "experimental" and "not been tested" in other["tts"]["reason"]
    old = H.assess(_hw([{"name": "NVIDIA GeForce RTX 3080", "vram_gb": 10.0, "driver": "560.00"}]))
    assert old["tts"]["status"] == "unsupported" and "nvidia.com" in old["tts"]["reason"]   # driver instructions
    small = H.assess(_hw([{"name": "NVIDIA GeForce RTX 3060", "vram_gb": 6.0, "driver": "621.01"}]))
    assert small["tts"]["status"] == "unsupported"
    amd = H.assess(_hw(other=["AMD Radeon RX 7900"]))
    assert amd["gpu"]["status"] == amd["tts"]["status"] == "unsupported" and "not supported" in amd["gpu"]["reason"]
    assert amd["whisper"] == {"status": "tested", "mode": "cpu", "reason": amd["whisper"]["reason"]}
    assert H.recommend(amd, "recommended") == ["core", "whisper"]
    assert H.recommend(ref, "minimal") == ["core"]
    assert H.recommend(ref, "full") == ["core", "gpu", "tts", "whisper", "voicedesign", "openvoice"]
    assert H.assess(_hw(build=19045))["core"]["status"] == "experimental"     # Windows 10 untested


def test_path_checks():
    assert E.check_path(Path(r"D:\Zero Voice\Ünïcödé 音声"), "x") == []
    assert E.check_path(Path("relative"), "x")
    assert E.check_path(Path(r"D:\bad|name"), "x")
    assert E.check_path(Path(r"D:\trailing \x"), "x")
    assert E.check_path(Path("D:\\" + "a" * 130), "Envs", 120)


# ---------------------------------------------------------------- downloader
class _Range(http.server.SimpleHTTPRequestHandler):
    data = b""
    fail_once = {"n": 0}
    cut = {"at": None}

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.fail_once["n"] > 0:
            self.fail_once["n"] -= 1
            self.send_error(503); return
        start = 0
        rng = self.headers.get("Range")
        if rng:
            start = int(rng.split("=")[1].split("-")[0])
        body = self.data[start:]
        self.send_response(206 if rng else 200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.cut["at"] is not None and not rng:          # drop the connection mid-file once
            self.wfile.write(body[: self.cut["at"]]); self.cut["at"] = None
            self.wfile.flush(); self.connection.close(); return
        self.wfile.write(body)


@pytest.fixture
def server():
    _Range.data = os.urandom(3 * D.CHUNK + 123)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Range)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}/f.bin", _Range
    srv.shutdown()


def test_download_resume_retry_integrity(server, tmp_path):
    url, h = server
    size, digest = len(h.data), hashlib.sha256(h.data).hexdigest()
    h.cut["at"] = D.CHUNK + 7                              # connection dropped: resumed with a Range request
    h.fail_once["n"] = 1                                   # one 503: retried
    t = D.download(url, tmp_path / "f.bin", size, digest, retries=4)
    assert t.read_bytes() == h.data and not (tmp_path / "f.bin.part").exists()
    with pytest.raises(D.IntegrityError):                  # wrong checksum: never accepted, partial removed
        D.download(url, tmp_path / "g.bin", size, "0" * 64, retries=1)
    assert not (tmp_path / "g.bin").exists() and not (tmp_path / "g.bin.part").exists()
    with pytest.raises(ValueError):
        D.download("http://example.com/x", tmp_path / "x", None, None)   # insecure source refused


def test_download_cancel_keeps_partial_for_resume(server, tmp_path):
    url, h = server
    size, digest = len(h.data), hashlib.sha256(h.data).hexdigest()
    ev = threading.Event()
    with pytest.raises(D.Cancelled):
        D.download(url, tmp_path / "f.bin", size, digest, cancel=ev,
                   progress=lambda have, total: ev.set() if have >= D.CHUNK else None)
    part = tmp_path / "f.bin.part"
    assert part.exists() and 0 < part.stat().st_size < size and not (tmp_path / "f.bin").exists()
    assert D.download(url, tmp_path / "f.bin", size, digest).read_bytes() == h.data


# ---------------------------------------------------------------- engine (core only, offline)
need_bundle = pytest.mark.skipif(not (BUNDLE / "app" / "payload_manifest.json").is_file(), reason="build the bundle first")


def _opts(name, **kw):
    root = IT / name
    if root.exists():
        shutil.rmtree(root)
    base = dict(app=root / "App", cache=root / "Cache", projects=root / "Data" / "Projects",
                recordings=root / "Data" / "Recordings", voices=root / "Data" / "Voices", exports=root / "Data" / "Exports",
                config=root / "Data" / "Settings", components=["core"], offline=True, package_cache=UVCACHE,
                shortcut_root=root / "shortcuts", associate=False, uninstall_key=f"ZeroVoiceSetupTest_{name}",
                smoke_test=False)
    base.update(kw)
    return root, E.Options(**base)


def _left(root: Path) -> list[str]:
    return sorted(str(p.relative_to(root)) for p in root.rglob("*")) if root.exists() else []


@need_bundle
def test_failure_rolls_back_everything(monkeypatch):
    root, o = _opts("rollback", associate=True, ext=".zvtestrb", progid="ZeroVoice.SetupTestRB")
    root.mkdir(parents=True)
    (root / "Data").mkdir()
    (root / "Data" / "keep.txt").write_text("user file", encoding="utf-8")   # pre-existing: must survive
    monkeypatch.setenv("ZV_SETUP_FAIL_AT", "state")                           # after env, folders, integration
    with pytest.raises(E.SetupError, match="Simulated failure"):
        E.Installer(o, E.Payload.at(BUNDLE)).install()
    assert _left(root) == ["Data", "Data\\keep.txt"]
    assert E._reg_get(r"Software\Classes\.zvtestrb") is None
    assert E._reg_get(rf"Software\Microsoft\Windows\CurrentVersion\Uninstall\{o.uninstall_key}", "DisplayName") is None


@need_bundle
def test_cancel_during_package_install_rolls_back():
    root, o = _opts("cancel")
    ev = threading.Event()
    inst = E.Installer(o, E.Payload.at(BUNDLE), cancel=ev,
                       progress=lambda step, f, d: ev.set() if step.startswith("env:") else None)
    with pytest.raises(D.Cancelled):
        inst.install()
    assert _left(root) == [] and inst.report["cancelled"]


@need_bundle
def test_offline_missing_package_is_reported_and_rolled_back(tmp_path):
    root, o = _opts("offline_missing", package_cache=tmp_path / "empty_cache")
    with pytest.raises(E.SetupError, match="missing from the offline package folder"):
        E.Installer(o, E.Payload.at(BUNDLE)).install()
    assert _left(root) == []


@need_bundle
def test_existing_working_installation_is_never_used():
    _, o = _opts("protect", app=ROOT)                           # the development checkout itself
    errs, _ = E.Installer(o, E.Payload.at(BUNDLE)).preflight()
    assert any("not a Zero Voice installation" in e for e in errs)
    _, o = _opts("protect_envs", envs=ROOT / "envs")           # the working environments
    errs, _ = E.Installer(o, E.Payload.at(BUNDLE)).preflight()
    assert any("never modified" in e for e in errs)


@need_bundle
def test_install_repair_uninstall_keeps_user_data():
    root, o = _opts("cycle")
    rep = E.Installer(o, E.Payload.at(BUNDLE)).install()
    assert rep["ok"] and rep["validation"] == {"env:app": True}
    st = C.install_state(o.app)
    assert st["components"] == ["core"] and json.loads((o.app / "zerovoice.layout.json").read_text("utf-8"))["voices"] == str(o.voices)
    (o.app / "src" / "zerovoice" / "paths.py").write_text("damaged", encoding="utf-8")
    (o.projects / "my project.zvproj").write_bytes(b"user data")
    (o.voices / "consent.json").write_text("{}", encoding="utf-8")
    rep = E.repair(o.app, E.Payload.at(BUNDLE))
    assert ("app", "src/zerovoice/paths.py") in rep["problems"]
    assert E.verify_install(o.app)["problems"] == []
    out = E.uninstall(o.app)
    assert out["ok"] and not o.app.exists() and not (o.envs / "app").exists()
    assert (o.projects / "my project.zvproj").read_bytes() == b"user data" and (o.voices / "consent.json").exists()
    assert not list((root / "shortcuts").rglob("*.lnk"))
    assert E._reg_get(rf"Software\Microsoft\Windows\CurrentVersion\Uninstall\{o.uninstall_key}", "DisplayName") is None


def test_setup_bundle_has_no_private_or_dev_files():
    if not BUNDLE.is_dir():
        pytest.skip("build the bundle first")
    names = [p.relative_to(BUNDLE / "app").as_posix() for p in (BUNDLE / "app").rglob("*") if p.is_file()]
    bad = [n for n in names if n.startswith(("tests/", "benchmarks/", "scripts/dev/", "voice_samples/", "models/",
                                             "envs/", "cache/", "config/", "projects/", "output/"))
           or n.endswith((".wav", ".pt", ".npy", ".zvproj", ".zvprofile", ".ini")) or n in ("CLAUDE.md", "PROGRESS.md")]
    assert not bad, bad[:5]
    assert "THIRD_PARTY_NOTICES.txt" in names and "deps/qwen3tts.lock.txt" in names
    assert (BUNDLE.parent / "Setup.exe").stat().st_size > 2000
    assert not list(BUNDLE.rglob("nvidia*")) and not list(BUNDLE.rglob("ffmpeg*.exe"))   # never redistributed


def test_version_strings_agree():
    """Phase 8: package, About dialog and Setup engine report the same release version."""
    import zerovoice
    from zerovoice.app import mainwindow
    from zerovoice.install import engine
    assert zerovoice.__version__ == mainwindow.VERSION == engine.VERSION == "0.1.0"