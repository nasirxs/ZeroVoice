"""Phase 6C-A: Final Voice Studio (CPU; real FFmpeg / Rubber Band processing, no model, no GPU)."""
import hashlib
import shutil
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest
import soundfile as sf

from zerovoice import postfx
from zerovoice.inspector.takes import TakeStore
from zerovoice.worker import jobs

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "cache" / "tmp" / "final_studio"
SR = 24000
pytestmark = pytest.mark.skipif(not shutil.which("ffmpeg"), reason="FFmpeg (scripts\\zv-env.ps1) needed")


def voice_like(seconds=2.0, f0=140.0, amp=0.3, seed=0):
    """Harmonic 'voiced' signal with sibilant noise bursts (stands in for speech)."""
    t = np.arange(int(SR * seconds)) / SR
    x = sum(np.sin(2 * np.pi * f0 * h * t) / h for h in range(1, 25))
    noise = np.random.default_rng(seed).standard_normal(len(t))
    burst = ((t % 0.5) < 0.08).astype(float)
    x = x / np.max(np.abs(x)) * 0.8 + 0.4 * noise * burst
    return (amp * x / np.max(np.abs(x))).astype(np.float32)


def band_db(x, lo, hi):
    f = np.fft.rfftfreq(len(x), 1 / SR)
    m = np.abs(np.fft.rfft(x)) ** 2
    return 10 * np.log10(m[(f >= lo) & (f < hi)].sum() + 1e-20)


def f0_of(x):
    f = np.fft.rfftfreq(len(x), 1 / SR)
    m = np.abs(np.fft.rfft(x * np.hanning(len(x))))
    sel = (f > 60) & (f < 400)
    return f[sel][np.argmax(m[sel])]


def rms_db(x):
    return 20 * np.log10(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


@pytest.fixture
def project():
    folder = WORK / "p.zvproj"
    shutil.rmtree(WORK, ignore_errors=True)
    texts = ["First sentence here.", "Second sentence here."]
    s = TakeStore.create(folder, "signature_podcast_pro", {"generation": {"seed": 1234, "sentence_pause_s": 0.32}},
                         texts, "sentence", " ".join(texts))
    (folder / "takes").mkdir(parents=True)
    for u in range(2):
        sf.write(folder / f"takes/u{u:02d}_a0.wav", voice_like(1.5, seed=u), SR, subtype="FLOAT")
        s.add_take(u, f"takes/u{u:02d}_a0.wav", 1234 + u, 0)
    s.save()
    yield folder
    shutil.rmtree(WORK, ignore_errors=True)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------- actual audio processing ----------
def test_each_control_really_changes_the_audio():
    x = voice_like()
    P = lambda **a: postfx.process(x, SR, {**a, "peak_protect": False})        # noqa: E731
    y = P(speed=1.25)
    assert abs(len(y) / len(x) - 1 / 1.25) < 0.02 and abs(f0_of(y) - f0_of(x)) < 3       # tempo, pitch kept
    y = P(pitch_st=3.0)
    assert abs(len(y) - len(x)) <= SR * 0.01 and abs(f0_of(y) / f0_of(x) - 2 ** 0.25) < 0.03  # pitch, duration kept
    assert abs(rms_db(P(gain_db=-6.0)) - rms_db(x) + 6.0) < 0.05
    lo = voice_like(f0=90.0)
    assert band_db(postfx.process(lo, SR, {"bass_db": 6.0, "peak_protect": False}), 60, 120) - band_db(lo, 60, 120) > 4
    assert band_db(P(mid_db=-6.0), 800, 1250) - band_db(x, 800, 1250) < -3
    assert band_db(P(presence_db=6.0), 3000, 4000) - band_db(x, 3000, 4000) > 4
    assert band_db(P(treble_db=6.0), 9000, 11500) - band_db(x, 9000, 11500) > 4
    y = P(deess=1.0)
    hf, lf = band_db(y, 5000, 11000) - band_db(x, 5000, 11000), band_db(y, 100, 1000) - band_db(x, 100, 1000)
    assert hf < -3 and hf < lf - 2, (hf, lf)                                     # sibilance cut far more than body


def test_neutral_bypass_keeps_the_original(project):
    assert postfx.is_identity(postfx.effective_audio({}))
    assert postfx.is_identity(postfx.effective_audio({"peak_protect": False}))     # protection alone: no processing
    info = jobs.project_info(project)
    assert all(t["play"] == t["wav"] for u in info["units"] for t in u["takes"])
    assert not (project / "takes" / "fx").exists()


# ---------- clipping protection / volume preservation ----------
def test_true_peak_protection_and_manual_volume_kept():
    from zerovoice.mastering import measure
    x = voice_like(amp=0.7)
    y = postfx.process(x, SR, {"gain_db": 12.0, "bass_db": 6.0})                 # protection on by default
    assert postfx.true_peak_db(y, SR) <= postfx.PEAK_TARGET_DBTP + 1e-6
    p = WORK / "tp.wav"; WORK.mkdir(parents=True, exist_ok=True)
    sf.write(p, y, SR, subtype="FLOAT")
    assert measure(p).true_peak <= postfx.PEAK_TARGET_DBTP + 0.1                 # FFmpeg EBU R128 agrees
    assert len(y) == len(x)                                                       # limiter never changes timing
    off = postfx.process(x, SR, {"gain_db": 12.0, "bass_db": 6.0, "peak_protect": False})
    assert postfx.true_peak_db(off, SR) > 0                                       # would clip without protection
    q = voice_like(amp=0.05)                                                      # quiet: volume change kept exactly
    assert abs(rms_db(postfx.process(q, SR, {"gain_db": 6.0})) - rms_db(q) - 6.0) < 0.05


def test_mastering_keeps_the_manual_volume(monkeypatch):
    import zerovoice.mastering as m
    got = {}
    monkeypatch.setattr(m, "master", lambda *a, **k: got.update(k) or {})
    jobs.job_master(None, jobs.NULL, "a.wav", "b.wav", "podcast_pro", "mono", volume_db=3.0)
    assert got["lufs"] == m.load_presets()["podcast_pro"]["lufs"]["mono"] + 3.0
    jobs.job_master(None, jobs.NULL, "a.wav", "b.wav", "podcast_pro", "mono")
    assert got["lufs"] is None                                                    # no manual volume: preset target


# ---------- preview / apply / export consistency, non-destructive, undo, persistence ----------
def test_preview_equals_applied_audio_and_never_degrades(project):
    orig = {p.name: sha(p) for p in (project / "takes").glob("*.wav")}
    a = {"gain_db": 3.0, "treble_db": 2.0, "speed": 1.1}
    pv = jobs.job_studio_preview(None, jobs.NULL, project=str(project), unit=1, post=None, unit_post=a)
    pv_sha = sha(pv["play"])
    info = jobs.job_set_delivery(None, jobs.NULL, project=str(project), units={"1": {"post": a}})
    t1 = info["units"][1]["takes"][0]
    assert Path(t1["play"]) == Path(pv["play"]) and sha(t1["play"]) == pv_sha    # preview == what plays / exports
    assert info["units"][0]["takes"][0]["play"] == info["units"][0]["takes"][0]["wav"]    # other sentence untouched
    for b in ({"gain_db": -4.0}, {"pitch_st": 1.0}, a):                          # change, change, back
        info = jobs.job_set_delivery(None, jobs.NULL, project=str(project), units={"1": {"post": b}})
    fresh = postfx.process(sf.read(project / "takes/u01_a0.wav", dtype="float32")[0], SR, postfx.effective_audio({}, a))
    assert np.array_equal(sf.read(project / info["units"][1]["takes"][0]["play"], dtype="float32")[0], fresh)
    assert {p.name: sha(p) for p in (project / "takes").glob("*.wav")} == orig       # originals never written


def test_narration_settings_persist_and_undo(project):
    from zerovoice.app.generation import delivery_state
    before = delivery_state(jobs.project_info(project))
    s = {"gain_db": 2.0, "presence_db": 3.0, "deess": 0.4, "peak_protect": True}
    jobs.job_set_delivery(None, jobs.NULL, project=str(project), post=s)
    st = TakeStore.open(project)                                                  # save / load
    assert st.data["post"] == {"gain_db": 2.0, "presence_db": 3.0, "deess": 0.4}  # defaults not stored
    info = jobs.project_info(project)
    assert all(t["play"] != t["wav"] for u in info["units"] for t in u["takes"])
    jobs.job_set_delivery(None, jobs.NULL, project=str(project), post=before["post"],   # what Undo sends
                          units={k: {"post": v.get("post")} for k, v in before["units"].items()})
    info = jobs.project_info(project)
    assert all(t["play"] == t["wav"] for u in info["units"] for t in u["takes"]) and "post" not in TakeStore.open(project).data


def test_measure_reports_original_and_adjusted_duration(project):
    jobs.job_set_delivery(None, jobs.NULL, project=str(project), post={"speed": 1.25})
    info = jobs.project_info(project)
    parts, pz = [], [u["pause_after_s"] for u in info["units"]]
    for i, u in enumerate(info["units"]):
        parts.append(sf.read(project / u["takes"][0]["play"], dtype="float32")[0])
        if i == 0:
            parts.append(np.zeros(int(round(pz[0] * SR)), np.float32))
    mix = WORK / "mix.wav"
    sf.write(mix, np.concatenate(parts), SR, subtype="FLOAT")
    r = jobs.job_measure(None, jobs.NULL, src=str(mix), project=str(project))
    assert r["original_s"] == pytest.approx(1.5 * 2 + pz[0], abs=0.01)
    assert r["adjusted_s"] == pytest.approx(1.5 * 2 / 1.25 + pz[0], abs=0.06)
    assert -40 < r["lufs"] < 0 and r["true_peak"] <= postfx.PEAK_TARGET_DBTP + 0.1


def test_old_projects_and_settings_schema():
    assert postfx.normalize({"speed": 1.1}) == {**postfx.DEFAULTS, "speed": 1.1}        # 6B projects load unchanged
    with pytest.raises(postfx.PostError):
        postfx.normalize({"peak_protect": 1})
    with pytest.raises(postfx.PostError):
        postfx.normalize({"presence_db": -1.0})                                   # presence is 0..+6
    d = postfx.studio_settings({"gain_db": 1.5})
    assert d["schema"] == postfx.STUDIO_SCHEMA and set(d) - {"schema"} == set(postfx.STUDIO_KEYS)
    assert postfx.from_studio_settings(d)["gain_db"] == 1.5


# ---------- panel ----------
def test_panel_knobs_values_reset_and_apply(qtbot):
    from PySide6.QtCore import QPoint, QPointF, Qt
    from PySide6.QtGui import QWheelEvent
    from PySide6.QtWidgets import QApplication
    from zerovoice.app.panels.studio import KNOBS, StudioPanel
    p = StudioPanel(); qtbot.addWidget(p)
    assert p.is_neutral() and p.settings()["peak_protect"] is True                # neutral by default
    p.set_project({"units": [{"index": 0}], "post": {"speed": 1.2}})
    assert p.spins["speed"].value() == 1.2 and p.dials["speed"].value() == 120     # loads what is applied
    p.target.setCurrentIndex(1)
    d = p.dials["gain_db"]
    ev = QWheelEvent(QPointF(20, 20), QPointF(20, 20), QPoint(0, 0), QPoint(0, 120), Qt.NoButton, Qt.NoModifier,
                     Qt.NoScrollPhase, False)
    QApplication.sendEvent(d, ev)
    assert p.spins["gain_db"].value() == 0.5                                       # wheel = one step
    p.spins["bass_db"].setValue(-3.5)
    assert p.dials["bass_db"].value() == -35                                       # typed value moves the knob
    p.reset("bass_db"); assert p.spins["bass_db"].value() == 0.0
    got = []
    p.apply_requested.connect(lambda t, s: got.append((t, s)))
    p.b_apply.click()
    assert got[0][0] == "narration" and got[0][1]["speed"] == 1.2 and got[0][1]["gain_db"] == 0.5
    assert p.pending()["post"]["gain_db"] == 0.5
    p.reset_all()
    assert all(p.spins[k].value() == postfx.DEFAULTS[k] for k in KNOBS) and p.is_neutral()
