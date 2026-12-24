"""Phase 6N-B: noise reduction and audio cleanup (CPU, synthetic audio; nothing is recorded or uploaded)."""
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from zerovoice import cleanup as C
from zerovoice.project.mix import render as mix_render
from zerovoice.project.model import Project
from zerovoice.user_presets import UserPresets

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "cache" / "tmp" / "cleanup"
SR = 48000
pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")


def voice_like(seconds=6.0, noise_db=-50.0, hum_db=None, seed=1):
    """Speech-like bursts (harmonics of 140 Hz, syllable envelope) with pauses, plus white noise and optional hum."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * SR)) / SR
    tone = sum(np.sin(2 * np.pi * 140 * k * t + k) / k for k in range(1, 12))
    env = ((np.sin(2 * np.pi * 2.5 * t) > 0.2) * (t % 2.0 < 1.4)).astype(float)
    env = np.convolve(env, np.hanning(480) / np.hanning(480).sum(), "same")
    x = 0.2 * tone * env + 10 ** (noise_db / 20) * rng.standard_normal(len(t))
    if hum_db is not None:
        x += 10 ** (hum_db / 20) * np.sqrt(2) * np.sin(2 * np.pi * 50 * t)
    x = np.stack([x, x], axis=1).astype(np.float32)
    return x, env


def lag(a, b):
    a, b = a[:, 0], b[:, 0]
    c = np.fft.irfft(np.fft.rfft(a, 2 * len(a)) * np.conj(np.fft.rfft(b, 2 * len(a))))
    k = int(np.argmax(c))
    return k if k < len(a) else k - 2 * len(a)


def test_off_is_default_and_bit_identical_bypass():
    x, _ = voice_like(2)
    assert C.normalize(None)["mode"] == "off" and not C.normalize(None)["gate"] and C.is_neutral(None)
    y = C.render(x, SR, None)
    assert y is not x and np.array_equal(y, x)


def test_attenuation_speech_preservation_and_timing():
    x, env = voice_like(6)
    for mode, min_red in (("light", 6), ("medium", 11), ("strong", 16)):
        y = C.render(x, SR, {"mode": mode})
        m = C.measure(x, y, SR)
        assert len(y) == len(x) and lag(x, y) == 0
        assert m["reduction_db"] >= min_red, (mode, m)
        assert abs(m["speech_change_db"]) <= 1.0, (mode, m)
        loud = env > 0.9                                       # speech waveform kept (no metallic / phase damage)
        assert np.corrcoef(x[loud, 0], y[loud, 0])[0, 1] > 0.995, mode


def test_render_is_reproducible():
    x, _ = voice_like(4)
    s = {"mode": "strong", "hum": 50, "gate": True}
    assert np.array_equal(C.render(x, SR, s), C.render(x.copy(), SR, s))


def test_hum_and_highpass_zero_phase_and_impulse_timing():
    x, _ = voice_like(4, hum_db=-30)
    f = np.fft.rfftfreq(len(x), 1 / SR)
    p50 = lambda v: (np.abs(np.fft.rfft(v[:, 0])) ** 2)[np.abs(f - 50) < 1].sum()    # noqa: E731
    y = C.render(x, SR, {"hum": 50})
    assert 10 * np.log10(p50(x) / p50(y)) > 20 and lag(x, y) == 0
    y60 = C.render(x, SR, {"hum": 60})
    assert 10 * np.log10(p50(x) / p50(y60)) < 1                 # 60 Hz setting leaves 50 Hz alone
    imp = np.zeros((SR * 2, 2), np.float32); imp[[SR // 2, SR], :] = 0.5
    imp += 1e-4 * np.random.default_rng(3).standard_normal(imp.shape).astype(np.float32)
    z = C.render(imp, SR, {"mode": "strong", "hum": 60, "highpass": 100, "gate": True})
    assert len(z) == len(imp)
    for k in (SR // 2, SR):                                     # clicks stay on the same sample
        w = np.abs(z[k - 200:k + 200, 0])
        assert abs(int(np.argmax(w)) - 200) <= 1


def test_room_tone_profile_and_validation():
    x, env = voice_like(4)
    room = x[(env < 0.01)][:SR // 2]
    y = C.render(x, SR, {"mode": "medium"}, room=room)
    assert C.measure(x, y, SR)["reduction_db"] >= 8
    for bad in ({"mode": "loud"}, {"hum": 55}, {"highpass": 500}, {"profile": {"key": "k", "a": 5, "b": 1}}):
        with pytest.raises(C.CleanupError):
            C.normalize(bad)


def test_profiles_store_cleanup_without_room_tone(tmp_path):
    st = UserPresets(tmp_path / "p.json")
    base = next(iter(st.factory))
    pid = st.create("Clean narration", {"base": base, "cleanup": {"mode": "light", "hum": 50,
                                                                  "profile": {"key": "x", "a": 0, "b": 10}}})
    d = UserPresets(tmp_path / "p.json").resolve(pid)
    assert d["cleanup"]["mode"] == "light" and d["cleanup"]["hum"] == 50 and "profile" not in d["cleanup"]
    pid2 = st.create("Plain", {"base": base, "cleanup": {"mode": "off"}})
    assert st.resolve(pid2)["cleanup"] is None


@pytest.fixture
def win(qtbot):
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.settings import AppSettings
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True, exist_ok=True)
    s = AppSettings(WORK / "s.ini"); s.set("paths/projects", str(WORK / "projects"))
    w = MainWindow(s, start_worker=False); qtbot.addWidget(w)
    w.editor.sources.folder = WORK / "timeline"
    yield w
    w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close()


def _import(w, qtbot, x, name, pos=0):
    path = WORK / name; sf.write(path, x, SR, subtype="PCM_24")
    n = len(w.editor.project.tracks[1].clips)
    w.editor.import_file(str(path), 1, pos, label=name)
    qtbot.waitUntil(lambda: len(w.editor.project.tracks[1].clips) == n + 1, timeout=10000)
    return path


def _wait(p, qtbot):
    qtbot.waitUntil(lambda: not p.busy, timeout=60000)


def test_apply_undo_redo_reset_persistence_and_export(win, qtbot):
    w, p, ed = win, win.cleanup_panel, win.editor
    x, env = voice_like(5)
    path = _import(w, qtbot, x, "take.wav", pos=48000)
    h0 = hashlib.sha256(path.read_bytes()).hexdigest()
    c0 = ed.project.tracks[1].clips[0]
    tr = ed.project.tracks[1].id
    from zerovoice.app.timeline.view import Selection
    ed.canvas.set_selection(Selection(c0.position, c0.end, (tr,))) if hasattr(ed.canvas, "set_selection") else \
        setattr(ed.canvas, "sel", Selection(c0.position, c0.end, (tr,)))
    p.mode.setCurrentIndex(p.mode.findData("medium"))
    assert p.b_apply.isEnabled()
    p.apply(); _wait(p, qtbot)
    c1 = ed.project.tracks[1].clips[0]
    assert c1.raw_source == c0.source and c1.source != c0.source and json.loads(c1.clean)["mode"] == "medium"
    assert (c1.position, c1.src_in, c1.src_out) == (c0.position, c0.src_in, c0.src_out)       # timing unchanged
    assert "Measured: noise floor" in p.status.text()
    assert hashlib.sha256(path.read_bytes()).hexdigest() == h0                                # original untouched
    # playback / mastering / export read the cleaned source: the mix equals the cleaned audio, sample for sample
    mixed = mix_render(ed.project, c1.position, c1.length, ed.sources.audio)
    assert np.allclose(mixed, np.asarray(ed.sources.audio(c1.source))[c1.src_in:c1.src_out], atol=1e-6)
    assert np.allclose(mix_render(ed.project, 0, c1.position, ed.sources.audio), 0)
    # re-applying different settings starts from the ORIGINAL, never from the cleaned copy
    p.mode.setCurrentIndex(p.mode.findData("strong")); p.apply(); _wait(p, qtbot)
    c2 = ed.project.tracks[1].clips[0]
    assert c2.raw_source == c0.source and c2.source not in (c0.source, c1.source)
    direct = C.render(np.asarray(ed.sources.audio(c0.source)), SR, {"mode": "strong"})
    assert np.allclose(np.asarray(ed.sources.audio(c2.source)), direct, atol=1e-6)
    # persistence: project file round trip keeps the link to the original and the settings
    q = Project.from_dict(json.loads(json.dumps(ed.project.to_dict())))
    assert q.tracks[1].clips[0] == c2 and dict(q.sources)[c2.source].endswith(".wav")
    # undo / redo / reset
    ed.undo.undo(); assert ed.project.tracks[1].clips[0].source == c1.source
    ed.undo.undo(); assert ed.project.tracks[1].clips[0].source == c0.source
    ed.undo.redo(); ed.undo.redo(); assert ed.project.tracks[1].clips[0].source == c2.source
    p.reset()
    c3 = ed.project.tracks[1].clips[0]
    assert c3.source == c0.source and not c3.raw_source and not c3.clean
    ed.undo.undo(); assert ed.project.tracks[1].clips[0].source == c2.source


def test_range_scope_splits_only_the_range_and_keeps_timing(win, qtbot):
    w, p, ed = win, win.cleanup_panel, win.editor
    x, _ = voice_like(6)
    _import(w, qtbot, x, "long.wav", pos=0)
    tr = ed.project.tracks[1].id
    from zerovoice.app.timeline.view import Selection
    ed.canvas.sel = Selection(2 * SR, 4 * SR, (tr,))
    p.scope.setCurrentIndex(p.scope.findData("range"))
    p.mode.setCurrentIndex(p.mode.findData("light"))
    p.apply(); _wait(p, qtbot)
    cl = ed.project.tracks[1].clips
    assert [(c.position, c.end) for c in cl] == [(0, 2 * SR), (2 * SR, 4 * SR), (4 * SR, 6 * SR)]
    assert [bool(c.raw_source) for c in cl] == [False, True, False]
    full = mix_render(ed.project, 0, 6 * SR, ed.sources.audio)
    assert np.allclose(full[:2 * SR], x[:2 * SR], atol=1e-6) and np.allclose(full[4 * SR:], x[4 * SR:], atol=1e-6)


def test_preview_ab_and_profile_dirty(win, qtbot, monkeypatch):
    w, p, ed = win, win.cleanup_panel, win.editor
    x, _ = voice_like(3)
    _import(w, qtbot, x, "pv.wav", pos=0)
    played = []
    monkeypatch.setattr(ed, "preview", lambda tag, key, frames, keep_position=False, start=None:
                        played.append((tag, key, start)))
    ed.seek(SR // 2)
    p.mode.setCurrentIndex(p.mode.findData("light"))
    n_before = ed.undo.count()
    p.preview(); _wait(p, qtbot)
    assert played[-1][0] == "clean:B" and ed.undo.count() == n_before          # preview changes nothing
    p.b_ab.setChecked(False); assert played[-1][0] == "clean:A" and played[-1][1] == ed.project.tracks[1].clips[0].source
    p.b_ab.setChecked(True); assert played[-1][0] == "clean:B"
    assert w.current_profile()["cleanup"]["mode"] == "light"
    p.set_settings(None); assert w.current_profile()["cleanup"] is None


def test_panel_fits_narrow_dock(win):
    assert win.cleanup_panel.minimumSizeHint().width() <= 336


def test_entire_narration_covers_recordings_imports_and_narration(win, qtbot):
    w, p, ed = win, win.cleanup_panel, win.editor
    from dataclasses import replace
    from zerovoice.app.timeline.view import Selection
    x, _ = voice_like(3)
    rec = _import(w, qtbot, x, "mic.wav", pos=0)                       # stands in for a microphone recording
    _import(w, qtbot, voice_like(3, seed=2)[0], "imported.wav", pos=4 * SR)
    c = ed.project.tracks[1].clips[0]                                   # and a narration clip on the Voice track
    vt = ed.project.tracks[0]
    ed.set_project(ed.project.with_track(vt.with_clips([replace(c, id="narr", position=0)])))
    h0 = hashlib.sha256(rec.read_bytes()).hexdigest()
    ed.canvas.sel = Selection(0, 0, ())                                 # nothing selected
    p.scope.setCurrentIndex(p.scope.findData("narration"))
    p.mode.setCurrentIndex(p.mode.findData("light"))
    p.apply(); _wait(p, qtbot)
    cl = [c for t in ed.project.tracks for c in t.clips]
    assert len(cl) == 3 and all(c.raw_source for c in cl), cl
    assert "Applied to 3 clip(s)" in p.status.text()
    assert p.b_ab.isEnabled() and p.b_ab.isChecked()                    # A/B ready after a successful apply
    assert hashlib.sha256(rec.read_bytes()).hexdigest() == h0           # original recording unchanged


def test_selected_clips_finds_the_recording_and_zero_clips_warns(win, qtbot):
    w, p, ed = win, win.cleanup_panel, win.editor
    from zerovoice.app.timeline.view import Selection
    _import(w, qtbot, voice_like(3)[0], "mic.wav", pos=2 * SR)
    tr = ed.project.tracks[1]
    ed.seek(0)                                                          # playhead NOT on the clip
    ed.canvas.sel = Selection(3 * SR, 3 * SR, (tr.id,))                 # a click on the recording
    p.scope.setCurrentIndex(p.scope.findData("clips"))
    p.mode.setCurrentIndex(p.mode.findData("light"))
    p.apply(); _wait(p, qtbot)
    assert ed.project.tracks[1].clips[0].raw_source and "Applied to 1 clip(s)" in p.status.text()
    n = ed.undo.count()
    ed.canvas.sel = Selection(10 * SR, 11 * SR, (tr.id,))               # a range with no audio in it
    p.apply(); _wait(p, qtbot)
    assert "Warning" in p.status.text() and "Applied" not in p.status.text() and ed.undo.count() == n


def test_warning_when_regeneration_replaces_cleaned_clips(win, qtbot):
    w, ed = win, win.editor
    from dataclasses import replace
    _import(w, qtbot, voice_like(2)[0], "n.wav", pos=0)
    c = ed.project.tracks[1].clips[0]
    vt = ed.project.tracks[0]
    before = ed.project.with_track(vt.with_clips([replace(c, raw_source=c.source, clean="{}")]))
    seen = []
    ed.cleanup_lost.connect(lambda n, why: seen.append((n, why)))
    after = before.with_track(vt.with_clips([replace(c, id="new")]))   # e.g. a new take / Final Studio Apply
    assert ed.note_cleanup_loss(before, after, "Final Studio Apply") == 1 and seen == [(1, "Final Studio Apply")]
    assert "Final Studio Apply replaced 1 cleaned clip" in w.cleanup_panel.status.text()
    assert ed.note_cleanup_loss(before, before, "x") == 0 and len(seen) == 1
