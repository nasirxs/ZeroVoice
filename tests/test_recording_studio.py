"""Phase 6N-A: Recording Studio (CPU; a simulated microphone — no device, nothing recorded, no system changes)."""
import json
import shutil
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from zerovoice.app.audio import recorder as rec
from zerovoice.app.audio.recorder import Recorder, RecorderError

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "cache" / "tmp" / "recording_studio"
EXCL16 = {"rate": 48000, "channels": 2, "dtype": "int16", "subtype": "PCM_16", "bits": 16, "exclusive": True}
pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")


def signal(n, ch, dtype, amp=0.25):
    t = np.arange(n) / 48000
    x = amp * np.sin(2 * np.pi * 220 * t)
    x = np.stack([x, 0.9 * x][:ch], axis=1)
    if dtype == "int16":
        return np.clip(np.round(x * 32768), -32768, 32767).astype(np.int16)
    if dtype == "int32":
        return (np.clip(np.round(x * 32768), -32768, 32767).astype(np.int32) << 16)
    return x.astype(np.float32)


class Mic:
    """sd.InputStream stand-in: delivers `seconds` of `signal` in 10 ms blocks; records the kwargs it was opened with."""
    seconds, amp, opened, refuse_exclusive = 2.0, 0.25, [], False

    def __init__(self, device, channels, samplerate, dtype, callback, extra_settings=None):
        if extra_settings is not None and Mic.refuse_exclusive:
            raise RuntimeError("device busy")
        Mic.opened.append({"dtype": dtype, "exclusive": extra_settings is not None, "channels": channels})
        self.x = signal(int(self.seconds * samplerate), channels, dtype, self.amp)
        self.cb, self.latency, self.done, self._stop = callback, 0.02, False, threading.Event()

    def start(self):
        def run():
            for i in range(0, len(self.x), 480):
                if self._stop.is_set():
                    break
                self.cb(self.x[i:i + 480], 480, None, SimpleNamespace(input_overflow=False))
                time.sleep(0.0005)
            self.done = True
        self.th = threading.Thread(target=run, daemon=True); self.th.start()

    def stop(self):
        while not self.done:
            time.sleep(0.002)
        self._stop.set(); self.th.join()

    def close(self):
        pass


@pytest.fixture(autouse=True)
def work():
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True, exist_ok=True)
    Mic.seconds, Mic.amp, Mic.opened, Mic.refuse_exclusive = 2.0, 0.25, [], False
    yield WORK
    shutil.rmtree(WORK, ignore_errors=True)


def test_exclusive_raw_is_bit_identical_with_sidecar(work):
    r = Recorder(stream_factory=Mic)
    r.start(work / "a.wav", 3, fmt=EXCL16)
    time.sleep(0.05)
    res = r.stop()
    data, sr = sf.read(res["path"], dtype="int16")
    assert sf.info(res["path"]).subtype == "PCM_16" and sr == 48000 and data.shape == (96000, 2)
    assert np.array_equal(data, signal(96000, 2, "int16"))                   # unconverted device samples
    assert Mic.opened[-1] == {"dtype": "int16", "exclusive": True, "channels": 2}
    side = json.loads((work / "a.recording.json").read_text(encoding="utf-8"))
    assert side["raw"] and side["exclusive"] and side["bits"] == 16 and side["system_settings_changed"] is False
    assert side["dropouts"] == 0 and side["clipped"] == 0 and side["latency_ms"] == 20.0 and side["frames"] == 96000


def test_pause_resume_and_live_data(work):
    Mic.seconds = 3.0
    r = Recorder(stream_factory=Mic)
    r.start(work / "p.wav", 3, fmt=EXCL16)
    while r.received < 48000:
        time.sleep(0.001)
    r.pause()
    n0 = r.received
    while r.received < n0 + 24000:
        time.sleep(0.001)
    assert r.level_for("studio") > 0.1                                       # meter works while paused
    r.resume()
    res = r.stop()
    assert res["frames"] < 144000 - 20000 and res["pauses"] and res["pauses"][0] == pytest.approx(1.0, abs=0.05)
    assert len(r.envelope) > 100 and max(r.envelope) == pytest.approx(0.25, abs=0.01)
    assert r.level() >= 0.0 and r.level_for("studio") >= 0.0                 # independent readers


def test_clipping_is_counted(work):
    Mic.amp = 1.2
    r = Recorder(stream_factory=Mic)
    r.start(work / "c.wav", 3, fmt=EXCL16)
    res = r.stop()
    assert res["peak"] >= 0.999 and res["clipped"] > 1000


def test_bit_depth_is_measured_not_assumed():
    def fac(lowbits, silent=False):
        def f(device, channels, samplerate, dtype, callback, extra_settings=None):
            x = np.zeros((4800, channels), np.int32) if silent else (signal(4800, channels, "int32") | lowbits)
            return SimpleNamespace(start=lambda: callback(x, len(x), None, None), stop=lambda: None, close=lambda: None)
        return f
    assert rec.measure_bits(1, seconds=0.01, stream_factory=fac(0)) == 16
    assert rec.measure_bits(1, seconds=0.01, stream_factory=fac(0x100)) == 24
    assert rec.measure_bits(1, seconds=0.01, stream_factory=fac(0x1)) == 32
    with pytest.raises(RecorderError):
        rec.measure_bits(1, seconds=0.01, stream_factory=fac(0, silent=True))


@pytest.fixture
def win(qtbot, work):
    from zerovoice.app.mainwindow import MainWindow
    from zerovoice.app.settings import AppSettings
    s = AppSettings(work / "s.ini"); s.set("paths/projects", str(work / "projects"))
    w = MainWindow(s, start_worker=False); qtbot.addWidget(w)
    w.editor.sources.folder = work / "timeline"
    w.editor.recorder = Recorder(stream_factory=Mic)
    yield w
    w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close()


def test_input_format_rules_and_exclusive_fallback(win, monkeypatch):
    ed = win.editor
    label = "Microphone (Test Mic) (Windows WASAPI)"
    monkeypatch.setattr(rec, "resolve_input", lambda name: 3 if name else None)
    monkeypatch.setattr(rec, "measure_bits", lambda dev: 16)
    monkeypatch.setattr(rec, "plan_exclusive", lambda dev, bits: dict(EXCL16, bits=bits))
    ed.settings.set("audio/input_device", label)
    dev, fmt, note = ed.input_format()
    assert dev == 3 and fmt["exclusive"] and "16-bit verified" in note
    assert json.loads(ed.settings.get("audio/input_bits")) == {label: 16}       # measured once, cached
    ed.settings.set("audio/input_exclusive", False)
    assert ed.input_format()[1] is None
    ed.settings.set("audio/input_exclusive", True)
    monkeypatch.setattr(rec, "plan_exclusive", lambda dev, bits: None)
    assert "not available" in ed.input_format()[2]
    monkeypatch.setattr(rec, "plan_exclusive", lambda dev, bits: dict(EXCL16, bits=bits))
    monkeypatch.setattr(rec, "probe", lambda d, rate=48000: (48000, 2))
    ed.recorder.prober = lambda d, rate: (48000, 2)
    Mic.refuse_exclusive = True                                                  # mic busy: shared, labelled
    win.a["record"].trigger()
    assert ed.recorder.recording and not ed.recorder.format["exclusive"] and "refused" in ed.rec_note
    win.a["record"].trigger()


def test_panel_record_pause_stop_timeline_and_export(win, qtbot, monkeypatch):
    w, p = win, win.record_panel
    monkeypatch.setattr(w.editor, "input_format", lambda measure=True: (3, dict(EXCL16), "WASAPI exclusive, 16-bit verified"))
    w.editor.settings.set("audio/input_device", "Mic (Windows WASAPI)")
    Mic.seconds, Mic.amp = 1.5, 1.2                                             # loud: clip indicator
    p.b_rec.click()
    assert p.state.text() == "● REC" and not p.b_rec.isEnabled() and p.b_pause.isEnabled()
    qtbot.wait(120)
    p.b_pause.click()
    assert "PAUSED" in p.state.text() and "Resume" in p.b_pause.text()
    p.b_pause.click()
    qtbot.waitUntil(lambda: p.clip.isChecked(), timeout=3000)
    p.b_stop.click()
    assert p.state.text() == "Ready" and p.b_rec.isEnabled() and "CLIPPED" in p.last.text()
    res = w.editor.last_recording
    qtbot.waitUntil(lambda: any(c for c in w.editor.project.tracks[1].clips), timeout=10000)   # on the timeline
    dst = WORK / "export" / "take.wav"; dst.parent.mkdir()
    monkeypatch.setattr("zerovoice.app.panels.record.QFileDialog.getSaveFileName", lambda *a, **k: (str(dst), ""))
    p.export_last()
    assert dst.read_bytes() == Path(res["path"]).read_bytes()                    # raw copy, byte-identical
    before = Path(res["path"]).read_bytes()
    monkeypatch.setattr("zerovoice.app.panels.record.QFileDialog.getSaveFileName", lambda *a, **k: (res["path"], ""))
    p.export_last()
    assert Path(res["path"]).read_bytes() == before                             # never overwrites the original


def test_panel_fits_narrow_dock(win):
    assert win.record_panel.minimumSizeHint().width() <= 336


def test_pause_marker_uses_captured_frames_not_writer_backlog(work):
    r = Recorder(stream_factory=Mic)
    r.start(work / "m.wav", 3, fmt=EXCL16)
    while r._kept < 48000:                                                        # 1 s captured
        time.sleep(0.001)
    r.pause()
    res = r.stop()
    assert res["pauses"][0] == pytest.approx(r._kept / 48000, abs=0.011) and res["frames"] == r._kept


def test_format_status_confirmed_by_recording_and_append(win, qtbot, monkeypatch):
    w, p, ed = win, win.record_panel, win.editor
    label = "Mic (Windows WASAPI)"
    monkeypatch.setattr(rec, "resolve_input", lambda name: 3 if name else None)
    monkeypatch.setattr(rec, "plan_exclusive", lambda dev, bits: dict(EXCL16, bits=bits))
    ed.settings.set("audio/input_device", label); ed.settings.set("audio/input_bits", "{}")
    monkeypatch.setattr(rec, "measure_bits", lambda dev: 16)
    p.exclusive.setChecked(True)
    assert not p.b_append.isEnabled()                                            # nothing to append to yet
    Mic.seconds = 1.0
    p.b_rec.click(); qtbot.wait(50); p.b_stop.click()
    qtbot.waitUntil(lambda: len(ed.project.tracks[1].clips) == 1, timeout=10000)
    first = ed.last_recording["path"]; raw1 = Path(first).read_bytes()
    entry = json.loads(ed.settings.get("audio/input_bits"))[label]
    assert entry == {"bits": 16, "rate": 48000, "channels": 2, "source": "last recording"}
    assert "Verified: 16-bit · 48 kHz · 2 ch" in p.fmt.text() and "last recording" in p.fmt.text()
    assert ed.input_format()[1]["bits"] == 16                                    # dict cache read back
    c1 = ed.project.tracks[1].clips[0]
    ed.seek(0)                                                                   # playhead elsewhere: append ignores it
    assert p.b_append.isEnabled()
    time.sleep(1.1)                                                              # new take name (1 s timestamps)
    p.b_append.click(); qtbot.wait(50); p.b_stop.click()
    qtbot.waitUntil(lambda: len(ed.project.tracks[1].clips) == 2, timeout=10000)
    c2 = max(ed.project.tracks[1].clips, key=lambda c: c.position)
    assert c2.position == c1.end and c2.id != c1.id                              # continues right after the take
    assert ed.last_recording["path"] != first and Path(first).read_bytes() == raw1   # earlier raw untouched
    assert ed.append_point() == c2.end
