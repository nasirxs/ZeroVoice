"""M6 recording + import (acceptance 13). This PC has no default input device, so the PortAudio input stream is replaced
by a simulated device that calls the real callback from its own thread, block by block, like PortAudio does. Everything
after the stream (queue, writer thread, file, dropout count, timeline placement, 48 kHz clip) is the real code.
Also imports MP3 / WAV / FLAC. Data under cache\\tmp\\recording (git-ignored)."""
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice.app.audio.recorder import Recorder, RecorderError, probe  # noqa: E402
from zerovoice.app.mainwindow import MainWindow  # noqa: E402
from zerovoice.app.settings import AppSettings  # noqa: E402

WORK = ROOT / "cache" / "tmp" / "recording"
pytestmark = pytest.mark.filterwarnings("ignore:Setting the shape on a NumPy array:DeprecationWarning")


class FakeInput:
    """Stands in for sd.InputStream: a thread delivers `seconds` of a 440 Hz tone in 10 ms blocks (paced by `speed`)."""
    seconds, speed, overflow_blocks = 10.0, 20.0, ()

    def __init__(self, device, channels, samplerate, dtype, callback):
        self.ch, self.sr, self.cb = channels, samplerate, callback
        self._stop = threading.Event()

    def start(self):
        def run():
            n, blk, i = int(self.seconds * self.sr), self.sr // 100, 0
            t = np.arange(n) / self.sr
            sig = (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
            while i < n and not self._stop.is_set():
                b = np.repeat(sig[i:i + blk, None], self.ch, axis=1)
                st = SimpleNamespace(input_overflow=(i // blk) in self.overflow_blocks)
                self.cb(b, len(b), None, st)
                i += blk
                time.sleep(0.01 / self.speed)
            self.done = True
        self.done = False
        self.th = threading.Thread(target=run, daemon=True); self.th.start()

    def stop(self):
        while not self.done:
            time.sleep(0.005)
        self._stop.set(); self.th.join()

    def close(self):
        pass


@pytest.fixture
def win(qtbot):
    shutil.rmtree(WORK, ignore_errors=True); WORK.mkdir(parents=True)
    s = AppSettings(WORK / "s.ini"); s.set("paths/projects", str(WORK / "projects"))
    w = MainWindow(s, start_worker=False); qtbot.addWidget(w)
    w.editor.sources.folder = WORK / "timeline"
    yield w
    w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close()


def test_recorder_writes_every_frame_and_counts_dropouts():
    FakeInput.overflow_blocks = (5, 9)
    r = Recorder(stream_factory=FakeInput, prober=lambda d, rate: (48000, 1))
    r.start(WORK / "r.wav" if WORK.exists() else (WORK.mkdir(parents=True) or WORK / "r.wav"))
    time.sleep(0.2)
    with pytest.raises(RecorderError):
        r.start(WORK / "again.wav")
    res = r.stop()
    FakeInput.overflow_blocks = ()
    assert res["frames"] == 480000 and res["rate"] == 48000 and res["dropouts"] == 2
    data, sr = sf.read(res["path"], dtype="float32")
    t = np.arange(480000) / 48000
    assert sr == 48000 and np.array_equal(data, (0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32))
    assert not Path(res["path"]).with_name("r.partial.wav").exists()


def test_record_10s_onto_recording_track(qtbot, win):
    w = win
    w.editor.recorder = Recorder(stream_factory=FakeInput, prober=lambda d, rate: (48000, 1))
    w.editor.seek(48000 * 2)                                    # record at the playhead (2 s)
    w.a["record"].trigger()
    assert w.editor.recorder.recording and w.a["record"].isChecked() and not w.a["play"].isEnabled()
    qtbot.wait(700)                                            # 10 s of audio at 20x speed
    w.a["record"].trigger()
    assert not w.editor.recorder.recording and not w.a["record"].isChecked()
    res = w.editor.last_recording
    assert res["dropouts"] == 0 and res["frames"] == 480000                  # no dropouts, nothing lost
    assert Path(res["path"]).parent == WORK / "projects" / "Recordings"     # persistent folder, not temp
    qtbot.waitUntil(lambda: len(w.editor.project.tracks[1].clips) == 1, timeout=20000)
    c = w.editor.project.tracks[1].clips[0]
    assert c.position == 96000 and c.length == 480000 and c.label.startswith("Recording")      # 48 kHz clip
    assert "Record" in w.a["undo"].text()
    # a second take at the same playhead goes after the first, never on top of it
    w.editor.seek(48000 * 2)
    w.a["record"].trigger(); qtbot.wait(700); w.a["record"].trigger()
    qtbot.waitUntil(lambda: len(w.editor.project.tracks[1].clips) == 2, timeout=20000)
    c2 = max(w.editor.project.tracks[1].clips, key=lambda c: c.position)
    assert c2.position == c.end


def test_record_device_rate_kept_and_resampled_for_timeline(qtbot, win):
    """A device without 48 kHz records at its own rate (original kept); the timeline clip is 48 kHz."""
    w = win
    FakeInput.seconds = 2.0
    try:
        w.editor.recorder = Recorder(stream_factory=FakeInput, prober=lambda d, rate: (44100, 2))
        w.a["record"].trigger(); qtbot.wait(300); w.a["record"].trigger()
    finally:
        FakeInput.seconds = 10.0
    res = w.editor.last_recording
    assert sf.info(res["path"]).samplerate == 44100 and sf.info(res["path"]).channels == 2
    qtbot.waitUntil(lambda: len(w.editor.project.tracks[1].clips) == 1, timeout=20000)
    assert abs(w.editor.project.tracks[1].clips[0].length - 96000) <= 2


def test_no_input_device_is_reported(qtbot, win, monkeypatch):
    w = win
    def none(d, rate):
        raise RecorderError("No input device. Connect a microphone or choose one in Audio › Audio Device…")
    w.editor.recorder = Recorder(stream_factory=FakeInput, prober=none)
    logs = []
    w.editor.log.connect(logs.append)
    w.a["record"].trigger()
    assert not w.editor.recorder.recording and not w.a["record"].isChecked() and "No input device" in logs[-1]


def test_real_device_probe_matches_this_pc():
    """On this PC there is no default input: probe must say so clearly instead of crashing."""
    import sounddevice as sd
    try:
        sd.query_devices(kind="input")
        has = True
    except Exception:
        has = False
    if has:
        rate, ch = probe(None)
        assert rate > 0 and 1 <= ch <= 2
    else:
        with pytest.raises(RecorderError, match="No input device"):
            probe(None)


def test_import_mp3_wav_flac(qtbot, win):
    w = win
    rng = np.random.default_rng(5)
    src = WORK / "src.wav"
    sf.write(src, rng.uniform(-.3, .3, (48000, 2)).astype(np.float32), 48000, subtype="PCM_24")
    sf.write(WORK / "a.flac", rng.uniform(-.3, .3, (22050, 1)).astype(np.float32), 44100, subtype="PCM_24")
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-c:a", "libmp3lame",
                    "-b:a", "192k", str(WORK / "a.mp3")], check=True)
    for f in (src, WORK / "a.flac", WORK / "a.mp3"):
        w.editor.import_file(str(f))
    qtbot.waitUntil(lambda: len(w.editor.project.tracks[1].clips) == 3, timeout=30000)
    lens = sorted(c.length for c in w.editor.project.tracks[1].clips)
    assert lens[0] == 24000 and lens[1] == 48000 and abs(lens[2] - 48000) <= 1200     # mp3 adds encoder padding


def test_level_is_current_not_whole_take_and_failed_start_leaves_no_file():
    WORK.mkdir(parents=True, exist_ok=True)
    r = Recorder(stream_factory=FakeInput, prober=lambda d, rate: (48000, 1))
    r.start(WORK / "lv.wav"); time.sleep(0.1)
    assert 0.2 < r.level() <= 0.25 and r.level() < 0.25 + 1e-6
    r.stop()
    assert r.level() == 0.0 and abs(r.peak - 0.25) < 1e-3       # meter resets; the take's peak is kept for the log

    def broken(**_):
        raise OSError("device busy")
    r = Recorder(stream_factory=broken, prober=lambda d, rate: (48000, 1))
    with pytest.raises(RecorderError, match="device busy"):
        r.start(WORK / "bad.wav")
    assert not r.recording and not (WORK / "bad.partial.wav").exists() and not (WORK / "bad.wav").exists()
