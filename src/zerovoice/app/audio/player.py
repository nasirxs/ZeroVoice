"""Timeline playback with sounddevice (PortAudio). The callback mixes each block straight from the project snapshot,
so playback starts instantly and edits during playback take effect on the next block (atomic snapshot swap).

Playhead accuracy: the callback records which timeline sample goes to the DAC at which stream time; `position()`
extrapolates with the stream clock, so the playhead shows what is being heard, not what was queued.
"""
from __future__ import annotations

import threading
import warnings

import numpy as np
import sounddevice as sd

from ...project.mix import render
from ...project.model import SR, Project

# sounddevice 0.5.6 sets ndarray.shape in its callback wrapper, deprecated in NumPy 2.5 (harmless; once per block).
warnings.filterwarnings("ignore", message="Setting the shape on a NumPy array", category=DeprecationWarning)


def output_devices() -> list[tuple[int, str]]:
    apis = sd.query_hostapis()
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_output_channels"] > 0:
            out.append((i, f"{d['name']} ({apis[d['hostapi']]['name']})"))
    return out


def resolve_device(name: str):
    """Settings store the device label; fall back to the system default if it disappeared."""
    if not name:
        return None
    return next((i for i, label in output_devices() if label == name), None)


class Player:
    def __init__(self, audio, device_name: str = "", blocksize: int = 1024):
        self.audio = audio
        self.device_name, self.blocksize = device_name, blocksize
        self.stream: sd.OutputStream | None = None
        self.project: Project | None = None
        self.pos = 0                  # next sample to render
        self.start_pos = 0
        self.stop_at: int | None = None
        self.loop: tuple[int, int] | None = None
        self.lin = 0                  # unwrapped samples handed to the device since start (+ start_pos)
        self._anchor = None           # (dac time of a block, unwrapped sample at that block's start)
        self._lock = threading.Lock()
        self.underflows = 0
        self.error: str | None = None
        self.meter = (0.0, 0.0)       # peak |sample| of the last block sent to the device, per channel

    # ---------- control (GUI thread) ----------
    @property
    def playing(self) -> bool:
        return self.stream is not None and self.stream.active

    def set_project(self, p: Project):
        self.project = p              # attribute swap is atomic; the callback reads it once per block

    def play(self, p: Project, start: int, stop_at: int | None = None, loop: tuple[int, int] | None = None):
        self.stop()
        self.project = p
        with self._lock:
            self.pos = self.start_pos = self.lin = max(0, int(start))
            self.stop_at = stop_at        # None = end of the project as it is now (follows edits during playback)
            self.loop = loop
            self._anchor = None
        self.error = None
        try:
            self.stream = sd.OutputStream(samplerate=SR, channels=2, dtype="float32", blocksize=self.blocksize,
                                          device=resolve_device(self.device_name), callback=self._cb,
                                          latency="low")
            self.stream.start()
        except Exception as e:   # device busy/unplugged: report, never crash the UI
            self.stream = None
            self.error = str(e)
            raise

    def stop(self) -> int:
        """Stop and return the position that was audible."""
        self.meter = (0.0, 0.0)
        pos = self.position()
        s, self.stream = self.stream, None
        if s is not None:
            try:
                s.abort()
                s.close()
            except Exception:
                pass
        return pos

    def position(self) -> int:
        with self._lock:
            anchor, pos, start = self._anchor, self.pos, self.start_pos
        s = self.stream
        if anchor is None or s is None:
            return pos if s is None else start
        try:
            now = s.time
        except Exception:
            return anchor[1]
        # The newest block reaches the DAC up to one latency in the future, so `now - dac` is usually negative.
        # Extrapolate on the unwrapped counter, then fold into the loop (folding first would cross the wrap point).
        x = max(start, anchor[1] + int(round((now - anchor[0]) * SR)))
        if self.loop:
            a, b = self.loop
            return x if x < b else a + (x - b) % (b - a)
        return min(x, pos)

    # ---------- audio thread ----------
    def _cb(self, out, frames, t, status):
        if status.output_underflow:
            self.underflows += 1
        p = self.project
        with self._lock:
            pos, loop, stop_at = self.pos, self.loop, self.stop_at
        dac = t.outputBufferDacTime
        if loop:
            a, b = loop
            if pos >= b:
                pos = a
            buf = np.empty((frames, 2), np.float32)
            filled, cur = 0, pos
            while filled < frames:
                n = min(frames - filled, b - cur)
                buf[filled:filled + n] = render(p, cur, n, self.audio)
                filled += n
                cur = cur + n if cur + n < b else a
            out[:] = buf
            new = cur
            self.meter = tuple(np.abs(buf).max(axis=0).tolist()) if frames else (0.0, 0.0)
        else:
            stop_at = stop_at if stop_at is not None else p.length
            n = max(0, min(frames, stop_at - pos))
            out[:n] = render(p, pos, n, self.audio) if n else out[:0]
            out[n:] = 0
            new = pos + n
            self.meter = tuple(np.abs(out[:n]).max(axis=0).tolist()) if n else (0.0, 0.0)
        with self._lock:
            if dac > 0:
                self._anchor = (dac, self.lin)
            self.lin += frames
            self.pos = new
        if not loop and new >= stop_at:
            raise sd.CallbackStop
