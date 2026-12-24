"""Recording from an input device (sounddevice / PortAudio) to a new WAV file.

- The PortAudio callback only copies the block into a queue; a writer thread appends it to the file (32-bit float WAV,
  the device's own rate — 48 kHz when the device supports it). The original recording is never resampled or
  overwritten; the timeline uses its 48 kHz cache copy like any import.
- Dropouts: every callback that reports input overflow is counted and reported (acceptance 13: none expected).

Phase 6N-A (Professional Recording Studio):
- WASAPI exclusive mode (default when available) captures the device's own samples, bypassing Windows/driver effects
  WITHOUT changing any system setting; shared mode (Windows mixer, 32-bit float) is the fallback and is labelled.
- Exclusive captures use the device's VERIFIED bit depth (measure_bits: a 1 s in-memory capture, nothing saved) and
  are written unconverted (16-bit -> PCM_16, 24-bit -> PCM_24). The raw file is never processed, resampled or
  overwritten; `<name>.recording.json` records device, mode, format, dropouts, clipping, pauses, latency and drift.
- Pause / resume keep the stream open (instant resume, no device reopen); paused audio is not written.
- Live data for the studio: level(), envelope (peak per block, for the waveform), clipped-sample count.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import sounddevice as sd


def input_devices() -> list[tuple[int, str]]:
    out = []
    for i, d in enumerate(sd.query_devices()):
        if d["max_input_channels"] > 0:
            out.append((i, f"{d['name']} ({sd.query_hostapis(d['hostapi'])['name']})"))
    return out


def resolve_input(name: str):
    """Configured device label -> index; None = system default (which may not exist)."""
    if not name:
        return None
    return next((i for i, label in input_devices() if label == name), None)



class RecorderError(Exception):
    pass


FULL_SCALE = {"int16": 32768.0, "int32": 2147483648.0, "float32": 1.0}
CLIP = 0.999                     # |sample| at or above this fraction of full scale counts as clipped
SUBTYPE = {16: ("int16", "PCM_16"), 24: ("int32", "PCM_24"), 32: ("int32", "PCM_32")}


def device_info(device) -> dict:
    d = sd.query_devices(device, kind="input")
    return {"name": d["name"], "api": sd.query_hostapis(d["hostapi"])["name"], "max_channels": int(d["max_input_channels"])}


def measure_bits(device, rate: int = 48000, channels: int = 2, seconds: float = 1.0, stream_factory=None) -> int:
    """Real bit depth of an exclusive-mode capture: capture int32 in memory (nothing saved) and see which low bits
    carry signal. PortAudio converts formats, so 'supported' formats alone do not prove the hardware resolution."""
    factory = stream_factory or sd.InputStream
    blocks = []
    st = factory(device=device, channels=channels, samplerate=rate, dtype="int32",
                 callback=lambda x, n, t, s: blocks.append(x.copy()), extra_settings=sd.WasapiSettings(exclusive=True))
    st.start(); time.sleep(seconds); st.stop(); st.close()
    x = np.concatenate(blocks) if blocks else np.zeros((0, channels), np.int32)
    if not np.any(x):
        raise RecorderError("The microphone delivered only silence (muted?).")
    return 32 if np.any(x & 0xFF) else 24 if np.any(x & 0xFFFF) else 16


def plan_exclusive(device, bits: int, rate: int = 48000) -> dict | None:
    """Exclusive-mode format at the verified bit depth, or None when exclusive mode is not available."""
    try:
        info = device_info(device)
    except Exception:
        return None
    if info["api"] != "Windows WASAPI":
        return None
    ch = max(1, min(2, info["max_channels"]))
    dtype, subtype = SUBTYPE.get(bits, SUBTYPE[16])
    try:
        sd.check_input_settings(device=device, channels=ch, samplerate=rate, dtype=dtype,
                                extra_settings=sd.WasapiSettings(exclusive=True))
    except Exception:
        return None
    return {"rate": rate, "channels": ch, "dtype": dtype, "subtype": subtype, "bits": bits, "exclusive": True}


def probe(device, rate: int = 48000) -> tuple[int, int]:
    """(sample rate, channels) to record with: 48 kHz if the device supports it, else its own default rate."""
    try:
        info = sd.query_devices(device, kind="input")
    except Exception as e:
        raise RecorderError("No input device. Connect a microphone or choose one in Audio › Audio Device…") from e
    ch = max(1, min(2, int(info["max_input_channels"])))
    try:
        sd.check_input_settings(device=device, channels=ch, samplerate=rate, dtype="float32")
    except Exception:
        rate = int(info["default_samplerate"])
    return rate, ch


class Recorder:
    def __init__(self, stream_factory=None, prober=None):
        self.stream_factory = stream_factory or sd.InputStream
        self.prober = prober or probe
        self.stream = None
        self.path: Path | None = None
        self.rate = 0
        self.channels = 0
        self.frames = 0
        self.dropouts = 0
        self.peak = 0.0          # loudest sample of the whole take (clipping check)
        self._recent = 0.0       # loudest sample since the last level() call (meter)
        self.started = 0.0
        self.paused = False
        self.pauses: list[float] = []      # seconds into the file where the take was paused
        self.clipped = 0                   # clipped samples in the written take
        self.envelope: list[float] = []    # peak per block (live waveform)
        self.received = 0                  # frames delivered by the device, paused ones included (drift check)
        self.format: dict = {}
        self.latency = None
        self._q: queue.Queue | None = None
        self._writer: threading.Thread | None = None
        self._error: str | None = None

    @property
    def recording(self) -> bool:
        return self.stream is not None

    def start(self, path: Path, device=None, rate: int = 48000, fmt: dict | None = None):
        """fmt: an exclusive-mode plan (plan_exclusive); None = shared mode, 32-bit float at 48 kHz if possible."""
        if self.recording:
            raise RecorderError("Already recording.")
        if fmt is None:
            rate, ch = self.prober(device, rate)
            fmt = {"rate": rate, "channels": ch, "dtype": "float32", "subtype": "FLOAT", "bits": 32, "exclusive": False}
        rate, ch = fmt["rate"], fmt["channels"]
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path, self.rate, self.channels, self.format, self.device = path, rate, ch, dict(fmt), device
        self.frames = self.dropouts = self.clipped = self.received = 0
        self.peak, self._recent, self._error = 0.0, 0.0, None
        self.paused, self.pauses, self.envelope, self.latency = False, [], [], None
        self._t_first = self._t_last = None
        self._cb_first = self._cb_frames = self._kept = 0
        self._scale = FULL_SCALE[fmt["dtype"]]
        self._q = queue.Queue()
        partial = path.with_name(path.stem + ".partial.wav")
        self._file = sf.SoundFile(partial, "w", rate, ch, subtype=fmt["subtype"])
        self._writer = threading.Thread(target=self._write_loop, name="zv-recorder", daemon=True)
        self._writer.start()
        try:
            kw = {"extra_settings": sd.WasapiSettings(exclusive=True)} if fmt["exclusive"] else {}
            self.stream = self.stream_factory(device=device, channels=ch, samplerate=rate, dtype=fmt["dtype"],
                                              callback=self._cb, **kw)
            self.stream.start()
            self.latency = getattr(self.stream, "latency", None)
        except Exception as e:
            self._q.put(None); self._writer.join(); self._file.close()
            self.stream = None
            partial.unlink(missing_ok=True)          # nothing was recorded: leave no empty file behind
            raise RecorderError(f"Could not open the input device: {e}") from e
        self.started = time.perf_counter()

    def _cb(self, indata, frames, _time, status):
        if status and status.input_overflow:
            self.dropouts += 1
        now = time.perf_counter()                    # clock check: device frames vs time between callbacks
        if self._t_first is None:
            self._t_first, self._cb_first = now, len(indata)
        self._t_last = now
        self._cb_frames += len(indata)
        if not self.paused:
            self._kept += len(indata)                # frames that will be in the file (pause markers, clock)
        self._q.put((indata.copy(), self.paused))

    def pause(self):
        if self.recording and not self.paused:
            self.paused = True
            self.pauses.append(self.elapsed())

    def resume(self):
        if self.recording:
            self.paused = False

    def _write_loop(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            b, paused = item if isinstance(item, tuple) else (item, False)
            try:
                self.received += len(b)
                a = np.abs(b.astype(np.float32)) / self._scale if len(b) else np.zeros(1, np.float32)
                bp = float(a.max()) if len(b) else 0.0
                self._recent = max(self._recent, bp)          # the meter keeps working while paused
                for k in self._readers:
                    self._readers[k] = max(self._readers[k], bp)
                if paused:
                    continue
                self._file.write(b)                           # unconverted device samples
                self.frames += len(b)
                self.peak = max(self.peak, bp)
                self.clipped += int(np.count_nonzero(a >= CLIP))
                self.envelope.append(bp)
            except Exception as e:      # disk full etc.: reported on stop
                self._error = str(e)

    _readers: dict = {}

    def level_for(self, reader: str) -> float:
        """Like level() for an additional meter (e.g. the Recording Studio) without stealing the transport's peaks."""
        if reader not in self._readers:
            self._readers = {**self._readers, reader: self._recent}      # start from the latest peak
        v, self._readers[reader] = self._readers[reader], 0.0
        return v

    def level(self) -> float:
        """Current level for the meter: the loudest sample since the previous call (not the whole take)."""
        v, self._recent = self._recent, 0.0
        return v

    _kept = 0

    def elapsed(self) -> float:
        """Seconds of audio in the take (captured, not paused) - the file position of a pause marker."""
        return max(self.frames, self._kept) / self.rate if self.rate else 0.0

    def stop(self) -> dict:
        """Stop and finalise the file. Returns {path, frames, rate, channels, dropouts}."""
        if not self.recording:
            raise RecorderError("Not recording.")
        try:
            self.stream.stop(); self.stream.close()
        finally:
            self.stream = None
            self._q.put(None); self._writer.join(); self._file.close()
            self._recent = 0.0
        tmp =self.path.with_name(self.path.stem + ".partial.wav")
        if self._error:
            raise RecorderError(f"Recording failed: {self._error}")
        if self.frames == 0:
            tmp.unlink(missing_ok=True)
            raise RecorderError("Nothing was recorded.")
        tmp.replace(self.path)
        span = (self._t_last - self._t_first) if self._t_first is not None else 0.0
        drift = ((self._cb_frames - self._cb_first) / (span * self.rate) - 1) * 1e6 if span > 5 and self.rate else None
        res = {"path": str(self.path), "frames": self.frames, "rate": self.rate, "channels": self.channels,
               "dropouts": self.dropouts, "peak": self.peak, "clipped": self.clipped, "pauses": list(self.pauses),
               "exclusive": bool(self.format.get("exclusive")), "bits": self.format.get("bits"),
               "subtype": self.format.get("subtype"),
               "latency_ms": round(self.latency * 1000, 1) if isinstance(self.latency, (int, float)) else None,
               "drift_ppm": round(drift) if drift is not None else None}
        try:
            info = device_info(self.device) if self.device is not None else {}
        except Exception:
            info = {}
        side = {"raw": True, "processing": "none (unprocessed capture; never modified)",
                "mode": "WASAPI exclusive (Windows effects bypassed, settings unchanged)" if res["exclusive"]
                else "shared (Windows mixer; system/driver effects may apply)",
                "device": info.get("name"), "api": info.get("api"), "duration_s": round(self.frames / self.rate, 3),
                "created": time.strftime("%Y-%m-%d %H:%M:%S"), "system_settings_changed": False,
                **{k: v for k, v in res.items() if k != "path"}, "file": self.path.name,
                "peak_dbfs": round(20 * np.log10(max(self.peak, 1e-9)), 2)}
        try:
            self.path.with_name(self.path.stem + ".recording.json").write_text(json.dumps(side, indent=2),
                                                                                encoding="utf-8")
        except OSError:
            pass
        return res
