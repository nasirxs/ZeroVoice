"""Render a project (or any window of it) to a stereo float32 buffer. Overlapping clips sum."""
from __future__ import annotations

import numpy as np

from .model import Project


def track_gains(tr) -> tuple[float, float]:
    """(left, right) linear gain of a track: fader (dB) x balance pan (centre = 1.0 / 1.0)."""
    g = 10.0 ** (tr.gain_db / 20.0)
    return g * min(1.0, 1.0 - tr.pan), g * min(1.0, 1.0 + tr.pan)


def audible(p: Project):
    """Tracks that sound: not muted, and soloed if any track is soloed."""
    solo = any(t.solo for t in p.tracks)
    return [t for t in p.tracks if not t.mute and (t.solo or not solo)]


def render(p: Project, start: int, n: int, audio) -> np.ndarray:
    """Samples [start, start+n) of the mix as (n, 2) float32. `audio(key)` returns a source as (frames, 2) float32.
    Track mute/solo/gain/pan apply; with every track at its defaults the result is identical to a plain sum."""
    out = np.zeros((n, 2), dtype=np.float32)
    end = start + n
    for tr in audible(p):
        if tr.mixed:
            buf = render(Project(tracks=(type(tr)(tr.name, tr.clips, tr.id),), sources=p.sources), start, n, audio)
            out += buf * np.asarray(track_gains(tr), dtype=np.float32)
            continue
        for c in tr.clips:
            s, e = max(c.position, start), min(c.end, end)
            if s >= e:
                continue
            src = audio(c.source)
            seg = src[c.src_in + (s - c.position): c.src_in + (e - c.position)]
            if c.gain == 1.0:
                out[s - start: s - start + len(seg)] += seg
            else:
                out[s - start: s - start + len(seg)] += seg * np.float32(c.gain)
    return out


