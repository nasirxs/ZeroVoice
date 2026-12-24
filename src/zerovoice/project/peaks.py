"""Waveform peak pyramid: per-block min/max at block sizes 64, 256, 1024, ... samples (channels combined).
Built once per source in a background thread, reading the (memory-mapped) audio in chunks, so memory stays at
~1/16 of the source size. Below 64 samples per pixel the visible slice of the source itself is used.
"""
from __future__ import annotations

import numpy as np

BASE = 64
FACTOR = 4
CHUNK = BASE * 16384     # ~1M frames per read


def _minmax(a: np.ndarray):
    a = np.asarray(a)
    return (a.min(axis=1), a.max(axis=1)) if a.ndim == 2 else (a, a)


class Peaks:
    def __init__(self, audio: np.ndarray):
        self.audio = audio
        self.frames = n = len(audio)
        nb = -(-n // BASE)
        lo, hi = np.empty(nb, np.float32), np.empty(nb, np.float32)
        for s in range(0, n, CHUNK):
            mn, mx = _minmax(audio[s:s + CHUNK])
            k, i = len(mn), s // BASE
            full = k // BASE * BASE
            lo[i:i + full // BASE] = mn[:full].reshape(-1, BASE).min(axis=1)
            hi[i:i + full // BASE] = mx[:full].reshape(-1, BASE).max(axis=1)
            if k > full:
                lo[i + full // BASE], hi[i + full // BASE] = mn[full:].min(), mx[full:].max()
        self.levels: list[tuple[int, np.ndarray, np.ndarray]] = [(BASE, lo, hi)] if nb else []
        block = BASE
        while len(lo) >= 2 * FACTOR:
            m = len(lo) // FACTOR * FACTOR
            lo2, hi2 = lo[:m].reshape(-1, FACTOR).min(axis=1), hi[:m].reshape(-1, FACTOR).max(axis=1)
            if len(lo) > m:
                lo2, hi2 = np.append(lo2, lo[m:].min()), np.append(hi2, hi[m:].max())
            block *= FACTOR
            lo, hi = lo2, hi2
            self.levels.append((block, lo, hi))

    def envelope(self, s0: float, spp: float, width: int) -> tuple[np.ndarray, np.ndarray]:
        """Min/max per pixel for `width` pixels starting at source frame s0 with `spp` frames per pixel."""
        mn = np.zeros(width, np.float32)
        mx = np.zeros(width, np.float32)
        if not self.frames or width <= 0:
            return mn, mx
        edges = np.clip((s0 + np.arange(width + 1) * spp).astype(np.int64), 0, self.frames)
        block, lo, hi = 1, None, None
        for b, l, h in self.levels:
            if b <= spp:
                block, lo, hi = b, l, h
        size = self.frames if block == 1 else len(lo)
        starts = np.minimum(edges[:-1] // block, size)
        ends = np.maximum(-(-edges[1:] // block), starts + 1)   # ceil: a pixel includes its last partial block
        valid = starts < size
        if valid.any():
            st, en = starts[valid], np.minimum(ends[valid], size)
            o, z = int(st[0]), int(en.max())                    # work on the visible slice only
            if block == 1:
                lo_s, hi_s = _minmax(self.audio[o:z])
            else:
                lo_s, hi_s = lo[o:z], hi[o:z]
            mn[valid] = _span_reduce(np.minimum, lo_s, st - o, en - o)
            mx[valid] = _span_reduce(np.maximum, hi_s, st - o, en - o)
        return mn, mx


def _span_reduce(op, arr, starts, ends):
    """op over arr[starts[i]:ends[i]] for every i (starts < ends <= len(arr)), vectorised: reduceat over interleaved
    (start, end) indices returns the wanted spans at even positions; one sentinel makes index len(arr) valid."""
    ext = np.append(arr, arr[-1])
    inter = np.empty(2 * len(starts), dtype=np.int64)
    inter[0::2], inter[1::2] = starts, ends
    return op.reduceat(ext, inter)[0::2]
