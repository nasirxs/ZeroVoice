"""Pure edit operations (sample-exact). Each takes a Project and returns a new Project; nothing is mutated.

Ranges are half-open [a, b) in timeline samples. `tracks` is an iterable of track ids (None = all tracks).
Semantics (Audacity-like):
- split(t): clips crossing t become two clips (same audio, so the render is unchanged).
- delete(a, b): removes the range and ripples later material left by (b - a) on the affected tracks.
- cut = copy + delete. copy returns a Clipboard; paste(t) inserts it and ripples later material right.
- trim(a, b): keeps only the range on the affected tracks; positions are unchanged.
"""
from __future__ import annotations

from dataclasses import dataclass, replace

from .model import Clip, Project, Track, new_id


@dataclass(frozen=True)
class Clipboard:
    length: int
    tracks: tuple[tuple[str, tuple[Clip, ...]], ...]   # (source track id, clips positioned relative to 0)


def _ids(p: Project, tracks) -> set[str]:
    return {t.id for t in p.tracks} if tracks is None else set(tracks)


def _check(a: int, b: int):
    if not (0 <= a < b):
        raise ValueError(f"empty or invalid range {a}..{b}")


def _part(c: Clip, a: int, b: int) -> Clip | None:
    """The piece of clip c that lies in timeline range [a, b), as a new clip (or None)."""
    s, e = max(c.position, a), min(c.end, b)
    if s >= e:
        return None
    if s == c.position and e == c.end:
        return c
    return replace(c, src_in=c.src_in + (s - c.position), src_out=c.src_in + (e - c.position), position=s, id=new_id())


def _map(p: Project, tracks, fn) -> Project:
    ids = _ids(p, tracks)
    return p if not ids else type(p)(tracks=tuple(t.with_clips(fn(t)) if t.id in ids else t for t in p.tracks),
                                      sources=p.sources, sample_rate=p.sample_rate)


def split(p: Project, t: int, tracks=None) -> Project:
    def fn(tr: Track):
        out = []
        for c in tr.clips:
            if c.position < t < c.end:
                out += [_part(c, c.position, t), _part(c, t, c.end)]
            else:
                out.append(c)
        return out
    return _map(p, tracks, fn)


def delete(p: Project, a: int, b: int, tracks=None, ripple: bool = True) -> Project:
    _check(a, b)
    n = b - a

    def fn(tr: Track):
        out = []
        for c in tr.clips:
            left, right = _part(c, c.position, a), _part(c, b, c.end)
            if left:
                out.append(left)
            if right:
                out.append(replace(right, position=right.position - n) if ripple else right)
        return out
    return _map(p, tracks, fn)


def copy(p: Project, a: int, b: int, tracks=None) -> Clipboard:
    _check(a, b)
    ids = _ids(p, tracks)
    out = []
    for tr in p.tracks:
        if tr.id in ids:
            parts = [_part(c, a, b) for c in tr.clips]
            out.append((tr.id, tuple(replace(x, position=x.position - a, id=new_id()) for x in parts if x)))
    return Clipboard(length=b - a, tracks=tuple(out))


def cut(p: Project, a: int, b: int, tracks=None) -> tuple[Project, Clipboard]:
    return delete(p, a, b, tracks), copy(p, a, b, tracks)


def paste(p: Project, t: int, cb: Clipboard, tracks=None) -> Project:
    """Insert the clipboard at t. Targets: the same tracks it came from; or, for a single-track clipboard and a
    single target track, that track."""
    if t < 0:
        raise ValueError("negative paste position")
    if len(cb.tracks) == 1 and tracks is not None and len(set(tracks)) == 1:
        mapping = {next(iter(tracks)): cb.tracks[0][1]}
    else:
        mapping = {tid: clips for tid, clips in cb.tracks if any(tr.id == tid for tr in p.tracks)}
    p = split(p, t, mapping.keys())

    def fn(tr: Track):
        moved = [replace(c, position=c.position + cb.length) if c.position >= t else c for c in tr.clips]
        return moved + [replace(c, position=c.position + t, id=new_id()) for c in mapping[tr.id]]
    return _map(p, mapping.keys(), fn)


def trim(p: Project, a: int, b: int, tracks=None) -> Project:
    _check(a, b)
    return _map(p, tracks, lambda tr: [x for x in (_part(c, a, b) for c in tr.clips) if x])


def add_clip(p: Project, track_id: str, clip: Clip, path: str | None = None) -> Project:
    tr = p.track(track_id)
    p = p.with_track(tr.with_clips([*tr.clips, clip]))
    return p.with_source(clip.source, path) if path else p


def layout_voice(p: Project, track_id: str, items: list[dict], pause_s) -> Project:
    """Lay out generated units on a track exactly like the worker's assembly (presets.assemble): unit i starts after
    all earlier units plus one pause each, counted in native samples, then scaled to the timeline rate.
    items: [{"unit", "key", "native_len", "native_sr", "frames", "label"}] in unit order (missing units are skipped).
    pause_s: one pause, or {unit: pause after that unit} (Phase 6B per-sentence / paragraph pauses).
    """
    clips, pos = [], 0
    for k, it in enumerate(items):
        sr = it["native_sr"]
        if k:
            prev = items[k - 1]["unit"]
            pos += int((pause_s.get(prev, 0.0) if isinstance(pause_s, dict) else pause_s) * sr)
        start = int(round(pos * p.sample_rate / sr))
        clips.append(Clip(it["key"], 0, it["frames"], start, label=it["label"], id=f"unit{it['unit']}"))
        pos += it["native_len"]
    return p.with_track(p.track(track_id).with_clips(clips))


def apply_unit_takes(p: Project, track_id: str, changes: dict, pause,
                     unit_keys: dict | None = None) -> tuple[Project, list[int]]:
    """Apply per-unit take changes to a generated track WITHOUT rebuilding it, so the user's other edits survive.

    changes: {unit: {"key", "frames", "label"} or None (no usable take)}; pause: samples between units.
    - unit clip present (id "unit<i>", untouched by edits) + new take: replaced in place; later clips ripple by the
      length difference.
    - unit clip present + None: removed together with one pause; later clips ripple left.
    - no unit clip + new take: inserted after the previous unit's clip (+ pause); later clips ripple right.
    - the unit's clip was split/trimmed by the user (its id is gone but its audio is still on the track): skipped and
      reported, never duplicated or guessed.
    Returns (new project, skipped units).
    """
    tr = p.track(track_id)
    clips = list(tr.clips)
    skipped = []

    def pa(u: int) -> int:          # samples after unit u (pause may be one value or {unit: samples})
        return pause.get(u, 0) if isinstance(pause, dict) else pause

    def shift(after: int, delta: int, inclusive: bool = False):
        for i, c in enumerate(clips):
            if c.position > after or (inclusive and c.position == after):
                clips[i] = replace(c, position=max(0, c.position + delta))

    for u in sorted(changes):
        item = changes[u]
        cid = f"unit{u}"
        c = next((c for c in clips if c.id == cid), None)
        if c is not None:
            if item is None:
                clips.remove(c)
                shift(c.position, -(c.length + pa(u)))
            elif not (c.source == item["key"] and c.length == item["frames"]):
                i = clips.index(c)      # intact clip (trim/split give new ids): keep its position and gain
                clips[i] = Clip(item["key"], 0, item["frames"], c.position, gain=c.gain,
                                label=item.get("label", ""), id=cid)
                shift(c.position, item["frames"] - c.length)
            continue
        if item is None:
            continue
        keys = (unit_keys or {}).get(u, set())
        if any(c.source in keys for c in clips):
            skipped.append(u)
            continue
        prev = [c for c in clips if c.id.startswith("unit") and c.id[4:].isdigit() and int(c.id[4:]) < u]
        last = max(prev, key=lambda c: c.end) if prev else None
        pos = last.end + pa(int(last.id[4:])) if last else 0
        later = any(c.position >= pos for c in clips)
        shift(pos, item["frames"] + (pa(u) if later else 0), inclusive=True)
        clips.append(Clip(item["key"], 0, item["frames"], pos, label=item.get("label", ""), id=cid))
    return p.with_track(tr.with_clips(clips)), skipped
