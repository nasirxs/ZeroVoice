"""Immutable, non-destructive project model. Positions and lengths are integer samples at the timeline rate (48 kHz).

A clip plays source frames [src_in, src_out) starting at timeline sample `position`. Edits build new objects and never
touch source audio, so an undo snapshot is just a reference to the previous Project.
"""
from __future__ import annotations

import uuid
from typing import ClassVar
from dataclasses import dataclass, field, replace

SR = 48000
VERSION = 1


def new_id() -> str:
    return uuid.uuid4().hex[:10]


@dataclass(frozen=True)
class Clip:
    source: str           # SourceCache key (48 kHz float32 copy; original file untouched)
    src_in: int
    src_out: int
    position: int
    gain: float = 1.0
    label: str = ""
    id: str = field(default_factory=new_id)
    raw_source: str = ""  # 6N-B: the original source when `source` is a cleaned copy ("" = not cleaned)
    clean: str = ""       # 6N-B: cleanup settings (JSON) that made `source` from `raw_source`

    def __post_init__(self):
        if not (0 <= self.src_in < self.src_out) or self.position < 0:
            raise ValueError(f"invalid clip span {self.src_in}..{self.src_out} at {self.position}")

    @property
    def length(self) -> int:
        return self.src_out - self.src_in

    @property
    def end(self) -> int:
        return self.position + self.length

    def to_dict(self) -> dict:
        d = {"id": self.id, "source": self.source, "src_in": self.src_in, "src_out": self.src_out,
             "position": self.position, "gain": self.gain, "label": self.label}
        if self.raw_source:                         # written only when cleaned: older files stay identical
            d["raw_source"], d["clean"] = self.raw_source, self.clean
        return d


@dataclass(frozen=True)
class Track:
    name: str
    clips: tuple[Clip, ...] = ()
    id: str = field(default_factory=new_id)
    gain_db: float = 0.0          # track fader (mix only; sources are never changed)
    pan: float = 0.0              # -1 left … +1 right (balance law: the centre is unity, so defaults are bit-identical)
    mute: bool = False
    solo: bool = False

    MIX_DEFAULTS: ClassVar[dict] = {"gain_db": 0.0, "pan": 0.0, "mute": False, "solo": False}

    @property
    def mixed(self) -> bool:
        return self.gain_db != 0.0 or self.pan != 0.0

    @property
    def end(self) -> int:
        return max((c.end for c in self.clips), default=0)

    def with_clips(self, clips) -> "Track":
        return replace(self, clips=tuple(sorted(clips, key=lambda c: (c.position, c.id))))

    def to_dict(self) -> dict:
        d = {"id": self.id, "name": self.name, "clips": [c.to_dict() for c in self.clips]}
        for k, v in self.MIX_DEFAULTS.items():       # written only when set: older files stay identical
            if getattr(self, k) != v:
                d[k] = getattr(self, k)
        return d


@dataclass(frozen=True)
class Section:
    """6J-A: a named part of a full video narration (made in its own project or imported audio). Its clips are the
    clips whose source (or cleaned clip's raw_source) is in `keys`, so moving / splitting / trimming keeps them in it.
    `meta` (JSON) is a snapshot of the part's script, takes, inspection and measured words for the metadata export."""
    id: str
    title: str
    keys: tuple[str, ...] = ()
    chapter: bool = False
    chapter_title: str = ""
    meta: str = ""

    def to_dict(self) -> dict:
        return {"id": self.id, "title": self.title, "keys": list(self.keys), "chapter": self.chapter,
                "chapter_title": self.chapter_title, "meta": self.meta}

    def owns(self, c: "Clip") -> bool:
        return c.source in self.keys or (bool(c.raw_source) and c.raw_source in self.keys)


@dataclass(frozen=True)
class Project:
    tracks: tuple[Track, ...]
    sources: tuple[tuple[str, str], ...] = ()   # (cache key, original path) pairs
    sample_rate: int = SR
    sections: tuple[Section, ...] = ()          # 6J-A sections of a full video narration (optional)

    @property
    def length(self) -> int:
        return max((t.end for t in self.tracks), default=0)

    def track(self, tid: str) -> Track:
        return next(t for t in self.tracks if t.id == tid)

    def with_track(self, track: Track) -> "Project":
        return replace(self, tracks=tuple(track if t.id == track.id else t for t in self.tracks))

    def with_source(self, key: str, path: str) -> "Project":
        if any(k == key for k, _ in self.sources):
            return self
        return replace(self, sources=(*self.sources, (key, path)))

    def to_dict(self) -> dict:
        d = {"version": VERSION, "sample_rate": self.sample_rate, "tracks": [t.to_dict() for t in self.tracks],
             "sources": {k: p for k, p in self.sources}}
        if self.sections:
            d["sections"] = [x.to_dict() for x in self.sections]
        return d

    @staticmethod
    def from_dict(d: dict) -> "Project":
        if d.get("version") != VERSION:
            raise ValueError(f"unsupported project version {d.get('version')}")
        tracks = tuple(Track(name=t["name"], id=t["id"], clips=tuple(Clip(**c) for c in t["clips"]),
                             **{k: type(v)(t[k]) for k, v in Track.MIX_DEFAULTS.items() if k in t}) for t in d["tracks"])
        secs = tuple(Section(**{**x, "keys": tuple(x.get("keys") or ())}) for x in d.get("sections") or ())
        return Project(tracks=tracks, sources=tuple(d.get("sources", {}).items()), sample_rate=d["sample_rate"],
                       sections=secs)


def empty_project() -> Project:
    return Project(tracks=(Track("Voice"), Track("Recording / Import")))
