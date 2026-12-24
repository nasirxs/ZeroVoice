"""Phase 6J-A: section-based full-video narration (pure timeline operations + section snapshots; no Qt).

A section is made in its own Zero Voice project (or is exported audio). Adding it to a master project copies its
audible clips (positions kept relative to each other, so its pauses and edits stay) after the current end plus a
gap, and stores a snapshot of its script, takes, inspection results and measured words (Section.meta) for the
metadata export. Sections can be reordered, replaced by a corrected version (later material moves by the length
change; nothing is regenerated) and removed — each one undoable step in the editor. Membership follows the clip's
source key, so moving / splitting / trimming / cleaning a clip keeps it in its section. No limits on count or length.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from .model import SR, Clip, Project, Section, Track, new_id


class SectionError(ValueError):
    pass


def spans(p: Project) -> list[tuple[Section, int | None, int | None]]:
    """(section, start, end) in timeline order (sections without clips last, start None)."""
    out = []
    for s in p.sections:
        cl = [c for t in p.tracks for c in t.clips if s.owns(c)]
        out.append((s, min((c.position for c in cl), default=None), max((c.end for c in cl), default=None)))
    return sorted(out, key=lambda x: (x[1] is None, x[1] or 0))


def _owner(p: Project, c: Clip) -> Section | None:
    return next((s for s in p.sections if s.owns(c)), None)


def _shift(c: Clip, d: int) -> Clip:
    return replace(c, position=c.position + d)


def append(p: Project, part: Project, section: Section, gap: int = SR, at: int | None = None) -> Project:
    """Add `part`'s audible clips as `section` at `at` (default: end of the timeline + gap; 0 when empty)."""
    if any(s.id == section.id for s in p.sections):
        raise SectionError(f"Section id {section.id} already exists.")
    solo = any(t.solo for t in part.tracks)
    tracks = [t for t in part.tracks if t.clips and not t.mute and (t.solo or not solo)]
    if not tracks:
        raise SectionError("The section has no audible audio.")
    first = min(c.position for t in tracks for c in t.clips)
    at = (p.length + gap if p.length else 0) if at is None else at
    out = list(p.tracks)
    for t in tracks:
        i = next((k for k, x in enumerate(out) if x.name == t.name), None)
        if i is None:
            out.append(Track(t.name, gain_db=t.gain_db, pan=t.pan)); i = len(out) - 1
        add = tuple(replace(c, id=new_id(), position=c.position - first + at) for c in t.clips)
        out[i] = out[i].with_clips(out[i].clips + add)
    keys = tuple(sorted({k for t in tracks for c in t.clips for k in (c.source, c.raw_source) if k}))
    srcs = dict(p.sources)
    for k, path in part.sources:
        if k in keys:
            srcs.setdefault(k, path)
    return replace(p, tracks=tuple(out), sources=tuple(srcs.items()),
                   sections=p.sections + (replace(section, keys=keys),))


def reorder(p: Project, order: list[str]) -> Project:
    """Lay sections out in `order` (ids), keeping each section's internal layout and the gap that followed it.
    Clips that belong to no section stay where they are."""
    sp = [x for x in spans(p) if x[1] is not None]
    if sorted(order) != sorted(s.id for s, _, _ in sp):
        raise SectionError("The new order must list every section that has audio once.")
    gaps = {s.id: (sp[i + 1][1] - e if i + 1 < len(sp) else None) for i, (s, _, e) in enumerate(sp)}
    gaps[sp[-1][0].id] = gaps[sp[-2][0].id] if len(sp) > 1 else SR    # a section moved off the end: its neighbour's gap
    by = {s.id: (s, a, b) for s, a, b in sp}
    pos, delta = sp[0][1], {}
    for sid in order:
        s, a, b = by[sid]
        delta[sid] = pos - a
        pos += (b - a) + gaps[sid]
    tracks = []
    for t in p.tracks:
        cl = []
        for c in t.clips:
            o = _owner(p, c)
            cl.append(_shift(c, delta[o.id]) if o and o.id in delta else c)
        tracks.append(t.with_clips(tuple(sorted(cl, key=lambda c: c.position))))
    return replace(p, tracks=tuple(tracks))


def remove(p: Project, sid: str) -> Project:
    """Delete a section's clips; material after it moves left so no hole is left (its following gap goes too)."""
    sp = spans(p)
    i = next((k for k, x in enumerate(sp) if x[0].id == sid), None)
    if i is None:
        raise SectionError("Unknown section.")
    s, a, _ = sp[i]
    nxt = next((x[1] for x in sp[i + 1:] if x[1] is not None), None)
    d = (nxt - a) if (a is not None and nxt is not None) else 0
    tracks = tuple(t.with_clips(tuple(_shift(c, -d) if c.position >= (nxt or 0) and d else c
                                      for c in t.clips if not s.owns(c))) for t in p.tracks)
    return replace(p, tracks=tracks, sections=tuple(x for x in p.sections if x.id != sid))


def replace_section(p: Project, sid: str, part: Project, new: Section) -> Project:
    """Swap in a corrected version of a section at the same start; later material moves by the length change."""
    sp = {s.id: (s, a, b) for s, a, b in spans(p)}
    if sid not in sp:
        raise SectionError("Unknown section.")
    old, a, b = sp[sid]
    if a is None:
        raise SectionError("The section has no audio on the timeline.")
    base = replace(p, tracks=tuple(t.with_clips(tuple(c for c in t.clips if not old.owns(c))) for t in p.tracks),
                   sections=tuple(x for x in p.sections if x.id != sid))
    keep = replace(new, id=old.id, title=old.title, chapter=old.chapter, chapter_title=old.chapter_title)
    probe = append(base, part, keep, at=a)
    added = probe.sections[-1]
    new_end = max(c.end for t in probe.tracks for c in t.clips if added.owns(c))
    d = new_end - b
    tracks = tuple(t.with_clips(tuple(_shift(c, d) if (not added.owns(c) and c.position >= b) else c
                                      for c in t.clips)) for t in probe.tracks)
    order = [x.id for x in p.sections]
    secs = sorted(probe.sections, key=lambda x: order.index(x.id))
    return replace(probe, tracks=tracks, sections=tuple(secs))


def edit(p: Project, sid: str, **kw) -> Project:
    """Title / chapter / chapter_title of a section (metadata only)."""
    if sid not in {s.id for s in p.sections}:
        raise SectionError("Unknown section.")
    return replace(p, sections=tuple(replace(s, **kw) if s.id == sid else s for s in p.sections))


def next_id(p: Project) -> str:
    n = 1 + max((int(s.id[3:]) for s in p.sections if s.id[:3] == "SEC" and s.id[3:].isdigit()), default=0)
    return f"SEC{n:03d}"


# ---------------- snapshots (what the metadata export needs from the section's own project) ----------------
def _sha(path: Path) -> str:
    from ..metadata import file_sha256             # one shared implementation (6R-B)
    return file_sha256(path)


def snapshot_project(folder: Path, part: Project, cache, origin: Path | None = None) -> dict:
    """Script, takes (+ inspection), measured words and source kinds of a section project. `cache.prepare` gives the
    same content keys as the timeline uses."""
    from ..metadata import source_kind
    folder = Path(folder)
    used = {k for t in part.tracks for c in t.clips for k in (c.source, c.raw_source) if k}
    info, km = {}, {}
    tj = folder / "takes.json"
    if tj.is_file():
        d = json.loads(tj.read_text(encoding="utf-8"))
        info = {k: d.get(k) for k in ("script", "voice", "preset", "unit")}
        info["units"] = [{k: u.get(k) for k in ("index", "text", "selected", "approved", "voice")} |
                         {"takes": [{k: t.get(k) for k in ("id", "wav", "inspection", "status")}
                                    for t in u.get("takes") or []]} for u in d.get("units") or []]
        takes = {t["id"]: (u["index"], t) for u in d.get("units") or [] for t in u.get("takes") or []}
        files = [f for f in (folder / "takes").rglob("*.wav")] if (folder / "takes").is_dir() else []
        for f in files:
            tid = next((i for i in takes if f.stem == i or f.stem.startswith(i + ".")), None)
            if tid is None:
                continue
            key = cache.prepare(f)
            if key not in used:
                continue
            ui, t = takes[tid]
            import soundfile as sf
            inf = sf.info(str(f))
            e = {"unit": ui, "take": tid, "processed": f.parent.name == "fx", "frames": cache.frames(key),
                 "native_s": inf.frames / inf.samplerate}
            asr = folder / "asr" / (Path(t["wav"]).name + ".asr.json")
            if not e["processed"] and asr.is_file():
                a = json.loads(asr.read_text(encoding="utf-8"))
                e["words"], e["asr_s"] = a.get("words") or [], a.get("duration")
            km[key] = e
    kinds = {k: source_kind(path) for k, path in part.sources if k in used and k not in km}
    o = Path(origin) if origin else None
    return {"info": info, "key_map": km, "kinds": kinds,
            "origin": {"name": (o or folder).stem, "file": (o or folder).name, "path": str(o) if o else None,
                       "sha256": _sha(o) if o and o.is_file() else None}}


def snapshot_audio(path: Path, key: str, frames: int) -> dict:
    """Exported audio as a section. If its Zero Voice metadata JSON sits next to it and belongs to exactly this file
    (same SHA-256), its text and measured words are kept (status derived); otherwise text is unavailable."""
    from .. import metadata as M
    path = Path(path)
    sha = _sha(path)
    side = path.with_suffix(".json")
    info, km = {}, {key: {"unit": 0, "take": "audio", "frames": frames, "processed": False}}
    try:
        d = json.loads(side.read_text(encoding="utf-8")) if side.is_file() else None
    except ValueError:
        d = None
    if d and d.get("schema") == M.SCHEMA and (d.get("audio") or {}).get("sha256") == sha:
        sr = d["timeline"]["positions_rate"]
        text = " ".join(s["text"] for s in d["segments"] if s.get("text") and s.get("text_status") != "unavailable")
        words = [{"word": w["word"], "start": w["start"] / sr, "end": w["end"] / sr, "probability": w.get("probability")}
                 for s in d["segments"] if s.get("word_status") in ("verified", "derived") for w in s["words"]]
        info = {"script": text, "units": [{"index": 0, "text": text, "selected": "audio", "approved": "audio",
                                           "takes": [{"id": "audio", "inspection": None}]}]}
        km[key].update(words=words, asr_s=frames / SR, native_s=frames / SR, from_metadata=True)
    else:
        km = {}
    return {"info": info, "key_map": km, "kinds": {} if km else {key: "import"},
            "origin": {"name": path.stem, "file": path.name, "sha256": sha, "metadata": bool(km)}}
