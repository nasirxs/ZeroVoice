"""Save / open a project folder `<name>.zvproj` (ARCHITECTURE.md §3). Pure Python, no Qt.

project.json (versioned) = timeline (tracks, clips) + where every clip's audio lives + UI state (voice, style, script,
Voice Expert settings). takes.json (TakeStore, owned by the worker) is never written here.

- Audio referenced from outside the folder (imports, recordings) is COPIED into `audio\\` on save, so a project is
  self-contained; originals are never moved or modified. Files already inside the folder are referenced relatively.
- Clip sources are content-addressed (sha256 of the file), so a copied file keeps its key and the timeline is restored
  sample-exactly on open.
"""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

from .model import Project

FORMAT = "zerovoice.project"
FORMAT_VERSION = 1


class ProjectFileError(Exception):
    pass


def _rel(folder: Path, p: Path) -> str | None:
    try:
        return p.resolve().relative_to(folder.resolve()).as_posix()
    except ValueError:
        return None


def save(folder: Path, project: Project, key_paths: dict[str, str], state: dict | None = None) -> Path:
    """Write project.json into `folder` (created if needed). key_paths: source key -> current file path for every key
    used by a clip. Returns the project.json path. Raises ProjectFileError if a source file is missing."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    used = {k for t in project.tracks for c in t.clips for k in (c.source, c.raw_source) if k}   # 6N-B originals too
    known = {**dict(project.sources), **key_paths}
    sources = {}
    for key in sorted(used):
        src = known.get(key)
        if not src or not Path(src).is_file():
            raise ProjectFileError(f"The audio of a clip is missing ({src or key}); cannot save.")
        src = Path(src)
        rel = _rel(folder, src)
        if rel is None:                                  # outside the project: keep a copy inside
            dst = folder / "audio" / src.name
            if dst.exists() and not _same_file(dst, src):
                dst = folder / "audio" / f"{src.stem}_{key[:8]}{src.suffix}"
            if not dst.exists():
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_name(dst.name + ".partial")
                shutil.copy2(src, tmp)
                os.replace(tmp, dst)
            rel = dst.relative_to(folder).as_posix()
        sources[key] = rel
    tl = project.to_dict()
    tl["sources"] = sources
    data = {"format": FORMAT, "version": FORMAT_VERSION, "timeline": tl, "state": state or {}}
    out = folder / "project.json"
    tmp = out.with_suffix(".json.partial")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    os.replace(tmp, out)
    return out


def _same_file(a: Path, b: Path) -> bool:
    if a.stat().st_size != b.stat().st_size:
        return False
    from .sources import file_key
    return file_key(a) == file_key(b)


def load(folder: Path) -> tuple[Project, dict[str, str], dict]:
    """Read project.json -> (timeline with absolute source paths, {key: absolute path}, state)."""
    folder = Path(folder)
    f = folder / "project.json"
    if not f.is_file():
        raise ProjectFileError(f"{folder.name} has no project.json (not a saved Zero Voice project).")
    try:
        d = json.loads(f.read_text(encoding="utf-8"))
    except ValueError as e:
        raise ProjectFileError(f"project.json is damaged: {e}") from e
    if d.get("format") != FORMAT or d.get("version") != FORMAT_VERSION:
        raise ProjectFileError(f"Unsupported project format {d.get('format')} v{d.get('version')}.")
    tl = dict(d["timeline"])
    paths = {k: str(folder / rel) for k, rel in tl.get("sources", {}).items()}
    missing = [p for p in paths.values() if not Path(p).is_file()]
    if missing:
        raise ProjectFileError(f"Missing audio in the project: {', '.join(Path(m).name for m in missing[:5])}")
    tl["sources"] = paths
    return Project.from_dict(tl), paths, d.get("state") or {}
