"""Phase 6P: the single-file Zero Voice project (`<name>.zvproj`), a versioned ZIP container. Pure Python, no Qt.

The container holds a saved project folder (project.json written by store.save, takes.json, takes, reports, ASR,
recordings and imports in audio\\, cleaned audio, renders) under relative paths, plus `zerovoice-container.json`
(format, version, and size + SHA-256 of every file). It never depends on audio outside itself.

- Audio is STORED (no recompression, bytes identical); JSON / text is deflated. Files are streamed in 1 MiB chunks,
  so memory use does not grow with project size; ZIP64 removes size limits.
- Save is atomic: written to a temporary file next to the target, re-opened and fully verified (every CRC, every
  size, the manifest), and only then moved over the existing project. A failed save leaves the previous file intact.
- Excluded by default: AI models / weights / embeddings (*.pt, *.safetensors, *.npy, ...), caches, partial files,
  the session lock, and voice-cloning references (voice_samples\\).
- Opening checks format and version, rejects unsafe names (absolute paths, drive letters, "..", links, duplicates,
  case-insensitive clashes) and verifies each file's size and SHA-256 while extracting into a fresh folder.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
import time
import zipfile
from pathlib import Path, PurePosixPath

FORMAT = "zerovoice.container"
VERSION = 1
MANIFEST = "zerovoice-container.json"
LOCK = ".zv_session.json"
CHUNK = 1 << 20
STORED_EXT = {".wav", ".flac", ".mp3", ".ogg", ".m4a", ".aac", ".opus", ".f32", ".png", ".jpg", ".zip"}
EXCLUDE_EXT = {".pt", ".pth", ".ckpt", ".safetensors", ".npy", ".npz", ".onnx", ".bin", ".partial", ".tmp", ".pyc"}
EXCLUDE_DIRS = {"cache", "__pycache__", ".git", "voice_samples", "models", "envs"}
EXCLUDE_NAMES = {LOCK, MANIFEST, "Thumbs.db", "desktop.ini"}


class ContainerError(Exception):
    pass


def included(rel: PurePosixPath) -> bool:
    parts = rel.parts
    return not (set(parts[:-1]) & EXCLUDE_DIRS or rel.suffix.lower() in EXCLUDE_EXT or rel.name in EXCLUDE_NAMES
                or rel.name.endswith(".partial.wav"))


def files_of(folder: Path) -> list[tuple[str, Path]]:
    out = []
    for dirpath, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if d not in EXCLUDE_DIRS and not Path(dirpath, d).is_symlink())
        for f in sorted(files):
            p = Path(dirpath, f)
            if p.is_symlink():
                continue
            rel = PurePosixPath(p.relative_to(folder).as_posix())
            if included(rel):
                out.append((str(rel), p))
    return out


def _hash_copy(src, dst=None, progress=None) -> str:
    h = hashlib.sha256()
    while True:
        b = src.read(CHUNK)
        if not b:
            return h.hexdigest()
        h.update(b)
        if dst is not None:
            dst.write(b)
        if progress:
            progress(len(b))


def pack(folder: Path, dst: Path, progress=None, meta: dict | None = None) -> dict:
    """Write `folder` into the container `dst` atomically. progress(done_bytes, total_bytes). Returns the manifest."""
    folder, dst = Path(folder), Path(dst)
    if not (folder / "project.json").is_file():
        raise ContainerError("Nothing to save: the project folder has no project.json.")
    files = files_of(folder)
    total = sum(p.stat().st_size for _, p in files) or 1
    done = [0]

    def tick(n):
        done[0] += n
        if progress:
            progress(done[0], total)
    tmp = dst.with_name(f".{dst.name}.saving-{os.getpid()}.tmp")
    entries = []
    try:
        dst.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp, "w", allowZip64=True) as z:
            for rel, p in files:
                comp = zipfile.ZIP_STORED if p.suffix.lower() in STORED_EXT else zipfile.ZIP_DEFLATED
                zi = zipfile.ZipInfo(rel, time.localtime(p.stat().st_mtime)[:6])
                zi.compress_type = comp
                zi.external_attr = (stat.S_IFREG | 0o644) << 16
                with open(p, "rb") as f, z.open(zi, "w", force_zip64=True) as out:
                    sha = _hash_copy(f, out, tick)
                st = p.stat()
                # mtime_ns: restored on opening, so results tied to a file (inspection audio_sig) stay valid
                entries.append({"path": rel, "size": st.st_size, "sha256": sha, "mtime_ns": st.st_mtime_ns})
            man = {"format": FORMAT, "version": VERSION, "app": "Zero Voice", "name": dst.stem,
                   "created": time.strftime("%Y-%m-%dT%H:%M:%S"), **(meta or {}), "files": entries}
            z.writestr(MANIFEST, json.dumps(man, indent=1), zipfile.ZIP_DEFLATED)
        verify(tmp)                                              # never replace a good project with a bad one
        os.replace(tmp, dst)
        return man
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _safe_name(name: str) -> PurePosixPath:
    if "\\" in name or name.startswith("/") or ":" in name or "\x00" in name:
        raise ContainerError(f"Unsafe path in project file: {name!r}")
    p = PurePosixPath(name)
    if not p.parts or any(x in ("", ".", "..") for x in p.parts):
        raise ContainerError(f"Unsafe path in project file: {name!r}")
    return p


def read_manifest(path: Path) -> dict:
    """Open checks without extracting: a ZIP, our format and version, safe and complete member list."""
    path = Path(path)
    if not path.is_file():
        raise ContainerError(f"{path.name} was not found.")
    if not zipfile.is_zipfile(path):
        raise ContainerError(f"{path.name} is not a Zero Voice project file (damaged or incomplete).")
    try:
        with zipfile.ZipFile(path) as z:
            names = z.namelist()
            if MANIFEST not in names:
                raise ContainerError(f"{path.name} is incomplete: no project manifest.")
            man = json.loads(z.read(MANIFEST).decode("utf-8"))
            infos = {i.filename: i for i in z.infolist()}
    except (zipfile.BadZipFile, OSError, ValueError, UnicodeDecodeError) as e:
        raise ContainerError(f"{path.name} is damaged: {e}") from e
    if man.get("format") != FORMAT:
        raise ContainerError(f"{path.name} is not a Zero Voice project file.")
    if not isinstance(man.get("version"), int) or man["version"] > VERSION:
        raise ContainerError(f"{path.name} was made by a newer Zero Voice (container v{man.get('version')}); "
                             "update the app to open it.")
    seen, folded = set(), set()
    for e in man.get("files", []):
        n = str(_safe_name(e["path"]))
        if n in seen or n.lower() in folded:
            raise ContainerError(f"Duplicate entry in project file: {n}")
        seen.add(n); folded.add(n.lower())
        i = infos.get(n)
        if i is None or i.file_size != e["size"]:
            raise ContainerError(f"{path.name} is incomplete or damaged ({n}).")
        if stat.S_ISLNK(i.external_attr >> 16):
            raise ContainerError(f"Links are not allowed in project files ({n}).")
    for n in names:                                          # nothing outside the manifest, nothing unsafe
        if n != MANIFEST and n not in seen and not n.endswith("/"):
            raise ContainerError(f"Unexpected entry in project file: {n!r}")
        if not n.endswith("/"):
            _safe_name(n)
    if "project.json" not in seen:
        raise ContainerError(f"{path.name} has no timeline (project.json).")
    return man


def verify(path: Path) -> dict:
    """Full check: manifest + every byte (size and SHA-256)."""
    man = read_manifest(path)
    with zipfile.ZipFile(path) as z:
        for e in man["files"]:
            try:
                with z.open(e["path"]) as f:
                    sha = _hash_copy(f)
            except (zipfile.BadZipFile, OSError) as x:
                raise ContainerError(f"{Path(path).name} is damaged ({e['path']}): {x}") from x
            if sha != e["sha256"]:
                raise ContainerError(f"{Path(path).name} is damaged ({e['path']} does not match its checksum).")
    return man


def extract(path: Path, dest: Path, progress=None) -> dict:
    """Extract into the NEW folder `dest` (must not exist), verifying every file; on any problem nothing is left."""
    path, dest = Path(path), Path(dest)
    man = read_manifest(path)
    if dest.exists():
        raise ContainerError(f"Working folder already exists: {dest}")
    total = sum(e["size"] for e in man["files"]) or 1
    done = [0]

    def tick(n):
        done[0] += n
        if progress:
            progress(done[0], total)
    part = dest.with_name(dest.name + ".opening")
    shutil.rmtree(part, ignore_errors=True)
    root = part.resolve()
    try:
        with zipfile.ZipFile(path) as z:
            for e in man["files"]:
                out = (part / _safe_name(e["path"])).resolve()
                if root not in out.parents:
                    raise ContainerError(f"Unsafe path in project file: {e['path']!r}")
                out.parent.mkdir(parents=True, exist_ok=True)
                with z.open(e["path"]) as f, open(out, "wb") as o:
                    sha = _hash_copy(f, o, tick)
                if sha != e["sha256"]:
                    raise ContainerError(f"{path.name} is damaged ({e['path']} does not match its checksum).")
                if isinstance(e.get("mtime_ns"), int) and e["mtime_ns"] > 0:
                    os.utime(out, ns=(e["mtime_ns"], e["mtime_ns"]))
        os.replace(part, dest)
        return man
    except zipfile.BadZipFile as x:
        shutil.rmtree(part, ignore_errors=True)
        raise ContainerError(f"{path.name} is damaged: {x}") from x
    except BaseException:
        shutil.rmtree(part, ignore_errors=True)
        raise
