"""Project session: New / Open / Open Recent / Save / Save As / Close, unsaved-changes prompts (M6).

Phase 6P: a project is ONE file, `<name>.zvproj` (project/container.py). While it is open it is extracted into a
private working folder (app/workspace.py); Save writes project.json there and packs the folder into the file
atomically (verified before the old file is replaced). Autosave keeps the working folder's project.json current;
after a crash the app offers to recover it. Legacy folder projects still open (and Save keeps saving them as
folders); Save As migrates them into a single file, leaving the original folder untouched.

The project folder is the generation project (`<name>.zvproj` with takes.json) when there is one, otherwise a folder
chosen on Save As. Opening restores the timeline sample-exactly (content-addressed sources), the takes (worker
project_info, adopted WITHOUT re-laying out the Voice track) and the UI state; the undo history starts empty.
"""
from __future__ import annotations

import json
import shutil
import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThreadPool, QTimer, Signal
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QProgressDialog

from ..project import container, store
from ..project.model import empty_project
from . import workspace as ws
from .generation import remap_path

MAX_RECENT = 8


class Session(QObject):
    changed = Signal()                  # folder / dirty state changed (window title, actions)
    _opened = Signal(object)

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.folder: Path | None = None   # working folder (private) or a legacy project folder (None = untitled)
        self.file: Path | None = None     # the single-file project (None = untitled or legacy folder)
        self._pending_file: Path | None = None
        self._recovered = False           # opened from a crash autosave: unsaved until saved
        self.loading = False
        self._saved_ui: dict = {}         # UI state (script, voice, style, Voice Expert) as last saved / opened
        self._opened.connect(self._finish_open)
        win.editor.undo.cleanChanged.connect(self._clean_changed)
        self._autosave = QTimer(self, interval=1000 * max(15, int(win.settings.get("project/autosave_s"))),
                                timeout=self.autosave)
        self._autosave.start()

    def attach_ui(self):
        """Called once the Voice & Script / Voice Expert panels exist: their edits count as unsaved changes."""
        w = self.win
        for sig in (w.script.textChanged, w.expert.changed, w.voice_combo.currentIndexChanged,
                    w.style_combo.currentIndexChanged):
            sig.connect(self._clean_changed)

    def _clean_changed(self, *_):
        try:
            self.changed.emit()
        except RuntimeError:      # emitted while the window is being destroyed
            pass

    # ---------- state ----------
    @property
    def dirty(self) -> bool:
        """Unsaved timeline edits / take decisions (undo stack) OR an edited script, voice, style or Voice Expert."""
        return self._recovered or not self.win.editor.undo.isClean() or self.ui_dirty()

    def ui_dirty(self) -> bool:
        cur, base = self.win.ui_state(), self._saved_ui
        if cur["script"].strip() != (base.get("script") or "").strip():
            return True
        if (cur.get("expert") or {}) != (base.get("expert") or {}):
            return True
        # voice/style only count once both are known (the lists fill when the engine is ready)
        return any(base.get(k) and cur.get(k) and cur[k] != base[k] for k in ("voice", "style"))

    def _mark_saved(self, state: dict | None = None):
        cur = self.win.ui_state()
        self._saved_ui = {**cur, **{k: v for k, v in (state or {}).items() if k in ("voice", "style") and v}}

    def current_folder(self) -> Path | None:
        gi = self.win.gen.info
        return self.folder or (Path(gi["project"]) if gi and gi.get("project") else None)

    def title(self) -> str:
        f = self.file or self.current_folder()
        name = f.stem if f and (self.file or not ws.inside(self.win.settings, f)) else "Untitled"
        return name + (" *" if self.dirty else "")

    def recent(self) -> list[str]:
        raw = self.win.settings.get("recent/projects")
        return [p for p in raw.split("|") if p] if raw else []

    def _add_recent(self, folder: Path):
        if ws.inside(self.win.settings, folder):            # never list a private working folder
            return
        items = [str(folder)] + [p for p in self.recent() if Path(p) != Path(folder)]
        self.win.settings.set("recent/projects", "|".join(items[:MAX_RECENT]))
        self.win.settings.set("paths/last_project_dir", str(Path(folder).parent))

    def _start_dir(self) -> str:
        d = self.win.settings.get("paths/last_project_dir")
        return d if d and Path(d).is_dir() else self.win.settings.get("paths/projects")

    def key_paths(self) -> dict[str, str]:
        """Source key -> file for everything the timeline may reference (imports, recordings, generated takes)."""
        out = dict(self.win.editor.project.sources)
        out.update({m["key"]: wav for wav, m in self.win.gen.media.items()})
        return out

    # ---------- prompts ----------
    def confirm_discard(self, what: str) -> bool:
        """True when it is OK to continue (saved, discarded or nothing to save)."""
        self.win.editor.finish_recording()      # a running recording becomes part of this project first
        if not self.dirty:
            return True
        r = QMessageBox.question(self.win, what, f"Save changes to {self.title().rstrip(' *')} first?",
                                 QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel, QMessageBox.Save)
        if r == QMessageBox.Save:
            return self.save()
        return r == QMessageBox.Discard

    # ---------- save ----------
    def save(self) -> bool:
        if self.file is not None:
            return self._save_container(self.file)
        f = self.current_folder()
        if f is None or ws.inside(self.win.settings, f):
            return self.save_as()
        return self._write(f)                     # a legacy folder project keeps saving as a folder

    def save_as(self, path: str | None = None) -> bool:
        """Save as ONE .zvproj file. A legacy folder (or an untitled generation) is copied into a private working
        folder first; the original folder is never changed."""
        if path is None:
            name = (self.file or self.current_folder() or Path("My Project")).stem
            name = "My Project" if ws.inside(self.win.settings, self.current_folder()) and not self.file else name
            path, _ = QFileDialog.getSaveFileName(self.win, "Save project as", str(Path(self._start_dir()) /
                                                  f"{name}.zvproj"), "Zero Voice project (*.zvproj)")
            if not path:
                return False
        dst = Path(path)
        if dst.suffix.lower() != ".zvproj":
            dst = dst.with_name(dst.name + ".zvproj")
        if any(p.is_file() for p in dst.parents):
            QMessageBox.warning(self.win, "Save as", "Choose a location outside the current project file.")
            return False
        if dst.is_dir():
            QMessageBox.warning(self.win, "Save as", f"{dst.name} is an existing project folder; it is never "
                                "overwritten. Choose another name.")
            return False
        src = self.current_folder()
        if src is not None and not ws.inside(self.win.settings, src):
            a, b = src.resolve(), dst.resolve()
            if a == b or a in b.parents:
                QMessageBox.warning(self.win, "Save as", "Choose a location outside the current project folder.")
                return False
        if src is not None and ws.inside(self.win.settings, src):
            work, remap = src, {}
        else:
            work = ws.new_folder(self.win.settings, dst.stem)
            remap = {}
            if src is not None and src.is_dir():
                shutil.copytree(src, work, ignore=shutil.ignore_patterns(container.LOCK, "*.partial"))
                remap = {str(src.resolve()): str(work.resolve())}
                if (work / "takes.json").is_file():
                    self.win.gen.adopt_folder(str(work))
            work.mkdir(parents=True, exist_ok=True)
        return self._save_container(dst, work, remap)

    def _progress(self, title: str, total_hint: int):
        """A modal progress dialog for large saves / loads (None for small ones)."""
        if total_hint < 32 * 1024 * 1024 or QApplication.instance() is None:
            return None, None
        dlg = QProgressDialog(title, None, 0, 1000, self.win)
        dlg.setWindowModality(Qt.WindowModal); dlg.setMinimumDuration(0); dlg.setAutoClose(False)
        dlg.setWindowTitle("Zero Voice"); dlg.show()

        def cb(done, total):
            dlg.setValue(int(1000 * done / max(1, total)))
            dlg.setLabelText(f"{title} {done / 1e6:,.0f} / {total / 1e6:,.0f} MB")
            QApplication.processEvents()
        return dlg, cb

    def _save_container(self, dst: Path, work: Path | None = None, remap: dict | None = None) -> bool:
        work = Path(work or self.current_folder())
        kp = self.key_paths()
        for old, new in (remap or {}).items():
            kp = {k: remap_path(p, old, new) for k, p in kp.items()}
        try:
            store.save(work, self.win.editor.project, kp, self.win.ui_state())
            size = sum(p.stat().st_size for _, p in container.files_of(work))
            dlg, cb = self._progress(f"Saving {dst.name}…", size)
            try:
                container.pack(work, dst, cb)
            finally:
                if dlg:
                    dlg.close()
        except (store.ProjectFileError, container.ContainerError, OSError) as e:
            QMessageBox.warning(self.win, "Save", f"{e}\n\nThe previously saved project file is unchanged.")
            return False
        self.folder, self.file, self._recovered = work, dst, False
        ws.write_lock(work, dst)
        self.win.editor.undo.setClean()
        self._mark_saved()
        self._add_recent(dst)
        self.win._log(f"Saved {dst.name}.")
        self.changed.emit()
        return True

    def autosave(self) -> bool:
        """Keep the private working folder's project.json current (crash recovery). Never writes the user's file."""
        w = self.win
        if not self.dirty or self.loading or w.gen.busy or getattr(w.editor.recorder, "recording", False):
            return False
        f = self.current_folder()
        if f is None:
            if not w.editor.project.length:
                return False
            f = ws.new_folder(w.settings, "Untitled")
            self.folder = f
        if not ws.inside(w.settings, f):
            return False                          # legacy folders are only written by an explicit Save
        try:
            store.save(f, w.editor.project, self.key_paths(), w.ui_state())
            ws.write_lock(f, self.file, autosaved=True)
        except (store.ProjectFileError, OSError) as e:
            w._log(f"Autosave skipped: {e}")
            return False
        return True

    def _write(self, folder: Path, remap: dict | None = None) -> bool:
        kp = self.key_paths()
        for old, new in (remap or {}).items():
            kp = {k: remap_path(p, old, new) for k, p in kp.items()}
        try:
            store.save(folder, self.win.editor.project, kp, self.win.ui_state())
        except (store.ProjectFileError, OSError) as e:
            QMessageBox.warning(self.win, "Save", str(e))
            return False
        self.folder = folder
        self.win.editor.undo.setClean()
        self._mark_saved()
        self._add_recent(folder)
        self.win._log(f"Saved {folder.name}.")
        self.changed.emit()
        return True

    # ---------- open / close ----------
    def open_dialog(self):
        if not self.confirm_discard("Open project"):
            return
        f, _ = QFileDialog.getOpenFileName(self.win, "Open project", self._start_dir(),
                                           "Zero Voice project (*.zvproj);;Older project folder (project.json takes.json)")
        if f:
            p = Path(f)
            self.open(str(p.parent if p.name in ("project.json", "takes.json") else p), confirmed=True)

    def _release(self):
        """Leave the current project: drop the session lock; remove a working folder that only holds a copy of a
        saved project file (its content is in the file). Untitled work is kept."""
        f = self.current_folder()
        if f is not None and ws.inside(self.win.settings, f):
            ws.clear_lock(f)
            if self.file is not None and Path(self.file).is_file():
                shutil.rmtree(f.parent if f.parent != ws.root(self.win.settings) else f, ignore_errors=True)
        self.file, self._recovered = None, False

    def open(self, folder: str, confirmed: bool = False):
        if self.loading or self.win.gen.busy:
            return
        self.win.editor.finish_recording()
        if not confirmed and not self.confirm_discard("Open project"):
            return
        if Path(folder).is_file():
            return self._open_container(Path(folder))
        folder = Path(folder)
        if not (folder / "project.json").is_file() and (folder / "takes.json").is_file():
            return self._open_generated(folder)
        try:
            project, paths, state = store.load(folder)
        except store.ProjectFileError as e:
            QMessageBox.warning(self.win, "Open project", str(e))
            return
        self.loading = True
        self.win._log(f"Opening {folder.name}…")
        cache = self.win.editor.sources

        def work():          # convert/verify every source in the background (cache hits are instant)
            try:
                keys = {k: cache.prepare(p) for k, p in paths.items()}
                self._opened.emit((folder, project, keys, state, None))
            except Exception as e:
                self._opened.emit((folder, project, None, state, str(e)))
        QThreadPool.globalInstance().start(work)

    def _open_container(self, path: Path):
        try:
            man = container.read_manifest(path)
        except container.ContainerError as e:
            QMessageBox.warning(self.win, "Open project", str(e))
            return
        work = ws.new_folder(self.win.settings, path.stem)
        dlg, cb = self._progress(f"Opening {path.name}…", sum(e["size"] for e in man["files"]))
        try:
            container.extract(path, work, cb)
        except (container.ContainerError, OSError) as e:
            QMessageBox.warning(self.win, "Open project", f"Could not open {path.name}: {e}")
            shutil.rmtree(work.parent, ignore_errors=True)
            return
        finally:
            if dlg:
                dlg.close()
        self._pending_file = path
        self.open(str(work), confirmed=True)

    def _finish_open(self, r):
        folder, project, keys, state, err = r
        self.loading = False
        file, self._pending_file = self._pending_file, None
        if err:
            QMessageBox.warning(self.win, "Open project", f"Could not open {folder.name}: {err}")
            return
        bad = [k for k, k2 in keys.items() if k != k2]
        if bad:      # a file changed on disk since saving: refuse rather than show different audio
            QMessageBox.warning(self.win, "Open project", f"{len(bad)} audio file(s) changed since the project was "
                                "saved; it was not opened.")
            return
        w = self.win
        self._release()
        w.editor.stop()
        w.editor.new_epoch()
        w.reset_generation()
        w.editor.set_project(project)
        w.editor.undo.clear()
        w.editor.undo.setClean()
        self.folder, self.file = folder, file
        self._recovered, self._pending_recovered = getattr(self, "_pending_recovered", False), False
        if ws.inside(w.settings, folder):
            ws.write_lock(folder, file)
        w.apply_ui_state(state)
        self._mark_saved(state)
        if (folder / "takes.json").is_file():
            w.gen.open_project(str(folder))
        self._add_recent(file or folder)
        w.editor.canvas.fit()
        w._log(f"Opened {(file or folder).name}.")
        self.changed.emit()

    def _open_generated(self, folder: Path):
        """A generated project that was never saved (no project.json, e.g. made before v0.1 or left by a crash): lay
        out its selected takes from takes.json."""
        try:
            t = json.loads((folder / "takes.json").read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            QMessageBox.warning(self.win, "Open project", f"takes.json is damaged: {e}")
            return
        w = self.win
        self._release()
        w.editor.stop()
        w.editor.new_epoch()
        w.reset_generation()
        w.editor.set_project(empty_project())
        w.editor.undo.clear()
        w.editor.undo.setClean()
        self.folder = folder
        st = {"voice": t.get("voice"), "style": t.get("preset"), "script": t.get("script", "")}
        w.apply_ui_state(st)
        self._mark_saved(st)
        w.gen.open_project(str(folder), adopt=False)
        self._add_recent(folder)
        w._log(f"Opened {folder.name} (generated project, not saved yet: the takes in use are laid out on the timeline).")
        self.changed.emit()

    def close(self) -> bool:
        if self.win.gen.busy:
            return False
        self.win.editor.finish_recording()
        if not self.confirm_discard("Close project"):
            return False
        w = self.win
        self._release()
        w.editor.stop()
        w.editor.new_epoch()
        w.reset_generation()
        w.editor.set_project(empty_project())
        w.editor.undo.clear()
        w.editor.undo.setClean()
        self.folder = None
        self._mark_saved()
        self.changed.emit()
        return True

    # ---------- crash recovery ----------
    def check_recovery(self) -> bool:
        """After an unexpected exit: offer the newest autosaved working folder. Declining keeps it on disk."""
        found = ws.orphans(self.win.settings)
        if not found:
            return False
        folder, d = found[0]
        when = time.strftime("%Y-%m-%d %H:%M", time.localtime(d["autosaved"]))
        name = Path(d["file"]).name if d.get("file") else "an untitled project"
        r = QMessageBox.question(self.win, "Recover project", f"Zero Voice did not close normally. Recover the "
                                 f"autosaved version of {name} from {when}?", QMessageBox.Yes | QMessageBox.No,
                                 QMessageBox.Yes)
        if r != QMessageBox.Yes:
            lock = folder / container.LOCK
            lock.replace(lock.with_name(".zv_session.declined.json"))
            return False
        return self.recover(folder, d)

    def recover(self, folder: Path, d: dict) -> bool:
        self._pending_file = Path(d["file"]) if d.get("file") else None
        self._pending_recovered = True          # unsaved until the user saves (the original file is untouched)
        self.open(str(folder), confirmed=True)
        return True


def stamp() -> str:
    return time.strftime("%Y%m%d_%H%M%S")
