"""Phase 6J-A: Sections & Chapters dialog — assemble a full video narration from separately made parts.

Add a saved Zero Voice project (or exported audio) as a section, reorder, replace with a corrected version, remove,
title it and mark chapter starts. Every change is one undo step; nothing is generated and no audio file changes.
"""
from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThreadPool, Signal
from PySide6.QtWidgets import (QDialog, QDoubleSpinBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
                               QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout)

from ... import metadata as M
from ...project import container, sections as S, store
from ...project.model import SR, Clip, Project, Section, Track
from .. import workspace as ws

AUDIO = "Audio (*.wav *.flac *.mp3 *.m4a *.ogg *.aac)"


def load_part(path: Path, settings, cache) -> tuple[Project, dict, str]:
    """(section timeline, snapshot, title) from a .zvproj file / project folder / audio file. Runs off the UI thread."""
    path = Path(path)
    if path.suffix.lower() == ".zvproj" or (path.is_dir() and (path / "project.json").is_file()):
        folder, origin = path, path
        if path.is_file():
            folder = ws.new_folder(settings, path.stem)          # private copy: the section's file is never changed
            container.extract(path, folder)
        elif path.name == "project.json":
            folder = origin = path.parent
        part, _, _ = store.load(folder)
        for _k, p in part.sources:
            cache.prepare(p)
        return part, S.snapshot_project(folder, part, cache, origin), path.stem.replace("_", " ")
    if path.is_dir():
        raise S.SectionError(f"{path.name} has no saved timeline (project.json): open it and Save it first.")
    key = cache.prepare(path)
    frames = cache.frames(key)
    part = Project((Track("Voice", (Clip(key, 0, frames, 0, label=path.stem),)),), sources=((key, str(path)),))
    return part, S.snapshot_audio(path, key, frames), path.stem.replace("_", " ")


class _Loader(QObject):
    done = Signal(object)


class SectionsDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.win, self.ed = win, win.editor
        self.setWindowTitle("Sections & Chapters")
        self.resize(720, 460)
        v = QVBoxLayout(self)
        v.addWidget(QLabel("Make each part in its own project, then add it here. The full narration, its subtitles, "
                           "metadata and YouTube chapters are timed from the final exported audio."))
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Section", "Start", "Length", "Chapter", "Chapter title"])
        self.table.verticalHeader().setVisible(False)
        self.table.itemChanged.connect(self._edited)
        v.addWidget(self.table, 1)
        grid = QGridLayout(); self.b = {}
        for n, (k, label, tip) in enumerate((
                ("add", "Add Project…", "Add a saved Zero Voice project (.zvproj) after the end of the timeline."),
                ("audio", "Add Audio…", "Add exported audio; its Zero Voice metadata JSON is used when it matches."),
                ("replace", "Replace from Project…", "Swap in a corrected version of the selected section at the same "
                                                     "place; later parts move by the length change."),
                ("up", "Move Up", "Play this section earlier (its pauses and edits move with it)."),
                ("down", "Move Down", "Play this section later."),
                ("remove", "Remove", "Remove the section's clips from the timeline (files are not deleted)."))):
            b = QPushButton(label); b.setToolTip(tip); b.clicked.connect(lambda _=False, k=k: self._do(k))
            self.b[k] = b; grid.addWidget(b, n // 3, n % 3)
        v.addLayout(grid)
        row = QHBoxLayout()
        self.gap = QDoubleSpinBox(); self.gap.setRange(0.0, 60.0); self.gap.setSingleStep(0.25); self.gap.setSuffix(" s")
        self.gap.setValue(float(win.settings.get("sections/gap_s")))
        self.gap.valueChanged.connect(lambda x: win.settings.set("sections/gap_s", x))
        row.addWidget(QLabel("Pause before an added section")); row.addWidget(self.gap); row.addStretch(1)
        v.addLayout(row)
        self.preview = QLabel(); self.preview.setWordWrap(True)
        self.preview.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.preview)
        close = QPushButton("Close"); close.clicked.connect(self.accept); v.addWidget(close, 0, Qt.AlignRight)
        self._loader = _Loader(); self._loader.done.connect(self._loaded)
        self.refresh()

    # ---------- view ----------
    def rows(self):
        return S.spans(self.ed.project)

    def refresh(self):
        self.table.blockSignals(True)
        sp = self.rows()
        self.table.setRowCount(len(sp))
        for r, (s, a, b) in enumerate(sp):
            vals = [s.title, "—" if a is None else f"{a / SR:,.3f} s", "—" if a is None else f"{(b - a) / SR:,.3f} s",
                    None, s.chapter_title]
            for c, val in enumerate(vals):
                it = QTableWidgetItem("" if val is None else val)
                it.setData(Qt.UserRole, s.id)
                if c in (1, 2):
                    it.setFlags(it.flags() & ~Qt.ItemIsEditable)
                if c == 3:
                    it.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                    it.setCheckState(Qt.Checked if s.chapter else Qt.Unchecked)
                self.table.setItem(r, c, it)
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)
        rows = [{"id": s.id, "title": s.title, "chapter": s.chapter, "chapter_title": s.chapter_title or s.title,
                 "start": a} for s, a, _ in sp]
        ch, warn = M.chapters(rows, self.ed.project.length, SR)
        self.preview.setText(("<b>YouTube chapters (timeline; final values come from the exported audio):</b><br>"
                              + "<br>".join(f"{c['timestamp']} {c['title']}" for c in ch)
                              + ("<br>⚠ " + "<br>⚠ ".join(warn) if warn else "")) if ch else
                             "Tick “Chapter” on the sections that start a YouTube chapter (not every sentence).")

    def current(self) -> str | None:
        it = self.table.item(self.table.currentRow(), 0) if self.table.currentRow() >= 0 else None
        return it.data(Qt.UserRole) if it else None

    def _apply(self, text, p, select=None):
        self.ed.apply(text, p)
        self.refresh()
        if select:
            for r in range(self.table.rowCount()):
                if self.table.item(r, 0).data(Qt.UserRole) == select:
                    self.table.selectRow(r)

    def _edited(self, it):
        sid, c = it.data(Qt.UserRole), it.column()
        kw = {0: {"title": it.text().strip() or "Untitled"}, 3: {"chapter": it.checkState() == Qt.Checked},
              4: {"chapter_title": it.text().strip()}}.get(c)
        if kw:
            self._apply("Edit section", S.edit(self.ed.project, sid, **kw), sid)

    # ---------- commands ----------
    def _do(self, op):
        sid = self.current()
        try:
            if op in ("add", "audio", "replace"):
                if op == "replace" and not sid:
                    return
                flt = "Zero Voice project (*.zvproj)" if op != "audio" else AUDIO
                f, _ = QFileDialog.getOpenFileName(self, "Choose a section", self.win.session._start_dir(), flt)
                if f:
                    self.load(f, op, sid)
            elif op in ("up", "down") and sid:
                order = [s.id for s, a, _ in self.rows() if a is not None]
                i = order.index(sid); j = i - 1 if op == "up" else i + 1
                if 0 <= j < len(order):
                    order[i], order[j] = order[j], order[i]
                    self._apply("Move section", S.reorder(self.ed.project, order), sid)
            elif op == "remove" and sid:
                s = next(x for x in self.ed.project.sections if x.id == sid)
                if QMessageBox.question(self, "Remove section", f"Remove '{s.title}' from the timeline?\nNo file is "
                                        "deleted, and Undo brings it back.") == QMessageBox.Yes:
                    self._apply("Remove section", S.remove(self.ed.project, sid))
        except S.SectionError as e:
            QMessageBox.warning(self, "Sections", str(e))

    def load(self, path, op="add", sid=None):
        """Prepare in the background (extract, convert, snapshot), then add / replace as one undo step."""
        w, cache, settings = self.win, self.ed.sources, self.win.settings
        w._busy_meter(True, f"Preparing {Path(path).name}…")
        for b in self.b.values():
            b.setEnabled(False)
        epoch = self.ed._epoch

        def work():
            try:
                self._loader.done.emit((op, sid, epoch, *load_part(Path(path), settings, cache), None))
            except Exception as e:
                self._loader.done.emit((op, sid, epoch, None, None, None, str(e) or type(e).__name__))
        QThreadPool.globalInstance().start(work)

    def _loaded(self, r):
        op, sid, epoch, part, snap, title, err = r
        self.win._busy_meter(False)
        for b in self.b.values():
            b.setEnabled(True)
        if err or epoch != self.ed._epoch:
            QMessageBox.warning(self, "Sections", err or "The project was closed meanwhile; nothing was added.")
            return
        meta = json.dumps(snap)
        try:
            if op == "replace":
                p = S.replace_section(self.ed.project, sid, part, Section(sid, title, meta=meta))
                self._apply("Replace section", p, sid)
            else:
                new = S.next_id(self.ed.project)
                p = S.append(self.ed.project, part, Section(new, title, meta=meta), round(self.gap.value() * SR))
                self._apply("Add section", p, new)
        except S.SectionError as e:
            QMessageBox.warning(self, "Sections", str(e))
            return
        if not snap["key_map"] and op == "audio":
            self.win._log(f"{title}: no matching Zero Voice metadata; use 'Transcribe the final audio' when exporting "
                          "subtitles.")


def open_dialog(win):
    SectionsDialog(win).exec()
