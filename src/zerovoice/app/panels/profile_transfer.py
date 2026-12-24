"""Phase 6M-C: Export / Import dialogs of the Voice Profile Manager (portable `.zvprofile` files).

Deliberately simple: Export = tick profiles (+ optional favourite slots, + optional voice-cloning assets after a
consent confirmation); Import = a preview of every profile with Import / Rename / Replace / Skip and warnings.
Nothing is generated and no audio is touched.
"""
from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDialog, QDialogButtonBox, QFileDialog, QLabel, QListWidget,
                               QListWidgetItem, QMessageBox, QTableWidget, QTableWidgetItem, QVBoxLayout)

from ... import profile_package as pkg

CONSENT_TEXT = ("I confirm these voices are my own or that I am explicitly authorized to use and share them, and the "
                "consent records are included.")
ACTION_LABELS = {"import": "Import", "rename": "Rename", "replace": "Replace", "skip": "Skip"}


def _start_dir(settings) -> str:
    d = settings.get("paths/last_profile_dir") if settings else ""
    return d if d and Path(d).is_dir() else str(Path.home() / "Documents")


class ExportDialog(QDialog):
    def __init__(self, store, selected: str | None = None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Export profiles")
        self.store = store
        v = QVBoxLayout(self)
        v.addWidget(QLabel("Profiles to export:"))
        self.list = QListWidget()
        for pid, d in sorted(store.items.items(), key=lambda kv: kv[1]["name"].casefold()):
            it = QListWidgetItem(d["name"]); it.setData(Qt.UserRole, pid)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if pid == selected or selected not in store.items else Qt.Unchecked)
            self.list.addItem(it)
        v.addWidget(self.list, 1)
        self.fav = QCheckBox("Include my 15 favourite-slot assignments")
        self.assets = QCheckBox("Include voice-cloning assets (voice prompt + consent record)")
        self.assets.setToolTip("Off by default. Recordings are never exported.")
        self.consent = QCheckBox(CONSENT_TEXT); self.consent.setEnabled(False)
        self.consent.setStyleSheet("QCheckBox { margin-left: 18px; }")
        self.assets.toggled.connect(self.consent.setEnabled)
        self.assets.toggled.connect(lambda on: on or self.consent.setChecked(False))
        for w in (self.fav, self.assets, self.consent):
            v.addWidget(w)
        note = QLabel("Not included: recordings, caches, models" + ("" if False else
                      " and — unless ticked above — voice prompts / embeddings."))
        note.setWordWrap(True); v.addWidget(note)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Export…")
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def chosen(self) -> list[str]:
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())
                if self.list.item(i).checkState() == Qt.Checked]


def export_profiles(parent, store, settings=None, selected: str | None = None, path: str | None = None):
    if not store.items:
        QMessageBox.information(parent, "Export profiles", "There are no custom profiles yet. Duplicate a profile "
                                "or save your settings as a profile first.")
        return None
    dlg = ExportDialog(store, selected, parent)
    if dlg.exec() != QDialog.Accepted:
        return None
    pids = dlg.chosen()
    if dlg.assets.isChecked() and not dlg.consent.isChecked():
        QMessageBox.warning(parent, "Export profiles", "Confirm consent to include voice-cloning assets, or untick it.")
        return None
    if not path:
        name = store.items[pids[0]]["name"] if len(pids) == 1 else "Zero Voice profiles"
        path, _ = QFileDialog.getSaveFileName(parent, "Export profiles", str(Path(_start_dir(settings)) /
                                              f"{name}{pkg.EXT}"), f"Zero Voice profiles (*{pkg.EXT})")
        if not path:
            return None
    try:
        man = pkg.export(store, pids, Path(path), favorites=dlg.fav.isChecked(), voice_assets=dlg.assets.isChecked(),
                         consent_confirmed=dlg.consent.isChecked())
    except (pkg.PackageError, OSError) as e:
        QMessageBox.warning(parent, "Export profiles", str(e))
        return None
    if settings:
        settings.set("paths/last_profile_dir", str(Path(path).parent))
    QMessageBox.information(parent, "Export profiles", f"Exported {len(man['profiles'])} profile(s) to "
                            f"{Path(path).name}" + (" with voice assets." if man["voice_assets"] else "."))
    return man


class ImportDialog(QDialog):
    def __init__(self, pv: dict, name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Import profiles — {name}")
        self.resize(640, 380)
        self.pv = pv
        v = QVBoxLayout(self)
        v.addWidget(QLabel("Nothing is generated and no audio changes. Existing profiles change only if you choose "
                           "Replace."))
        self.table = QTableWidget(len(pv["profiles"]), 3)
        self.table.setHorizontalHeaderLabels(["Profile", "Contents", "Action"])
        self.table.verticalHeader().setVisible(False)
        self.actions = []
        for r, p in enumerate(pv["profiles"]):
            self.table.setItem(r, 0, QTableWidgetItem(p["name"] + (" — exists" if p["duplicate_of"] or
                                                                   p["protected_name"] else "")))
            bits = [f"style {p['base']}", f"voice {p['voice'] or 'current'}", f"accent {p['accent']}",
                    f"{p['params']} model setting(s)", f"{len(p['post'])} audio setting(s)",
                    "mastering" if p["mastering"] else "", "cleanup" if p["cleanup"] else ""]
            it = QTableWidgetItem(", ".join(b for b in bits if b))
            if p["warnings"]:
                it.setToolTip("\n".join(p["warnings"]))
            self.table.setItem(r, 1, it)
            c = QComboBox()
            opts = ["skip"] if p["action"] == "skip" else \
                (["rename", "skip"] + (["replace"] if p["duplicate_of"] and not p["protected_name"] else [])
                 if p["duplicate_of"] or p["protected_name"] else ["import", "skip"])
            for o in opts:
                c.addItem(ACTION_LABELS[o], o)
            c.setCurrentIndex(c.findData(p["action"]))
            self.table.setCellWidget(r, 2, c); self.actions.append(c)
        self.table.resizeColumnsToContents()
        v.addWidget(self.table, 1)
        warns = [f"{p['name']}: {w}" for p in pv["profiles"] for w in p["warnings"]]
        if warns:
            w = QLabel("⚠ " + "\n⚠ ".join(warns)); w.setWordWrap(True); v.addWidget(w)
        self.fav = QCheckBox("Also apply its favourite-slot assignments (replaces those slots)")
        self.fav.setVisible(bool(pv["favorites"])); v.addWidget(self.fav)
        self.assets = QCheckBox(f"Install its voices ({', '.join(pv['voice_assets'])}); installed voices are never "
                                "replaced")
        self.assets.setVisible(bool(pv["voice_assets"])); v.addWidget(self.assets)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.button(QDialogButtonBox.Ok).setText("Import")
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def chosen(self) -> dict:
        return {i: c.currentData() for i, c in enumerate(self.actions)}


def import_profiles(parent, store, settings=None, path: str | None = None, voices_root=None):
    if not path:
        path, _ = QFileDialog.getOpenFileName(parent, "Import profiles", _start_dir(settings),
                                              f"Zero Voice profiles (*{pkg.EXT})")
        if not path:
            return None
    try:
        pv = pkg.preview(store, Path(path), voices_root)
    except (pkg.PackageError, OSError) as e:
        QMessageBox.warning(parent, "Import profiles", str(e))
        return None
    dlg = ImportDialog(pv, Path(path).name, parent)
    if dlg.exec() != QDialog.Accepted:
        return None
    try:
        rep = pkg.import_(store, Path(path), dlg.chosen(), favorites=dlg.fav.isChecked(),
                          voice_assets=dlg.assets.isChecked(), voices_root=voices_root)
    except (pkg.PackageError, OSError) as e:
        QMessageBox.warning(parent, "Import profiles", str(e))
        return None
    if settings:
        settings.set("paths/last_profile_dir", str(Path(path).parent))
    msg = (f"Imported {len(rep['added'])}, replaced {len(rep['replaced'])}, skipped {len(rep['skipped'])}."
           + (f"\nVoices added: {', '.join(rep['voices'])}" if rep["voices"] else "")
           + ("\n\n" + "\n".join(rep["warnings"]) if rep["warnings"] else ""))
    QMessageBox.information(parent, "Import profiles", msg)
    return rep
