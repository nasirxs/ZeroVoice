"""Zero Voice Setup — graphical wizard (Phase 6H-A). Pages: Welcome · System · Components · Locations · Install ·
Validation · Finish; from an installed copy: Modify / Repair / Uninstall. All work runs in engine.py on a worker
thread; the wizard never needs a terminal."""
from __future__ import annotations

import os
import subprocess
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QFont
from PySide6.QtWidgets import (QApplication, QButtonGroup, QCheckBox, QFileDialog, QGridLayout, QHBoxLayout, QLabel,
                               QLineEdit, QListWidget, QListWidgetItem, QMessageBox, QPlainTextEdit, QProgressBar,
                               QPushButton, QRadioButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWizard,
                               QWizardPage)

from .. import components as C
from . import engine as E
from . import hardware as H

P_WELCOME, P_SYSTEM, P_COMPONENTS, P_LOCATIONS, P_UNINSTALL, P_INSTALL, P_VALIDATION, P_FINISH = range(8)
BADGE = {"tested": ("Tested", "#3fb950"), "experimental": ("Experimental", "#d29922"),
         "unsupported": ("Unsupported", "#f85149")}
MODES = [("recommended", "Recommended", "What this computer runs well (tested or within documented limits)."),
         ("minimal", "Minimal", "The application only: editing, recording, mastering and export. No AI components."),
         ("full", "Full", "Every component this computer supports, including the optional accent tools."),
         ("custom", "Custom", "Choose components yourself; required components are added automatically.")]


def default_options() -> dict:
    local = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    docs = Path.home() / "Documents" / "Zero Voice"
    app = local / "Programs" / "Zero Voice"
    return {"app": app, "envs": app / "envs", "models": app / "models", "projects": docs / "Projects",
            "recordings": docs / "Recordings", "voices": docs / "Voice Library", "exports": docs / "Exports",
            "cache": local / "Zero Voice" / "cache", "config": docs / "Settings"}


class Runner(QObject):
    progress = Signal(str, float, str)
    line = Signal(str)
    finished = Signal(bool, object)

    def __init__(self):
        super().__init__()
        self.cancel = threading.Event()

    def start(self, fn):
        def go():
            try:
                self.finished.emit(True, fn(self))
            except BaseException as e:  # noqa: BLE001
                self.finished.emit(False, e)
        threading.Thread(target=go, daemon=True).start()

    def prog(self, step, frac, detail=""):
        self.progress.emit(step, -1.0 if frac is None else float(frac), detail)


def _title(text: str) -> QLabel:
    lab = QLabel(text); f = QFont(); f.setPointSize(11); lab.setFont(f); lab.setWordWrap(True)
    return lab


class Wizard(QWizard):
    def __init__(self, args, here: Path):
        super().__init__()
        self.args, self.here = args, Path(here)
        self.payload = E.Payload.at(Path(args.payload) if args.payload else self.here)
        self.state = C.install_state(self.here) if args.maintenance else {}
        self.action = "install"
        self.hw = self.assess = None
        self.report = None
        self.setWindowTitle("Zero Voice Setup")
        self.setWizardStyle(QWizard.ModernStyle)
        self.setMinimumSize(820, 600)
        try:
            from ..app.icons import app_icon, logo_pixmap
            self.setWindowIcon(app_icon())
            self.setPixmap(QWizard.LogoPixmap, logo_pixmap(48))
        except Exception:  # noqa: BLE001 - branding must never block Setup
            pass
        for pid, page in ((P_WELCOME, WelcomePage()), (P_SYSTEM, SystemPage()), (P_COMPONENTS, ComponentsPage()),
                          (P_LOCATIONS, LocationsPage()), (P_UNINSTALL, UninstallPage()), (P_INSTALL, InstallPage()),
                          (P_VALIDATION, ValidationPage()), (P_FINISH, FinishPage())):
            self.setPage(pid, page)
        self.setStartId(P_WELCOME)


class WelcomePage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Welcome to Zero Voice")
        v = QVBoxLayout(self)
        self.text = _title("")
        v.addWidget(self.text)
        self.group = QButtonGroup(self)
        self.radios = {}
        for key, label in (("modify", "Modify — add or remove components"), ("repair", "Repair — verify and fix files"),
                           ("uninstall", "Uninstall — remove Zero Voice (your projects and voices are kept)")):
            r = QRadioButton(label); self.radios[key] = r; self.group.addButton(r); v.addWidget(r)
        v.addStretch(1)

    def initializePage(self):
        w = self.wizard()
        maint = bool(w.state)
        self.text.setText(
            "Zero Voice is already installed here. What would you like to do?" if maint else
            "Setup checks this computer, recommends the components it can run, and installs them. Everything stays on "
            "this computer: no account, no cloud service, and nothing you record or generate is uploaded.\n\n"
            "You choose where the application, AI models, projects, recordings and voice library are kept.")
        for r in self.radios.values():
            r.setVisible(maint)
        if maint:
            self.radios["modify"].setChecked(True)

    def nextId(self):
        w = self.wizard()
        if not w.state:
            w.action = "install"; return P_SYSTEM
        w.action = next(k for k, r in self.radios.items() if r.isChecked())
        return {"modify": P_SYSTEM, "repair": P_INSTALL, "uninstall": P_UNINSTALL}[w.action]


class SystemPage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Your computer")
        self.setSubTitle("Zero Voice only marks a configuration as tested when it was verified.")
        v = QVBoxLayout(self)
        self.hw = QLabel("Checking this computer…"); self.hw.setWordWrap(True); self.hw.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.hw)
        self.table = QTableWidget(0, 3); self.table.setHorizontalHeaderLabels(["Component", "Status", "Details"])
        self.table.horizontalHeader().setStretchLastSection(True); self.table.verticalHeader().hide()
        self.table.setEditTriggers(QTableWidget.NoEditTriggers); self.table.setWordWrap(True)
        v.addWidget(self.table, 1)

    def initializePage(self):
        w = self.wizard()
        if w.hw is None:
            QApplication.setOverrideCursor(Qt.WaitCursor)
            try:
                w.hw = H.detect(); w.assess = H.assess(w.hw)
            finally:
                QApplication.restoreOverrideCursor()
        hw = w.hw
        gpus = "; ".join(f"{g['name']} ({g['vram_gb']} GB, driver {g['driver']})" for g in hw["nvidia"]) or "no NVIDIA GPU"
        if hw["other_gpus"]:
            gpus += "; other: " + ", ".join(hw["other_gpus"])
        self.hw.setText(f"<b>{hw['windows']}</b>, {hw['arch']} · {hw['cpu']} ({hw['cores']} threads) · "
                        f"{hw['ram_gb']} GB RAM<br>GPU: {gpus}<br>FFmpeg: "
                        f"{hw['ffmpeg'][0] if hw['ffmpeg'] else 'not found (needed for MP3/video import and export)'}")
        self.table.setRowCount(0)
        for c in C.ORDER:
            a = w.assess[c]; r = self.table.rowCount(); self.table.insertRow(r)
            self.table.setItem(r, 0, QTableWidgetItem(C.COMPONENTS[c]["title"]))
            label, color = BADGE[a["status"]]
            it = QTableWidgetItem(label + (" (CPU)" if a.get("mode") == "cpu" else ""))
            it.setForeground(Qt.GlobalColor.white); it.setBackground(QColor(color))
            self.table.setItem(r, 1, it)
            self.table.setItem(r, 2, QTableWidgetItem(a["reason"]))
        self.table.resizeColumnsToContents(); self.table.resizeRowsToContents()

    def nextId(self):
        return P_COMPONENTS


class ComponentsPage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Components")
        self.setSubTitle("Choose an installation type. Components that need others add them automatically.")
        v = QVBoxLayout(self)
        h = QHBoxLayout(); self.modes = QButtonGroup(self); self.mode_radio = {}
        for key, label, tip in MODES:
            r = QRadioButton(label); r.setToolTip(tip); self.modes.addButton(r); self.mode_radio[key] = r; h.addWidget(r)
            r.toggled.connect(self._mode)
        v.addLayout(h)
        self.list = QListWidget(); v.addWidget(self.list, 1)
        self.list.itemChanged.connect(self._changed)
        self.list.currentItemChanged.connect(self._describe)
        self.desc = QLabel(); self.desc.setWordWrap(True); self.desc.setMinimumHeight(70); v.addWidget(self.desc)
        self.total = QLabel(); self.total.setWordWrap(True); v.addWidget(self.total)
        self._busy = False

    def initializePage(self):
        w = self.wizard()
        self._busy = True
        self.list.clear()
        for c in C.ORDER:
            s, a = C.COMPONENTS[c], w.assess[c]
            it = QListWidgetItem(f"{s['title']}   —   {BADGE[a['status']][0]}")
            it.setData(Qt.UserRole, c)
            flags = Qt.ItemIsSelectable | Qt.ItemIsEnabled | Qt.ItemIsUserCheckable
            if a["status"] == "unsupported" and c != "core":
                flags &= ~Qt.ItemIsEnabled
            it.setFlags(flags); it.setCheckState(Qt.Unchecked)
            self.list.addItem(it)
        self._busy = False
        if w.action == "modify":
            self.mode_radio["custom"].setChecked(True); self._apply(w.state.get("components", ["core"]))
        else:
            self.mode_radio["recommended"].setChecked(True); self._mode()

    def _items(self):
        return [self.list.item(i) for i in range(self.list.count())]

    def _apply(self, comps):
        self._busy = True
        comps = set(C.resolve(comps))
        for it in self._items():
            it.setCheckState(Qt.Checked if it.data(Qt.UserRole) in comps else Qt.Unchecked)
        self._busy = False
        self._summary()

    def _mode(self):
        w = self.wizard()
        if w is None or w.assess is None:
            return
        key = next((k for k, r in self.mode_radio.items() if r.isChecked()), "recommended")
        if key != "custom":
            self._apply(H.recommend(w.assess, key))
        locked = key != "custom"
        for it in self._items():
            c = it.data(Qt.UserRole)
            ok = w.assess[c]["status"] != "unsupported" or c == "core"
            f = it.flags()
            it.setFlags((f | Qt.ItemIsEnabled) if (ok and not locked and c != "core") else (f & ~Qt.ItemIsEnabled))

    def _changed(self, it):
        if self._busy:
            return
        c = it.data(Qt.UserRole)
        sel = self.selected()
        if it.checkState() == Qt.Checked:
            self._apply(sel)                                   # adds requirements
        else:                                                  # removing a requirement removes its dependents
            drop, todo = set(), [c]
            while todo:
                x = todo.pop(); drop.add(x); todo += C.dependents(x)
            self._apply([s for s in sel if s not in drop])

    def _describe(self, it, _=None):
        if it is None:
            return
        c = it.data(Qt.UserRole); s = C.COMPONENTS[c]; a = self.wizard().assess[c]
        need = ", ".join(C.COMPONENTS[r]["title"] for r in s["requires"]) or "nothing"
        self.desc.setText(f"<b>{s['title']}</b> — {s['purpose']}<br><i>Without it:</i> {s['without'] or 'required'}"
                          f"<br><i>Needs:</i> {need}<br><i>This computer:</i> {a['reason']}")

    def selected(self) -> list[str]:
        return [it.data(Qt.UserRole) for it in self._items() if it.checkState() == Qt.Checked]

    def _summary(self):
        o = E.Options(app=default_options()["app"], components=self.selected())
        mm = C.model_manifest()
        dl = sum(mm[m]["bytes"] for c in o.components for m in C.COMPONENTS[c]["models"]) / 2**30
        self.total.setText(f"Disk space needed: about {sum(E.required_gb(o).values()):.1f} GB · "
                           f"AI model downloads: {dl:.2f} GB (exact; skipped when verified copies are reused) · "
                           f"Python packages: downloaded from PyPI / PyTorch unless a package folder is used.")

    def validatePage(self):
        self.wizard().components = C.resolve(self.selected())
        return True

    def nextId(self):
        return P_INSTALL if self.wizard().action == "modify" else P_LOCATIONS


class LocationsPage(QWizardPage):
    FIELDS = [("app", "Application"), ("envs", "Python environments"), ("models", "AI models"), ("projects", "Projects"),
              ("recordings", "Recordings"), ("voices", "Voice library"), ("cache", "Cache"), ("exports", "Exports")]

    def __init__(self):
        super().__init__()
        self.setTitle("Locations")
        self.setSubTitle("Folders may contain spaces and any language's characters. Your data is kept separate from "
                         "the application and is never removed by Uninstall.")
        g = QGridLayout(self); self.edits = {}
        for r, (k, label) in enumerate(self.FIELDS):
            e = QLineEdit(); b = QPushButton("Browse…")
            b.clicked.connect(lambda _=False, e=e: self._browse(e))
            g.addWidget(QLabel(label), r, 0); g.addWidget(e, r, 1); g.addWidget(b, r, 2)
            self.edits[k] = e
        r = len(self.FIELDS)
        self.offline = QCheckBox("Install offline from previously downloaded files")
        g.addWidget(self.offline, r, 0, 1, 3)
        self.pkg = QLineEdit(); self.pkg.setPlaceholderText("Package folder (a saved package cache)")
        self.msrc = QLineEdit(); self.msrc.setPlaceholderText("Folders with AI model files to reuse (separate with ;)")
        self.ff = QLineEdit(); self.ff.setPlaceholderText("FFmpeg folder (contains ffmpeg.exe)")
        for i, (lab, e) in enumerate((("Package folder", self.pkg), ("Reuse models from", self.msrc), ("FFmpeg", self.ff))):
            b = QPushButton("Browse…"); b.clicked.connect(lambda _=False, e=e: self._browse(e))
            g.addWidget(QLabel(lab), r + 1 + i, 0); g.addWidget(e, r + 1 + i, 1); g.addWidget(b, r + 1 + i, 2)
        self.msg = QLabel(); self.msg.setWordWrap(True); g.addWidget(self.msg, r + 4, 0, 1, 3)

    def initializePage(self):
        d = default_options()
        for k, e in self.edits.items():
            e.setText(str(d[k]))
        hw = self.wizard().hw
        if hw and hw["ffmpeg"]:
            self.ff.setText(hw["ffmpeg"][0])

    def _browse(self, e: QLineEdit):
        d = QFileDialog.getExistingDirectory(self, "Choose a folder", e.text().split(";")[0])
        if d:
            e.setText(str(Path(d)))

    def options(self) -> E.Options:
        w = self.wizard()
        d = default_options()
        vals = {k: Path(e.text().strip()) for k, e in self.edits.items()}
        cfg = vals["projects"].parent / "Settings" if vals["projects"] != d["projects"] else d["config"]
        return E.Options(components=w.components, offline=self.offline.isChecked(),
                         package_cache=self.pkg.text().strip() or None,
                         model_sources=[s.strip() for s in self.msrc.text().split(";") if s.strip()],
                         ffmpeg=self.ff.text().strip() or None, config=cfg, **vals)

    def validatePage(self):
        w = self.wizard()
        try:
            o = self.options()
        except (TypeError, ValueError) as e:
            self.msg.setText(str(e)); return False
        inst = E.Installer(o, w.payload)
        errs, warns = inst.preflight()
        if errs:
            self.msg.setText("<span style='color:#f85149'>" + "<br>".join(errs) + "</span>")
            return False
        if warns and QMessageBox.warning(self, "Zero Voice Setup", "\n\n".join(warns) + "\n\nContinue?",
                                         QMessageBox.Yes | QMessageBox.No) != QMessageBox.Yes:
            return False
        w.options = o
        return True

    def nextId(self):
        return P_INSTALL


class UninstallPage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Uninstall Zero Voice")
        v = QVBoxLayout(self)
        v.addWidget(_title("The application, its Python environments, the AI models Setup installed, shortcuts and the "
                           "project file association are removed.\n\nYour projects, recordings, voice library, exports "
                           "and settings are always kept."))
        self.cache = QCheckBox("Also remove downloaded packages and temporary files (crash-recovery copies are kept)")
        v.addWidget(self.cache); v.addStretch(1)

    def nextId(self):
        return P_INSTALL


class InstallPage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Installing")
        v = QVBoxLayout(self)
        self.step = QLabel(); v.addWidget(self.step)
        self.bar = QProgressBar(); self.bar.setRange(0, 1000); v.addWidget(self.bar)
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); v.addWidget(self.log, 1)
        self.cancel_b = QPushButton("Cancel installation"); v.addWidget(self.cancel_b, 0, Qt.AlignRight)
        self.done = False
        self.ok = False

    def initializePage(self):
        w = self.wizard()
        self.done = self.ok = False
        self.setTitle({"install": "Installing", "modify": "Changing components", "repair": "Repairing",
                       "uninstall": "Uninstalling"}[w.action])
        self.r = r = Runner()
        r.progress.connect(self._prog); r.line.connect(self.log.appendPlainText); r.finished.connect(self._fin)
        self.cancel_b.clicked.connect(lambda: (r.cancel.set(), self.step.setText("Cancelling — undoing changes…")))
        self.cancel_b.setEnabled(w.action != "uninstall")
        a, here, pl = w.action, w.here, w.payload
        if a == "install":
            fn = lambda rr: E.Installer(w.options, pl, rr.prog, rr.line.emit, rr.cancel).install()  # noqa: E731
        elif a == "modify":
            fn = lambda rr: E.modify(here, pl, w.components, rr.prog, rr.line.emit, rr.cancel)  # noqa: E731
        elif a == "repair":
            fn = lambda rr: E.repair(here, pl, rr.prog, rr.line.emit, rr.cancel)  # noqa: E731
        else:
            keep = w.page(P_UNINSTALL).cache.isChecked()
            fn = lambda rr: E.uninstall(here, remove_cache=keep, log=rr.line.emit)  # noqa: E731
        r.start(fn)

    def _prog(self, step, frac, detail):
        self.step.setText(f"{step} {detail}")
        if frac >= 0:
            self.bar.setRange(0, 1000); self.bar.setValue(int(frac * 1000))
        else:
            self.bar.setRange(0, 0)

    def _fin(self, ok, res):
        self.done, self.ok = True, ok
        self.cancel_b.setEnabled(False)
        self.bar.setRange(0, 1000); self.bar.setValue(1000 if ok else 0)
        w = self.wizard()
        if ok:
            w.report = res; self.step.setText("Finished.")
        else:
            cancelled = type(res).__name__ == "Cancelled"
            self.step.setText("Cancelled — all changes were undone." if cancelled else "Setup could not finish. "
                              "Changes made by this run were undone.")
            self.log.appendPlainText(str(res))
        self.completeChanged.emit()

    def isComplete(self):
        return self.done and self.ok

    def nextId(self):
        return P_VALIDATION if self.wizard().action != "uninstall" else P_FINISH


class ValidationPage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Validation")
        v = QVBoxLayout(self); self.text = QLabel(); self.text.setWordWrap(True); v.addWidget(self.text); v.addStretch(1)

    def initializePage(self):
        rep = self.wizard().report or {}
        val = rep.get("validation", {})
        rows = []
        for k, res in val.items():
            if k == "launch":
                ok = res.get("ok")
                rows.append(f"{'✔' if ok else '✘'} Application start test: window {res.get('window_shown_s', '?')} s, "
                            f"engine ready {res.get('worker_ready_s', '?')} s" + ("" if ok else f" — {res.get('error')}"))
            else:
                rows.append(f"{'✔' if res else '✘'} {k.replace('env:', 'Environment ')}")
        if rep.get("problems") is not None:
            rows.insert(0, f"Repaired: {len(rep['problems'])} problem(s) found and fixed.")
        for wmsg in rep.get("warnings", []):
            rows.append("⚠ " + wmsg)
        self.text.setText("<br>".join(rows) or "Nothing to validate.")

    def nextId(self):
        return P_FINISH


class FinishPage(QWizardPage):
    def __init__(self):
        super().__init__()
        self.setTitle("Done")
        v = QVBoxLayout(self); self.text = _title(""); v.addWidget(self.text)
        self.launch = QCheckBox("Start Zero Voice now"); v.addWidget(self.launch); v.addStretch(1)

    def initializePage(self):
        w = self.wizard()
        un = w.action == "uninstall"
        self.text.setText("Zero Voice was removed. Your projects, recordings and voice library are still in place."
                          if un else "Zero Voice is ready. Use the Zero Voice shortcut on the desktop or in the Start "
                          "menu; double-click a .zvproj project to open it.")
        self.launch.setVisible(not un); self.launch.setChecked(not un)

    def validatePage(self):
        w = self.wizard()
        if self.launch.isVisible() and self.launch.isChecked():
            app = w.options.app if w.action == "install" else w.here
            st = C.install_state(app)
            envs = Path(st["options"]["envs"]) if st else app / "envs"
            subprocess.Popen([str(envs / "app" / "Scripts" / "pythonw.exe"), "-I", str(app / "scripts" / "zero_voice.pyw")],
                             cwd=str(app), creationflags=0x08000000)
        return True


def run(args, here: Path) -> int:
    app = QApplication.instance() or QApplication([])
    try:
        from ..app.theme import stylesheet
        app.setStyleSheet(stylesheet("dark"))
    except Exception:  # noqa: BLE001
        pass
    w = Wizard(args, here)
    w.components = ["core"]
    w.show()
    return app.exec()
