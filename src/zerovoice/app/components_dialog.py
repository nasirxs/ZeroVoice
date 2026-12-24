"""Settings > Components & Updates (Phase 6H-B).

Shows every component with its state, versions, hardware fit, sizes, dependencies and location, and runs the shared
installer service (zerovoice.install) for install / verify / repair / remove / move / FFmpeg and for updates.
Nothing is installed without the user pressing a button and confirming; updates are only validated combinations.
The development checkout (not made by Setup) is shown read-only.
"""
from __future__ import annotations

import threading
import traceback
from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDialog, QFileDialog, QHBoxLayout, QHeaderView,
                               QLabel, QLineEdit, QMessageBox, QProgressBar, QPushButton, QSplitter, QTableWidget,
                               QTableWidgetItem, QTextBrowser, QVBoxLayout, QWidget)

from .. import components as C
from ..install import engine as E
from ..install import ffmpeg as F
from ..install import updates as U


class Task(QThread):
    """Runs one service call off the UI thread; progress / log come back as signals."""
    progressed = Signal(str, float)
    logged = Signal(str)
    finished_ok = Signal(object)
    failed = Signal(str)

    def __init__(self, fn, parent=None):
        super().__init__(parent)
        self.fn, self.cancel = fn, threading.Event()

    def progress(self, *a):
        if a and isinstance(a[0], str):                       # installer: (step, fraction, detail)
            self.progressed.emit(f"{a[0]} {a[2] if len(a) > 2 else ''}".strip(), -1.0 if a[1] is None else float(a[1]))
        elif len(a) >= 2 and a[1]:                            # downloader: (have, size)
            self.progressed.emit(f"downloading {a[0] / 2**20:.0f} / {a[1] / 2**20:.0f} MB", a[0] / a[1])

    def run(self):
        try:
            self.finished_ok.emit(self.fn(self))
        except BaseException as e:  # noqa: BLE001 - reported to the user
            self.failed.emit("Cancelled - nothing was changed." if type(e).__name__ == "Cancelled"
                             else f"{e}" if isinstance(e, (U.UpdateError, E.SetupError)) else
                             f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=3)}")


HEAD = ["Component", "Status", "Installed version", "Zero Voice tested", "Upstream (not tested)", "Hardware",
        "Download / installed", "Location"]


class ComponentsDialog(QDialog):
    def __init__(self, parent=None, app: Path | None = None, config: Path | None = None, before_change=None,
                 after_change=None, hw: dict | None = None):
        super().__init__(parent)
        from .. import paths
        self.app = Path(app or paths.APP)
        self.cfg = Path(config or paths.CONFIG)
        self.before_change, self.after_change = before_change, after_change
        self.hw, self.task, self.upstream, self.updates, self.feed = hw, None, {}, [], {}
        self.s = U.load_settings(self.cfg)
        self.setWindowTitle("Components & Updates")
        self.resize(1180, 720)
        lay = QVBoxLayout(self)
        self.banner = QLabel(); self.banner.setWordWrap(True)
        lay.addWidget(self.banner)
        # --- update settings
        row = QHBoxLayout()
        self.channel = QComboBox(); self.channel.addItems(["stable", "experimental"])
        self.channel.setCurrentText(self.s["channel"])
        self.notify = QCheckBox("Notify me when updates are available (never installs by itself)")
        self.notify.setChecked(self.s["notify"])
        self.offline = QCheckBox("Offline"); self.offline.setChecked(self.s["offline"])
        self.feed_edit = QLineEdit(self.s["feeds"].get(self.s["channel"], ""))
        self.feed_edit.setPlaceholderText("Release feed: HTTPS address or a folder (none configured yet)")
        self.pkg = QLineEdit(self.s.get("package_cache", "")); self.pkg.setPlaceholderText("Offline package folder (optional)")
        self.check_btn = QPushButton("Check for Updates")
        for w in (QLabel("Channel"), self.channel, self.feed_edit, self.pkg, self.offline, self.check_btn):
            row.addWidget(w)
        lay.addLayout(row)
        lay.addWidget(self.notify)
        # --- components table + details
        split = QSplitter(Qt.Vertical)
        self.table = QTableWidget(0, len(HEAD)); self.table.setHorizontalHeaderLabels(HEAD)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows); self.table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setStretchLastSection(True)
        split.addWidget(self.table)
        bottom = QWidget(); bl = QHBoxLayout(bottom); bl.setContentsMargins(0, 0, 0, 0)
        self.details = QTextBrowser(); bl.addWidget(self.details, 3)
        self.upd_table = QTableWidget(0, 5); self.upd_table.setHorizontalHeaderLabels(["Update", "Component", "From > to", "Channel", "Status"])
        self.upd_table.setSelectionBehavior(QAbstractItemView.SelectRows); self.upd_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.upd_table.horizontalHeader().setStretchLastSection(True)
        bl.addWidget(self.upd_table, 3)
        split.addWidget(bottom)
        lay.addWidget(split, 1)
        # --- actions
        acts = QHBoxLayout()
        self.b = {k: QPushButton(t) for k, t in [("install", "Install"), ("verify", "Verify files"), ("repair", "Repair"),
                                                 ("remove", "Remove"), ("move", "Change location…"),
                                                 ("ff_get", "Download pinned FFmpeg"), ("ff_use", "Use FFmpeg folder…"),
                                                 ("apply", "Install selected update…")]}
        for w in self.b.values():
            acts.addWidget(w)
        acts.addStretch(1)
        self.cancel_btn = QPushButton("Cancel"); self.cancel_btn.setEnabled(False)
        close = QPushButton("Close"); close.clicked.connect(self.accept)
        acts.addWidget(self.cancel_btn); acts.addWidget(close)
        lay.addLayout(acts)
        self.bar = QProgressBar(); self.bar.setRange(0, 1000); self.status = QLabel("")
        lay.addWidget(self.bar); lay.addWidget(self.status)
        # --- wiring
        self.table.itemSelectionChanged.connect(self._show_details)
        self.upd_table.itemSelectionChanged.connect(self._show_update)
        self.check_btn.clicked.connect(self.check_updates)
        self.cancel_btn.clicked.connect(lambda: self.task and self.task.cancel.set())
        self.channel.currentTextChanged.connect(lambda c: self.feed_edit.setText(self.s["feeds"].get(c, "")))
        for k, fn in [("install", self.do_install), ("verify", self.do_verify), ("repair", self.do_repair),
                      ("remove", self.do_remove), ("move", self.do_move), ("ff_get", self.do_ff_get),
                      ("ff_use", self.do_ff_use), ("apply", self.do_apply)]:
            self.b[k].clicked.connect(fn)
        for w in (self.notify, self.offline):
            w.toggled.connect(lambda *_: self._save())
        self.feed_edit.editingFinished.connect(self._save); self.pkg.editingFinished.connect(self._save)
        self.refresh()

    # ------------------------------------------------------------ state
    def _save(self):
        self.s["channel"] = self.channel.currentText(); self.s["notify"] = self.notify.isChecked()
        self.s["offline"] = self.offline.isChecked(); self.s["package_cache"] = self.pkg.text().strip()
        self.s["feeds"][self.s["channel"]] = self.feed_edit.text().strip()
        U.save_settings(self.cfg, self.s)

    def refresh(self):
        self.st = U.status(self.app, self.hw)
        self.hw = self.st["hardware"]
        self.managed = self.st["managed"]
        self.banner.setText(
            "Installed components of this Zero Voice installation. 'Zero Voice tested' is the validated version Zero Voice "
            "installs; 'Upstream' only shows what the publishers released and is never installed automatically."
            if self.managed else
            "This copy of Zero Voice was not installed by Zero Voice Setup (development installation). Components are "
            "shown for information; install, repair, removal and updates are managed manually here.")
        rows = self.st["rows"]
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            up = self.upstream.get(r["id"], {})
            vals = [r["title"], ("Installed" if r["installed"] else "Not installed") + (" (required)" if r["required"] else ""),
                    ", ".join(f"{k} {v}" for k, v in {**r["version"], **{m: v for m, v in r["models"].items() if v}}.items()) or "-",
                    (r["recommended"] or {}).get("id", "-") if r["id"] != "ffmpeg" else F.PIN["version"],
                    ", ".join(f"{k} {v}" for k, v in up.items()) or ("offline" if self.upstream.get("offline") else "not checked"),
                    (r["hardware"] or {}).get("status", "-"),
                    f"{r['download_mb']:,} MB / {r['installed_mb']:,} MB" if r["download_mb"] else f"- / {r['installed_mb']:,} MB",
                    "; ".join(x for x in r["location"] if x)]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(str(v)); it.setToolTip(str(v))
                self.table.setItem(i, j, it)
        if self.table.currentRow() < 0:
            self.table.selectRow(0)
        self._show_details(); self._enable()

    def _row(self) -> dict | None:
        i = self.table.currentRow()
        return self.st["rows"][i] if 0 <= i < len(self.st["rows"]) else None

    def _enable(self):
        r, busy = self._row(), self.task is not None
        m = self.managed and not busy and r is not None
        opt = m and r["id"] not in ("core", "ffmpeg")
        self.b["install"].setEnabled(opt and not r["installed"])
        self.b["remove"].setEnabled(opt and r["installed"])
        self.b["verify"].setEnabled(m and r["id"] != "ffmpeg")
        self.b["repair"].setEnabled(m and r["id"] != "ffmpeg")
        self.b["move"].setEnabled(m and r["id"] not in ("ffmpeg", "gpu"))
        self.b["ff_get"].setEnabled(m and r["id"] == "ffmpeg")
        self.b["ff_use"].setEnabled(m and r["id"] == "ffmpeg")
        self.b["apply"].setEnabled(self.managed and not busy and 0 <= self.upd_table.currentRow() < len(self.updates))
        self.check_btn.setEnabled(not busy)
        self.cancel_btn.setEnabled(busy)

    def _show_details(self):
        r = self._row()
        self._enable()
        if not r:
            return
        t = lambda cs: ", ".join(C.COMPONENTS[c]["title"] for c in cs) or "none"  # noqa: E731
        hw = r["hardware"] or {}
        rec = r["recommended"] or {}
        h = [f"<h3>{r['title']}</h3><p>{r['purpose']}</p><p><b>Without it:</b> {r['without']}</p>",
             f"<p><b>Needs:</b> {t(r['requires'])}<br><b>Needed by:</b> {t(r['dependents'])}</p>",
             f"<p><b>Hardware:</b> {hw.get('status', '-')} - {hw.get('reason', '')}</p>"]
        if rec.get("validated"):
            h.append(f"<p><b>Validated combination {rec['id']}:</b> {rec['validated']}<br>"
                     + ", ".join(f"{k} {v}" for k, v in rec.get("versions", {}).items()) + "</p>")
        if r["id"] == "ffmpeg":
            c = r["check"]
            h.append(f"<p><b>Check:</b> {'all required encoders and filters work' if c['ok'] else 'missing ' + ', '.join(c['missing'])}"
                     + (f" (affects {', '.join(c['lost'])})" if c["lost"] else "") + "</p>"
                     f"<p><b>Pinned download:</b> {F.PIN['version']}, {F.PIN['size'] / 2**20:.0f} MB, from {F.PIN['source']}, "
                     f"SHA-256 verified. Licence: {F.PIN['license']}.</p>")
        self.details.setHtml("".join(h))

    def _show_update(self):
        self._enable()
        i = self.upd_table.currentRow()
        if 0 <= i < len(self.updates):
            u = self.updates[i]
            w = "".join(f"<p style='color:#c60'><b>Warning:</b> {x}</p>" for x in u["warnings"])
            self.details.setHtml(f"<h3>{u['kind'].title()} update: {u['component']}</h3><p>{u.get('from') or '-'} &gt; {u['to']}"
                                 f" ({u['channel']})</p>{w}<p><b>Validated:</b> {u['validated'] or 'not stated'}</p>"
                                 f"<p><b>Changes:</b> {u['changelog'] or '-'}</p>")

    # ------------------------------------------------------------ running service calls
    def run(self, label: str, fn, touches_engine: bool = False, refresh: bool = True):
        if touches_engine and self.before_change:
            self.before_change()
        self.task = Task(fn, self)
        self.status.setText(label + "…"); self.bar.setValue(0)
        self.task.progressed.connect(lambda s, f: (self.status.setText(f"{label}: {s}"),
                                                   self.bar.setRange(0, 0 if f < 0 else 1000), f >= 0 and self.bar.setValue(int(f * 1000))))

        def end(msg, ok):
            self.task = None
            self.bar.setRange(0, 1000); self.bar.setValue(1000 if ok else 0)
            self.status.setText(msg)
            if touches_engine and self.after_change:
                self.after_change()
            if refresh:
                self.refresh()
            self._enable()
            self.last = (ok, msg)
        self.task.finished_ok.connect(lambda res: end(f"{label}: done. {self._summary(res)}", True))
        self.task.failed.connect(lambda e: (end(f"{label}: {e}", False),
                                            QMessageBox.warning(self, "Components & Updates", e) if self.isVisible() else None))
        self._enable()
        self.task.start()
        return self.task

    @staticmethod
    def _summary(res) -> str:
        if isinstance(res, dict):
            if "problems" in res:
                p = res["problems"]
                return "No problems found." if not p else f"{len(p)} problem(s): " + ", ".join(f"{k} {v}" for k, v in p[:6])
            if res.get("restart"):
                return "Restart Zero Voice to use the new location."
        return ""

    def _confirm(self, text: str) -> bool:
        return QMessageBox.question(self, "Components & Updates", text) == QMessageBox.Yes

    def _kw(self, t):
        return dict(progress=t.progress, log=t.logged.emit, cancel=t.cancel)

    def _comps(self) -> list[str]:
        return list(C.install_state(self.app).get("components", ["core"]))

    def do_install(self):
        r = self._row()
        new = C.resolve(self._comps() + [r["id"]])
        extra = [c for c in new if c not in self._comps()]
        if not self._confirm(f"Install {', '.join(C.COMPONENTS[c]['title'] for c in extra)}?\nOnly missing files are "
                             "downloaded; verified files already on this PC are reused."):
            return
        pc = self.pkg.text().strip() or None
        self.run("Install", lambda t: E.modify(self.app, E.Payload.at(self.app), new, offline=self.offline.isChecked(),
                                               package_cache=pc, **self._kw(t)), True)

    def do_remove(self):
        r = self._row()
        keep = [c for c in self._comps() if c != r["id"] and r["id"] not in C.resolve([c])]
        gone = [c for c in self._comps() if c not in keep]
        if not self._confirm(f"Remove {', '.join(C.COMPONENTS[c]['title'] for c in gone)}?\nProjects, recordings, voices, "
                             "presets and consent records are not touched. Model files not placed by Setup are kept."):
            return
        self.run("Remove", lambda t: E.modify(self.app, E.Payload.at(self.app), keep, **self._kw(t)), True)

    def do_verify(self):
        self.run("Verify", lambda t: E.verify_install(self.app, full_hash=True, log=t.logged.emit))

    def do_repair(self):
        if not self._confirm("Check every file and repair what is damaged or missing?"):
            return
        self.run("Repair", lambda t: E.repair(self.app, E.Payload.at(self.app), **self._kw(t)), True)

    def do_move(self):
        r = self._row()
        what = "envs" if r["id"] == "core" or not C.COMPONENTS[r["id"]]["models"] else "models"
        d = QFileDialog.getExistingDirectory(self, f"New folder for all {'Python environments' if what == 'envs' else 'AI models'}")
        if d and self._confirm(f"Move all {'Python environments' if what == 'envs' else 'AI models'} to\n{d}?\n"
                               "Each item is checked after the move; if anything fails, everything is moved back."):
            self.run("Move", lambda t: U.relocate(self.app, what, Path(d), log=t.logged.emit), True)

    def do_ff_get(self):
        if self._confirm(f"Download FFmpeg {F.PIN['version']} ({F.PIN['size'] / 2**20:.0f} MB) from {F.PIN['source']}?\n"
                         f"The file is SHA-256 verified and tested before it is used. Licence: {F.PIN['license']}."):
            self.run("FFmpeg", lambda t: U.install_ffmpeg(self.app, cancel=t.cancel, progress=t.progress), True)

    def do_ff_use(self):
        d = QFileDialog.getExistingDirectory(self, "Folder that contains ffmpeg.exe")
        if d:
            self.run("FFmpeg", lambda t: U.use_ffmpeg(self.app, Path(d)), True)

    def check_updates(self):
        self._save()
        off, src, ch = self.offline.isChecked(), self.feed_edit.text().strip(), self.channel.currentText()
        rows = self.st["rows"]

        def work(t):
            feed = U.load_feed(src, off) if src else {}
            ups = U.upstream(rows, off)
            return feed, ups, (U.check_updates(self.app, ch, feed) if self.managed else [])

        def show(res):
            self.feed, self.upstream, self.updates = res
            self.upd_table.setRowCount(len(self.updates))
            for i, u in enumerate(self.updates):
                for j, v in enumerate([u["kind"], u["component"], f"{(u.get('from') or '-')} > {u['to']}", u["channel"],
                                       "validated" if u["validated"] else "-"]):
                    self.upd_table.setItem(i, j, QTableWidgetItem(str(v)))
            note = ("No release feed configured: dependency and model updates come from validated combinations shipped "
                    "with Zero Voice." if not src else "")
            self.status.setText(f"{len(self.updates)} validated update(s) available. {note}".strip())
            self.refresh()
        t = self.run("Check for updates", work, refresh=False)
        t.finished_ok.connect(show)

    def do_apply(self):
        u = self.updates[self.upd_table.currentRow()]
        warn = "\n".join("Warning: " + w for w in u["warnings"])
        if not self._confirm(f"Install the {u['kind']} update for {u['component']}: {u.get('from') or '-'} > {u['to']}?\n"
                             f"{warn}\nIt is prepared separately, checked, and only then activated; if the check fails the "
                             "current version stays active."):
            return
        base = self.feed.get("_base")
        pc, off = self.pkg.text().strip() or None, self.offline.isChecked()
        if u["kind"] == "dependency":
            fn = lambda t: U.apply_dependency(self.app, u["combo"], package_cache=pc, offline=off, **self._kw(t))  # noqa: E731
        elif u["kind"] == "model":
            fn = lambda t: U.apply_model(self.app, u["name"], u["entry"], base=base, **self._kw(t))  # noqa: E731
        else:
            fn = lambda t: U.apply_app(self.app, u["entry"], base=base, **self._kw(t))  # noqa: E731
        t = self.run("Update", fn, True)
        t.finished_ok.connect(lambda *_: setattr(self, "updates", []) or self.upd_table.setRowCount(0))
