"""Zero Voice main window (M2 shell): menus, toolbars, docks, themes, modes, engine worker connection, status bar.

Features that arrive in later milestones are present as disabled actions with a tooltip naming the milestone. No
simulated results: panels show real worker data (voices, presets, jobs, engine state) or an honest empty state.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import psutil
from PySide6.QtCore import QByteArray, QProcess, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QFont, QKeySequence
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QInputDialog, QScrollArea, QStackedWidget, QDialog, QDialogButtonBox, QDockWidget, QFileDialog,
                               QFormLayout, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMainWindow, QMessageBox,
                               QPlainTextEdit, QProgressBar, QPushButton, QSpinBox, QCheckBox, QTableWidget,
                               QTableWidgetItem, QTabWidget, QToolBar, QToolButton, QVBoxLayout, QWidget)

from . import icons as zicons
from . import theme
from .batch import Batch, BatchPanel
from .dialogs import ExportDialog, NewVoiceDialog, StemsDialog
from .generation import Generation
from .panels.expert import ExpertPanel
from .panels.inspector import InspectorPanel, collect_issues, selection_issues
from .panels.mastering import MasteringPanel
from .panels.script import ScriptEdit, SentenceHighlighter, norm
from .panels.steps import StepBar
from .panels.status import ProductionStatus
from .panels.takes import TakesPanel
from .production import Production
from .session import Session
from .settings import AppSettings
from .timeline.view import fmt_time
from .transport import LevelMeter
from .worker_bridge import WorkerBridge

APP_NAME = "Zero Voice"
LAYOUT_VERSION = 2          # bump when toolbars/docks change: an older saved layout is ignored once
VERSION = "0.1.0"
LATER = {"M6": "Available in M6"}


# ---------------- small widgets ----------------
class StatusMonitor:
    """Status bar: engine state, VRAM (worker heartbeat), GPU utilisation (nvidia-smi, async), CPU/RAM, offline."""

    def __init__(self, win):
        self.win = win
        sb = win.statusBar()
        self.engine = QLabel("Engine: starting…")
        self.vram, self.gpu, self.cpu, self.ram = QLabel("VRAM –"), QLabel("GPU –"), QLabel("CPU –"), QLabel("RAM –")
        self.offline = QLabel("Offline ✔")
        self.offline.setToolTip("All processing is local; the engine runs with Hugging Face offline mode.")
        for w in (self.engine, self.vram, self.gpu, self.cpu, self.ram, self.offline):
            sb.addPermanentWidget(w)
        self.worker_rss = None
        self.proc = QProcess(win)
        self.proc.finished.connect(self._smi_done)
        psutil.cpu_percent()
        self.timer = QTimer(win, interval=2000, timeout=self.tick)
        self.timer.start()

    def set_engine(self, state: str, mode: str | None):
        names = {"starting": "starting…", "restarting": "restarting…", "idle": "ready (model not loaded)",
                 "loading": "loading model…", "loaded": "model loaded", "unloading": "unloading…",
                 "stopped": "stopped", "crashed": "stopped unexpectedly"}
        m = f" · {mode}" if mode and state not in ("starting", "restarting", "stopped", "crashed") else ""
        self.engine.setText(f"Engine: {names.get(state, state)}{m}")
        self.engine.setObjectName("badge_error" if state == "crashed" else "")
        self.engine.style().polish(self.engine)

    def on_heartbeat(self, hb: dict):
        a, r = hb.get("vram_allocated_gb"), hb.get("vram_reserved_gb")
        self.vram.setText(f"VRAM {a:.1f}/{r:.1f} GB" if a is not None else "VRAM –")
        self.worker_rss = hb.get("rss_gb")

    def tick(self):
        if self.proc.state() == QProcess.NotRunning:
            self.proc.start("nvidia-smi", ["--query-gpu=utilization.gpu,memory.used,memory.total",
                                           "--format=csv,noheader,nounits"])
        vm = psutil.virtual_memory()
        self.cpu.setText(f"CPU {psutil.cpu_percent():.0f} %")
        w = f" (engine {self.worker_rss:.1f})" if self.worker_rss else ""
        self.ram.setText(f"RAM {vm.used / 1024**3:.1f}/{vm.total / 1024**3:.0f} GB{w}")

    def stop(self):
        """Window closing: stop polling and finish any in-flight nvidia-smi before the QProcess is destroyed."""
        self.timer.stop()
        if getattr(self, "_stopped", False):       # closing twice is harmless
            return
        self._stopped = True
        self.proc.finished.disconnect(self._smi_done)
        if self.proc.state() != QProcess.NotRunning:
            self.proc.kill()
            self.proc.waitForFinished(1000)

    def _smi_done(self):
        out = bytes(self.proc.readAllStandardOutput()).decode(errors="replace").strip().splitlines()
        try:
            util, used, total = (float(x) for x in out[0].split(","))
            self.gpu.setText(f"GPU {util:.0f} % · {used / 1024:.1f}/{total / 1024:.0f} GB")
        except (IndexError, ValueError):
            self.gpu.setText("GPU –")


class SettingsDialog(QDialog):
    def __init__(self, win):
        super().__init__(win)
        self.setWindowTitle("Preferences")
        s = win.settings
        f = QFormLayout(self)
        self.theme = QComboBox(); self.theme.addItems(["dark", "light"]); self.theme.setCurrentText(s.get("ui/theme"))
        self.mode = QComboBox(); self.mode.addItems(["beginner", "expert"]); self.mode.setCurrentText(s.get("ui/mode"))
        self.idle = QSpinBox(); self.idle.setRange(1, 240); self.idle.setSuffix(" min"); self.idle.setValue(s.get("engine/idle_unload_min"))
        self.stock = QCheckBox("Use the stock engine (stable fallback; slower, identical output)")
        self.stock.setChecked(s.get("engine/stock_fallback"))
        self.projects = QLineEdit(s.get("paths/projects"))
        self.audacity = QLineEdit(s.get("paths/audacity")); self.audacity.setPlaceholderText("Not set (Audacity not installed)")
        b = QPushButton("Browse…"); b.clicked.connect(self._browse_audacity)
        row = QHBoxLayout(); row.addWidget(self.audacity); row.addWidget(b)
        f.addRow("Theme", self.theme); f.addRow("Mode", self.mode)
        f.addRow("Unload model after idle", self.idle); f.addRow("", self.stock)
        f.addRow("Projects folder", self.projects); f.addRow("Audacity", row)
        consent = QLabel("Consent enforcement: always on (voices without a consent record are refused).")
        consent.setObjectName("muted"); f.addRow(consent)
        comp = QPushButton("Components && Updates…"); comp.clicked.connect(win.open_components)
        f.addRow("Components", comp)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept); bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _browse_audacity(self):
        p, _ = QFileDialog.getOpenFileName(self, "Audacity executable", "C:/Program Files", "audacity.exe (audacity.exe)")
        if p:
            self.audacity.setText(p)


# ---------------- main window ----------------
class MainWindow(QMainWindow):
    def __init__(self, settings: AppSettings | None = None, start_worker: bool = True):
        super().__init__()
        self.settings = settings or AppSettings()
        self.setWindowTitle(f"{APP_NAME} — no project")
        self.resize(1440, 880)
        self.voices: list[dict] = []
        self.presets: dict = {}
        self._pending: dict[str, str] = {}   # job id -> purpose
        self.max_latency_ms = 0.0
        self.bridge = WorkerBridge(stock=self.settings.get("engine/stock_fallback"),
                                   idle_timeout_s=60.0 * self.settings.get("engine/idle_unload_min"), parent=self)
        self._build_central()
        self._build_docks()
        self.session.attach_ui()
        self._build_actions()
        self._build_menus()
        self._build_toolbars()
        self.monitor = StatusMonitor(self)
        self.prod_status = ProductionStatus(self)         # Phase 6I-B: global production status meter
        self.statusBar().insertWidget(0, self.prod_status, 0)       # fixed 280–400 px, no stretch
        self.batch.changed.connect(self.prod_status.refresh)
        self._wire_bridge()
        self.apply_theme(self.settings.get("ui/theme"))
        self.dock_voice.setMinimumWidth(280)            # 6K-B: voice / profile / script controls never clip
        self.resizeDocks([self.dock_voice, self.dock_right], [290, 400], Qt.Horizontal)
        self.resizeDocks([self.dock_bottom], [150], Qt.Vertical)
        self._default_state = self.saveState(LAYOUT_VERSION)
        st = self.settings.raw().value("window/state")
        if isinstance(st, QByteArray) and self.settings.raw().value("window/layout_version") == str(LAYOUT_VERSION):
            self.restoreGeometry(self.settings.raw().value("window/geometry", QByteArray()))
            self.restoreState(st, LAYOUT_VERSION)
            self._layout_restored = True
        if self.settings.raw().value("window/bottom_collapsed") in (True, "true"):
            QTimer.singleShot(0, lambda: self.set_bottom_collapsed(True))
        self.apply_mode(self.settings.get("ui/mode"))
        self._lat_last = time.perf_counter()
        self._lat = QTimer(self, interval=50, timeout=self._latency_tick)
        self._lat.start()
        if start_worker:
            QTimer.singleShot(0, self.bridge.start)

    # ---------- layout ----------
    def _build_central(self):
        from .editor import Editor
        self.editor = Editor(self.settings, self)
        self.timeline = self.editor.canvas
        sel = QLabel()
        self.editor.selection_text.connect(sel.setText)
        self.editor._sel_changed(self.editor.canvas.sel)
        self.editor.log.connect(lambda m: self._log(m))
        sel.setObjectName("muted")
        sel.setFont(QFont("Cascadia Mono", 9))
        box = QWidget(); v = QVBoxLayout(box); v.setContentsMargins(0, 0, 0, 0); v.setSpacing(0)
        v.addWidget(self.editor.view, 1); v.addWidget(sel)
        self.setCentralWidget(box)

    def _dock(self, title, widget, area, name):
        d = QDockWidget(title, self)
        d.setObjectName(name)
        d.setWidget(widget)
        d.setFeatures(QDockWidget.DockWidgetMovable | QDockWidget.DockWidgetFloatable | QDockWidget.DockWidgetClosable)
        self.addDockWidget(area, d)
        return d

    def _build_docks(self):
        self._norm = norm
        self.gen = Generation(self.bridge, self.editor, self.settings, self)
        self.session = Session(self)
        self.session.changed.connect(lambda: self._update_title())
        self.prod = Production(self.bridge, self.editor, self.gen, self.settings, self)
        from .metadata_export import MetadataExporter
        self.metadata = MetadataExporter(self)          # 6J-A subtitles / timeline metadata
        self.production_id = ""
        self._last_export = None
        self.prod.exported.connect(self._on_exported)
        self.prod.folder_fn = self.session.current_folder
        self.editor.record_folder = self._record_folder
        # Left: voice & script
        w = QWidget(); v = QVBoxLayout(w)
        v.setContentsMargins(10, 8, 10, 8); v.setSpacing(5)

        def section(t):
            lb = QLabel(t); lb.setObjectName("section"); return lb
        v.addWidget(section("VOICE"))
        self.voice_combo = QComboBox(); self.voice_combo.setPlaceholderText("Loading voices…")
        vrow = QHBoxLayout(); vrow.setSpacing(4); vrow.addWidget(self.voice_combo, 1)
        self.b_voice_test = QToolButton(); self.b_voice_test.setText("▶ Test")
        self.b_voice_test.setToolTip("Preview this voice with a test sentence (not added to the project)")
        self.b_voice_new = QToolButton(); self.b_voice_new.setText("＋")
        self.b_voice_new.setToolTip("New voice profile from your recordings (consent required)")
        vrow.addWidget(self.b_voice_test); vrow.addWidget(self.b_voice_new)
        v.addLayout(vrow)
        # performance profile for the whole script / selected sentences (Phase 6L-F); generation uses the voice above
        prow = QHBoxLayout(); prow.setSpacing(4)
        self.perf_combo = QComboBox(); self.perf_combo.setObjectName("perf_combo")
        self.perf_combo.setToolTip("Performance profile to assign. Sentences keep it through save/load, inspection "
                                   "and regeneration.")
        self.b_perf_sel = QToolButton(); self.b_perf_sel.setText("Sentences")
        self.b_perf_sel.setToolTip("Assign to the sentences selected in the script (or the sentence at the cursor), "
                                   "then render them with it. Other sentences are not changed. Undoable.")
        self.b_perf_all = QToolButton(); self.b_perf_all.setText("All")
        self.b_perf_all.setToolTip("Assign to the entire script and render the sentences that need it. Undoable.")
        prow.addWidget(QLabel("Performance")); prow.addWidget(self.perf_combo, 1)
        v.addLayout(prow)
        arow = QHBoxLayout(); arow.setSpacing(4)                 # assign buttons on their own row (narrow panel)
        arow.addWidget(QLabel("Assign to")); arow.addWidget(self.b_perf_sel, 1); arow.addWidget(self.b_perf_all, 1)
        self.b_perf_sel.setText("Selected sentences")
        v.addLayout(arow)
        for cb in (self.voice_combo, self.perf_combo):   # (style list: below)          # never wider than the panel: elide long names
            cb.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon); cb.setMinimumContentsLength(8)
        self.perf_label = QLabel(""); self.perf_label.setObjectName("perf_label"); self.perf_label.setWordWrap(True)
        v.addWidget(self.perf_label)
        # 15 favourite profiles + the always-available Signature Voice (Phase 6M-A/B); built when the store exists
        self.fav_holder = QVBoxLayout(); self.fav_holder.setContentsMargins(0, 0, 0, 0)
        v.addLayout(self.fav_holder)
        self.consent_label = QLabel(""); self.consent_label.setWordWrap(True); v.addWidget(self.consent_label)
        v.addWidget(section("STYLE"))
        self.style_combo = QComboBox(); self.style_combo.setPlaceholderText("Loading presets…")
        self.style_combo.setSizeAdjustPolicy(QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.style_combo.setMinimumContentsLength(8)
        v.addWidget(self.style_combo)
        v.addWidget(section("SCRIPT"))
        self.script = ScriptEdit(); self.script.setPlaceholderText("Type or paste your script here…")
        self.script.paste_joined.connect(lambda w: (
            self._log(f"Paste check: the pasted text joined an existing word ({w}) — the cursor was inside a word. "
                      "Your text was not changed; check that spot (Ctrl+Z undoes the paste)."),
            self.statusBar().showMessage(f"Paste joined a word: {w} — check the script (Ctrl+Z undoes it)", 15000)))
        self.script.setObjectName("script"); self.script.setMinimumHeight(120)
        self.highlighter = SentenceHighlighter(self.script.document(), lambda: self.settings.get("ui/theme"))
        v.addWidget(self.script, 1)
        self.script_stats = QLabel(); self.script_stats.setObjectName("muted"); self.script_stats.setWordWrap(True)
        v.addWidget(self.script_stats)
        self.legend = QLabel(); self.legend.setWordWrap(True)
        v.addWidget(self.legend)
        self.hints_label = QLabel(); self.hints_label.setWordWrap(True); self.hints_label.setObjectName("muted")
        self.hints_label.setTextFormat(Qt.RichText)
        self.hints_label.linkActivated.connect(lambda _l: self.show_delivery_hints())
        self.hints_label.setToolTip("Punctuation-based delivery guidance: how commas, full stops, ? and ! shape the "
                                    "voice. Advice only — your script is never changed automatically.")
        v.addWidget(self.hints_label)
        self.generate_btn = QPushButton("Generate"); self.generate_btn.setObjectName("primary")
        self.generate_btn.setEnabled(False)
        self.generate_btn.clicked.connect(self.generate)
        v.addWidget(self.generate_btn)
        self.gen_progress = QProgressBar(); self.gen_progress.setVisible(False)
        v.addWidget(self.gen_progress)
        self.cb_auto_inspect = QCheckBox("Inspect after generating")
        self.cb_auto_inspect.setToolTip("Generate → Inspect: check every sentence with speech recognition when "
                                        "generation finishes (Qwen is unloaded first).")
        self.cb_auto_master = QCheckBox("Master after generating")
        self.cb_auto_master.setToolTip("Master the timeline with the style's mastering preset when generation (and "
                                       "inspection, if on) finishes. The raw takes are never changed.")
        for cb, key in ((self.cb_auto_inspect, "workflow/auto_inspect"), (self.cb_auto_master, "workflow/auto_master")):
            cb.setChecked(self.settings.get(key))
            cb.toggled.connect(lambda on, k=key: self.settings.set(k, bool(on)))
            v.addWidget(cb)
        self.voice_combo.currentIndexChanged.connect(self._voice_changed)
        left = QScrollArea(); left.setWidget(w); left.setWidgetResizable(True)
        left.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff); left.setFrameShape(QScrollArea.NoFrame)
        left.setMinimumHeight(140)
        self.dock_voice = self._dock("Voice && Script", left, Qt.LeftDockWidgetArea, "dock_voice")

        # Right: Voice Expert / Inspector / Mastering
        self.right_tabs = QTabWidget()
        from ..user_presets import UserPresets
        try:
            up = UserPresets()
        except Exception:            # a damaged user preset file must never stop the app
            up = None
        self.expert = ExpertPanel(up)
        self.expert.snapshot = lambda: {"base": self.style_combo.currentData(), "voice": self.voice_combo.currentData()}
        self.right_tabs.addTab(self.expert, "Voice Expert")
        self.expert.set_folds(set(filter(None, self.settings.get("ui/expert_folded").split("|"))))
        self.expert.fold_changed.connect(lambda *_: self.settings.set(
            "ui/expert_folded", "|".join(sorted(self.expert.folds_closed()))))
        from .panels.studio import StudioPanel
        self.studio = StudioPanel()                      # Phase 6C-A: Final Voice Studio
        self.right_tabs.addTab(self._scroll(self.studio), "Final Studio")
        self.favs = None
        if self.expert.store is not None:
            from .panels.profiles import FavoritesBar
            self.favs = FavoritesBar(self.expert.store)
            self.fav_holder.addWidget(self.favs)
        self.inspector = InspectorPanel()
        self.mastering = MasteringPanel()
        self.right_tabs.addTab(self.inspector, "Inspector")
        self.right_tabs.addTab(self._scroll(self.mastering), "Mastering")

        self.dock_right = self._dock("Expert · Inspect · Master", self.right_tabs, Qt.RightDockWidgetArea, "dock_right")

        # Bottom: Queue / Takes / Log
        self.bottom_tabs = QTabWidget()
        self.queue = QTableWidget(0, 5)
        self.queue.setHorizontalHeaderLabels(["Job", "Task", "State", "Progress", ""])
        self.queue.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.queue.verticalHeader().setVisible(False)
        self.queue.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.b_clear_jobs = QToolButton(); self.b_clear_jobs.setObjectName("collapse")
        self.b_clear_jobs.setText("Clear completed"); self.b_clear_jobs.clicked.connect(self.clear_completed_jobs)
        self.b_clear_jobs.setToolTip("Remove finished, failed and cancelled jobs from the Queue")
        self.bottom_tabs.addTab(self.queue, "Queue")
        self.takes_panel = TakesPanel()
        self.bottom_tabs.addTab(self.takes_panel, "Takes")
        self.log = QPlainTextEdit(); self.log.setReadOnly(True); self.log.setMaximumBlockCount(2000)
        self.bottom_tabs.addTab(self.log, "Log")
        self.batch = Batch(self.bridge, self.settings, self)
        self.batch_panel = BatchPanel(self.batch, lambda: (self.voice_combo.currentData() if self._voice_ok() else None,
                                                           self.style_combo.currentData()),
                                      self._exports_dir() / "batch")
        self.bottom_tabs.addTab(self.batch_panel, "Batch")
        self.batch.log.connect(self._log)
        self.b_collapse = QToolButton(); self.b_collapse.setObjectName("collapse")
        self.b_collapse.clicked.connect(lambda: self.set_bottom_collapsed(not self._bottom_collapsed))
        corner = QWidget(); cl = QHBoxLayout(corner); cl.setContentsMargins(0, 0, 4, 0); cl.setSpacing(4)
        cl.addWidget(self.b_clear_jobs); cl.addWidget(self.b_collapse)
        self.bottom_tabs.setCornerWidget(corner, Qt.TopRightCorner)
        self.bottom_tabs.tabBarClicked.connect(lambda _i: self._bottom_collapsed and self.set_bottom_collapsed(False))
        self.bottom_tabs.setMinimumHeight(self.bottom_tabs.tabBar().sizeHint().height() + 6)
        self.dock_bottom = self._dock("Queue · Takes · Log", self.bottom_tabs, Qt.BottomDockWidgetArea, "dock_bottom")
        self._bottom_collapsed = False
        self._set_collapse_label()

    def _act(self, text, slot=None, shortcut=None, later=None, checkable=False):
        a = QAction(text, self)
        if shortcut:
            a.setShortcut(QKeySequence(shortcut))
        if checkable:
            a.setCheckable(True)
        if later:
            a.setEnabled(False)
            a.setToolTip(LATER[later]); a.setStatusTip(LATER[later])
        elif slot:
            a.triggered.connect(slot)
        return a

    def _build_actions(self):
        A = self._act
        self.a = {
            # file
            "new": A("&New Project", self.new_project, "Ctrl+N"), "open": A("&Open…", lambda: self.session.open_dialog(), "Ctrl+O"),
            "save": A("&Save", lambda: self.session.save(), "Ctrl+S"),
            "save_as": A("Save &As…", lambda: self.session.save_as(), "Ctrl+Shift+S"),
            "import": A("&Import Audio…", lambda: self.editor.import_dialog(self), "Ctrl+Shift+I"),
            "sections": A("Sections && C&hapters…", self.open_sections),
            "export": A("&Export Audio…", self.export_audio, "Ctrl+Shift+E"),
            "stems": A("Export S&tems…", lambda: self.export_stems(False)),
            "export_subs": A("&Generate Subtitles…", self.generate_subtitles),
            "export_package": A("Export &Video Production Package…", self.export_package),
            "export_meta": A("Export Timeline &Metadata…", lambda: self.export_metadata(("json", "csv", "txt"))),
            "audacity": A("Edit in Au&dacity…", lambda: self.export_stems(True)),
            "close": A("&Close Project", lambda: self.session.close()), "exit": A("E&xit", self.close, "Ctrl+Q"),
            # edit
            "undo": A("&Undo", self.editor.undo.undo, "Ctrl+Z"), "redo": A("&Redo", self.editor.undo.redo, "Ctrl+Y"),
            "cut": A("Cu&t", self.editor.cut, "Ctrl+X"), "copy": A("&Copy", self.editor.copy, "Ctrl+C"),
            "paste": A("&Paste", self.editor.paste, "Ctrl+V"), "delete": A("&Delete", self.editor.delete, "Del"),
            "split": A("Sp&lit", self.editor.split, "Ctrl+I"), "trim": A("&Trim to Selection", self.editor.trim, "Ctrl+T"),
            "select_all": A("Select &All", self.editor.select_all, "Ctrl+A"), "prefs": A("Pre&ferences…", self.open_settings, "Ctrl+,"),
            "components": A("Components && &Updates…", self.open_components),
            # view
            "zoom_in": A("Zoom &In", self.editor.zoom_in, "Ctrl+1"), "zoom_out": A("Zoom &Out", self.editor.zoom_out, "Ctrl+3"),
            "zoom_fit": A("&Fit to Width", self.editor.zoom_fit, "Ctrl+F"),
            "vzoom_in": A("Taller &Tracks", self.editor.vzoom_in, "Ctrl+Shift+Up"),
            "vzoom_out": A("Shorter T&racks", self.editor.vzoom_out, "Ctrl+Shift+Down"),
            "auto_fit": A("Fit to Width After &Generating", lambda on: self.settings.set("ui/auto_fit", bool(on)), checkable=True),
            "reset_layout": A("&Reset Workspace Layout", self.reset_layout),
            "clear_jobs": A("&Clear Completed Jobs", self.clear_completed_jobs),
            # generate
            "gen_all": A("Generate &All", self.generate, "Ctrl+G"),
            "gen_sel": A("Generate &Selected Sentences", self.generate_selected, "Ctrl+Shift+G"),
            "batch": A("&Batch Generate…", self.show_batch),
            "regen": A("&Regenerate Flagged", self.regenerate_flagged), "new_take": A("New &Take for Sentence", lambda: self._new_take(self.takes_panel.selected_units())),
            "stop": A("&Stop", lambda: self.gen.stop(), "Esc"),
            "alts": A("Generate &Alternatives for Sentence", lambda: self._alternatives(self.expert.alt_count.value())),
            "new_voice": A("New &Voice Profile…", self.new_voice_profile),
            "test_voice": A("&Test Voice…", self.test_voice),
            "hints": A("&Delivery Hints…", lambda: self.show_delivery_hints()),
            "stop_now": A("Stop &Now (restart engine)", lambda: self.gen.stop_now()),
            # audio
            "play": A("&Play / Pause", self.editor.play_pause, "Space"), "stop_play": A("S&top", self.editor.stop),
            "skip_start": A("Skip to &Start", self.editor.skip_start, "Home"),
            "skip_end": A("Skip to &End", self.editor.skip_end, "End"),
            "ab": A("Compare Raw / &Mastered", self.ab_master, "Ctrl+B"),
            "record": A("&Record", self.editor.record, "R", checkable=True), "loop": A("&Loop Selection", self.editor.loop, "L"),
            "device": A("Audio &Device…", lambda: self.editor.device_dialog(self)),
            # inspect
            "insp_all": A("Inspect &All", self.inspect_all), "insp_sel": A("Inspect &Selection", self.inspect_selection),
            "next_issue": A("&Next Issue", lambda: self.inspector.step(1), "F8"),
            "prev_issue": A("&Previous Issue", lambda: self.inspector.step(-1), "Shift+F8"),
            # tracks
            "add_track": A("&Add Track", self.editor.add_track), "rm_track": A("&Remove Track", self.editor.remove_track),
            # tools
            "master": A("&Mastering Panel…", self.show_mastering), "master_now": A("&Master", self.master_now, "Ctrl+M"), "engine_status": A("&Engine Status…", self.show_engine_status),
            "clean_cache": A("&Clean Up Cache and Renders…", self.clean_timeline_cache),
            "unload": A("&Unload Models", self.unload_models), "restart": A("&Restart Engine", self.restart_engine),
            "stock": A("Use &Stock Engine (fallback)", self.toggle_stock, checkable=True),
            # help
            "guide": A("&Getting Started", self.show_guide, "F1"),
            "shortcuts": A("&Keyboard Shortcuts", self.show_shortcuts), "about": A("&About Zero Voice", self.show_about),
        }
        self.a["stock"].setChecked(self.settings.get("engine/stock_fallback"))
        self.a["auto_fit"].setChecked(self.settings.get("ui/auto_fit"))
        self.a["insp_all"].setText("&Inspect All")
        u = self.editor.undo
        u.canUndoChanged.connect(self.a["undo"].setEnabled); u.canRedoChanged.connect(self.a["redo"].setEnabled)
        u.undoTextChanged.connect(lambda t: self.a["undo"].setText(f"&Undo {t}".strip()))
        u.redoTextChanged.connect(lambda t: self.a["redo"].setText(f"&Redo {t}".strip()))
        self.a["undo"].setEnabled(False); self.a["redo"].setEnabled(False)
        self.theme_group = QActionGroup(self)
        self.a["theme_dark"] = A("&Dark", lambda: self.set_theme("dark"), checkable=True)
        self.a["theme_light"] = A("&Light", lambda: self.set_theme("light"), checkable=True)
        self.mode_group = QActionGroup(self)
        self.a["mode_beginner"] = A("&Beginner Mode", lambda: self.set_mode("beginner"), checkable=True)
        self.a["mode_expert"] = A("&Expert Mode", lambda: self.set_mode("expert"), checkable=True)
        for k in ("theme_dark", "theme_light"):
            self.theme_group.addAction(self.a[k])
        for k in ("mode_beginner", "mode_expert"):
            self.mode_group.addAction(self.a[k])

    def _build_menus(self):
        mb, a = self.menuBar(), self.a

        def menu(title, keys):
            m = mb.addMenu(title)
            for k in keys:
                m.addSeparator() if k == "-" else m.addAction(a[k])
            return m
        fm = menu("&File", ["new", "open"])
        self.recent_menu = fm.addMenu("Open &Recent")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        for k in ["save", "save_as", "-", "import", "sections", "export", "export_subs", "export_meta", "export_package", "stems",
                  "audacity", "-", "close", "exit"]:
            fm.addSeparator() if k == "-" else fm.addAction(a[k])
        menu("&Edit", ["undo", "redo", "-", "cut", "copy", "paste", "delete", "split", "trim", "-", "select_all", "-", "prefs", "components"])
        vm = menu("&View", ["zoom_in", "zoom_out", "zoom_fit", "vzoom_in", "vzoom_out", "auto_fit", "-",
                            "mode_beginner", "mode_expert", "-"])
        tm = vm.addMenu("&Theme"); tm.addAction(a["theme_dark"]); tm.addAction(a["theme_light"])
        pm = vm.addMenu("Show &Panels")
        for d, sc in ((self.dock_voice, "Ctrl+Alt+1"), (self.dock_right, "Ctrl+Alt+2"), (self.dock_bottom, "Ctrl+J")):
            t = d.toggleViewAction(); t.setShortcut(QKeySequence(sc)); pm.addAction(t)
        vm.addSeparator(); vm.addAction(a["clear_jobs"]); vm.addAction(a["reset_layout"])
        menu("&Generate", ["gen_all", "gen_sel", "regen", "new_take", "alts", "-", "new_voice", "test_voice", "hints", "-", "batch", "-", "stop", "stop_now"])
        menu("&Audio", ["play", "stop_play", "record", "loop", "skip_start", "skip_end", "-", "ab", "-", "device"])
        menu("&Inspect", ["insp_all", "insp_sel", "-", "next_issue", "prev_issue"])
        self.tracks_menu = menu("&Tracks", ["add_track", "rm_track"])
        menu("T&ools", ["master_now", "master", "-", "engine_status", "unload", "restart", "stock", "-", "clean_cache"])
        menu("&Help", ["guide", "shortcuts", "-", "about"])

    ICONS_DOCK: dict = {}

    def _build_toolbars(self):
        a = self.a
        self.ICONS_DOCK = {}

        def tb(name, keys, break_before=False):
            if break_before:
                self.addToolBarBreak()
            t = QToolBar(name, self); t.setObjectName(f"tb_{name.lower()}"); t.setMovable(True)
            t.setToolButtonStyle(Qt.ToolButtonIconOnly)
            for k in keys:
                t.addSeparator() if k == "-" else t.addAction(a[k])
            self.addToolBar(t)
            return t
        size = QSize(20, 20)
        tb("File", ["new", "open", "save", "-", "import", "export"])
        tr = tb("Transport", ["skip_start", "play", "stop_play", "record", "skip_end", "loop"])
        self.clock = QLabel("00:00:00.000"); self.clock.setObjectName("clock")
        self.clock.setToolTip("Playhead position (h:m:s.ms)")
        tr.addSeparator(); tr.addWidget(self.clock)
        self.meter = LevelMeter(lambda: self.settings.get("ui/theme"))
        tr.addWidget(self.meter)
        tb("History", ["undo", "redo"])
        pn = tb("Panels", [])
        for d, ic in ((self.dock_voice, "panel_left"), (self.dock_right, "panel_right"), (self.dock_bottom, "panel_bottom")):
            act = d.toggleViewAction()
            self.ICONS_DOCK[ic] = act
            pn.addAction(act)
        self.addToolBarBreak()
        g = QToolBar("Production", self); g.setObjectName("tb_generate"); g.setMovable(True)
        self.prod_buttons = {}
        for k, label, name in (("gen_all", "Generate", "generate"), ("stop", "Stop", "quiet"),
                               ("insp_all", "Inspect", "prod"), ("master_now", "Master", "prod"),
                               ("export", "Export", "prod"), ("ab", "A/B", "quiet")):
            b = QToolButton(); b.setDefaultAction(a[k]); b.setObjectName(name)
            b.setToolButtonStyle(Qt.ToolButtonTextBesideIcon); b.setText(label); b.setIconSize(size)
            a[k].setIconText(label)
            g.addWidget(b); self.prod_buttons[k] = b
            if k == "stop":
                g.addAction(a["stop_now"])
                g.addSeparator()
        self.addToolBar(g)
        tb("Edit", ["cut", "copy", "paste", "trim", "split"])
        tb("View", ["zoom_in", "zoom_out", "zoom_fit", "vzoom_in", "vzoom_out"])
        for t in self.findChildren(QToolBar):
            t.setIconSize(size)
        st = QToolBar("Steps", self); st.setObjectName("tb_steps"); st.setMovable(False)
        self.addToolBarBreak()
        self.steps = StepBar()
        self.steps.step_clicked.connect(self._go_step)
        self.steps_action = st.addWidget(self.steps)
        self.steps_bar = st
        self.addToolBar(st)
        self._steps_timer = QTimer(self, interval=400, timeout=self._update_steps)
        self._steps_timer.start()
        self._transport_timer = QTimer(self, interval=40, timeout=self._transport_tick)
        self._transport_timer.start()

    ICONS = {"new": "new", "open": "open", "save": "save", "import": "import", "export": "export",
             "skip_start": "skip_start", "play": "play", "stop_play": "stop", "record": "record",
             "skip_end": "skip_end", "loop": "loop", "undo": "undo", "redo": "redo", "cut": "cut", "copy": "copy",
             "paste": "paste", "trim": "trim", "split": "split", "zoom_in": "zoom_in", "zoom_out": "zoom_out",
             "zoom_fit": "zoom_fit", "vzoom_in": "vzoom_in", "vzoom_out": "vzoom_out", "gen_all": "generate",
             "stop": "stop_gen", "insp_all": "inspect", "master_now": "master", "master": "master", "ab": "ab",
             "clear_jobs": "clear", "add_track": "add_track", "rm_track": "rm_track", "stop_now": "stop_gen"}

    def _apply_icons(self, name: str):
        for k, ic in self.ICONS.items():
            col = "error" if k == "record" else "on_accent" if k == "gen_all" else "text"
            self.a[k].setIcon(zicons.icon(ic, name, col))
        for ic, act in self.ICONS_DOCK.items():
            act.setIcon(zicons.icon(ic, name))
            act.setToolTip(f"Show / hide the {act.text().replace('&', '')} panel ({act.shortcut().toString()})")
        self._icon_play = zicons.icon("play", name)
        self._icon_pause = zicons.icon("pause", name)
        self._play_icon_state = None
        for k, act in self.a.items():          # tooltips name the shortcut
            sc = act.shortcut().toString(QKeySequence.NativeText)
            txt = act.text().replace("&", "")
            act.setToolTip(f"{txt} ({sc})" if sc else txt)

    def _transport_tick(self):
        ed = self.editor
        playing = ed.player.playing
        if playing != self._play_icon_state:
            self._play_icon_state = playing
            self.a["play"].setIcon(self._icon_pause if playing else self._icon_play)
            self.a["play"].setText("&Pause" if playing else "&Play / Pause")
        self.clock.setText(fmt_time(ed.position()))
        self._sync_script(ed.position())
        if ed.recorder is not None and ed.recorder.recording:
            lv = ed.input_level()
            self.meter.feed((lv, lv))
        elif playing:
            self.meter.feed(ed.player.meter)
        else:
            self.meter.feed(None)

    # ---------- worker ----------
    def _wire_bridge(self):
        b = self.bridge
        b.engine_state.connect(lambda s: self.monitor.set_engine(s, (b.hello or {}).get("mode") if s != "loaded" else self._mode_name()))
        b.started.connect(self._worker_started)
        b.failed.connect(lambda e: self._log(f"Engine failed to start: {e}"))
        b.heartbeat.connect(self.monitor.on_heartbeat)
        b.job_changed.connect(self._job_changed)
        b.job_changed.connect(self.prod_status.on_job)
        b.engine_state.connect(self.prod_status.on_engine)
        b.event.connect(self._on_event)
        b.engine_state.connect(lambda _s: (self._update_generate(), self.expert.set_engine(self._mode_name())))
        g = self.gen
        g.log.connect(self._log)
        g.busy_changed.connect(self._gen_busy)
        g.busy_changed.connect(self.prod_status.refresh)
        g.busy_changed.connect(self._studio_after_busy)
        g.stop_now_available.connect(lambda on: self.a["stop_now"].setEnabled(on))
        g.info_changed.connect(self._gen_info)
        g.compare_ready.connect(self.takes_panel.set_compare)
        self.editor.record_state.connect(self._record_state)
        from .panels.record import RecordPanel
        self.record_panel = RecordPanel(self.editor, self.settings, self.a["record"])
        self.right_tabs.addTab(self.record_panel, "Record")
        from .panels.cleanup import CleanupPanel
        self.cleanup_panel = CleanupPanel(self.editor, progress=self._cleanup_progress,
                                          save_reference=lambda path: self.new_voice_profile(references=[path]))
        self.right_tabs.addTab(self.cleanup_panel, "Cleanup")
        self.editor.cleanup_lost.connect(self._cleanup_lost)
        from .panels.stt import SpeechToTextPanel            # 6Q
        self.stt_panel = SpeechToTextPanel(self)
        self.right_tabs.addTab(self._scroll(self.stt_panel), "Speech to Text")
        self.stt_panel.changed.connect(lambda: self.session.changed.emit() if hasattr(self, "session") else None)
        pr = self.prod
        pr.log.connect(self._log)
        pr.busy_changed.connect(self._prod_busy)
        pr.busy_changed.connect(self.prod_status.refresh)
        pr.mastered.connect(self.mastering.set_report)
        pr.exported.connect(lambda _r: setattr(self, "_exported_for", self.editor.project))
        pr.selection_inspected.connect(self._selection_inspected)
        self.mastering.master.connect(pr.master)
        self.mastering.play.connect(self._play_master)
        self.mastering.stop.connect(self.editor.stop_preview)
        self.editor.project_changed.connect(lambda: self.mastering.set_current(pr.master_current()))
        self.editor.project_changed.connect(self._refresh_inspector)
        self.inspector.inspect_all.connect(self.inspect_all)
        self.inspector.regenerate.connect(self.regenerate_flagged)
        self.inspector.seek.connect(self._seek_issue)
        self.inspector.play_unit.connect(self._play_unit)
        self.inspector.review.connect(lambda u, t, on: self.gen.decide("review" if on else "unreview", u, t))
        self.inspector.back.connect(lambda: (setattr(self, "_sel_issues", None), self._refresh_inspector()))
        for k, c in self.expert.regen.items():             # regeneration limits are remembered (Settings)
            c.setValue(self.settings.get(f"regen/{k}"))
            c.valueChanged.connect(lambda v, key=k: self.settings.set(f"regen/{key}", v))
        self.expert.changed.connect(lambda: self.takes_panel.set_current_params(self.expert.params()))
        ex = self.expert
        ex.preset_selected.connect(self._apply_preset)
        ex.post_apply.connect(lambda: self.gen.set_delivery(post=self.current_post(), label="Voice Processing"))
        ex.unit_apply.connect(lambda u, d: self.gen.set_delivery(units={str(u): d}, label=f"Sentence {u + 1} Delivery"))
        ex.alternatives.connect(self._alternatives)
        ex.accent_requested.connect(self._accent_takes)
        ex.post_ab.connect(self.ab_processed)
        self.b_voice_new.clicked.connect(self.new_voice_profile)
        self.b_voice_test.clicked.connect(lambda: self.test_voice())
        self.takes_panel.units.itemSelectionChanged.connect(lambda: self.expert.set_unit(self.takes_panel._unit()))
        self.takes_panel.units.itemSelectionChanged.connect(lambda: self.studio.set_unit(self.takes_panel._unit()))
        st = self.studio
        if self.favs:
            fb = self.favs
            fb.select.connect(self.load_profile)
            fb.signature.connect(self.load_signature)
            fb.save_new.connect(self.profile_save_new)
            fb.update.connect(self.profile_update)
            fb.assign.connect(self.profile_assign)
            fb.manage.connect(self.manage_profiles)
            fb.set_collapsed(self.settings.get("ui/favorites_collapsed"))
            fb.collapsed_changed.connect(lambda c: self.settings.set("ui/favorites_collapsed", bool(c)))
            self._prof_timer = QTimer(self); self._prof_timer.timeout.connect(self._update_profile_state)
            self._prof_timer.start(600)
        st.preview_requested.connect(self._studio_preview)
        st.ab_requested.connect(self._studio_ab)
        st.apply_requested.connect(self._studio_apply)
        st.measure_requested.connect(self.prod.measure)
        self.prod.measured.connect(st.show_measure)
        self.bridge.event.connect(self._studio_event)
        tp = self.takes_panel
        tp.decide.connect(lambda act, u, t: self.gen.decide(act, u, t))
        tp.new_take.connect(self._new_take)
        tp.preview.connect(lambda tag, wav, m: self.gen.preview(tag, wav, m))
        tp.stop_preview.connect(self.editor.stop_preview)
        tp.unit_activated.connect(self._jump_to_unit)
        tp.units.itemSelectionChanged.connect(self._maybe_compare)
        tp.matched.toggled.connect(lambda _on: self._maybe_compare())
        self.script.textChanged.connect(self._update_generate)
        self.script.textChanged.connect(self._update_script_stats)
        self.script.textChanged.connect(self._update_hints)
        b.event.connect(self._gen_progress_event)
        g.info_changed.connect(lambda _i: QTimer.singleShot(0, self._update_script_stats))
        self.editor.project_changed.connect(self._update_actions)
        self.editor.project_changed.connect(self._update_script_stats)
        self.editor.canvas.selection_changed.connect(lambda _s: self.a["rm_track"].setEnabled(
            self.editor.removable_track() is not None))
        pr.mastered.connect(lambda _r: self._update_actions())
        self.mastering.raw.connect(self._play_raw)
        self.expert.open_mastering.connect(self.show_mastering)
        self.mastering.ab.connect(self.ab_master)
        self._update_actions()
        self._update_script_stats()
        self.script.sentence_activated.connect(self._jump_to_sentence)
        self.script.sentence_clicked.connect(self._locate_sentence)
        self.script.cursorPositionChanged.connect(self._update_perf)
        self.b_perf_sel.clicked.connect(lambda: self._assign_perf(self._script_units()))
        self.b_perf_all.clicked.connect(lambda: self._assign_perf(
            [u["index"] for u in (self.gen.info or {}).get("units") or []]))
        self.gen.busy_changed.connect(self._update_perf)
        self.style_combo.currentIndexChanged.connect(self._style_changed)
        self.voice_combo.currentIndexChanged.connect(lambda _i: self._update_generate())
        self.a["stop"].setEnabled(False); self.a["stop_now"].setEnabled(False)
        self._update_generate()      # nothing generate-related is enabled until engine, voice, style and script are ready

    def _mode_name(self):
        return "stock" if self.bridge.stock else "fast"

    def _exports_dir(self) -> Path:
        return Path(self.settings.get("paths/exports") or Path(self.settings.get("paths/projects")) / "exports")

    def _worker_started(self, hello):
        self._log(f"Engine worker ready (pid {hello['pid']}, {hello['mode']} engine, protocol {hello['protocol']}).")
        self.monitor.set_engine("idle", hello["mode"])
        feats = hello.get("features") or {}
        self.features = feats
        missing = [c for c in ("tts", "whisper") if c in feats and not feats[c]]
        if missing:
            from ..components import missing_message
            self._log(missing_message(missing))
        self._update_notice()
        for op in ("list_voices", "list_presets"):
            jid = self.bridge.submit(op)
            if jid:
                self._pending[jid] = op

    def _on_event(self, ev):
        t, jid = ev["type"], ev.get("id")
        if t in ("heartbeat",):
            return
        if t in ("result", "error", "cancelled") and jid in self._pending:
            purpose = self._pending.pop(jid)
            if t == "result" and purpose == "list_voices":
                self._set_voices(ev["result"]["voices"])
            elif t == "result" and purpose == "list_presets":
                self._set_presets(ev["result"])
            elif t == "result" and purpose == "create_voice":
                self._set_voices(ev["result"]["voices"])
                self._log(f"Voice profile created: {ev['result']['voice']} (private, local). Use ▶ Test to hear it.")
            elif t == "result" and purpose == "voice_test":
                self.gen.preview("voicetest", ev["result"]["wav"])
                self._log(f"Voice test: {ev['result']['seconds']} s — {ev['result']['wav']}")
            elif t == "error" and purpose in ("create_voice", "voice_test"):
                QMessageBox.warning(self, "Voice", f"{ev.get('error')}")
        if t == "state":
            self._log(f"Engine {ev['engine']} ({ev.get('mode')})")
        elif t == "error":
            self._log(f"Error{' in ' + jid if jid else ''}: {ev.get('error')}")

    def _voices_imported(self):
        from ..voices import list_voices          # 6M-C: voices added by a profile import (no engine work)
        self._set_voices(list_voices())

    def _set_voices(self, voices):
        """(Re)fill the voice list, keeping the user's choice across engine restarts."""
        keep = self._pending_ui.pop("voice", None) or self.voice_combo.currentData()
        self.voices = voices
        QTimer.singleShot(0, self._maybe_default)
        self.voice_combo.blockSignals(True)
        self.voice_combo.clear()
        for v in voices:
            self.voice_combo.addItem(v["name"] + ("  (default)" if v["default"] else ""), v["id"])
        d = next((i for i, v in enumerate(voices) if v["id"] == keep), None)
        if d is None:
            d = next((i for i, v in enumerate(voices) if v["default"]), 0)
        self.voice_combo.blockSignals(False)
        keep_p = self.perf_combo.currentData()
        self.perf_combo.clear()
        self.perf_combo.addItem("Project voice", None)
        for v in voices:
            self.perf_combo.addItem(v["name"], v["id"])
        self.perf_combo.setCurrentIndex(max(0, self.perf_combo.findData(keep_p)))
        self._update_perf()
        if voices:
            self.voice_combo.setCurrentIndex(-1)
            self.voice_combo.setCurrentIndex(d)

    def _voice_changed(self, i):
        if 0 <= i < len(self.voices):
            v = self.voices[i]
            self.consent_label.setText("✔ consent record on file" if v["consent"] else "✖ no consent record — cannot be used")
            self.consent_label.setObjectName("badge_ok" if v["consent"] else "badge_error")
            self.consent_label.style().polish(self.consent_label)

    def _set_presets(self, res):
        keep = self._pending_ui.pop("style", None) or self.style_combo.currentData()
        self.presets = res["styles"]
        QTimer.singleShot(0, self._maybe_default)
        self.gen.set_presets(self.presets)
        self.style_combo.blockSignals(True)
        self.style_combo.clear()
        for k, p in self.presets.items():
            name = p["name"] if p["name"] != k else k.replace("_", " ").title()   # preset files may omit a name
            p["name"] = name
            self.style_combo.addItem(name, k)
        i = self.style_combo.findData(keep)
        self.style_combo.blockSignals(False)
        if self.presets:      # keep the choice across engine restarts; otherwise the first style
            self.style_combo.setCurrentIndex(-1)
            self.style_combo.setCurrentIndex(i if i >= 0 else 0)

    # ---------- generation ----------
    def _style_changed(self, _i=None):
        self.expert.set_style(self.presets.get(self.style_combo.currentData()))
        if self.style_combo.currentData():
            self.expert.select_factory(self.style_combo.currentData())
        self.mastering.set_default((self.presets.get(self.style_combo.currentData()) or {}).get("mastering"))
        self._update_generate()

    def _voice_ok(self) -> bool:
        i = self.voice_combo.currentIndex()
        return 0 <= i < len(self.voices) and bool(self.voices[i]["consent"])

    def _update_generate(self):
        ok = (self.bridge.ready and not self.gen.busy and self._voice_ok() and bool(self.style_combo.currentData())
              and bool(self.script.toPlainText().strip()))
        self.generate_btn.setEnabled(ok)
        self.a["gen_all"].setEnabled(ok)
        self.a["gen_sel"].setEnabled(ok)
        self.a["new_take"].setEnabled(self.bridge.ready and not self.gen.busy and bool(self.gen.info))
        idle = self.bridge.ready and not self.gen.busy
        self.a["insp_all"].setEnabled(idle and bool(self.gen.info and self.gen.info.get("units")))
        self.a["regen"].setEnabled(idle and bool((self.gen.info or {}).get("flagged")))
        self.inspector.set_busy(not idle)
        self.inspector.b_inspect.setEnabled(self.a["insp_all"].isEnabled())
        why = ("" if ok else "Engine starting…" if not self.bridge.ready else "Generating…" if self.gen.busy else
               "Choose a voice with a consent record" if not self._voice_ok() else
               "Choose a style" if not self.style_combo.currentData() else "Type a script first")
        self.generate_btn.setToolTip(why)

    _layout_restored = False
    _shown_once = False

    def showEvent(self, e):
        """6K-B: first run (no saved layout): size the side panels once the window has its real size, so they are
        neither squeezed nor clipped. A saved layout is never touched."""
        super().showEvent(e)
        if not self._shown_once:
            self._shown_once = True
            if not self._layout_restored:
                QTimer.singleShot(0, lambda: self.resizeDocks([self.dock_voice, self.dock_right], [290, 400],
                                                              Qt.Horizontal))

    @staticmethod
    def _scroll(w):
        """6K-B: a tab that scrolls on small or scaled displays instead of forcing the window off screen."""
        from PySide6.QtWidgets import QFrame, QScrollArea
        sa = QScrollArea(); sa.setWidgetResizable(True); sa.setFrameShape(QFrame.NoFrame)
        sa.setWidget(w)              # horizontal scrolling only when the panel is narrower than its controls
        return sa

    def master_guard(self, what: str) -> bool:
        """6K-B: an assembled master project (sections) keeps its section clips unless the owner confirms that
        narration generation may replace them. True = go ahead."""
        secs = self.editor.project.sections
        if not secs:
            return True
        box = QMessageBox(QMessageBox.Warning, what,
                          f"This is an assembled master project with {len(secs)} section(s).\n\n{what} replaces "
                          "the Voice track — the assembled section clips — with newly generated narration. "
                          "Undo restores it.\n\nReplace the assembled sections?", parent=self)
        yes = box.addButton("Replace sections", QMessageBox.DestructiveRole)
        box.setDefaultButton(box.addButton(QMessageBox.Cancel))
        box.exec()
        return box.clickedButton() is yes

    def generate(self):
        if not self.generate_btn.isEnabled():
            return
        if not self.master_guard("Generate"):
            return
        if self.gen.info and QMessageBox.question(
                self, "Generate", "Generate a new project from the script?\nThe current takes stay on disk; the Voice "
                "track is replaced (Undo restores it).") != QMessageBox.Yes:
            return
        if self.gen.generate(self.script.toPlainText().strip(), self.voice_combo.currentData(),
                             self.style_combo.currentData(), self.expert.params(), self.current_post(),
                             seed=self.active_seed):
            self._auto_stage = "generated"

    def generate_selected(self):
        """New takes for the sentences selected (or under the cursor) in the script; whole project if none yet."""
        if not self.gen.info:
            return self.generate()
        cur = self.script.textCursor()
        text = cur.selectedText().replace("\u2029", "\n") or cur.block().text()
        from ..text import split_sentences
        wanted = {self._norm(s) for s in split_sentences(text)}
        units = [u["index"] for u in self.gen.info["units"] if self._norm(u["text"]) in wanted]
        if not units:
            self._log("The selected text does not match a generated sentence (edited text needs a new generation).")
            return
        self._new_take(units)

    def _new_take(self, units, count: int = 1):
        if units and self.master_guard("New take"):
            self.gen.new_take(units, self.expert.params(), count)

    # ---------- Phase 6B: advanced voice expert ----------
    def _target_units(self) -> list[int]:
        units = self.takes_panel.selected_units()
        if not units and self.gen.info and self.gen.info.get("units"):
            units = [0] if len(self.gen.info["units"]) == 1 else []
        return units

    def _alternatives(self, n: int):
        units = self._target_units()
        if not units:
            self._log("Select the sentence(s) in the Takes tab first.")
            return
        self._new_take(units, n)
        self._log(f"Generating {n} alternative take(s) for sentence(s) {', '.join(str(u + 1) for u in units)} — "
                  "compare them in the Takes tab.")

    def _accent_takes(self, accent: str):
        units = self._target_units()
        if not units:
            self._log("Select the sentence(s) in the Takes tab first.")
            return
        locked = [u for u in units if self.gen.info["units"][u]["approved"]]
        if locked:
            self._log(f"Approved sentences are skipped: {', '.join(str(u + 1) for u in locked)}.")
        self.gen.accent_takes([u for u in units if u not in locked], accent)

    def _apply_preset(self, d: dict):
        """A preset was chosen in Voice Expert: style and voice follow it (model/post/accent are set by the panel)."""
        i = self.style_combo.findData(d.get("base"))
        if i >= 0 and i != self.style_combo.currentIndex():
            self.style_combo.setCurrentIndex(i)
        if d.get("voice"):
            j = self.voice_combo.findData(d["voice"])
            if j >= 0:
                self.voice_combo.setCurrentIndex(j)
            else:
                self._log(f"The preset's voice '{d['voice']}' is not available; keeping the current voice.")

    _ab_processed = False

    # ---------- Voice Profile Manager / favourites (Phase 6M-A/B) ----------
    active_ref: str | None = None
    active_seed: int | None = None
    _default_done = False
    STUDIO_ONLY = ("bass_db", "mid_db", "treble_db", "presence_db", "deess", "peak_protect")

    def current_post(self) -> dict:
        """Post-processing to generate/apply with: Voice Expert (pauses, speed, volume, pitch, trim) + Final Studio
        tone, de-esser and protection. Absolute values, always rendered from the original takes (never stacked)."""
        from .. import postfx
        s = self.studio.settings()
        return postfx.compact({**postfx.normalize(self.expert.post()), **{k: s[k] for k in self.STUDIO_ONLY}})

    def current_profile(self) -> dict:
        m = self.mastering
        return {**self.expert.settings(), "post": self.current_post(), "seed": self.active_seed,
                "mastering": {"preset": m.preset.currentData(), "channels": m.channels.currentData()},
                "cleanup": self.cleanup_panel.profile_settings() if hasattr(self, "cleanup_panel") else None}

    def _profile_dirty(self) -> bool:
        from .. import postfx
        from ..voices import DEFAULT_VOICE
        ref, st = self.active_ref, self.expert.store
        if not ref or st is None:
            return False
        cur = self.current_profile()
        if ref == "signature":
            return cur["voice"] != DEFAULT_VOICE or bool(cur["params"]) or bool(cur["post"]) or \
                cur["seed"] is not None or cur["cleanup"] is not None
        try:
            d = st.resolve(ref)
        except Exception:
            return False
        if d.get("voice_only"):
            return cur["voice"] != d["voice"]
        if d.get("voice") and cur["voice"] != d["voice"]:
            return True
        if (d.get("mastering") or None) and cur["mastering"] != {**cur["mastering"], **d["mastering"]}:
            return True
        return cur["base"] != d.get("base") or cur["params"] != (d.get("params") or {}) or \
            cur["post"] != postfx.compact(d.get("post") or {}) or cur["accent"] != (d.get("accent") or "signature") or \
            cur["seed"] != d.get("seed") or cur["cleanup"] != (d.get("cleanup") or None)

    def _update_profile_state(self):
        if not self.favs:
            return
        st, ref = self.expert.store, self.active_ref
        name = "Original Signature" if ref == "signature" else st.ref_name(ref) if ref else None
        if ref and name is None:                     # deleted meanwhile
            self.active_ref, ref = None, None
        self.favs.set_state(ref, name, self._profile_dirty(), bool(ref) and ref in st.items)

    def load_profile(self, ref: str):
        """Load every saved setting into the controls. Nothing is generated; the open project and its audio are not
        changed (Final Studio values become pending until Apply)."""
        from .. import postfx
        st = self.expert.store
        try:
            d = st.resolve(ref)
        except Exception as e:
            self._log(f"Profile: {e}")
            return
        if d.get("voice_only"):
            j = self.voice_combo.findData(d["voice"])
            if j < 0:
                self._log(f"Voice profile '{d['voice']}' is not available.")
                return
            self.voice_combo.setCurrentIndex(j)
        else:
            self.expert.fill_presets(ref)
            self.expert._preset_chosen()             # params/post/accent + style and voice (existing 6B path)
            p = postfx.normalize(d.get("post") or {})
            self.studio.set_values({k: p[k] for k in self.STUDIO_ONLY})
            if d.get("mastering"):
                self.mastering.set_default(d["mastering"])
            self.active_seed = d.get("seed")
            self.cleanup_panel.set_settings(d.get("cleanup"))
        self.active_ref = ref
        self._update_profile_state()
        self._log(f"Profile loaded: {d['name']} (settings only — nothing regenerated; open project unchanged).")

    def load_signature(self):
        from .. import postfx
        from ..voices import DEFAULT_VOICE
        j = self.voice_combo.findData(DEFAULT_VOICE)
        if j >= 0:
            self.voice_combo.setCurrentIndex(j)
        self.expert.reset_original()
        self.studio.set_values({k: postfx.DEFAULTS[k] for k in self.STUDIO_ONLY})
        self.cleanup_panel.set_settings(None)
        self.active_seed, self.active_ref = None, "signature"
        self._update_profile_state()
        self._log("Original voice with its original settings.")

    def _maybe_default(self):
        st = self.expert.store
        if self._default_done or not self.favs or not getattr(self, "voices", None) or not getattr(self, "presets", None):
            return
        self._default_done = True
        if st.default:
            self.load_profile(st.default)

    def profile_save_new(self):
        name, ok = QInputDialog.getText(self, "Save as New Profile", "Name for the new custom profile:")
        if not ok:
            return
        try:
            pid = self.expert.store.create(name, self.current_profile())
        except Exception as e:
            QMessageBox.warning(self, "Profile", str(e))
            return
        self.expert.fill_presets(pid)
        self.active_ref = pid
        self._update_profile_state()
        self._log(f"Saved profile '{name.strip()}'.")

    def profile_update(self):
        st, ref = self.expert.store, self.active_ref
        if ref not in st.items:
            QMessageBox.information(self, "Profile", "Protected profiles cannot be changed: use Save as New.")
            return
        try:
            st.update(ref, self.current_profile())
        except Exception as e:
            QMessageBox.warning(self, "Profile", str(e))
        self._update_profile_state()
        self._log(f"Updated profile '{st.items[ref]['name']}' (existing projects keep their own settings).")

    def profile_assign(self, slot: int):
        try:
            self.expert.store.set_favorite(slot, self.active_ref)
        except Exception as e:
            QMessageBox.warning(self, "Favourites", str(e))
        self._update_profile_state()

    def manage_profiles(self):
        from .panels.profiles import ProfileManager
        dlg = ProfileManager(self.expert.store, getattr(self, "voices", []) or [], self, self.settings)
        dlg.voices_changed.connect(self._voices_imported)
        if self.active_ref and self.active_ref != "signature":
            dlg.select_ref(self.active_ref)
        dlg.load.connect(self.load_profile)
        dlg.preview.connect(self.preview_profile)
        dlg.new_voice.connect(self.new_voice_profile)
        dlg.changed.connect(lambda: (self.expert.fill_presets(), self._update_profile_state()))
        dlg.exec()

    def preview_profile(self, ref: str):
        d = self.expert.store.resolve(ref)
        self.test_voice(voice=d.get("voice") or self.voice_combo.currentData(),
                        params=None if d.get("voice_only") else (d.get("params") or {}))

    # ---------- Final Voice Studio (Phase 6C-A) ----------
    _studio_job = None
    _studio_ab_files: tuple | None = None
    _studio_ab_on = False

    def _studio_preview(self, pending: dict):
        u = self.takes_panel._unit()
        if not u or not self.gen.info:
            return
        self._studio_job = self.bridge.submit("studio_preview", project=self.gen.info["project"], unit=u["index"],
                                              post=pending["post"], unit_post=pending["unit_post"])
        self._log(f"Final Voice Studio: preparing a preview of sentence {u['index'] + 1}…")

    def _studio_event(self, ev):
        if ev.get("id") != self._studio_job or ev.get("type") not in ("result", "error", "cancelled"):
            return
        self._studio_job = None
        if ev["type"] != "result":
            self._log(f"Final Voice Studio preview: {ev.get('error') or 'cancelled'}")
            return
        r = ev["result"]
        self._studio_ab_files, self._studio_ab_on = (r["wav"], r["play"]), True
        self.gen.preview(f"{r['unit']}:studio:ab", r["play"])
        self._log(f"Sentence {r['unit'] + 1}: playing the adjusted preview (A/B switches to the original).")

    def _studio_ab(self):
        u = self.takes_panel._unit()
        if not u:
            return
        files = self._studio_ab_files
        if not files:
            t = next((t for t in u["takes"] if t["id"] == u["selected"]), None)
            files = (t["wav"], t.get("play") or t["wav"]) if t else None
        if not files:
            return
        self._studio_ab_on = not self._studio_ab_on
        self.gen.preview(f"{u['index']}:studio{int(self._studio_ab_on)}:ab", files[1 if self._studio_ab_on else 0])
        self._log(f"Sentence {u['index'] + 1}: {'adjusted' if self._studio_ab_on else 'original'}.")

    def _studio_apply(self, target: str, settings: dict):
        info = self.gen.info
        if not info or not info.get("units"):
            return
        from .. import postfx
        s = {k: v for k, v in settings.items() if k in postfx.STUDIO_KEYS}
        tone = {k: v for k, v in s.items() if k in postfx.TONE_KEYS}
        proj = {k: v for k, v in (info.get("post") or {}).items()}
        keep = lambda up: {k: v for k, v in (up or {}).items() if k not in postfx.TONE_KEYS}   # noqa: E731
        if target == "narration":
            units = {str(u["index"]): {"post": keep(u.get("post"))} for u in info["units"]
                     if set(u.get("post") or {}) & set(postfx.TONE_KEYS)}
            ok = self.gen.set_delivery(post={**proj, **s}, units=units, label="Final Voice Studio")
            what = "entire narration"
        else:
            sel = self.takes_panel.selected_units() or ([self.takes_panel._unit()["index"]]
                                                       if self.takes_panel._unit() else [])
            if not sel:
                return
            eff = postfx.normalize(proj)
            diff = {k: v for k, v in tone.items() if v != eff[k]}       # equal to the narration: no override
            units = {str(i): {"post": {**keep(info["units"][i].get("post")), **diff}} for i in sel}
            post = {**proj, "peak_protect": s["peak_protect"]} if s["peak_protect"] != eff["peak_protect"] else None
            ok = self.gen.set_delivery(post=post, units=units, label="Final Voice Studio")
            what = "sentence(s) " + ", ".join(str(i + 1) for i in sel)
        if ok is not False:
            self._studio_ab_files = None
            self._log(f"Final Voice Studio applied to {what}; adjusted takes are rebuilt from the originals.")
            self._measure_after = True

    _measure_after = False

    def _studio_after_busy(self, busy: bool):
        if busy or not self._measure_after:
            return
        if self.gen._pending_media:                       # 48 kHz copies still being prepared
            QTimer.singleShot(300, lambda: self._studio_after_busy(self.gen.busy))
            return
        self._measure_after = False
        self.prod.measure()

    def ab_processed(self):
        """Current sentence: original take ⇄ processed version, at the same position (Voice Expert A/B)."""
        u = self.takes_panel._unit()
        if not u:
            return
        t = next((t for t in u["takes"] if t["id"] == u["selected"]), None)
        if not t or not t.get("play") or t["play"] == t["wav"]:
            self._log("This sentence is not processed (post-processing at defaults).")
            return
        self._ab_processed = not self._ab_processed
        wav = t["play"] if self._ab_processed else t["wav"]
        self.gen.preview(f"{u['index']}:{'fx' if self._ab_processed else 'orig'}:ab", wav)
        self._log(f"Sentence {u['index'] + 1}: playing {'processed' if self._ab_processed else 'original'} take.")

    def show_delivery_hints(self):
        from ..text import delivery_hints
        hints = delivery_hints(self.script.toPlainText())
        guide = ("How the voice reads punctuation: commas and full stops = phrase breaks, ? = rising ending, "
                 "! = more energy, … or — = a held pause.")
        if not hints:
            QMessageBox.information(self, "Delivery hints", f"No suggestions — punctuation looks fine.\n\n{guide}")
            return
        lines = "\n".join(f"Sentence {h['unit'] + 1}: {h['text']}" for h in hints)
        QMessageBox.information(self, "Delivery hints", f"{lines}\n\n{guide}\n\nAdvice only: the script is not "
                                "changed. Edit the punctuation, then generate (or New Take) to hear the difference.")

    def _update_hints(self):
        from ..text import delivery_hints
        text = self.script.toPlainText()
        n = len(delivery_hints(text)) if text.strip() else 0
        self.hints_label.setText(f'<a href="#">Delivery hints ({n})…</a>' if n else
                                 ('<a href="#">Delivery hints</a> · punctuation looks fine' if text.strip() else ""))

    def _cleanup_lost(self, n: int, why: str):
        msg = f"Warning: {why} replaced {n} cleaned clip(s) with uncleaned audio. Apply Cleanup again if needed."
        self.cleanup_panel.status.setText(msg)
        self.statusBar().showMessage(msg, 15000)

    def _cleanup_progress(self, text):
        """6N-B cleanup jobs use the global progress meter (indeterminate) unless a generation is running."""
        g = self.gen_progress
        if text:
            if not g.isVisible():
                g.setRange(0, 0); g.setFormat(text); g.setVisible(True); self._cleanup_meter = True
            elif getattr(self, "_cleanup_meter", False):
                g.setFormat(text)
        elif getattr(self, "_cleanup_meter", False):
            self._cleanup_meter = False; g.setVisible(False)

    def new_voice_profile(self, references: list[str] | None = None):
        if not self.bridge.ready:
            self._log("The engine is still starting; try again in a moment.")
            return
        dlg = NewVoiceDialog(self, {v["id"] for v in self.voices})
        for r in references or []:                   # e.g. a cleaned recording (6N-B); consent is still required
            dlg.files.addItem(r)
        if references:
            dlg._validate()
        if dlg.exec() != QDialog.Accepted:
            return
        d = dlg.values()
        from ..voices import VoiceError, write_consent
        try:
            write_consent(d["speaker"], d["speaker_name"], d["relation"], d["statement"])
        except VoiceError as e:
            QMessageBox.warning(self, "New Voice Profile", str(e))
            return
        jid = self.bridge.submit("create_voice", speaker=d["speaker"], profile=d["profile"], name=d["name"],
                                 references=d["references"])
        if jid:
            self._pending[jid] = "create_voice"
            self._pending_ui["voice"] = f"{d['speaker']}/{d['profile']}"
            self._log(f"Creating voice profile '{d['name']}' (encoding the reference on the GPU)…")

    def test_voice(self, voice: str | None = None, params: dict | None = None):
        if not (self.bridge.ready and (voice or self._voice_ok())):
            self._log("Choose a voice with a consent record (engine must be ready).")
            return
        text, ok = QInputDialog.getText(self, "Test Voice", "Sentence to speak:",
                                        text="Hello, this is a quick test of my voice in Zero Voice.")
        if not ok or not text.strip():
            return
        vid = voice or self.voice_combo.currentData()
        from zerovoice.paths import OUTPUT
        out = OUTPUT / "voice_tests" / vid.replace("/", "_") / f"test_{time.strftime('%Y%m%d_%H%M%S')}.wav"
        prm = self.expert.params() if params is None else params
        jid = self.bridge.submit("voice_test", voice=vid, text=text, out=str(out), params=prm or None)
        if jid:
            self._pending[jid] = "voice_test"
            self._log(f"Testing voice {self.voice_combo.currentText()}…")

    def _gen_busy(self, busy):
        self.a["stop"].setEnabled(busy)
        self.takes_panel.set_busy(busy)
        self.right_tabs.setTabEnabled(0, not busy)
        self._update_generate()
        if busy:
            self.gen_progress.setRange(0, 0); self.gen_progress.setFormat("Starting…")
        self.gen_progress.setVisible(busy)
        if not busy and self._auto_stage:
            QTimer.singleShot(0, self._after_job)

    # ---------- production workflow: Generate → (Inspect) → Master ----------
    _auto_stage: str | None = None
    _remaster_after = False

    def _after_job(self):
        stage = self._auto_stage
        if stage is None or self.gen.busy:
            return
        if self.gen._pending_media:              # last takes still being converted for the timeline
            QTimer.singleShot(200, self._after_job)
            return
        self._auto_stage = None
        if stage == "regenerated":
            if self._remaster_after and not self.prod.master_current() and self.editor.project.length:
                self._log("Regenerated takes changed the timeline: refreshing the master…")
                self.master_now()
            return
        if stage == "generated" and self.settings.get("ui/auto_fit"):
            self.editor.canvas.fit()
        units = (self.gen.info or {}).get("units") or []
        if not units or not all(u["selected"] for u in units):
            if self.cb_auto_inspect.isChecked() or self.cb_auto_master.isChecked():
                self._log("Automatic workflow stopped: not every sentence has a take (generation was stopped).")
            return
        if stage == "generated" and self.cb_auto_inspect.isChecked():
            self._auto_stage = "inspected"
            self._log("Workflow: inspecting every sentence…")
            self.inspect_all()
            return
        if self.cb_auto_master.isChecked():
            self._log("Workflow: mastering with the style's preset…")
            self.master_now()

    def _gen_progress_event(self, ev):
        if ev.get("type") != "progress" or ev.get("id") != self.gen.job:
            return
        done, total, stage = ev.get("done"), ev.get("total"), ev.get("stage") or ""
        if total:
            self.gen_progress.setRange(0, int(total)); self.gen_progress.setValue(int(done or 0))
            noun = "sentences" if stage in ("generate", "take", "") else "takes"
            self.gen_progress.setFormat(f"{stage.capitalize() or 'Working'}: %v / %m {noun}")
        else:
            self.gen_progress.setRange(0, 0); self.gen_progress.setFormat(stage.capitalize() or "Working…")

    def master_now(self):
        """Master the timeline now with the preset chosen in the Mastering panel (style default)."""
        if not self.editor.project.length or self.prod.busy:
            self._log("Master: nothing on the timeline yet." if not self.editor.project.length else "Master: busy.")
            return
        self.show_mastering()
        self.mastering._go()

    def ab_master(self):
        """Raw ⇄ mastered at the same position (not loudness-matched: you hear what mastering changes)."""
        m = self.prod.master_info
        if not m:
            self._log("Compare: master the timeline first.")
            return
        ed = self.editor
        if ed.previewing == "master":
            pos = ed.player.position()
            ed.stop_preview()
            ed._play(min(pos, max(0, ed.project.length - 1)), None)
            self._log("Playing: raw timeline mix.")
        else:
            pos = ed.position()
            if ed.player.playing:
                ed.player.stop(); ed.timer.stop()
            if not self.prod.master_current():         # never play an outdated master as if it were current
                self._log("The master is out of date (the timeline changed): mastering again — press A/B when done.")
                self.master_now()
                return
            self.gen.preview("master", m["output"], start=pos)
            self._log("Playing: mastered.")

    def clear_completed_jobs(self):
        for r in reversed(range(self.queue.rowCount())):
            st = self.queue.item(r, 2)
            if st is not None and st.text() in ("done", "failed", "cancelled"):
                self.queue.removeRow(r)

    def _update_actions(self):
        """Enable only what can be done now (nothing to play, no master yet, recording, rendering…)."""
        ed = self.editor
        has = bool(ed.project.length)
        rec = ed.recorder is not None and ed.recorder.recording
        busy = self.prod.busy
        for k in ("play", "loop", "skip_end"):
            self.a[k].setEnabled(has and not rec)
        self.a["master_now"].setEnabled(has and not busy and not rec)
        self.a["ab"].setEnabled(bool(self.prod.master_info) and not rec)
        self.a["rm_track"].setEnabled(ed.removable_track() is not None)
        for k in ("export", "stems", "audacity"):
            self.a[k].setEnabled(has and not busy and not rec)
        self.mastering.b_master.setEnabled(has and not busy and not rec)
        self._update_steps()                  # Beginner mode gating has the last word

    def _update_script_stats(self):
        import re
        from ..text import split_sentences
        text = self.script.toPlainText()
        words = len(re.findall(r"[\w'’-]+", text))
        sents = split_sentences(text) if text.strip() else []
        info = self.gen.info or {}
        units = info.get("units") or []
        voice = self.editor.project.tracks[0] if self.editor.project.tracks else None
        gw = sum(len(u["text"].split()) for u in units if u["selected"])
        secs = (voice.end / 48000) if voice is not None else 0
        if gw >= 15 and secs > 1:
            wps, basis = gw / secs, "measured from this voice"
        else:
            wps, basis = 2.5, "estimate at 150 words/min"
        dur = words / wps if words else 0
        self.script_stats.setText(f"{words} words · {len(sents)} sentence{'s' if len(sents) != 1 else ''} · "
                                  f"≈ {int(dur // 60)}:{int(dur % 60):02d} ({basis})")
        h = self.highlighter
        if not h.active or not sents:
            self.legend.setText("")
            return
        c = theme.colors(self.settings.get("ui/theme"))
        n = {"generated": 0, "approved": 0, "rejected": 0, "pending": 0, None: 0}
        for st in sents:
            n[h.status.get(norm(st))] = n.get(h.status.get(norm(st)), 0) + 1
        parts = [(c["accent"], n["generated"], "generated"), (c["ok"], n["approved"], "approved"),
                 (c["warn"], n["rejected"], "all takes rejected")]
        html = " &nbsp; ".join(f'<span style="color:{col}">■</span> {k} {lab}' for col, k, lab in parts if k)
        if n[None]:
            html += f' &nbsp; <span style="color:{c["warn"]}">〰</span> {n[None]} edited / new'
        self.legend.setText(html)


    _expert_project = None

    def _gen_info(self, info):
        proj = (info or {}).get("project")
        self.expert.set_project(info, reset_controls=proj != self._expert_project)
        self._expert_project = proj
        self.takes_panel.set_info(info)
        self.expert.set_unit(self.takes_panel._unit())
        self.studio.set_project(info)
        self.studio.set_unit(self.takes_panel._unit())
        self._sel_issues = None             # takes changed: selection results no longer apply
        self._refresh_inspector()
        self.highlighter.set_info(info)
        self._hl_unit = -1                  # re-evaluate the highlighted sentence for the new takes / project
        self._update_perf()
        self._update_title()
        self._update_generate()

    def _maybe_compare(self):
        u = self.takes_panel.current_unit()
        units = (self.gen.info or {}).get("units") or []
        if (u is not None and u < len(units) and len(units[u]["takes"]) > 1 and self.takes_panel.matched.isChecked()
                and u not in self.takes_panel.compare):
            self.gen.request_compare(u)

    def _jump_to_unit(self, unit: int):
        tr = self.editor.project.tracks[0]
        c = next((c for c in tr.clips if c.id == f"unit{unit}"), None)
        if c:
            from .timeline.view import Selection
            self.editor.canvas.set_selection(Selection(c.position, c.end, (tr.id,)))
            self.editor.seek(c.position)
            cv = self.editor.canvas
            if not (cv.x0 <= c.position < cv.x0 + cv.visible_samples):
                cv.scroll_to(max(0, c.position - cv.visible_samples * 0.1))

    # ---------- script <-> timeline sync (Phase 6K-A) ----------
    _hl_unit = None
    _k2u: tuple = (None, {})

    def _unit_at(self, s: int):
        """Sentence whose audio is at sample s on the voice track: its "unit<i>" clip, or (split / trimmed pieces)
        the take its source belongs to."""
        info = self.gen.info
        if not info or not self.editor.project.tracks:
            return None
        if self._k2u[0] is not info:
            k2u = {}
            for u in info.get("units") or []:
                for t in u["takes"]:
                    for w in (t.get("wav"), t.get("play")):
                        if w in self.gen.media:
                            k2u[self.gen.media[w]["key"]] = u["index"]
            self._k2u = (info, k2u)
        for c in self.editor.project.tracks[0].clips:
            if c.position <= s < c.end:
                if c.id.startswith("unit") and c.id[4:].isdigit():
                    return int(c.id[4:])
                return self._k2u[1].get(c.source)
        return None

    def _sync_script(self, s: int, force: bool = False):
        """Highlight (and scroll to) the sentence at the playhead: clicks, drags, seeks and playback all pass here."""
        u = self._unit_at(s)
        if u == self._hl_unit and not force:
            return
        self._hl_unit = u
        units = (self.gen.info or {}).get("units") or []
        self.script.show_sentence(self._norm(units[u]["text"]) if u is not None and u < len(units) else None)

    # ---------- performance profiles (Phase 6L-F) ----------
    def _script_units(self) -> list[int]:
        """Sentences covered by the script selection, else the sentence at the cursor (matched in order)."""
        from .panels.script import sentence_spans
        units = (self.gen.info or {}).get("units") or []
        c = self.script.textCursor()
        a, b = c.selectionStart(), c.selectionEnd()
        out, k = [], 0
        for start, end, sent in sentence_spans(self.script.toPlainText()):
            while k < len(units) and self._norm(units[k]["text"]) != sent:
                k += 1
            if k >= len(units):
                break
            if (start < b and end > a) if b > a else start <= a <= end:
                out.append(units[k]["index"])
            k += 1
        return out

    def _voice_name(self, vid) -> str:
        return next((v["name"] for v in getattr(self, "voices", []) or [] if v["id"] == vid), vid or "project voice")

    def _assign_perf(self, units: list[int]):
        if not units:
            self._log("Performance profile: put the cursor in (or select) the sentences to change first.")
            return
        vid = self.perf_combo.currentData()
        if self.gen.assign_performance(units, vid):
            self._log(f"Performance profile {self._voice_name(vid or (self.gen.info or {}).get('voice'))} → "
                      f"sentence(s) {', '.join(str(u + 1) for u in units)}; rendering those that need it "
                      "(other sentences unchanged).")

    def _update_perf(self, *_):
        info = self.gen.info or {}
        ok = bool(info.get("units")) and not self.gen.busy and self.perf_combo.count() > 0
        self.b_perf_sel.setEnabled(ok); self.b_perf_all.setEnabled(ok)
        units = self._script_units() if info.get("units") else []
        if not units:
            self.perf_label.setText("")
            return
        u = info["units"][units[0]]
        stale = set(self.gen.stale_performance())
        txt = f"Sentence {units[0] + 1}: {self._voice_name(u.get('voice_effective'))}"
        mixed = {info["units"][i].get("voice_effective") for i in units}
        if len(units) > 1:
            txt = f"Sentences {units[0] + 1}–{units[-1] + 1}: " + (
                self._voice_name(u.get("voice_effective")) if len(mixed) == 1 else "mixed profiles")
        if stale & set(units):
            txt += " · selected take made with another profile"
        self.perf_label.setText(txt)

    def _locate_sentence(self, sentence: str):
        """Single click in the script: show that sentence's audio (playhead to its start when stopped; while playing
        only the view follows, so clicking to edit never jumps playback). Selection and text are untouched."""
        for u in (self.gen.info or {}).get("units") or []:
            if self._norm(u["text"]) != sentence:
                continue
            c = next((c for c in self.editor.project.tracks[0].clips if self._unit_at(c.position) == u["index"]),
                     None) if self.editor.project.tracks else None
            if c is None:
                return
            cv = self.editor.canvas
            if not self.editor.player.playing:
                self.editor.seek(c.position)
            if not (cv.x0 <= c.position < cv.x0 + cv.visible_samples):
                cv.scroll_to(max(0, c.position - cv.visible_samples * 0.1))
            self._sync_script(c.position if not self.editor.player.playing else self.editor.position(), force=True)
            return

    def _jump_to_sentence(self, sentence: str):
        for u in (self.gen.info or {}).get("units") or []:
            if self._norm(u["text"]) == sentence:
                self._jump_to_unit(u["index"])
                self.takes_panel.units.selectRow(u["index"])
                return

    # ---------- inspection / mastering / export (M5) ----------
    _sel_issues: dict | None = None
    _sel_project = None
    _report_cache: dict = {}

    def _refresh_inspector(self, *_):
        """Issues of the takes in use, positioned on the current timeline (re-mapped after every edit). Selection
        results stay only while the timeline they were measured on is unchanged."""
        if self._sel_issues is not None and self.editor.project is self._sel_project:
            return
        self._sel_issues = self._sel_project = None
        info = self.gen.info
        data = collect_issues(info, self.editor.project, self.gen.media, self._report_cache) if info else None
        self.inspector.set_data(data, (info or {}).get("flagged"), reviewed=(info or {}).get("reviewed"))
        self.inspector.set_busy(not (self.bridge.ready and not self.gen.busy))

    def _play_unit(self, unit: int):
        """Play one sentence's clip (Inspector: verify by ear)."""
        tr = self.editor.project.tracks[0]
        c = next((c for c in tr.clips if c.id == f"unit{unit}"), None)
        if c is None:
            self._log(f"Sentence {unit + 1} is not on the timeline.")
            return
        self._jump_to_unit(unit)
        if self.editor.player.playing:
            self.editor.player.stop(); self.editor.timer.stop()
        self.editor._play(c.position, c.end)

    def inspect_all(self):
        if self.gen.info and not self.gen.busy:
            self._sel_issues = None
            self.right_tabs.setCurrentWidget(self.inspector)
            self.gen.inspect(self.expert.regen_bounds().get("max_errors"))

    def inspect_selection(self):
        s = self.editor.canvas.sel
        if s.empty:
            self._log("Inspect Selection: select a range on the timeline first.")
            return
        units, cut = [], []
        for c in self.editor.project.tracks[0].clips:
            if c.id.startswith("unit") and c.id[4:].isdigit() and c.position < s.b and c.end > s.a:
                units.append(int(c.id[4:]))
                if c.position < s.a or c.end > s.b:
                    cut.append(int(c.id[4:]))
        self._sel_note = (f"The selection cuts sentence(s) {', '.join(str(u + 1) for u in sorted(set(cut)))}: "
                          "words outside it are reported as missing. Select whole sentences for a clean result."
                          if cut else "" if units else
                          "No generated sentence in the selection: compared with the whole script.")
        texts = [u["text"] for u in (self.gen.info or {}).get("units") or [] if u["index"] in sorted(set(units))]
        text = " ".join(texts) or self.script.toPlainText().strip()
        if not text:
            self._log("Inspect Selection: no script text to compare with.")
            return
        self.right_tabs.setCurrentWidget(self.inspector)
        self._sel_request = self.editor.project
        self.prod.inspect_selection(s.a, s.b, text)

    _sel_note = ""
    _sel_request = None

    def _selection_inspected(self, r):
        if self.editor.project is not self._sel_request:
            self._log("Selection inspected, but the timeline changed meanwhile: results discarded (inspect again).")
            return
        self._sel_issues, self._sel_project = selection_issues(r["result"], r["start"]), self.editor.project
        self.inspector.set_data(self._sel_issues, [], scope="selection", note=self._sel_note)
        self._log(f"Selection inspected: {r['result']['overall']['errors']} error(s).")

    def _seek_issue(self, pos: int, unit):
        self.editor.seek(pos)
        self._sync_script(pos, force=True)
        cv = self.editor.canvas
        if not (cv.x0 <= pos < cv.x0 + cv.visible_samples):
            cv.scroll_to(max(0, pos - cv.visible_samples * 0.25))
        if unit is not None and unit < self.takes_panel.units.rowCount():
            self.takes_panel.units.selectRow(unit)

    def regenerate_flagged(self):
        if self.gen.info and (self.gen.info.get("flagged")) and not self.gen.busy:
            if not self.master_guard("Regenerate"):
                return
            self._sel_issues = None
            self._remaster_after = bool(self.prod.master_info)   # a master existed: refresh it with the new takes
            self._auto_stage = "regenerated"
            self.gen.regenerate(**self.expert.regen_bounds())

    def show_batch(self):
        self.dock_bottom.show()
        self.bottom_tabs.setCurrentWidget(self.batch_panel)

    def show_mastering(self):
        self.dock_right.show()
        self.right_tabs.setCurrentWidget(self.mastering.parentWidget().parentWidget())  # inside its scroll area

    def _prod_busy(self, busy):
        self.mastering.set_busy(busy)
        for k in ("export", "stems", "audacity"):
            self.a[k].setEnabled(not busy)
        if hasattr(self, "clock"):
            self._update_actions()

    def _play_raw(self):
        ed = self.editor
        pos = ed.player.position() if ed.previewing == "master" else ed.position()
        ed.stop_preview()
        ed._play(min(pos, max(0, ed.project.length - 1)), None)

    def _play_master(self):
        m = self.prod.master_info
        if m:
            self.gen.preview("master", m["output"])

    def _default_name(self) -> str:
        """The project's name (6P file or folder), else the generation's, for export file names."""
        from . import workspace
        f = getattr(getattr(self, "session", None), "file", None)
        if f:
            return Path(f).stem
        folder = self.session.current_folder() if hasattr(self, "session") else None
        if folder and not workspace.inside(self.settings, folder):
            return Path(folder).stem
        info = self.gen.info
        return Path(info["project"]).stem if info else "zero_voice"

    def export_audio(self):
        if not self.editor.project.length:
            self._log("Export: the timeline is empty.")
            return
        s = self.editor.canvas.sel
        out_dir = self._exports_dir()
        dlg = ExportDialog(self, out_dir / f"{self._default_name()}.wav", not s.empty, self.prod.master_info,
                           self.prod.master_current(), title=self._default_name())
        if dlg.exec():
            opts = dlg.options(self.editor.project.length, None if s.empty else (s.a, s.b))
            if opts.get("metadata"):
                from .metadata_export import MetadataDialog
                md = MetadataDialog(self, self.production_id, settings=self.settings,
                                    audio_note=f"Written next to {Path(opts['dst']).name} after the export.")
                if md.exec() != QDialog.Accepted:
                    return
                opts["metadata_opts"] = md.options()
                self.set_production_id(opts["metadata_opts"]["production_id"])
            self.prod.export(opts)

    def _on_exported(self, res):
        """6J-A: remember the latest export (metadata may describe it later) and write requested metadata now."""
        self._last_export = res
        mo = res.get("metadata")
        if mo:
            base = Path(res["output"]).with_suffix("")
            if mo.get("transcribe"):
                self.metadata.transcribe_then_run(mo, res, base)
            else:
                self.metadata.run(mo, res, base)

    def export_metadata(self, formats):
        if not self.editor.project.length:
            self._log("Export: the timeline is empty.")
            return
        from . import metadata_export
        metadata_export.start(self, formats)

    def export_package(self):
        """6J-B: final narration WAV + all timing files from that exact WAV, as a validated folder or ZIP."""
        from .package_export import PackageExporter
        if not getattr(self, "packager", None):
            self.packager = PackageExporter(self)
        self.packager.start()

    def generate_subtitles(self):
        from . import metadata_export                  # preview + optional Faster Whisper on the final audio
        metadata_export.generate_subtitles(self)

    def open_sections(self):
        from .panels.sections import open_dialog       # 6J-A section-based full-video narration
        open_dialog(self)

    def set_production_id(self, pid: str):
        if pid != self.production_id:
            self.production_id = pid
            self.session.changed.emit() if hasattr(self, "session") else None

    def _busy_meter(self, on: bool, text: str = ""):
        self._cleanup_progress(text if on else None)

    def export_stems(self, audacity: bool):
        if not self.editor.project.length:
            self._log("Export: the timeline is empty.")
            return
        from .production import find_audacity
        exe = find_audacity(self.settings.get("paths/audacity"))
        name = self._default_name()
        from .production import stems_targets
        p = self.editor.project
        dlg = StemsDialog(self, self._exports_dir() / f"{name}_stems", name, exe,
                          audacity, targets=lambda folder, nm, labels: stems_targets(p, folder, nm, labels))
        if dlg.exec():
            o = dlg.options()
            self.prod.stems(o["folder"], o["name"], o["subtype"], o["labels"], o["open_audacity"], o["overwrite"])

    def clean_timeline_cache(self):
        """Delete 48 kHz timeline copies that nothing open uses (the current timeline, its undo history and the
        generation's takes are kept). Originals and takes on disk are never touched; removed copies are re-made on
        demand."""
        keep = self.editor.keys_in_use() | {m["key"] for m in self.gen.media.values()}
        files, size = self.editor.sources.unused(keep)
        renders = [] if self.prod.busy else self.prod.old_renders()
        rsize = sum(f.stat().st_size for f in renders)
        if not files and not renders:
            QMessageBox.information(self, "Clean up", "Nothing to clean up.")
            return
        if QMessageBox.question(self, "Clean up",
                                f"Delete {len(files)} unused timeline copies ({size / 1e6:.0f} MB) and {len(renders)} "
                                f"old renders of this project ({rsize / 1e6:.0f} MB)?\nThe current master, your "
                                "recordings, takes, exports and projects are not affected.") != QMessageBox.Yes:
            return
        n = self.editor.sources.remove(files)
        m = 0
        for f in renders:
            try:
                f.unlink(); m += 1
            except OSError:
                pass
        self._log(f"Clean up: removed {n} timeline copies ({size / 1e6:.0f} MB) and {m} renders ({rsize / 1e6:.0f} MB).")

    def new_project(self):
        """New Project = close the current one (asking to save unsaved changes) and start untitled."""
        if not self.gen.busy:
            self.session.close()

    def _record_folder(self) -> Path:
        """New recordings: inside the saved project (audio\\), else a persistent Recordings folder (never temp)."""
        from . import workspace                 # 6P: raw recordings never live in the private workspace
        f = self.session.current_folder()
        return f / "audio" if f and not workspace.inside(self.settings, f) else \
            Path(self.settings.get("paths/recordings") or Path(self.settings.get("paths/projects")) / "Recordings")

    def reset_generation(self):
        g = self.gen
        g.info, g._applied, g._full, g._adopt, g._last_project = None, None, True, False, None
        self.prod.master_info = None
        self.mastering.set_report(None)
        self._sel_issues = None
        self._gen_info(None)

    def ui_state(self) -> dict:
        st = {"voice": self.voice_combo.currentData(), "style": self.style_combo.currentData(),
              "script": self.script.toPlainText(), "expert": self.expert.params()}
        if getattr(self, "production_id", ""):
            st["production_id"] = self.production_id          # 6J-A (saved with the project)
        if getattr(self, "stt_panel", None) and self.stt_panel.state():
            st["transcripts"] = self.stt_panel.state()          # 6Q (inside project.json / .zvproj)
        return st

    _pending_ui: dict = {}

    def apply_ui_state(self, st: dict):
        """Restore a project's choices. Voice/style lists fill when the engine is ready: until then they are kept as
        pending and applied by _set_voices / _set_presets."""
        self._pending_ui = {}
        for k, combo in (("voice", self.voice_combo), ("style", self.style_combo)):
            if st.get(k):
                i = combo.findData(st[k])
                if i >= 0:
                    combo.setCurrentIndex(i)
                else:
                    self._pending_ui[k] = st[k]
        self.script.setPlainText(st.get("script", ""))
        self.production_id = st.get("production_id", "")
        if getattr(self, "stt_panel", None):
            self.stt_panel.load(st.get("transcripts"))
        self.expert.reset()
        for k, v in (st.get("expert") or {}).items():
            if k in self.expert.w:
                self.expert._set(k, v)

    def _record_state(self, on: bool):
        a = self.a["record"]
        a.blockSignals(True); a.setChecked(on); a.blockSignals(False)
        a.setText("■ Stop &Recording" if on else "&Record")
        for k in ("play", "gen_all", "export", "master_now"):
            self.a[k].setEnabled(not on)
        self.mastering.b_master.setEnabled(not on and not self.prod.busy)
        if not on:
            self._update_generate()
            self._prod_busy(self.prod.busy)
        self._update_actions()

    def _fill_recent(self):
        m = self.recent_menu
        m.clear()
        items = self.session.recent()
        for p in items:
            act = m.addAction(Path(p).stem)
            act.setToolTip(p); act.setEnabled(Path(p).is_dir())
            act.triggered.connect(lambda _=False, f=p: self.session.open(f))
        if not items:
            m.addAction("(none)").setEnabled(False)

    def _update_title(self):
        try:
            self.setWindowTitle(f"{APP_NAME} — {self.session.title()}")
        except RuntimeError:          # undo stack already destroyed (window closing)
            pass

    def _job_changed(self, jid):
        j = self.bridge.jobs[jid]
        row = next((r for r in range(self.queue.rowCount()) if self.queue.item(r, 0).text() == jid), None)
        if row is None:
            row = self.queue.rowCount()
            self.queue.insertRow(row)
            self.queue.setItem(row, 0, QTableWidgetItem(jid))
            self.queue.setItem(row, 1, QTableWidgetItem(j["op"].replace("_", " ")))
            btn = QPushButton("Cancel"); btn.clicked.connect(lambda _=False, i=jid: self.bridge.cancel(i))
            self.queue.setCellWidget(row, 4, btn)
        self.queue.setItem(row, 2, QTableWidgetItem(j["state"]))
        pr = j.get("progress") or {}
        txt = f"{pr.get('stage', '')} {pr.get('done')}/{pr.get('total')}" if pr.get("total") else pr.get("stage", "")
        if j["state"] == "failed":
            txt = j.get("error", "")[:120]
        self.queue.setItem(row, 3, QTableWidgetItem(txt))
        w = self.queue.cellWidget(row, 4)
        if w:
            w.setEnabled(j["state"] in ("queued", "running"))

    def _log(self, msg):
        self.log.appendPlainText(f"{time.strftime('%H:%M:%S')}  {msg}")

    # ---------- commands ----------
    def unload_models(self):
        if self.bridge.submit("unload") is None:
            self._log("Engine not ready.")

    def restart_engine(self):
        self._log("Restarting engine…")
        self.bridge.restart()

    def toggle_stock(self, checked):
        self.settings.set("engine/stock_fallback", bool(checked))
        self._log(f"Switching to the {'stock (fallback)' if checked else 'optimised'} engine…")
        self.bridge.restart(stock=bool(checked))

    def show_engine_status(self):
        b = self.bridge
        info = {"state": b.state, "mode": (b.hello or {}).get("mode"), "worker_pid": (b.hello or {}).get("pid"),
                "contained": (b.hello or {}).get("contained"), "protocol": (b.hello or {}).get("protocol"),
                "jobs": {k: v["state"] for k, v in list(b.jobs.items())[-10:]}}
        QMessageBox.information(self, "Engine status", json.dumps(info, indent=2))

    def open_components(self):
        """Settings > Components & Updates. The engine worker is stopped while files it uses change."""
        from .components_dialog import ComponentsDialog
        d = ComponentsDialog(self, before_change=self.bridge.shutdown, after_change=self.bridge.restart)
        d.exec()

    def _update_notice(self):
        """Optional notification (off by default): checks the configured feed in the background, never installs."""
        from ..install import updates as U
        from ..paths import APP, CONFIG
        s = U.load_settings(CONFIG)
        src = s["feeds"].get(s["channel"], "")
        if not (s["notify"] and src) or s["offline"] or getattr(self, "_upd_checked", False):
            return
        self._upd_checked = True
        from .components_dialog import Task
        t = Task(lambda _t: U.check_updates(APP, s["channel"], U.load_feed(src)), self)
        t.finished_ok.connect(lambda items: items and self._log(
            f"{len(items)} validated update(s) available - Settings > Components & Updates."))
        t.failed.connect(lambda e: self._log(f"Update check failed: {e}"))
        self._upd_task = t
        t.start()

    def open_settings(self):
        d = SettingsDialog(self)
        if d.exec() != QDialog.Accepted:
            return
        s = self.settings
        old_idle, old_stock = s.get("engine/idle_unload_min"), s.get("engine/stock_fallback")
        s.set("ui/theme", d.theme.currentText()); s.set("ui/mode", d.mode.currentText())
        s.set("engine/idle_unload_min", d.idle.value()); s.set("engine/stock_fallback", d.stock.isChecked())
        s.set("paths/projects", d.projects.text().strip()); s.set("paths/audacity", d.audacity.text().strip())
        self.apply_theme(s.get("ui/theme")); self.apply_mode(s.get("ui/mode"))
        if d.idle.value() != old_idle:
            self.bridge.idle_timeout_s = 60.0 * d.idle.value()
            self.bridge.immediate("set_idle_timeout", seconds=self.bridge.idle_timeout_s)
        if d.stock.isChecked() != old_stock:
            self.a["stock"].setChecked(d.stock.isChecked())
            self.toggle_stock(d.stock.isChecked())

    def set_theme(self, name):
        self.settings.set("ui/theme", name)
        self.apply_theme(name)

    def apply_theme(self, name):
        from PySide6.QtWidgets import QApplication
        theme.apply(QApplication.instance(), name)
        self.a["theme_dark" if name == "dark" else "theme_light"].setChecked(True)
        self._apply_icons(name)
        self.highlighter.rehighlight()
        self._update_script_stats()
        self.timeline.update()

    def set_mode(self, mode):
        self.settings.set("ui/mode", mode)
        self.apply_mode(mode)

    _exported_for = None

    def step_state(self) -> list[bool]:
        info = self.gen.info or {}
        units = info.get("units") or []
        d = self.inspector.data
        audio_only = not info and bool(self.editor.project.length)     # imported / recorded audio, nothing generated
        return [audio_only or self._voice_ok(), audio_only or bool(self.script.toPlainText().strip()),
                audio_only or bool(units) and all(u["selected"] for u in units) and bool(self.editor.project.length),
                audio_only or bool(d and d["inspected"] and d["inspected"] == d["total"]) and not info.get("flagged"),
                self.prod.master_current(),
                self._exported_for is not None and self._exported_for is self.editor.project and self.prod.master_current()]

    def _update_steps(self):
        if not self.steps_bar.isVisible():
            return
        st = self.step_state()
        self.steps.set_state(st)
        # each step enables its own controls (Beginner mode only); never while recording or rendering
        free = not self.prod.busy and not (self.editor.recorder is not None and self.editor.recorder.recording)
        self.mastering.b_master.setEnabled(st[2] and free)
        self.a["master_now"].setEnabled(st[2] and free and bool(self.editor.project.length))
        self.a["export"].setEnabled(st[4] and free)

    def _go_step(self, i: int):
        if i == 0:
            self.dock_voice.show(); self.voice_combo.setFocus()
        elif i == 1:
            self.dock_voice.show(); self.script.setFocus()
        elif i == 2:
            self.generate()
        elif i == 3:
            self.dock_right.show(); self.right_tabs.setCurrentWidget(self.inspector)
            if self.a["insp_all"].isEnabled() and not (self.inspector.data and self.inspector.data["inspected"]):
                self.inspect_all()
        elif i == 4:
            self.show_mastering()
        else:
            self.export_audio()

    def apply_mode(self, mode):
        beginner = mode == "beginner"
        self.inspector.b_regen.setText("⚠ Fix flagged sentences" if beginner else "⚠ Regenerate Flagged")
        self.a["mode_beginner" if beginner else "mode_expert"].setChecked(True)
        self.right_tabs.setTabVisible(0, not beginner)          # Voice Expert
        self.bottom_tabs.setTabVisible(1, not beginner)         # Takes
        self.tracks_menu.menuAction().setVisible(not beginner)
        self.steps_action.setVisible(beginner)
        self.steps_bar.setVisible(beginner)
        if not beginner:                       # Expert mode: no step gating
            self._prod_busy(self.prod.busy)
            self.mastering.set_busy(self.prod.busy)
        self._update_steps()
        for k in ("cut", "copy", "paste", "trim", "split", "add_track", "rm_track"):
            self.a[k].setVisible(not beginner)

    def set_bottom_collapsed(self, collapse: bool):
        """Collapse the bottom panel to its tab bar (tabs stay visible) or expand it back to its previous height."""
        stack = self.bottom_tabs.findChild(QStackedWidget)
        if collapse == self._bottom_collapsed:
            return
        self._bottom_collapsed = collapse
        if collapse:
            self._bottom_h = max(self.dock_bottom.height(), 120)
            stack.setVisible(False)
            h = self.bottom_tabs.tabBar().sizeHint().height() + 34
            self.dock_bottom.setMaximumHeight(h)
        else:
            stack.setVisible(True)
            self.dock_bottom.setMaximumHeight(16777215)
            self.dock_bottom.show()
            QTimer.singleShot(0, lambda: self.resizeDocks([self.dock_bottom], [getattr(self, "_bottom_h", 150)],
                                                          Qt.Vertical))
        self._set_collapse_label()

    def _set_collapse_label(self):
        c = self._bottom_collapsed
        self.b_collapse.setText("▴ Expand" if c else "▾ Collapse")
        self.b_collapse.setToolTip("Show the Queue / Takes / Log content" if c else
                                   "Shrink this panel to its tabs (click a tab to expand)")

    def reset_layout(self):
        self.set_bottom_collapsed(False)
        self.restoreState(self._default_state, LAYOUT_VERSION)
        self.apply_mode(self.settings.get("ui/mode"))

    def show_guide(self):
        from PySide6.QtWidgets import QTextBrowser
        d = QDialog(self); d.setWindowTitle("Getting Started"); d.resize(760, 640)
        tb = QTextBrowser(d)
        guide = Path(__file__).resolve().parents[3] / "USER_GUIDE.md"
        tb.setMarkdown(guide.read_text(encoding="utf-8") if guide.is_file() else "USER_GUIDE.md not found.")
        QVBoxLayout(d).addWidget(tb)
        d.exec()

    def show_shortcuts(self):
        rows = [(a.text().replace("&", ""), a.shortcut().toString()) for a in self.a.values() if not a.shortcut().isEmpty()]
        QMessageBox.information(self, "Keyboard shortcuts", "\n".join(f"{s:>14}   {t}" for t, s in rows))

    def show_about(self):
        from .icons import logo_pixmap
        box = QMessageBox(self)
        box.setObjectName("about_box")
        box.setWindowTitle("About Zero Voice")
        box.setIconPixmap(logo_pixmap(96, self.devicePixelRatioF()))
        box.setTextFormat(Qt.RichText)
        box.setText((
            f"<b>Zero Voice</b> {VERSION}<br>Local-first voice cloning and audio production.<br><br>"
            "Everything runs on this computer; nothing is uploaded.<br>"
            "Only personal or explicitly authorised voices with a consent record can be used.<br><br>"
            "Qt for Python (PySide6) — LGPL-3.0 · Qwen3-TTS — Apache-2.0 · faster-whisper / Whisper — MIT · "
            "OpenVoice V2 — MIT · FFmpeg — LGPL/GPL · sounddevice/PortAudio — MIT · NumPy, SoundFile, psutil — BSD"))
        box.setStandardButtons(QMessageBox.Ok)
        self._about = box
        box.open()

    # ---------- misc ----------
    def _latency_tick(self):
        now = time.perf_counter()
        late = (now - self._lat_last) * 1000 - 50
        self._lat_last = now
        if late > self.max_latency_ms:
            self.max_latency_ms = late

    def closeEvent(self, e):
        if not getattr(self, "_closing", False):
            left = sum(1 for it in self.batch.items if it["state"] in ("waiting", "running"))
            if self.batch.running and QMessageBox.question(
                    self, "Exit", f"A batch is running ({left} item(s) not finished). Exit and stop it?\nFinished "
                    "items and their exports are kept.", QMessageBox.Yes | QMessageBox.No, QMessageBox.No) \
                    != QMessageBox.Yes:
                e.ignore()
                return
            self.editor.finish_recording()       # the take goes on the timeline, so the prompt below covers it
            if not self.session.confirm_discard("Exit"):
                e.ignore()
                return
            self._closing = True
            self.session._release()               # clean exit: no crash-recovery prompt next time
        self.settings.raw().setValue("window/geometry", self.saveGeometry())
        self.settings.raw().setValue("window/state", self.saveState(LAYOUT_VERSION))
        self.settings.raw().setValue("window/layout_version", str(LAYOUT_VERSION))
        self.settings.raw().setValue("window/bottom_collapsed", self._bottom_collapsed)
        self.settings.raw().sync()
        self.monitor.stop()
        self._lat.stop()
        self.editor.shutdown()
        self.hide()   # the user sees the app close at once; engine shutdown below is bounded (<= ~2 s when idle)
        from PySide6.QtWidgets import QApplication
        QApplication.processEvents()
        self.bridge.shutdown()
        super().closeEvent(e)
