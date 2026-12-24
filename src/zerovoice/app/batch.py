"""Batch generation (M6): many scripts, one project each, processed one after another by the worker.

Per script: generate (with inspection) → Regenerate Flagged within the saved limits (only if something is flagged) →
assemble + master with the style's mastering preset → export the master as WAV 24-bit / 48 kHz to the output folder.
Every step is an ordinary worker job (visible in the Queue tab); a failed or cancelled item can be retried from the step
that failed. Existing output files are never replaced (a numbered name is used instead).
An engine restart (Stop now, engine switch, crash) does not fail the batch: the interrupted step is repeated once the
engine is ready again (at most MAX_RESTARTS times per item).
"""
from __future__ import annotations

import time
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QPushButton,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from .generation import slug

STEPS = ("generate", "regenerate", "master", "export")
MAX_RESTARTS = 3
ENGINE_WAIT_S = 300
ENGINE_LOST = ("Engine restarted", "Engine stopped unexpectedly")


def free_name(folder: Path, stem: str, ext: str = ".wav") -> Path:
    p = folder / f"{stem}{ext}"
    i = 2
    while p.exists():
        p = folder / f"{stem}_{i}{ext}"; i += 1
    return p


class Batch(QObject):
    changed = Signal(int)               # item index
    log = Signal(str)

    def __init__(self, bridge, settings, parent=None):
        super().__init__(parent)
        self.bridge, self.settings = bridge, settings
        self.items: list[dict] = []
        self.current: int | None = None
        self.job: str | None = None
        self.out_dir: Path | None = None
        self._user_cancel = False
        bridge.event.connect(self._on_event)          # progress
        bridge.job_changed.connect(self._on_job)      # end of a job, including jobs ended by an engine restart

    @property
    def running(self) -> bool:
        return self.current is not None

    def add(self, scripts: list[str], voice: str, preset: str):
        for s in scripts:
            self.items.append({"script": str(s), "voice": voice, "preset": preset, "step": "generate",
                               "state": "waiting", "project": None, "output": None, "error": None, "detail": "",
                               "restarts": 0, "wait": 0})
            self.changed.emit(len(self.items) - 1)

    def start(self, out_dir: Path):
        self.out_dir = Path(out_dir)
        if not self.running:
            self._next()

    def retry(self, i: int):
        it = self.items[i]
        if it["state"] in ("failed", "cancelled"):
            it.update(state="waiting", error=None, restarts=0, wait=0)
            self.changed.emit(i)
            if not self.running and self.out_dir:
                self._next()

    def cancel(self, i: int):
        it = self.items[i]
        if i == self.current and self.job:
            self._user_cancel = True
            self.bridge.cancel(self.job)
        elif i == self.current:              # waiting for the engine: the pending retry sees this and moves on
            it.update(state="cancelled", error="cancelled"); self.changed.emit(i)
        elif it["state"] == "waiting":
            it["state"] = "cancelled"; self.changed.emit(i)

    # ---------- pipeline ----------
    def _next(self):
        self.current = next((i for i, it in enumerate(self.items) if it["state"] == "waiting"), None)
        if self.current is None:
            self.job = None
            self.log.emit("Batch finished.")
            return
        self._run_step()

    def _run_step(self):
        if self.current is None:
            return
        i, it = self.current, self.items[self.current]
        if it["state"] == "cancelled":       # cancelled while waiting for the engine
            self.job = None
            return self._next()
        it["state"] = "running"
        if not self.bridge.ready:            # engine starting / restarting: wait for it instead of failing
            it["wait"] += 1
            if it["wait"] > ENGINE_WAIT_S:
                return self._fail("The engine did not become ready.")
            it["detail"] = f"{it['step']}: waiting for the engine…"
            self.changed.emit(i)
            QTimer.singleShot(1000, self._run_step)
            return
        it["wait"] = 0
        self._user_cancel = False
        step = it["step"]
        if step == "generate":
            try:
                text = Path(it["script"]).read_text(encoding="utf-8").strip()
            except OSError as e:
                return self._fail(f"Cannot read the script: {e}")
            if not text:
                return self._fail("The script is empty.")
            root = Path(self.settings.get("paths/projects"))
            it["project"] = str(root / f"{slug(text)}_{time.strftime('%Y%m%d_%H%M%S')}_b{i + 1}.zvproj")
            jid = self.bridge.submit("project_new", project=it["project"], preset=it["preset"], script=text,
                                     voice=it["voice"], inspect=True)
        elif step == "regenerate":
            b = {k: self.settings.get(f"regen/{k}") for k in ("max_attempts", "max_total", "max_errors")}
            jid = self.bridge.submit("regenerate", project=it["project"], **b)
        elif step == "master":
            jid = self.bridge.submit("assemble", project=it["project"], master=True)
        else:
            dst = free_name(self.out_dir, Path(it["project"]).stem)
            jid = self.bridge.submit("export", src=it["mastered"], dst=str(dst), format="wav24", sample_rate=48000)
        if jid is None:
            return self._fail("Engine not ready.")
        self.job = jid
        it["detail"] = step
        self.changed.emit(i)

    def _fail(self, msg, state="failed"):
        i = self.current
        self.items[i].update(state=state, error=msg)
        self.log.emit(f"Batch item {i + 1} {state} at {self.items[i]['step']}: {msg}")
        self.changed.emit(i)
        self.job = None
        self._next()

    def _on_event(self, ev):
        if self.job is None or ev.get("id") != self.job or ev["type"] != "progress":
            return
        i, it = self.current, self.items[self.current]
        it["detail"] = f"{it['step']} {ev.get('done', '')}/{ev.get('total', '')}".strip(" /")
        self.changed.emit(i)

    def _on_job(self, jid):
        if self.job is None or jid != self.job:
            return
        j = self.bridge.jobs.get(jid) or {}
        st = j.get("state")
        if st == "done":
            return self._done(j.get("result") or {})
        if st == "cancelled" and self._user_cancel:
            return self._fail("cancelled", "cancelled")
        if st == "cancelled" or (st == "failed" and j.get("error") in ENGINE_LOST):
            return self._requeue(j.get("error") or "engine stopped")
        if st == "failed":
            return self._fail(j.get("error") or "error")

    def _requeue(self, why: str):
        """The engine went away under the current step: repeat that step once it is back."""
        i, it = self.current, self.items[self.current]
        self.job = None
        it["restarts"] += 1
        if it["restarts"] > MAX_RESTARTS:
            return self._fail(f"{why} ({MAX_RESTARTS} times)")
        if it["step"] == "generate":
            it["project"] = None             # a new project folder; the interrupted one stays on disk
        self.log.emit(f"Batch item {i + 1}: {why}; repeating {it['step']} when the engine is ready.")
        QTimer.singleShot(1000, self._run_step)

    def _done(self, res):
        i, it = self.current, self.items[self.current]
        step = it["step"]
        if step == "generate":
            it["step"] = "regenerate" if res.get("flagged") else "master"
        elif step == "regenerate":
            it["still_flagged"] = res.get("still_flagged") or []
            it["step"] = "master"
        elif step == "master":
            it["mastered"], it["loudness"] = res["mastered"], res["mastering"]["after"]
            it["step"] = "export"
        else:
            it.update(output=res["output"], state="done", step="done",
                      detail=f"{res['duration']:.1f} s, {it['loudness']['integrated']:.1f} LUFS"
                      + (f", ⚠ sentences {', '.join(str(u + 1) for u in it.get('still_flagged', []))} still flagged"
                         if it.get("still_flagged") else ""))
            self.log.emit(f"Batch item {i + 1} done → {Path(res['output']).name}")
            self.changed.emit(i)
            self.job = None
            return self._next()
        self._run_step()


class BatchPanel(QWidget):
    def __init__(self, batch: Batch, current_choice, default_out: Path):
        """current_choice() -> (voice id, style id) chosen in the Voice & Script panel."""
        super().__init__()
        self.batch, self.current_choice = batch, current_choice
        self.out = default_out
        self.table = QTableWidget(0, 5)
        self.table.setHorizontalHeaderLabels(["Script", "Step", "State", "Result", ""])
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.b_add = QPushButton("Add scripts (.txt)…"); self.b_add.clicked.connect(self._add)
        self.b_start = QPushButton("▶ Start batch"); self.b_start.clicked.connect(self._start)
        self.out_label = QLabel(); self.out_label.setObjectName("muted")
        self.b_out = QPushButton("Output folder…"); self.b_out.clicked.connect(self._pick_out)
        row = QHBoxLayout()
        for w in (self.b_add, self.b_start, self.b_out, self.out_label):
            row.addWidget(w)
        row.addStretch(1)
        note = QLabel("Each script becomes its own project with the chosen voice and style: generate + inspect → fix "
                      "flagged (Regeneration limits) → master (style preset) → WAV 24-bit / 48 kHz. Existing files "
                      "are never replaced.")
        note.setObjectName("muted"); note.setWordWrap(True)
        v = QVBoxLayout(self); v.setContentsMargins(0, 0, 0, 0)
        v.addLayout(row); v.addWidget(self.table, 1); v.addWidget(note)
        batch.changed.connect(self._row)
        self._show_out()

    def _show_out(self):
        self.out_label.setText(f"→ {self.out}")

    def _pick_out(self):
        d = QFileDialog.getExistingDirectory(self, "Batch output folder", str(self.out))
        if d:
            self.out = Path(d); self._show_out()

    def _add(self):
        files, _ = QFileDialog.getOpenFileNames(self, "Scripts", "", "Text (*.txt)")
        if files:
            self.add(files)

    def add(self, files):
        voice, style = self.current_choice()
        if not (voice and style):
            return
        self.batch.add(files, voice, style)

    def _start(self):
        from ..export import protected_reason
        if protected_reason(self.out / "x.wav"):
            self.batch.log.emit(f"Batch: {protected_reason(self.out / 'x.wav')}")
            return
        self.out.mkdir(parents=True, exist_ok=True)
        self.batch.start(self.out)

    def _row(self, i):
        it = self.batch.items[i]
        while self.table.rowCount() <= i:
            self.table.insertRow(self.table.rowCount())
        vals = (Path(it["script"]).name, it["step"], it["state"],
                it["error"] or (Path(it["output"]).name + " · " + it["detail"] if it["output"] else it["detail"]))
        for c, txt in enumerate(vals):
            cell = QTableWidgetItem(txt)
            if c == 3 and it["output"]:
                cell.setToolTip(it["output"])
            self.table.setItem(i, c, cell)
        retry = it["state"] in ("failed", "cancelled")
        b = QPushButton("Retry" if retry else "Cancel")
        b.setEnabled(retry or it["state"] in ("waiting", "running"))
        b.clicked.connect(lambda _=False, k=i, r=retry: self.batch.retry(k) if r else self.batch.cancel(k))
        self.table.setCellWidget(i, 4, b)
        self.table.item(i, 2).setTextAlignment(Qt.AlignCenter)
