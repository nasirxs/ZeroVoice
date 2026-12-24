"""Global production status meter (Phase 6I-B): one compact, always-visible line in the status bar.

Built only from what already exists: worker jobs (WorkerBridge.jobs: op, state, last progress event), the engine
state (model loading) and the app's own busy flags (generation, production renders, batch, follow-up steps).
- Percent / "n / N sentences" only when the worker reports done/total; otherwise an animated (indeterminate) bar.
- Remaining time only once at least 2 items of the current stage are done (measured rate); never invented.
- "Ready" only when nothing is running, queued or pending anywhere.
"""
from __future__ import annotations

import time

from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtWidgets import QGridLayout, QLabel, QProgressBar, QSizePolicy, QWidget

STYLE = """
#prod_meter { border: 1px solid palette(mid); border-radius: 6px; }
#prod_op { font-weight: 600; }
#prod_op[ready="true"] { font-weight: 400; color: palette(placeholder-text); }
#prod_pct { font-size: 20px; font-weight: 700; color: palette(highlight); }
#prod_detail { color: palette(placeholder-text); font-size: 11px; }
#prod_bar { border: none; border-radius: 3px; background: palette(base); max-height: 6px; min-height: 6px; }
#prod_bar::chunk { border-radius: 3px; background: palette(highlight); }
"""   # palette(highlight) = Signature Teal in both themes

OPS = {"project_new": "Generating", "generate": "Generating", "generate_units": "Generating", "new_take": "Generating",
       "check": "Inspecting", "inspect_file": "Inspecting selection", "regenerate": "Regenerating",
       "master": "Mastering", "export": "Exporting", "assemble": "Assembling", "accent_takes": "Accent takes",
       "set_delivery": "Processing voice", "create_voice": "Creating voice profile", "voice_test": "Voice test",
       "compare": "Preparing comparison", "load": "Loading model", "unload": "Unloading model"}
STAGES = {"generate": "generating", "take": "generating", "inspect": "inspecting", "master": "mastering",
          "regenerate_round": "round", "load": "loading model", "process": "processing", "prepare": "preparing",
          "encode": "encoding", "accent_design": "designing accent", "accent_convert": "converting to voice"}
UNIT = {"generate": "sentences", "take": "sentences", "inspect": "takes", "process": "sentences",
        "accent_design": "sentences", "accent_convert": "sentences"}


def fmt(s: float) -> str:
    s = int(round(s))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


class ProductionStatus(QWidget):
    def __init__(self, win):
        super().__init__()
        self.win = win
        # two rows: [operation .......... | big %] / [wide teal bar] / [sentences · elapsed · remaining]
        self.setObjectName("prod_meter"); self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(STYLE)
        self.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Fixed)      # never stretches across the status bar
        self.setMinimumWidth(280); self.setMaximumWidth(400)
        self.label = QLabel("Ready"); self.label.setObjectName("prod_op")
        self.pct = QLabel(""); self.pct.setObjectName("prod_pct")
        self.pct.setAlignment(Qt.AlignRight | Qt.AlignVCenter); self.pct.setMinimumWidth(64)
        self.bar = QProgressBar(); self.bar.setObjectName("prod_bar"); self.bar.setTextVisible(False)
        self.detail = QLabel(""); self.detail.setObjectName("prod_detail")
        g = QGridLayout(self); g.setContentsMargins(10, 4, 10, 4); g.setHorizontalSpacing(10); g.setVerticalSpacing(2)
        g.addWidget(self.label, 0, 0); g.addWidget(self.bar, 1, 0); g.addWidget(self.detail, 2, 0)
        g.addWidget(self.pct, 0, 1, 3, 1); g.setColumnStretch(0, 1)
        self.bar.setRange(0, 1); self.bar.setValue(0)
        self.setToolTip("Production status: current operation, progress, elapsed / remaining time, pending work")
        # height from the real font metrics (+ bar, spacing, padding) so no row is clipped vertically
        self.setFixedHeight(self.label.sizeHint().height() + self.detail.fontMetrics().height() + 6 + 2 * 2 + 4 * 2 + 4)
        self.started: dict[str, float] = {}           # job id -> time it started running
        self.stage: dict[str, tuple] = {}             # job id -> (stage, t0, done0) for the rate
        self.last = ""                                # final status of the last finished operation
        self.engine = "idle"
        self.timer = QTimer(self, interval=500, timeout=self.refresh)

    # ---------- inputs ----------
    def on_engine(self, state: str):
        self.engine = state
        self.refresh()

    def on_job(self, jid: str):
        j = self.win.bridge.jobs.get(jid) or {}
        st = j.get("state")
        if st == "running":
            self.started.setdefault(jid, time.monotonic())
        elif st in ("done", "failed", "cancelled"):
            t0 = self.started.pop(jid, None)
            self.stage.pop(jid, None)
            name = OPS.get(j.get("op"), (j.get("op") or "job").replace("_", " ").capitalize())
            took = f" in {fmt(time.monotonic() - t0)}" if t0 else ""
            self.last = {"done": f"✓ {name} finished{took}",
                         "failed": f"✗ {name} failed: {(j.get('error') or '')[:80]}",
                         "cancelled": f"■ {name} cancelled"}[st]
        self.refresh()

    # ---------- state ----------
    def _local_busy(self) -> list[str]:
        """App-side work that is not a worker job (or follows one): counted so Ready is never shown early."""
        w, out = self.win, []
        if getattr(w.gen, "_pending_media", None):
            out.append("placing takes on the timeline")
        if getattr(w.prod, "busy", False) and not any(
                j["state"] in ("queued", "running") and j["op"] in ("master", "export", "inspect_file")
                for j in w.bridge.jobs.values()):
            out.append("rendering mix")
        if getattr(w, "_auto_stage", None):
            out.append({"generated": "inspection next", "inspected": "mastering next",
                        "regenerated": "refreshing master next"}.get(w._auto_stage, "next step"))
        if getattr(getattr(w, "batch", None), "running", False):
            out.append("batch running")
        return out

    def snapshot(self) -> dict:
        """What the meter shows (also used by tests)."""
        jobs = self.win.bridge.jobs
        running = [(k, j) for k, j in jobs.items() if j["state"] == "running" and j["op"] not in ("ping", "status")]
        queued = [k for k, j in jobs.items() if j["state"] == "queued"]
        local = self._local_busy()
        loading = self.engine in ("loading", "starting", "restarting", "unloading")
        if not running and not queued and not local and not loading and not getattr(self.win.gen, "busy", False):
            return {"ready": True, "text": "Ready" + (f" · {self.last}" if self.last else ""), "percent": None,
                    "indeterminate": False, "op": "Ready", "detail": self.last}
        parts, percent, indeterminate = [], None, True
        if running:
            jid, j = running[0]
            pr = j.get("progress") or {}
            stage, done, total = pr.get("stage") or "", pr.get("done"), pr.get("total")
            name = OPS.get(j["op"], j["op"].replace("_", " ").capitalize())
            if stage in STAGES and stage != "regenerate_round" and f" {STAGES[stage]}" not in f" {name.lower()}":
                name += f" · {STAGES[stage]}"
            elif j["op"] == "regenerate" and stage == "regenerate_round" and done:
                name += f" · round {done}"
            parts.append(name)
            now = time.monotonic()
            if total and done is not None and stage != "regenerate_round":
                total, done = int(total), int(done)
                percent = int(100 * done / total) if total else None
                indeterminate = percent is None
                parts.append(f"{done} / {total} {UNIT.get(stage, 'steps')}")
                st = self.stage.get(jid)
                if st is None or st[0] != stage or done < st[2]:
                    self.stage[jid] = st = (stage, now, done)
                n = done - st[2]
                if n >= 2 and done < total and now - st[1] > 3:
                    parts.append(f"~{fmt((now - st[1]) / n * (total - done))} left")
            t0 = self.started.get(jid)
            if t0:              # after the sentence count (if any), before the remaining time
                parts.insert(2 if total and done is not None and stage != "regenerate_round" else 1,
                             f"{fmt(now - t0)} elapsed")
        elif loading:
            parts.append({"loading": "Loading model", "unloading": "Unloading model"}.get(self.engine,
                                                                                         "Starting engine"))
        elif local:
            parts.append(local.pop(0).capitalize())
        if self.engine == "loading" and running:
            parts.append("loading model")
        pend = len(queued) + (len(running) - 1 if running else 0)
        if pend:
            parts.append(f"{pend} pending")
        parts += local
        return {"ready": False, "text": " · ".join(parts), "percent": percent, "indeterminate": indeterminate,
                "op": parts[0] if parts else "Working", "detail": " · ".join(parts[1:])}

    def sizeHint(self) -> QSize:
        return QSize(340, super().sizeHint().height())

    def refresh(self, *_):
        """Only the current operation: its name, its own bar and percent; the next one replaces it when it starts."""
        s = self.snapshot()
        self.label.setText(s["op"])
        self.detail.setText(s["detail"])
        self.label.setProperty("ready", s["ready"]); self.label.style().polish(self.label)
        self.bar.setVisible(not s["ready"]); self.detail.setVisible(not s["ready"])
        if s["ready"]:                                  # compact idle indicator; last result in the tooltip
            self.label.setText("● Ready" + (f"  ·  {s['detail']}" if s["detail"] else ""))
            self.bar.setRange(0, 1); self.bar.setValue(0)
            self.pct.setText("")
            self.timer.stop()
            return
        if s["indeterminate"]:
            self.bar.setRange(0, 0)                    # animated: exact progress unknown, no number shown
            self.pct.setText("")
        else:
            self.bar.setRange(0, 100); self.bar.setValue(s["percent"])
            self.pct.setText(f"{s['percent']}%")
        if not self.timer.isActive():
            self.timer.start()
