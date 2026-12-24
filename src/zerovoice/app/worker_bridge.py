"""Qt bridge over the tested WorkerClient: events arrive on a reader thread and are re-emitted as Qt signals,
which Qt delivers on the GUI thread. Nothing here blocks the GUI except a bounded wait during app shutdown.

Job tracking lives here so the Queue panel and status bar share one model:
jobs[id] = {"op", "state": queued|running|done|failed|cancelled, "progress": last progress event, "result"/"error"}.
"""
from __future__ import annotations

import time

from PySide6.QtCore import QObject, QThreadPool, Signal

from ..worker.client import WorkerClient, WorkerError


class WorkerBridge(QObject):
    event = Signal(dict)          # every protocol event (GUI thread)
    engine_state = Signal(str)    # starting | idle | loading | loaded | unloading | stopped | crashed | restarting
    job_changed = Signal(str)     # job id whose entry in .jobs changed
    heartbeat = Signal(dict)
    started = Signal(dict)        # hello
    failed = Signal(str)          # could not start

    def __init__(self, stock: bool = False, idle_timeout_s: float = 600.0, parent=None):
        super().__init__(parent)
        self.stock, self.idle_timeout_s = stock, idle_timeout_s
        self.client: WorkerClient | None = None
        self.jobs: dict[str, dict] = {}
        self.state = "stopped"
        self.hello: dict | None = None
        self._expect_exit = False
        self._gen = 0          # generation of the current client; events from older clients are dropped
        self._raw.connect(self._on_raw)

    _raw = Signal(int, dict)  # (generation, event): reader/start thread -> GUI thread hop

    # ---------- lifecycle ----------
    # Every start creates a new client with a new generation. Starting, killing and waiting all happen off the GUI
    # thread; a retired client is aborted (WorkerClient.abort serialises process creation against the kill), so a
    # restart during a pending start can never leave an untracked worker behind.
    def start(self):
        old = self._retire()          # never replace a client without retiring it (bumps the generation)
        if old is not None:
            QThreadPool.globalInstance().start(old.abort)
        self._set_state("starting")
        self._expect_exit = False
        g = self._gen
        env = {"ZV_ENGINE_STOCK": "1" if self.stock else "0"}
        c = WorkerClient(on_event=lambda ev: self._raw.emit(g, ev), env=env,
                         args=("--idle-timeout", str(self.idle_timeout_s)))
        self.client, self.hello = c, None
        QThreadPool.globalInstance().start(lambda: self._start_blocking(c, g))

    def _start_blocking(self, c: WorkerClient, g: int):
        try:
            c.start()
        except (WorkerError, OSError) as e:
            if not c.aborted:
                self._raw.emit(g, {"id": None, "type": "_start_failed", "error": str(e)})

    def _retire(self) -> WorkerClient | None:
        """Detach the current client: its events are ignored from now on. Caller aborts it."""
        old, self.client, self.hello = self.client, None, None
        self._gen += 1
        if old is not None:
            old.on_event = None
        return old

    def restart(self, stock: bool | None = None):
        if stock is not None:
            self.stock = stock
        self._set_state("restarting")
        self._fail_open_jobs("Engine restarted")
        self.start()   # retires and aborts the old client off the GUI thread

    def hard_cancel(self):
        """Stop now: terminate the worker tree (frees VRAM immediately), mark open jobs cancelled, restart."""
        self._fail_open_jobs(None, state="cancelled")
        self.restart()

    def shutdown(self, timeout: float = 2.0):
        """App exit. Busy or still starting: kill the tree at once (finished work is safe: atomic writes).
        Idle: graceful shutdown op with a short bound, then kill. The Job Object guarantees nothing survives."""
        self._expect_exit = True
        busy = any(j["state"] in ("queued", "running") for j in self.jobs.values())
        ready = self.ready
        self._fail_open_jobs(None, state="cancelled")
        c = self._retire()
        if c is not None:
            if ready and not busy:
                try:
                    c.send("shutdown")
                    c.p.stdin.close()
                    c.p.wait(timeout)
                except Exception:
                    pass
            c.abort()
        self._set_state("stopped")

    # ---------- requests ----------
    @property
    def ready(self) -> bool:
        return self.client is not None and self.client.alive and self.hello is not None

    def submit(self, op: str, **params) -> str | None:
        if not self.ready:
            return None
        jid = self.client.send(op, **params)
        self.jobs[jid] = {"op": op, "state": "queued", "progress": None, "submitted": time.time()}
        self.job_changed.emit(jid)
        return jid

    def cancel(self, jid: str):
        if self.ready and self.jobs.get(jid, {}).get("state") in ("queued", "running"):
            self.client.cancel(jid)

    def immediate(self, op: str, **params):
        if self.ready:
            self.client.send(op, **params)

    # ---------- events (GUI thread) ----------
    def _set_state(self, s: str):
        if s != self.state:
            self.state = s
            self.engine_state.emit(s)

    def _fail_open_jobs(self, error: str | None, state: str = "failed"):
        for jid, j in self.jobs.items():
            if j["state"] in ("queued", "running"):
                j["state"] = state
                if error:
                    j["error"] = error
                self.job_changed.emit(jid)

    def _on_raw(self, g: int, ev: dict):
        if g == self._gen:
            self._on_event(ev)

    def _on_event(self, ev: dict):
        t, jid = ev.get("type"), ev.get("id")
        if t == "_start_failed":
            self._set_state("crashed")
            self.failed.emit(ev["error"])
            return
        if t == "hello":
            self.hello = ev
            self._set_state("idle")
            self.started.emit(ev)
        elif t == "state":
            self._set_state(ev["engine"])
        elif t == "heartbeat":
            self.heartbeat.emit(ev)
        elif t == "exited":
            self.hello = None
            if not self._expect_exit:
                self._fail_open_jobs("Engine stopped unexpectedly")
                self._set_state("crashed")
            return
        elif jid in self.jobs:
            j = self.jobs[jid]
            if t == "started":
                j["state"] = "running"
            elif t == "progress":
                j["progress"] = ev
            elif t == "result":
                j.update(state="done", result=ev.get("result"))
            elif t == "error":
                j.update(state="failed", error=ev.get("error"))
            elif t == "cancelled":
                j["state"] = "cancelled"
            self.job_changed.emit(jid)
        self.event.emit(ev)
