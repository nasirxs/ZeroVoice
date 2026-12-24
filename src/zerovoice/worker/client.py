"""Worker client used by the desktop app and the tests (standard library only; no torch, no Qt).

- start(): launches the worker suspended, assigns it to a kill-on-close Job Object, then resumes it. The whole worker
  tree (venv launcher -> interpreter -> Whisper) is inside the job before anything can spawn.
- cancel(job): soft cancel; the job stops at its next safe point (between sentences, or while Whisper runs).
- hard_kill(): TerminateJobObject; every process in the tree ends at once and the GPU memory is freed. Use it when a
  soft cancel cannot stop in time (a long single-pass clip) or the worker hangs. Then call restart().
- If the app process dies, Windows closes the job handle and the worker tree is terminated.
Events are delivered to `on_event` from a reader thread (the UI forwards them to the GUI thread with a Qt signal).
"""
from __future__ import annotations

import itertools
import os
import queue
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable

from ..proc import CREATE_NO_WINDOW, CREATE_SUSPENDED, KillOnCloseJob, resume_process
from .protocol import PROTOCOL_VERSION, decode, encode

ROOT = Path(__file__).resolve().parents[3]
from zerovoice.paths import CACHE, env_python  # noqa: E402
QWEN_PY = env_python("qwen3tts")
WORKER_SCRIPT = ROOT / "scripts" / "zv_worker.py"
LOG_DIR = CACHE / "logs"


class WorkerError(Exception):
    pass


class WorkerClient:
    def __init__(self, on_event: Callable[[dict], None] | None = None, env: dict | None = None, args=(),
                 python: Path | None = None, log_path: Path | None = None):
        # 6H-A: without the voice-generation component the worker runs in the core environment (audio jobs,
        # transcription via the Whisper environment); TTS jobs then report the missing component.
        python = python or (QWEN_PY if QWEN_PY.is_file() else env_python("app"))
        self.on_event, self.env, self.args, self.python = on_event, env or {}, list(args), python
        self.log_path = log_path or LOG_DIR / "worker.log"
        self.p: subprocess.Popen | None = None
        self.job: KillOnCloseJob | None = None
        self.hello: dict | None = None
        self.events: queue.Queue = queue.Queue()
        self._ids = itertools.count(1)
        self._wlock = threading.Lock()
        self.bad_lines = 0
        self._life = threading.Lock()   # serialises process creation vs. abort()
        self.aborted = False
        self._klock = threading.Lock()

    # ---------- lifecycle ----------
    @property
    def alive(self) -> bool:
        return self.p is not None and self.p.poll() is None

    def start(self, timeout: float = 60.0) -> dict:
        if self.alive:
            raise WorkerError("Worker already running.")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = open(self.log_path, "a", encoding="utf-8")
        log.write(f"\n===== worker start {time.strftime('%Y-%m-%d %H:%M:%S')} =====\n")
        log.flush()
        with self._life:
            if self.aborted:
                log.close()
                raise WorkerError("Worker start aborted.")
            self._spawn(log)
        self.hello = None
        self.events = queue.Queue()
        threading.Thread(target=self._read, args=(self.p,), daemon=True).start()
        ev = self.wait_for(lambda e: e["type"] == "hello", timeout)
        if ev is None:
            self.hard_kill()
            if self.aborted:
                raise WorkerError("Worker start aborted.")
            raise WorkerError(f"Worker did not start within {timeout:.0f} s (see {self.log_path}).")
        if ev.get("protocol") != PROTOCOL_VERSION:
            self.hard_kill()
            raise WorkerError(f"Worker protocol {ev.get('protocol')} != client protocol {PROTOCOL_VERSION}.")
        self.hello = ev
        return ev

    def _spawn(self, log):
        self.job = KillOnCloseJob()
        self.p = subprocess.Popen([str(self.python), "-I", str(WORKER_SCRIPT), *self.args],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log,
                                  env={**os.environ, **self.env}, text=True, encoding="utf-8", bufsize=1,
                                  creationflags=CREATE_SUSPENDED | CREATE_NO_WINDOW if os.name == "nt" else 0)
        log.close()
        if os.name == "nt":
            if not self.job.assign_pid(self.p.pid) or not resume_process(self.p._handle):
                self.p.kill()
                raise WorkerError("Could not place the worker in its job object.")

    def _read(self, p):
        for line in p.stdout:
            try:
                ev = decode(line)
            except Exception:
                self.bad_lines += 1
                continue
            self.events.put(ev)
            if self.on_event:
                try:
                    self.on_event(ev)
                except Exception:
                    pass
        self.events.put({"id": None, "type": "exited", "code": p.wait()})
        if self.on_event:
            try:
                self.on_event({"id": None, "type": "exited", "code": p.returncode})
            except Exception:
                pass

    def stop(self, timeout: float = 30.0) -> int | None:
        """Graceful: shutdown op (running job cancelled at its next safe point, models unloaded); else hard kill."""
        if not self.alive:
            return self.p.returncode if self.p else None
        try:
            self.send("shutdown")
            self.p.stdin.close()
            return self.p.wait(timeout)
        except (OSError, subprocess.TimeoutExpired):
            self.hard_kill()
            return self.p.returncode

    def hard_kill(self, timeout: float = 15.0) -> float:
        """Terminate the whole worker tree immediately. Returns seconds until the worker process was gone."""
        with self._klock:   # abort() may race the start thread's own cleanup
            return self._hard_kill(timeout)

    def _hard_kill(self, timeout: float) -> float:
        t0 = time.perf_counter()
        if self.job:
            self.job.terminate(1)
        if self.p and self.p.poll() is None:
            self.p.kill()
        if self.p:
            try:
                self.p.wait(timeout)
            except subprocess.TimeoutExpired:
                pass
        if self.job:
            self.job.close()
            self.job = None
        return time.perf_counter() - t0

    def abort(self) -> float:
        """Permanently retire this client from any thread: a start in progress fails fast and never leaves a
        process behind (creation and abort are serialised), and a running worker tree is terminated."""
        self.on_event = None
        with self._life:
            self.aborted = True
        return self.hard_kill()

    def restart(self, timeout: float = 60.0) -> dict:
        if self.alive:
            self.hard_kill()
        return self.start(timeout)

    # ---------- requests ----------
    def send(self, op: str, **params) -> str:
        if not self.alive:
            raise WorkerError("Worker is not running.")
        jid = f"j{next(self._ids)}"
        with self._wlock:
            self.p.stdin.write(encode({"id": jid, "op": op, "params": params}))
            self.p.stdin.flush()
        return jid

    def cancel(self, job_id: str) -> str:
        return self.send("cancel", job=job_id)

    # ---------- waiting helpers (tests, scripts; the UI uses on_event instead) ----------
    def wait_for(self, pred, timeout: float) -> dict | None:
        end = time.time() + timeout
        while time.time() < end:
            try:
                ev = self.events.get(timeout=0.2)
            except queue.Empty:
                continue
            if pred(ev):
                return ev
            if ev["type"] == "exited":
                return None
        return None

    def call(self, op: str, timeout: float = 600.0, **params) -> dict:
        jid = self.send(op, **params)
        ev = self.wait_for(lambda e: e["id"] == jid and e["type"] in ("result", "error", "cancelled"), timeout)
        return ev or {"id": jid, "type": "timeout"}
