"""Engine worker server: JSON lines over stdin/stdout (protocol.py), one GPU job at a time.

Threads: reader (requests; immediate ops answered at once), heartbeat (engine/VRAM/RAM/queue), and the job loop on
the main thread (all torch/CUDA work stays on one thread). Library chatter that goes to stdout (C or Python) is
redirected to stderr at the file-descriptor level, so the protocol stream carries only protocol lines.
Stdin EOF (the UI has gone) means shutdown: the current job is cancelled at its next safe point and the models are
unloaded.

Start: envs\\qwen3tts\\Scripts\\python.exe -I scripts\\zv_worker.py [--idle-timeout 600] [--heartbeat 2]
"""
from __future__ import annotations

import argparse
import os
import queue
import sys
import threading
import time
import traceback

from .jobs import JOBS, Cancelled, Context, EngineManager
from ..components import available, missing_for, missing_message


class ComponentMissing(Exception):
    pass
OFFLINE_FLAGS = ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE")

from .protocol import IMMEDIATE_OPS, JOB_OPS, PROTOCOL_VERSION, decode, encode


def claim_stdout():
    """Return a private text stream on the original stdout and point fd 1 / sys.stdout at stderr."""
    sys.stdout.flush()
    proto = os.fdopen(os.dup(1), "w", encoding="utf-8", newline="\n", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return proto


def claim_stdin():
    """Return a private (non-inheritable) text stream on the original stdin and point fd 0 at NUL.

    Windows: while the reader thread blocks in ReadFile on the stdin pipe, CreateProcess for any child that inherits
    that handle (e.g. a library spawning a tool) blocks until a line arrives. Children must never inherit the pipe.
    """
    proto = os.fdopen(os.dup(0), "r", encoding="utf-8")  # os.dup -> non-inheritable (PEP 446)
    nul = os.open(os.devnull, os.O_RDONLY)
    os.dup2(nul, 0)
    os.close(nul)
    sys.stdin = open(os.devnull, "r")
    return proto


class Server:
    def __init__(self, out, idle_timeout: float = 600.0, heartbeat_s: float = 2.0):
        self.features = available()          # 6H-A: installed components
        self.out, self.idle_timeout, self.heartbeat_s = out, idle_timeout, heartbeat_s
        self._wlock, self._slock = threading.Lock(), threading.Lock()
        self.q: queue.Queue = queue.Queue()
        self.queued: dict = {}
        self.cancelled: set = set()
        self.running = None
        self.stop = threading.Event()
        self.mgr = EngineManager(on_state=lambda s: self.send(None, "state", engine=s, mode=self.mgr.mode))

    # ---------- output ----------
    def send(self, id_, type_, **kw):
        line = encode({"id": id_, "type": type_, **kw})
        with self._wlock:
            try:
                self.out.write(line)
                self.out.flush()
            except (OSError, ValueError):
                self.stop.set()  # UI pipe closed

    # ---------- input ----------
    def reader(self, inp):
        for line in inp:
            line = line.strip()
            if not line:
                continue
            try:
                msg = decode(line)
            except Exception as e:
                self.send(None, "error", error=f"Bad message: {e}", kind="ProtocolError")
                continue
            self.handle(msg)
        self.shutdown()  # EOF: parent closed the pipe

    def handle(self, msg: dict):
        id_, op, params = msg.get("id"), msg.get("op"), msg.get("params") or {}
        if op in IMMEDIATE_OPS:
            return self.immediate(id_, op, params)
        if op not in JOB_OPS:
            return self.send(id_, "error", error=f"Unknown op '{op}'.", kind="ProtocolError")
        if id_ is None:
            return self.send(None, "error", error="Job requests need an id.", kind="ProtocolError")
        with self._slock:
            self.queued[id_] = op
            pos = len(self.queued)
        self.q.put(msg)
        self.send(id_, "accepted", op=op, position=pos)

    def immediate(self, id_, op, params):
        if op == "ping":
            self.send(id_, "result", result={"pong": True, "protocol": PROTOCOL_VERSION})
        elif op == "status":
            self.send(id_, "result", result=self.status())
        elif op == "set_idle_timeout":
            self.idle_timeout = float(params["seconds"])
            self.send(id_, "result", result={"idle_timeout": self.idle_timeout})
        elif op == "cancel":
            target = params.get("job")
            with self._slock:
                known = target == self.running or target in self.queued
                if known:
                    self.cancelled.add(target)
            if known:
                self.send(id_, "result", result={"cancelling": target})
            else:
                self.send(id_, "error", error=f"No queued or running job '{target}'.", kind="NotFound")
        elif op == "shutdown":
            self.send(id_, "result", result={"shutting_down": True})
            self.shutdown()

    def shutdown(self):
        self.stop.set()
        self.q.put(None)

    # ---------- status / heartbeat ----------
    def status(self) -> dict:
        import psutil
        with self._slock:
            q = list(self.queued)
        return {"protocol": PROTOCOL_VERSION, "pid": os.getpid(), "engine": "loaded" if self.mgr.loaded else "idle",
                "mode": self.mgr.mode, "running": self.running, "queued": q, "idle_timeout": self.idle_timeout,
                "rss_gb": round(psutil.Process().memory_info().rss / 1024**3, 2), **self.mgr.vram()}

    def heartbeat(self):
        while not self.stop.wait(self.heartbeat_s):
            try:
                self.send(None, "heartbeat", **self.status())
            except Exception:
                pass

    # ---------- job loop (main thread) ----------
    def run(self):
        while True:
            try:
                msg = self.q.get(timeout=0.5)
            except queue.Empty:
                if self.stop.is_set():
                    break
                if (self.mgr.loaded and self.running is None and not self.queued
                        and time.monotonic() - self.mgr.last_used > self.idle_timeout):
                    self.mgr.unload()
                continue
            if msg is None:
                break
            id_, op = msg["id"], msg["op"]
            with self._slock:
                self.queued.pop(id_, None)
                skip = id_ in self.cancelled or self.stop.is_set()
                if not skip:
                    self.running = id_
            if skip:
                self.cancelled.discard(id_)
                self.send(id_, "cancelled", stage="queued")
                continue
            self.send(id_, "started", op=op)
            ctx = Context(emit=lambda ev, i=id_: self.send(i, "progress", **ev),
                          is_cancelled=lambda i=id_: i in self.cancelled or self.stop.is_set())
            try:
                miss = missing_for(op, self.features)        # 6H-A: component not installed
                if miss:
                    raise ComponentMissing(missing_message(miss))
                res = JOBS[op](self.mgr, ctx, **(msg.get("params") or {}))
                self.send(id_, "result", result=res)
            except Cancelled:
                self.send(id_, "cancelled", stage="running")
            except ModuleNotFoundError as e:                  # e.g. a TTS job in a core-only install
                self.send(id_, "error", error=f"A component needed for this is not installed ({e.name}). "
                          "Open Zero Voice Setup and choose Modify or Repair.", kind="ComponentMissing")
            except Exception as e:
                self.send(id_, "error", error=str(e) or type(e).__name__, kind=type(e).__name__,
                          trace=traceback.format_exc()[-2000:])
            finally:
                with self._slock:
                    self.running = None
                    self.cancelled.discard(id_)
                self.mgr.last_used = time.monotonic()
        # drain: anything still queued is reported as cancelled
        with self._slock:
            left = list(self.queued)
            self.queued.clear()
        for i in left:
            self.send(i, "cancelled", stage="queued")
        self.mgr.unload()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--idle-timeout", type=float, default=600.0, help="seconds before an idle engine is unloaded")
    ap.add_argument("--heartbeat", type=float, default=2.0)
    a = ap.parse_args(argv)
    from ..proc import contain_self
    contained = contain_self()  # children (Whisper) die with this process, even if it is killed or crashes
    out = claim_stdout()
    inp = claim_stdin()
    srv = Server(out, a.idle_timeout, a.heartbeat)
    srv.send(None, "hello", protocol=PROTOCOL_VERSION, pid=os.getpid(), mode=srv.mgr.mode,
             python=sys.executable, idle_timeout=srv.idle_timeout, contained=contained,
             offline=all(os.environ.get(k) == "1" for k in OFFLINE_FLAGS), features=srv.features)
    threading.Thread(target=srv.reader, args=(inp,), daemon=True).start()
    threading.Thread(target=srv.heartbeat, daemon=True).start()
    srv.run()
    srv.stop.set()
    return 0


if __name__ == "__main__":
    sys.exit(main())
