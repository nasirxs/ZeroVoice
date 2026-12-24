"""End-to-end engine worker test: real worker processes, real Qwen + Whisper (GPU, ~3-4 min).

Checks: clean protocol stream; approved presets bit-identical through the worker (fast and stock); persistent engine
across jobs; per-sentence progress; cancel running and queued jobs; Whisper only after Qwen is unloaded; idle unload
frees VRAM; export; errors keep the worker alive; stdin EOF shuts it down.
Run: envs\\qwen3tts\\Scripts\\python.exe -I tests\\test_worker_e2e.py
"""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import json
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice.presets import SIGNATURE_DIR  # noqa: E402
from zerovoice.worker.protocol import decode, encode  # noqa: E402

fails = 0
TMP = ROOT / "cache" / "tmp" / "worker_e2e"
shutil.rmtree(TMP, ignore_errors=True)
TMP.mkdir(parents=True)
STYLES = SIGNATURE_DIR / "styles"
POD_TEXT = json.loads((STYLES / "signature_podcast_pro.json").read_text(encoding="utf-8"))["takes"][0]["text"]
POD_REF = STYLES / json.loads((STYLES / "signature_podcast_pro.json").read_text(encoding="utf-8"))["takes"][0]["native_file"]
HOOK_TEXT = (ROOT / "benchmarks" / "scripts" / "07_hook.txt").read_text(encoding="utf-8").strip()
HOOK_REF = STYLES / "signature_viral_hook_s1234.native.wav"


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}", flush=True)


def same_audio(a, b):
    x, _ = sf.read(a, dtype="float32"); y, _ = sf.read(b, dtype="float32")
    return len(x) == len(y) and np.array_equal(x, y)


class Worker:
    def __init__(self, env_extra=None, args=()):
        env = {**os.environ, **(env_extra or {})}
        self.err = open(TMP / f"worker_{len(list(TMP.glob('worker_*.log')))}.log", "w", encoding="utf-8")
        self.p = subprocess.Popen([sys.executable, "-I", str(ROOT / "scripts" / "zv_worker.py"), *args],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.err, env=env,
                                  text=True, encoding="utf-8", bufsize=1)
        self.q, self.all, self.bad, self.n = queue.Queue(), [], [], 0
        threading.Thread(target=self._read, daemon=True).start()
        self.hello = self.next(lambda e: e["type"] == "hello", 60)

    def _read(self):
        for line in self.p.stdout:
            try:
                ev = decode(line)
            except Exception:
                self.bad.append(line)
                continue
            self.all.append(ev)
            self.q.put(ev)

    def next(self, pred, timeout):
        end = time.time() + timeout
        while time.time() < end:
            try:
                ev = self.q.get(timeout=0.5)
            except queue.Empty:
                continue
            if pred(ev):
                return ev
        return None

    def send(self, op, **params):
        self.n += 1
        jid = f"t{self.n}"
        self.p.stdin.write(encode({"id": jid, "op": op, "params": params}))
        self.p.stdin.flush()
        return jid

    def wait(self, jid, timeout=600):
        ev = self.next(lambda e: e["id"] == jid and e["type"] in ("result", "error", "cancelled"), timeout)
        return ev or {"type": "timeout"}

    def call(self, op, timeout=600, **params):
        return self.wait(self.send(op, **params), timeout)

    def events(self, jid):
        return [e for e in self.all if e["id"] == jid]


# ---------------- fast (default) worker ----------------
w = Worker(args=("--heartbeat", "1"))
check("hello: protocol 1, fast mode", w.hello and w.hello["protocol"] == 1 and w.hello["mode"] == "fast", str(w.hello)[:120])
r = w.call("list_voices", 60)
check("list_voices", r["type"] == "result" and r["result"]["voices"][0]["id"] == "owner/owner_signature")
r = w.call("list_presets", 60)
check("list_presets", r["type"] == "result" and {"signature_podcast_pro", "signature_viral_hook"} <= set(r["result"]["styles"]))

# Podcast Pro through the worker: generate (no inspection) + assemble -> bit-identical to the approved take
pod = TMP / "podcast"
jid = w.send("project_new", project=str(pod), preset="signature_podcast_pro", script=POD_TEXT, inspect=False)
r = w.wait(jid)
prog = [e for e in w.events(jid) if e["type"] == "progress" and e.get("take")]
check("podcast project generated", r["type"] == "result", r.get("error", ""))
check("progress per sentence with timing", len(prog) == len(r["result"]["units"]) and all("gen_s" in e for e in prog), f"{len(prog)} events")
loads = [e for e in w.all if e["type"] == "state" and e["engine"] == "loaded"]
r = w.call("assemble", project=str(pod), master=False)
check("Podcast Pro via worker bit-identical", r["type"] == "result" and same_audio(r["result"]["native"], POD_REF))

# restore_units (undo/redo of take decisions): puts the record back exactly; unknown takes are refused
info0 = w.call("project_info", project=str(pod))["result"]
u0 = info0["units"][0]
st0 = {"index": 0, "selected": u0["selected"], "approved": u0["approved"], "statuses": {t["id"]: t["status"] for t in u0["takes"]}}
r = w.call("restore_units", project=str(pod), units=[{**st0, "selected": None, "statuses": {u0["selected"]: "rejected"}}])
check("restore_units applies a record", r["type"] == "result" and r["result"]["units"][0]["selected"] is None
      and r["result"]["units"][0]["takes"][0]["status"] == "rejected", str(r)[:600])
r = w.call("restore_units", project=str(pod), units=[{**st0, "selected": "nope"}])
check("restore_units refuses unknown take", r["type"] == "error")
r = w.call("restore_units", project=str(pod), units=[st0])
check("restore_units round-trips", r["type"] == "result" and r["result"]["units"] == info0["units"])

# Hook in the same worker: engine must stay loaded (no second load)
hook = TMP / "hook"
r = w.call("project_new", project=str(hook), preset="signature_viral_hook", script=HOOK_TEXT, inspect=False)
check("Viral Hook via worker bit-identical", r["type"] == "result" and same_audio(r["result"]["units"][0]["takes"][0]["wav"], HOOK_REF))
loads2 = [e for e in w.all if e["type"] == "state" and e["engine"] == "loaded"]
check("engine persistent across jobs (loaded once)", len(loads) == 1 and len(loads2) == 1)

# Cancel: running job stops after a sentence; queued job never runs; worker stays usable
long_text = " ".join([POD_TEXT, POD_TEXT])
can = TMP / "cancel"
j_run = w.send("project_new", project=str(can), preset="signature_podcast_pro", script=long_text, inspect=False)
j_q = w.send("list_voices")
w.next(lambda e: e["id"] == j_run and e["type"] == "progress" and e.get("take"), 120)
t0 = time.time()
w.send("cancel", job=j_q)
w.send("cancel", job=j_run)
r = w.wait(j_run, 60)
dt = time.time() - t0
takes = json.loads((can / "takes.json").read_text(encoding="utf-8"))
n_takes = sum(len(u["takes"]) for u in takes["units"])
check("running job cancelled at sentence boundary", r["type"] == "cancelled" and 1 <= n_takes < len(takes["units"]),
      f"{n_takes}/{len(takes['units'])} takes kept, stopped in {dt:.1f}s")
check("queued job cancelled", w.wait(j_q, 10).get("stage") == "queued")
check("worker alive after cancel", w.call("list_voices", 30)["type"] == "result")

# Errors keep the worker alive
r = w.call("project_new", project=str(TMP / "bad"), preset="signature_viral_hook", script="Hi.", voice="nobody/none")
check("unknown voice -> error event", r["type"] == "error" and r["kind"] == "VoiceError")
r = w.call("project_new", project=str(TMP / "bad2"), preset="no_such_preset", script="Hi.")
check("unknown preset -> error event", r["type"] == "error")

# Inspection: Qwen unloaded before Whisper; approved takes WER 0
mark = len(w.all)
jid = w.send("check", project=str(pod))
r = w.wait(jid, 600)
seq = [e for e in w.all[mark:] if (e["type"] == "state") or (e["id"] == jid and e["type"] == "progress")]
i_idle = next((i for i, e in enumerate(seq) if e["type"] == "state" and e["engine"] == "idle"), None)
i_insp = next((i for i, e in enumerate(seq) if e.get("stage") == "inspect"), None)
check("Qwen unloaded before Whisper starts", i_idle is not None and i_insp is not None and i_idle < i_insp)
check("inspection via worker: WER 0, nothing flagged", r["type"] == "result" and r["result"]["flagged"] == []
      and all(t["errors"] == 0 for u in r["result"]["units"] for t in u["takes"]), r.get("error", ""))

# Master + export through the worker
r = w.call("assemble", project=str(pod), master=True)
check("assemble + master within spec", r["type"] == "result" and r["result"]["mastering"]["within_spec"])
for fmt, codec in (("wav24", "pcm_s24le"), ("mp3_320", "mp3")):
    e = w.call("export", src=r["result"]["mastered"], dst=str(TMP / "export" / f"podcast_{fmt}"), format=fmt)
    check(f"export {fmt} via worker", e["type"] == "result" and e["result"]["codec"] == codec and e["result"]["sample_rate"] == 48000)

# Idle unload frees VRAM
w.call("set_idle_timeout", 10, seconds=2)
r = w.call("load", 120)
check("explicit load", r["type"] == "result" and r["result"]["vram_allocated_gb"] > 3)
ev = w.next(lambda e: e["type"] == "state" and e["engine"] == "idle", 30)
hb = w.next(lambda e: e["type"] == "heartbeat", 10)
check("idle timeout unloads engine", ev is not None and hb and hb["engine"] == "idle" and hb.get("vram_allocated_gb", 9) < 0.1,
      f"heartbeat VRAM {hb and hb.get('vram_allocated_gb')} GB")
check("protocol stream clean (no stray stdout lines)", not w.bad, f"{len(w.bad)} bad lines")

# stdin EOF -> clean exit
w.p.stdin.close()
try:
    code = w.p.wait(60)
except subprocess.TimeoutExpired:
    w.p.kill(); code = None
check("stdin EOF shuts worker down", code == 0, f"exit {code}")

# ---------------- stock fallback worker ----------------
s = Worker({"ZV_ENGINE_STOCK": "1"})
check("stock worker hello mode", s.hello and s.hello["mode"] == "stock")
r = s.call("project_new", project=str(TMP / "hook_stock"), preset="signature_viral_hook", script=HOOK_TEXT, inspect=False)
check("Viral Hook via stock worker bit-identical", r["type"] == "result" and same_audio(r["result"]["units"][0]["takes"][0]["wav"], HOOK_REF))
s.call("shutdown", 30)
try:
    code = s.p.wait(60)
except subprocess.TimeoutExpired:
    s.p.kill(); code = None
check("shutdown op exits cleanly", code == 0, f"exit {code}")

shutil.rmtree(TMP, ignore_errors=True)
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
