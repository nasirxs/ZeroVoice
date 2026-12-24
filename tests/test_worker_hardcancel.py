"""Forced termination: process-tree cleanup, GPU memory release, data safety and restart (GPU, ~3-4 min).

Scenarios: job-object basics; hard kill during a long single-pass clip; hard kill while Whisper runs; worker crash
(only the interpreter killed) while Whisper runs; app crash (the client's process killed); restart after each, with the
Viral Hook preset bit-identical. Completed and approved takes must be byte-identical afterwards, and takes.json valid.
Run: envs\\qwen3tts\\Scripts\\python.exe -I tests\\test_worker_hardcancel.py
"""
# needs: private-voice   (skipped when the unpublished reference voice is not present)
import hashlib
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import psutil
import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice.presets import SIGNATURE_DIR  # noqa: E402
from zerovoice.proc import KillOnCloseJob, contain_self  # noqa: E402,F401
from zerovoice.worker.client import WorkerClient  # noqa: E402

fails = 0
TMP = ROOT / "cache" / "tmp" / "worker_hardcancel"
shutil.rmtree(TMP, ignore_errors=True)
TMP.mkdir(parents=True)
STYLES = SIGNATURE_DIR / "styles"
POD_TEXT = json.loads((STYLES / "signature_podcast_pro.json").read_text(encoding="utf-8"))["takes"][0]["text"]
HOOK_TEXT = (ROOT / "benchmarks" / "scripts" / "07_hook.txt").read_text(encoding="utf-8").strip()
HOOK_REF = STYLES / "signature_viral_hook_s1234.native.wav"
PY = sys.executable


def check(name, ok, info=""):
    global fails
    fails += not ok
    print(f"{'PASS' if ok else 'FAIL'} {name} {info}", flush=True)


def gpu_used_mb() -> int:
    return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip().splitlines()[0])


def tree(pid):
    try:
        p = psutil.Process(pid)
        return [p] + p.children(recursive=True)
    except psutil.NoSuchProcess:
        return []


def all_gone(procs, timeout=10.0):
    _, alive = psutil.wait_procs(procs, timeout=timeout)
    return not alive, alive


def vram_back(base, timeout=20.0, tol=300):
    end, used = time.time() + timeout, None
    while time.time() < end:
        used = gpu_used_mb()
        if used <= base + tol:
            return True, used
        time.sleep(0.5)
    return False, used


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def project_ok(folder):
    """takes.json parses, every referenced take exists, is readable audio and no reference is a .partial file."""
    d = json.loads((folder / "takes.json").read_text(encoding="utf-8"))
    for u in d["units"]:
        for t in u["takes"]:
            if ".partial" in t["wav"] or not (folder / t["wav"]).is_file():
                return False, f"bad reference {t['wav']}"
            sf.info(str(folder / t["wav"]))
    return True, d


def whisper_procs(root_pid):
    return [p for p in tree(root_pid) if "whisper" in " ".join(p.cmdline()).lower()]


def wait_whisper(root_pid, timeout=60):
    end = time.time() + timeout
    while time.time() < end:
        w = whisper_procs(root_pid)
        if w:
            return w
        time.sleep(0.2)
    return []


# ---------- 1. job-object basics (no GPU) ----------
grand = "import subprocess,sys,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); time.sleep(120)"
job = KillOnCloseJob()
p = subprocess.Popen([PY, "-c", grand], creationflags=0x08000000)
job.assign_pid(p.pid)
time.sleep(1.5)
procs = tree(p.pid)
job.terminate()
ok, _ = all_gone(procs, 5)
check("job terminate kills child + grandchild", len(procs) >= 2 and ok, f"{len(procs)} processes")
job.close()
selfjob = ("import sys; sys.path.insert(0, r'%s'); from zerovoice.proc import contain_self; assert contain_self(); "
           "import subprocess,time; subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); time.sleep(120)"
           % (ROOT / "src"))
p = subprocess.Popen([PY, "-c", selfjob], creationflags=0x08000000)
time.sleep(2.5)
procs = tree(p.pid)
real = [q for q in procs if q.children()]  # the interpreter that spawned the sleeper
for q in real or procs[:1]:
    q.kill()  # simulate a crash of the contained process only
ok, alive = all_gone(procs, 5)
check("contained process killed -> its children die", len(procs) >= 2 and ok, f"{len(procs)} processes, alive {len(alive)}")

base = gpu_used_mb()
print(f"GPU baseline {base} MB")

# ---------- 2. completed/approved takes, then hard kill during generation ----------
w = WorkerClient(log_path=TMP / "worker.log")
hello = w.start()
check("worker contained in its own job", hello.get("contained") is True)
pod = TMP / "podcast"
r = w.call("project_new", project=str(pod), preset="signature_podcast_pro", script=POD_TEXT, inspect=False)
check("podcast project created", r["type"] == "result", r.get("error", ""))
w.call("decide", project=str(pod), action="approve", unit=0, take="u00_a0")
before = {f.name: sha(f) for f in (pod / "takes").glob("*.wav")}
tj_before = json.loads((pod / "takes.json").read_text(encoding="utf-8"))
jid = w.send("generate_units", project=str(pod), units=[0, 1, 2, 3, 4], inspect=False)
w.wait_for(lambda e: e["id"] == jid and e["type"] == "progress" and e.get("take"), 120)
procs = tree(w.p.pid)
dt = w.hard_kill()
ok, alive = all_gone(procs, 10)
check("hard kill mid-generation: whole tree gone", ok, f"{len(procs)} processes in {dt:.2f}s")
ok_v, used = vram_back(base)
check("GPU memory released", ok_v, f"{used} MB vs baseline {base} MB")
ok_p, d = project_ok(pod)
check("takes.json valid, references intact", ok_p, "" if ok_p else d)
check("completed takes byte-identical", all(sha(pod / "takes" / n) == h for n, h in before.items()))
check("approved unit untouched", d["units"][0]["approved"] == "u00_a0" and
      [t["id"] for t in d["units"][0]["takes"]] == [t["id"] for t in tj_before["units"][0]["takes"]])
check("new takes (if any) are complete and listed", all((pod / t["wav"]).is_file() for u in d["units"] for t in u["takes"]))

# ---------- 3. long single-pass clip: hard kill mid-clip ----------
w.restart()
long = TMP / "long_hook"
jid = w.send("project_new", project=str(long), preset="signature_viral_hook", script=" ".join([HOOK_TEXT] * 4), inspect=False)
w.wait_for(lambda e: e["id"] == jid and e["type"] == "progress" and e.get("stage") == "generate", 120)
time.sleep(6)  # well inside a ~40 s single-pass render
procs = tree(w.p.pid)
dt = w.hard_kill()
ok, _ = all_gone(procs, 10)
check("hard kill mid single-pass clip: tree gone fast", ok and dt < 5, f"{dt:.2f}s")
ok_v, used = vram_back(base)
check("GPU memory released after mid-clip kill", ok_v, f"{used} MB")
ok_p, d = project_ok(long)
check("interrupted single-pass project consistent (no take, no partial reference)", ok_p and not d["units"][0]["takes"])
(long / "takes" / "u00_a0.partial.wav").write_bytes(b"truncated")  # simulate a write cut off mid-way

# ---------- 4. hard kill while Whisper runs ----------
w.restart()
jid = w.send("check", project=str(pod))
wp = wait_whisper(w.p.pid)
check("Whisper child started under the worker", bool(wp), f"{len(wp)} process(es)")
procs = tree(w.p.pid)
dt = w.hard_kill()
ok, _ = all_gone(procs, 10)
check("hard kill during Whisper: worker + Whisper gone", ok and not any(p.is_running() for p in wp), f"{dt:.2f}s")
ok_v, used = vram_back(base)
check("GPU memory released (Whisper too)", ok_v, f"{used} MB")

# ---------- 5. worker crash (interpreter only) while Whisper runs ----------
w.restart()
real_pid = w.hello["pid"]
jid = w.send("check", project=str(pod))
wp = wait_whisper(w.p.pid)
psutil.Process(real_pid).kill()  # crash: no cleanup code runs in the worker
ok, alive = all_gone(wp, 10)
check("worker crash -> Whisper children die (worker's own job)", bool(wp) and ok, f"alive {len(alive)}")
ok_v, used = vram_back(base)
check("GPU memory released after worker crash", ok_v, f"{used} MB")
ev = w.wait_for(lambda e: e["type"] == "exited", 15)
check("client notices the exit", ev is not None or not w.alive)
w.hard_kill()

# ---------- 6. app crash (client process killed) ----------
app = ("import sys,time; sys.path.insert(0, r'%s'); from zerovoice.worker.client import WorkerClient; "
       "c = WorkerClient(); h = c.start(); print(h['pid'], flush=True); c.send('load'); time.sleep(300)" % (ROOT / "src"))
a = subprocess.Popen([PY, "-c", app], stdout=subprocess.PIPE, text=True, creationflags=0x08000000)
wpid = int(a.stdout.readline().strip() or 0)
time.sleep(8)  # model loading
procs = [p for p in tree(a.pid) if p.pid != a.pid]
psutil.Process(a.pid).kill()
ok, alive = all_gone(procs + ([psutil.Process(wpid)] if psutil.pid_exists(wpid) else []), 10)
check("app crash -> worker tree terminated", wpid > 0 and ok, f"{len(procs)} processes, alive {len(alive)}")
ok_v, used = vram_back(base)
check("GPU memory released after app crash", ok_v, f"{used} MB")

# ---------- 7. restart works; output still bit-identical; leftovers cleaned ----------
w = WorkerClient(log_path=TMP / "worker.log")
w.start()
r = w.call("project_new", project=str(TMP / "hook_after"), preset="signature_viral_hook", script=HOOK_TEXT, inspect=False)
x, _ = sf.read(r["result"]["units"][0]["takes"][0]["wav"], dtype="float32") if r["type"] == "result" else (None, 0)
y, _ = sf.read(HOOK_REF, dtype="float32")
check("restarted worker: Viral Hook bit-identical", x is not None and len(x) == len(y) and np.array_equal(x, y))
r = w.call("generate_units", project=str(pod), units=[1], inspect=False)
check("interrupted project resumes (new take)", r["type"] == "result" and r["result"]["made"], str(r.get("result", {}).get("made")))
ok_p, d = project_ok(pod)
check("project still consistent; completed takes unchanged", ok_p and all(sha(pod / "takes" / n) == h for n, h in before.items()))
w.call("generate_units", project=str(long), units=[], inspect=False)  # triggers partial cleanup without GPU work
check("stale .partial files cleaned up", not list(long.rglob("*.partial.*")))
check("graceful stop", w.stop() == 0)

shutil.rmtree(TMP, ignore_errors=True)
print(f"\n{fails} failure(s)")
sys.exit(1 if fails else 0)
