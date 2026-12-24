"""Phase 7: repeated launches of the real app exactly like the shortcut (pythonw, --smoke-test, separate settings
file). Per launch: window / worker times, worst UI-timer latency, peak RAM of the app and worker processes; after each
exit: leftover Zero Voice processes. Then one in-process run: 15 worker restarts and 20 project open / close cycles
with RAM growth and worker-process count. Output: build\\it\\phase7\\perf.json.   Usage: perf_probe.py [launches]"""
import json
import subprocess
import sys
import time
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "build" / "it" / "phase7"
PYW = ROOT / "envs" / "app" / "Scripts" / "pythonw.exe"


def zv() -> list[psutil.Process]:
    out = []
    for p in psutil.process_iter(["name", "cmdline"]):
        c = " ".join(p.info["cmdline"] or [])
        if p.info["name"] and p.info["name"].startswith("python") and ("zero_voice.pyw" in c or "zv_worker" in c) \
                and "perf_probe" not in c:
            out.append(p)
    return out


def launch(i: int) -> dict:
    rep, ini = OUT / f"smoke_{i}.json", OUT / f"smoke_{i}.ini"
    rep.unlink(missing_ok=True); ini.unlink(missing_ok=True)
    t0 = time.perf_counter()
    proc = subprocess.Popen([str(PYW), "-I", str(ROOT / "scripts" / "zero_voice.pyw"), "--smoke-test", str(rep),
                             "--settings", str(ini)], cwd=ROOT)
    peak = {"app": 0, "worker": 0}
    pp = psutil.Process(proc.pid)
    while proc.poll() is None:
        # venv python.exe / pythonw.exe are launchers that start the real interpreter as a child: take the largest
        # process of each kind (app window, engine worker)
        try:
            for c in [pp] + pp.children(recursive=True):
                k = "worker" if "zv_worker" in " ".join(c.cmdline()) else "app"
                peak[k] = max(peak[k], c.memory_info().rss)
        except psutil.Error:
            pass
        time.sleep(0.05)
    wall = time.perf_counter() - t0
    time.sleep(1.5)
    r = json.loads(rep.read_text("utf-8")) if rep.is_file() else {"error": "no report"}
    ini.unlink(missing_ok=True)
    return {"launch": i, "exit": proc.returncode, "wall_s": round(wall, 2), "window_s": r.get("window_shown_s"),
            "worker_s": r.get("worker_ready_s"), "max_ui_latency_ms": r.get("max_ui_latency_ms"),
            "app_peak_mb": round(peak["app"] / 2**20), "worker_peak_mb": round(peak["worker"] / 2**20),
            "left_over": [p.pid for p in zv()], "error": r.get("error")}


def in_process() -> dict:
    """Worker restarts and project open/close in one window: RAM growth and worker processes left behind."""
    code = r'''
import json, os, sys, time, shutil
from pathlib import Path
import psutil
ROOT = Path(sys.argv[1]); OUT = Path(sys.argv[2])
sys.path.insert(0, str(ROOT / "src"))
from PySide6.QtWidgets import QApplication, QMessageBox
app = QApplication([])
from zerovoice.app.mainwindow import MainWindow
from zerovoice.app.settings import AppSettings
from zerovoice.app.session import Session
Session.confirm_discard = lambda self, what: True
QMessageBox.question = staticmethod(lambda *a, **k: QMessageBox.Yes)
work = OUT / "inproc"; shutil.rmtree(work, ignore_errors=True); work.mkdir(parents=True)
s = AppSettings(work / "s.ini"); s.set("paths/projects", str(work / "projects")); s.set("paths/workspace", str(work / "ws"))
w = MainWindow(s, start_worker=True); w.show()
def wait(pred, t=120):
    end = time.time() + t
    while not pred() and time.time() < end:
        app.processEvents(); time.sleep(0.01)
    return pred()
me = psutil.Process()
def workers():
    return [c.pid for c in me.children(recursive=True) if "zv_worker" in " ".join(c.cmdline())]
wait(lambda: w.bridge.ready and bool(w.presets))
rss0 = me.memory_info().rss
res = {"restarts": []}
for i in range(15):
    old = w.bridge.hello["pid"]
    w.bridge.restart()
    ok = wait(lambda: w.bridge.ready and w.bridge.hello and w.bridge.hello["pid"] != old)
    time.sleep(0.3); app.processEvents()
    res["restarts"].append({"ok": ok, "workers": len(workers())})
rss1 = me.memory_info().rss
# project cycles: an imported tone saved as .zvproj, then open / close 20 times
import numpy as np, soundfile as sf
tone = work / "tone.wav"; sf.write(tone, (0.2 * np.sin(np.arange(48000 * 5) * 2 * np.pi * 440 / 48000)).astype("float32"), 48000, subtype="PCM_24")
w.editor.import_file(str(tone), 1, 0)
wait(lambda: w.editor.project.length > 0, 30)
f = work / "projects" / "Cycle.zvproj"; f.parent.mkdir(parents=True, exist_ok=True)
saved = w.session.save_as(str(f))
w.session.close()
rss_c0 = me.memory_info().rss
cyc = []
for i in range(20):
    w.session.open(str(f)); wait(lambda: not w.session.loading and w.editor.project.length > 0, 60)
    cyc.append(w.editor.project.length > 0)
    w.session.close(); app.processEvents()
import gc; gc.collect(); app.processEvents()
rss_c1 = me.memory_info().rss
res.update(saved=bool(saved), cycles_ok=sum(cyc), rss_start_mb=round(rss0 / 2**20), rss_after_restarts_mb=round(rss1 / 2**20),
           rss_before_cycles_mb=round(rss_c0 / 2**20), rss_after_cycles_mb=round(rss_c1 / 2**20), workers_end=len(workers()))
w.close(); app.processEvents(); time.sleep(2)
res["workers_after_close"] = len(workers())
(OUT / "inproc.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
'''
    s = OUT / "inproc_probe.py"
    s.write_text(code, encoding="utf-8")
    subprocess.run([str(ROOT / "envs" / "app" / "Scripts" / "python.exe"), "-I", "-X", "utf8", str(s), str(ROOT), str(OUT)],
                   cwd=ROOT, timeout=1800)
    time.sleep(2)
    r = json.loads((OUT / "inproc.json").read_text("utf-8")) if (OUT / "inproc.json").is_file() else {"error": "no result"}
    r["left_over_after_exit"] = [p.pid for p in zv()]
    return r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    before = [p.pid for p in zv()]
    runs = [launch(i) for i in range(n)]
    res = {"already_running_before": before, "launches": runs, "in_process": in_process()}
    (OUT / "perf.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    for r in runs:
        print(r)
    print(json.dumps(res["in_process"], indent=1))


if __name__ == "__main__":
    main()
