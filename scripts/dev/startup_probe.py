"""Developer tool (6R-B): startup time and idle memory of the app and the worker. Usage: app python, -I.
Prints: import + window time, app RSS idle; with --worker: time until the engine is ready, worker RSS, VRAM."""
import subprocess
import sys
import time

T0 = time.perf_counter()
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
import psutil  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication(sys.argv[:1])
from zerovoice.app.mainwindow import MainWindow  # noqa: E402
from zerovoice.app.settings import AppSettings  # noqa: E402

t_imp = time.perf_counter() - T0
cfg = ROOT / "cache" / "probe_settings.ini"
w = MainWindow(AppSettings(cfg), start_worker="--worker" in sys.argv)
w.resize(1280, 720); w.show(); app.processEvents()
t_win = time.perf_counter() - T0
for _ in range(20):
    app.processEvents(); time.sleep(0.05)
me = psutil.Process()
print(f"app: imports {t_imp:.2f}s, window shown {t_win:.2f}s, RSS idle {me.memory_info().rss / 2**20:.0f} MB")


def vram():
    try:
        return subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                              capture_output=True, text=True).stdout.strip() + " MiB"
    except OSError:
        return "?"


if "--worker" in sys.argv:
    t1 = time.perf_counter()
    while not w.bridge.ready and time.perf_counter() - t1 < 300:
        app.processEvents(); time.sleep(0.05)
    t_ready = time.perf_counter() - T0
    for _ in range(40):
        app.processEvents(); time.sleep(0.05)
    kids = [c for c in me.children(recursive=True) if "python" in c.name().lower()]
    rss = sum(c.memory_info().rss for c in kids)
    print(f"worker: ready {w.bridge.ready} at {t_ready:.1f}s after start, {len(kids)} process(es), "
          f"RSS idle {rss / 2**20:.0f} MB, GPU memory used {vram()}")
w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close(); app.processEvents()
cfg.unlink(missing_ok=True)
