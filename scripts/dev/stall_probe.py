"""Developer tool: start the window with the worker and print the UI-thread stack whenever it is blocked > 120 ms.
Usage: app python -I stall_probe.py [threshold_ms]"""
import sys
import threading
import time
import traceback
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from PySide6.QtCore import QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

app = QApplication(sys.argv[:1])
from zerovoice.app.mainwindow import MainWindow  # noqa: E402
from zerovoice.app.settings import AppSettings  # noqa: E402

main_id = threading.get_ident()
beat = [time.perf_counter()]
seen = Counter()
LIMIT = (float(sys.argv[1]) if len(sys.argv) > 1 else 120) / 1000
T0 = time.perf_counter()
when = {}


def watch():
    while not stop.is_set():
        time.sleep(0.02)
        if time.perf_counter() - beat[0] > LIMIT:
            f = sys._current_frames().get(main_id)
            if f:
                st = [f"{Path(fs.filename).name}:{fs.lineno} {fs.name}" for fs in traceback.extract_stack(f)][-6:]
                k = " <- ".join(reversed(st))
                seen[k] += 1
                when.setdefault(k, round(time.perf_counter() - T0, 2))


stop = threading.Event()
cfg = ROOT / "cache" / "stall_probe.ini"
w = MainWindow(AppSettings(cfg), start_worker=True)
t = QTimer(); t.timeout.connect(lambda: beat.__setitem__(0, time.perf_counter())); t.start(10)
threading.Thread(target=watch, daemon=True).start()
w.show()
end = time.perf_counter() + 12
while time.perf_counter() < end:
    app.processEvents(); time.sleep(0.005)
stop.set()
print("max_latency_ms", round(w.max_latency_ms, 1))
for s, n in seen.most_common(8):
    print(f"{n * 20:5d} ms  at {when[s]:5.2f}s  {s}")
w.editor.undo.setClean(); w.bridge._expect_exit = True; w.close(); app.processEvents()
cfg.unlink(missing_ok=True)
