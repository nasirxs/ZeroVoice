"""Zero Voice desktop app entry point (UI process; never imports torch).

Normal launch: the `Zero Voice` shortcut runs envs\\app\\Scripts\\pythonw.exe scripts\\zero_voice.pyw (no console).
`--smoke-test OUT.json`: start, wait for the engine worker, voices and presets, write a report, exit (used by tests).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

ASSETS = Path(__file__).with_name("assets")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="zero_voice")
    ap.add_argument("--smoke-test", metavar="OUT")
    ap.add_argument("--settings", help="alternative settings INI (tests)")
    ap.add_argument("project", nargs="?", help="a .zvproj project file to open (double-click / Open with)")
    a, qt_args = ap.parse_known_args(argv)
    t0 = time.perf_counter()
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QGuiApplication
    # Windows display scaling (125 %, 150 %, …): exact scale factors, crisp SVG icons
    QGuiApplication.setHighDpiScaleFactorRoundingPolicy(Qt.HighDpiScaleFactorRoundingPolicy.PassThrough)
    from .icons import app_icon, set_taskbar_identity
    set_taskbar_identity()                 # before the first window: taskbar button uses the Zero Voice icon
    app = QApplication([sys.argv[0], *qt_args])
    app.setApplicationName("Zero Voice")
    app.setOrganizationName("Zero Voice")
    app.setWindowIcon(app_icon())          # official branding: assets/branding/ZeroVoice.ico + ZeroVoice-logo.png
    from .mainwindow import MainWindow
    from .settings import AppSettings
    win = MainWindow(AppSettings(Path(a.settings)) if a.settings else AppSettings())
    win.show()
    shown = time.perf_counter() - t0
    if not a.smoke_test:                   # 6P: open the double-clicked project, else offer crash recovery
        if a.project:
            QTimer.singleShot(0, lambda: win.session.open(a.project, confirmed=True))
        else:
            QTimer.singleShot(800, win.session.check_recovery)

    if a.smoke_test:
        rep = {"window_shown_s": round(shown, 2)}

        def poll():
            # lists answered (a fresh installation has no voices or presets yet: empty lists are valid)
            if win.bridge.ready and getattr(win, "features", None) is not None and not any(
                    v in ("list_voices", "list_presets") for v in win._pending.values()):
                rep.update(worker_ready_s=round(time.perf_counter() - t0, 2), hello=win.bridge.hello,
                           features=win.features,
                           voices=[v["id"] for v in win.voices], presets=list(win.presets),
                           max_ui_latency_ms=round(win.max_latency_ms, 1), title=win.windowTitle())
                Path(a.smoke_test).write_text(json.dumps(rep, indent=2), encoding="utf-8")
                win.close()
            elif time.perf_counter() - t0 > 90:
                rep["error"] = "timeout waiting for worker"
                Path(a.smoke_test).write_text(json.dumps(rep, indent=2), encoding="utf-8")
                win.close()
        QTimer(win, interval=100, timeout=poll).start()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
