"""Zero Voice Setup entry point (Phase 6H-A).

Started by Setup.exe (bundle: payload\\runtime\\python\\pythonw.exe) or by the "Zero Voice Setup" shortcut of an
installed copy (--maintenance). Without --silent it opens the graphical wizard; --silent runs the same engine
unattended and writes a JSON report (used for validation and managed installs).
"""
import argparse
import json
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]               # payload\app or the installed application folder
sys.path.insert(0, str(HERE / "src"))
SITE = HERE.parent / "setup-site"                          # bundle only: Qt for the wizard before any env exists
if SITE.is_dir():
    sys.path.insert(0, str(SITE))


def parse(argv=None):
    a = argparse.ArgumentParser(description="Zero Voice Setup")
    a.add_argument("--payload", help="Setup payload folder (set by Setup.exe)")
    a.add_argument("--maintenance", action="store_true", help="modify / repair / uninstall this installation")
    a.add_argument("--silent", action="store_true")
    a.add_argument("--action", choices=["install", "repair", "modify", "uninstall", "detect"], default="install")
    a.add_argument("--mode", choices=["recommended", "minimal", "full", "custom"], default="recommended")
    a.add_argument("--components", default="", help="custom: comma-separated component ids")
    for k in ("app", "envs", "models", "projects", "recordings", "voices", "cache", "exports", "config", "ffmpeg",
              "package-cache", "shortcut-root"):
        a.add_argument(f"--{k}")
    a.add_argument("--model-source", action="append", default=[], help="folder with verified model files to reuse")
    a.add_argument("--offline", action="store_true")
    a.add_argument("--no-shortcuts", action="store_true")
    a.add_argument("--no-desktop", action="store_true")
    a.add_argument("--no-associate", action="store_true")
    a.add_argument("--ext", default=".zvproj")
    a.add_argument("--progid", default="ZeroVoice.Project")
    a.add_argument("--uninstall-key", default="ZeroVoice")
    a.add_argument("--no-smoke-test", action="store_true")
    a.add_argument("--remove-cache", action="store_true")
    a.add_argument("--cancel-after", type=float, default=0, help="test: cancel after N seconds")
    a.add_argument("--report")
    return a.parse_args(argv)


def silent(a) -> dict:
    from zerovoice.install import engine as E, hardware as H
    payload = E.Payload.at(Path(a.payload) if a.payload else HERE)
    if a.action == "detect":
        hw = H.detect()
        return {"hardware": hw, "assessment": H.assess(hw)}
    if a.action == "uninstall":
        return E.uninstall(Path(a.app or HERE), remove_cache=a.remove_cache)
    cancel = threading.Event()
    if a.cancel_after:
        threading.Timer(a.cancel_after, cancel.set).start()
    if a.action == "repair":
        return E.repair(Path(a.app or HERE), payload, cancel=cancel)
    comps = ([c for c in a.components.split(",") if c] if a.mode == "custom"
             else H.recommend(H.assess(H.detect()), a.mode))
    if a.action == "modify":
        return E.modify(Path(a.app or HERE), payload, comps, cancel=cancel)
    o = E.Options(app=Path(a.app), components=comps, offline=a.offline, package_cache=a.package_cache,
                  model_sources=a.model_source, ffmpeg=a.ffmpeg, shortcuts=not a.no_shortcuts, desktop=not a.no_desktop,
                  shortcut_root=a.shortcut_root, associate=not a.no_associate, ext=a.ext, progid=a.progid,
                  uninstall_key=a.uninstall_key, smoke_test=not a.no_smoke_test,
                  **{k: getattr(a, k) for k in ("envs", "models", "projects", "recordings", "voices", "cache", "exports",
                                                "config") if getattr(a, k)})
    return E.Installer(o, payload, log=lambda m: print(m, flush=True), cancel=cancel).install()


def main(argv=None) -> int:
    a = parse(argv)
    if not a.silent:
        from zerovoice.install.wizard import run
        return run(a, HERE)
    try:
        rep = silent(a)
        code = 0
    except BaseException as e:  # noqa: BLE001 - the report must always be written
        rep, code = {"ok": False, "error": str(e) or type(e).__name__, "kind": type(e).__name__}, 1
    if a.report:
        Path(a.report).write_text(json.dumps(rep, indent=1, default=str, ensure_ascii=False), encoding="utf-8")
    else:
        print(json.dumps(rep, indent=1, default=str, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
