"""Phase 7: run every test file in its own process (pytest files in envs\\app, standalone GPU scripts in
envs\\qwen3tts), one at a time (one large model at a time). Records exit code, duration and the summary line, and after
each file checks for orphaned Zero Voice processes, files written into the real projects\\Recordings folder and VRAM
left in use. Output: build\\it\\phase7\\suite.json.   Usage: run_suite.py [name-filter ...]"""
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
APP_PY = ROOT / "envs" / "app" / "Scripts" / "python.exe"
QWEN_PY = ROOT / "envs" / "qwen3tts" / "Scripts" / "python.exe"
OUT = ROOT / "build" / "it" / "phase7" / "suite.json"
REC = ROOT / "projects" / "Recordings"
WS = ROOT / "cache" / "workspace"
PRIVATE_VOICE = ((ROOT / "voice_samples/owner/signature/styles/signature_podcast_pro.json").is_file()
                 and (ROOT / "src/zerovoice/style_presets.json").is_file())          # see tests/conftest.py


def kind(f: Path) -> str:
    head = f.read_text(encoding="utf-8")[:1500]
    m = re.search(r"Run:\s*[^\n]*", head)          # the command may start on the next line
    if m and "qwen3tts" in m.group(0) and "-m pytest" not in m.group(0):
        return "standalone"
    return "pytest" if re.search(r"(?m)^def test_", f.read_text(encoding="utf-8")) else "none"


def zv_procs() -> list[str]:
    r = subprocess.run(["powershell", "-NoProfile", "-Command",
                        "Get-CimInstance Win32_Process -Filter \"Name like 'python%'\" | ForEach-Object { \"$($_.ProcessId)|$($_.CommandLine)\" }"],
                       capture_output=True, text=True)
    return [l for l in r.stdout.splitlines() if str(ROOT).lower() in l.lower() and "run_suite" not in l and "pytest" not in l]


def vram() -> int:
    try:
        return int(subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout.split()[0])
    except Exception:  # noqa: BLE001
        return -1


def main():
    flt = sys.argv[1:]
    files = sorted(p for p in (ROOT / "tests").glob("test_*.py") if not flt or any(x in p.name for x in flt))
    res = json.loads(OUT.read_text("utf-8")) if OUT.is_file() and flt else {}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    base_vram = vram()
    for f in files:
        k = kind(f)
        if k == "none":
            res[f.name] = {"kind": "none", "note": "helper module without tests"}
            continue
        if not PRIVATE_VOICE and "needs: private-voice" in f.read_text(encoding="utf-8"):
            res[f.name] = {"kind": k, "note": "skipped: needs the unpublished reference voice"}
            print(f"{f.name:40} skipped: needs the unpublished reference voice", flush=True)
            continue
        cmd = ([str(QWEN_PY), "-I", "-X", "utf8", str(f)] if k == "standalone" else
               [str(APP_PY), "-I", "-X", "utf8", "-m", "pytest", str(f), "-q", "-p", "no:cacheprovider", "-rfE"])
        rec0 = sorted(p.name for p in REC.iterdir()) if REC.is_dir() else []
        ws0 = {p.name for p in WS.iterdir()} if WS.is_dir() else set()
        t0 = time.time()
        try:
            p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace",
                               timeout=3600)
            out, code = p.stdout + p.stderr, p.returncode
        except subprocess.TimeoutExpired as e:
            out, code = (e.stdout or "") if isinstance(e.stdout, str) else "", "timeout"
        dt = round(time.time() - t0, 1)
        time.sleep(2)
        lines = [l for l in out.splitlines() if l.strip()]
        summ = next((l for l in reversed(lines) if re.search(r"passed|failed|error|failure|OK|PASS|FAIL", l, re.I)), lines[-1] if lines else "")
        fails = [l for l in lines if l.startswith(("FAILED", "ERROR")) or re.search(r"\bFAIL\b", l)][:15]
        rec1 = sorted(p.name for p in REC.iterdir()) if REC.is_dir() else []
        res[f.name] = {"kind": k, "exit": code, "s": dt, "summary": summ.strip()[:300], "fails": fails,
                       "recordings_added": sorted(set(rec1) - set(rec0)), "recordings_removed": sorted(set(rec0) - set(rec1)),
                       "workspace_added": sorted(({p.name for p in WS.iterdir()} if WS.is_dir() else set()) - ws0),
                       "orphans": zv_procs(), "vram_after_mb": vram(), "tail": lines[-12:] if code not in (0,) else []}
        print(f"{f.name:40} {code!s:8} {dt:7}s  {summ.strip()[:110]}", flush=True)
        OUT.write_text(json.dumps({**res, "_base_vram_mb": base_vram}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
