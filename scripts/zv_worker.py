"""Launch the Zero Voice engine worker (started by the desktop app; no terminal needed).

Sets the per-process cache/temp locations on D: (same as scripts/zv-env.ps1) because the app does not run that
script. Nothing system-wide is changed.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice.paths import CACHE  # noqa: E402  (6H-A: layout-aware)

for k, sub in (("HF_HOME", "hf"), ("TORCH_HOME", "torch"), ("XDG_CACHE_HOME", "xdg")):
    os.environ.setdefault(k, str(CACHE / sub))
os.environ["TMP"] = os.environ["TEMP"] = str(CACHE / "tmp")  # keep temp files with the cache
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
# Offline by design (privacy rule): models load only from the layout's models folder; no hub lookups, no downloads.
for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_DATASETS_OFFLINE"):
    os.environ[k] = "1"
(CACHE / "tmp").mkdir(parents=True, exist_ok=True)

from zerovoice.worker.server import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
