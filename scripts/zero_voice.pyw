"""Zero Voice launcher (pythonw: no console window). Target of the `Zero Voice` shortcut."""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from zerovoice.paths import CACHE  # noqa: E402  (6H-A: layout-aware)

os.environ["TMP"] = os.environ["TEMP"] = str(CACHE / "tmp")
(CACHE / "tmp").mkdir(parents=True, exist_ok=True)

from zerovoice.app.main import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
