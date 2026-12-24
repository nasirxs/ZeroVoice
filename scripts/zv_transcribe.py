"""Transcribe audio with Faster Whisper (run with envs\\whisper\\Scripts\\python.exe -I). See zerovoice.inspector.transcribe."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from zerovoice.inspector.transcribe import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
