"""Phase 7H: SHA-256 checksums of the Setup bundle (build\\dist\\ZeroVoice-Setup). Writes RELEASE_CHECKSUMS.txt:
Setup.exe, the notices, the payload manifest, and one aggregate over every payload file (path + hash, sorted), so the
whole bundle can be verified with this script's --verify."""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
B = ROOT / "build" / "dist" / "ZeroVoice-Setup"
OUT = ROOT / "RELEASE_CHECKSUMS.txt"


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def compute() -> list[str]:
    files = sorted(p for p in B.rglob("*") if p.is_file())
    agg = hashlib.sha256()
    for p in files:
        agg.update(f"{p.relative_to(B).as_posix()} {sha(p)}\n".encode())
    lines = [f"{sha(B / n)}  {n}" for n in ("Setup.exe", "THIRD_PARTY_NOTICES.txt", "payload/app/payload_manifest.json")]
    lines.append(f"{agg.hexdigest()}  ZeroVoice-Setup/ (all {len(files)} files: sha256 over 'path sha256' lines)")
    return lines


if __name__ == "__main__":
    lines = compute()
    if "--verify" in sys.argv:
        ok = OUT.read_text("utf-8").split("\n", 3)[3].strip().splitlines() == lines
        print("bundle matches RELEASE_CHECKSUMS.txt" if ok else "MISMATCH"); sys.exit(0 if ok else 1)
    OUT.write_text("Zero Voice 0.1.0 - Setup bundle checksums (SHA-256)\nVerify: scripts/dev/release_checksums.py --verify"
                   "\nUnsigned build (see KNOWN_ISSUES.md P1).\n" + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
