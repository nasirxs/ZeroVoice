"""Download an approved Hugging Face model snapshot to models and record its provenance.

Usage: python -I download_model.py <repo_id> [revision] [--include "converter/*"]
LFS files whose SHA-256 matches an already-verified file in another model folder are hard-linked, not downloaded.

Why curl: on this network the parallel Python downloaders (HTTP and Xet) stalled with open but idle
connections, while a single resumable curl connection runs steadily. Each file is fetched at a pinned
commit SHA, resumed on interruption, size-checked, and SHA-256 verified for LFS files.
Writes models/<name>/ZV_PROVENANCE.json (repo, commit, license, files, sizes, hashes).
"""
import argparse
import fnmatch
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from huggingface_hub import HfApi

MODELS = (Path(__file__).resolve().parents[1] / "models")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(url: str, dest: Path, size: int, attempts: int = 20) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for i in range(1, attempts + 1):
        have = part.stat().st_size if part.exists() else 0
        if have == size:
            break
        # --speed-limit/--speed-time abort a stalled transfer so the loop can resume it.
        cmd = ["curl.exe", "-sS", "-L", "--fail", "-C", "-", "--retry", "5", "--retry-delay", "5",
               "--connect-timeout", "30", "--speed-limit", "10240", "--speed-time", "60",
               "-o", str(part), url]
        rc = subprocess.run(cmd).returncode
        have = part.stat().st_size if part.exists() else 0
        print(f"    attempt {i}: curl rc={rc}, {have / 1024**2:.1f}/{size / 1024**2:.1f} MB", flush=True)
        if have == size:
            break
        if have > size:
            part.unlink()
    else:
        raise RuntimeError(f"Failed to download {dest.name} after {attempts} attempts")
    part.replace(dest)


def known_files() -> dict:
    """sha256 -> existing verified file path, from other models' ZV_PROVENANCE.json (for hard-link reuse)."""
    out = {}
    for prov in MODELS.glob("*/ZV_PROVENANCE.json"):
        for rel, meta in json.loads(prov.read_text(encoding="utf-8")).get("files", {}).items():
            p = prov.parent / rel
            if isinstance(meta, dict) and meta.get("sha256") and p.is_file():
                out[meta["sha256"]] = p
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo")
    ap.add_argument("revision", nargs="?", default="main")
    ap.add_argument("--include", nargs="*", help="only files matching these glob patterns (plus README/LICENSE)")
    a = ap.parse_args()
    repo, rev = a.repo, a.revision
    info = HfApi().model_info(repo, revision=rev, files_metadata=True)
    target = MODELS / repo.split("/")[-1]
    t0 = time.time()
    files, problems, linked = {}, [], []
    siblings = [s for s in info.siblings
                if not a.include or s.rfilename.lower().startswith(("readme", "license"))
                or any(fnmatch.fnmatch(s.rfilename, pat) for pat in a.include)]
    reuse = known_files()
    total = sum(s.size or 0 for s in siblings)
    print(f"{repo} @ {info.sha}: {len(siblings)}/{len(info.siblings)} files, {total / 1024**3:.2f} GB", flush=True)
    for s in siblings:
        dest = target / s.rfilename
        lfs_sha = s.lfs.sha256 if s.lfs else None
        url = f"https://huggingface.co/{repo}/resolve/{info.sha}/{s.rfilename}"
        src = reuse.get(lfs_sha) if lfs_sha else None
        if dest.exists() and dest.stat().st_size == s.size and (lfs_sha is None or sha256(dest) == lfs_sha):
            print(f"  ok (cached) {s.rfilename}", flush=True)
        elif src is not None and src.stat().st_size == s.size and src.resolve() != dest.resolve():
            dest.parent.mkdir(parents=True, exist_ok=True)
            if dest.exists():
                dest.unlink()
            os.link(src, dest)  # NTFS hard link: same bytes, no extra disk space
            linked.append(s.rfilename)
            print(f"  hard-linked {s.rfilename} <- {src}", flush=True)
        else:
            print(f"  get {s.rfilename} ({s.size / 1024**2:.1f} MB)", flush=True)
            fetch(url, dest, s.size)
        actual = sha256(dest)
        if dest.stat().st_size != s.size or (lfs_sha and actual != lfs_sha):
            problems.append(s.rfilename)
        files[s.rfilename] = {"size": s.size, "sha256": actual, "lfs_sha256_expected": lfs_sha}
    prov = {
        "repo_id": repo,
        "requested_revision": rev,
        "commit_sha": info.sha,
        "last_modified": str(info.last_modified),
        "license": (info.card_data or {}).get("license") if info.card_data else None,
        "downloaded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "download_seconds": round(time.time() - t0, 1),
        "total_bytes": total,
        "include_patterns": a.include,
        "hard_linked_from_existing": linked,
        "verification": "size + SHA-256 (LFS files against Hugging Face metadata)",
        "failed_verification": problems,
        "files": files,
    }
    (target / "ZV_PROVENANCE.json").write_text(json.dumps(prov, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in prov.items() if k != "files"}, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
