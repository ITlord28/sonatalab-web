"""Download 5-Model 2D Council V2.1 weights from GitHub Release with SHA-256 verification.

Usage:
    python backend/scripts/download_weights.py [--force] [--quiet]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
COUNCIL_DIR = BACKEND_DIR / "weights" / "council_v21"
MANIFEST_PATH = COUNCIL_DIR / "manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_file(url: str, dst: Path, quiet: bool = False) -> None:
    tmp = dst.with_suffix(dst.suffix + ".part")
    if not quiet:
        print(f"Downloading {dst.name} from {url} ...")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(dst)


def ensure_weights(force: bool = False, quiet: bool = False) -> int:
    if not MANIFEST_PATH.is_file():
        print(f"ERROR: Missing manifest at {MANIFEST_PATH}", file=sys.stderr)
        return 1

    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    files = manifest.get("files", [])
    if not files:
        print("Manifest contains no weight files.", file=sys.stderr)
        return 1

    COUNCIL_DIR.mkdir(parents=True, exist_ok=True)
    for entry in files:
        fname = entry["filename"]
        expected_sha = entry["sha256"]
        url = entry["url"]
        dst = COUNCIL_DIR / fname

        if dst.is_file() and not force:
            actual_sha = sha256_file(dst)
            if actual_sha == expected_sha:
                if not quiet:
                    print(f"OK (verified): {fname}")
                continue
            print(f"Checksum mismatch for {fname}; re-downloading...", file=sys.stderr)

        try:
            download_file(url, dst, quiet=quiet)
        except Exception as exc:
            print(f"ERROR downloading {fname}: {exc}", file=sys.stderr)
            return 2

        actual_sha = sha256_file(dst)
        if actual_sha != expected_sha:
            dst.unlink(missing_ok=True)
            print(
                f"ERROR: SHA-256 verification failed for {fname} "
                f"(expected {expected_sha[:12]}, got {actual_sha[:12]})",
                file=sys.stderr,
            )
            return 3
        if not quiet:
            print(f"VERIFIED: {fname} ({dst.stat().st_size / 1e6:.2f} MB)")

    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SonataLab V2.1 2D Council weights")
    parser.add_argument("--force", action="store_true", help="Re-download all files")
    parser.add_argument("--quiet", action="store_true", help="Suppress routine logs")
    args = parser.parse_args()
    sys.exit(ensure_weights(force=args.force, quiet=args.quiet))


if __name__ == "__main__":
    main()
