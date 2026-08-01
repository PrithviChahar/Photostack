"""Scan a folder of images into the database.

Usage:
    python -m scripts.scan [root] [--force]

Default root is data/raw. Without --force, files whose content is already
in the database are skipped (idempotent re-run). With --force, rows for
existing paths are re-processed in place (new hash, EXIF, thumbnail).
"""

import argparse
import sys
from pathlib import Path

from app.db import ensure_schema
from app.scanners.local import PROJECT_ROOT, scan


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan images into the photo database")
    parser.add_argument("root", nargs="?", default=str(PROJECT_ROOT / "data" / "raw"))
    parser.add_argument("--force", action="store_true", help="re-process files already in the DB")
    args = parser.parse_args()

    root = Path(args.root)
    if not root.is_dir():
        print(f"error: {root} is not a directory")
        return 1

    print(f"scanning {root} (force={args.force})")
    ensure_schema()
    counts = scan(root, force=args.force)

    print("\n=== Summary ===")
    for key in ("added", "updated", "skipped", "dup_sha_skipped", "not_images", "errors"):
        print(f"{key:15s}: {counts.get(key, 0)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
