"""Compute perceptual hashes for all photos and group near-duplicates.

Stage 1 fills any missing perceptual_hash (64-bit pHash hex). Stage 2 finds
candidate pairs via the pHash multi-index and confirms each pair with SSIM
on 32x32 grayscale downscales before merging into groups with union-find.
Group ids are written back to the database.

Usage:
    python -m scripts.find_duplicates [--threshold 10] [--ssim-threshold 0.65]
"""

import argparse
import sys
from pathlib import Path

from app.db import SessionLocal, ensure_schema
from app.dedup.near_duplicates import (
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_SSIM_THRESHOLD,
    duplicate_groups,
    mask_iou,
    phash_hex,
    ssim,
)
from app.models import Photo

BATCH_SIZE = 250


def main() -> int:
    parser = argparse.ArgumentParser(description="Group near-duplicate photos")
    parser.add_argument("--threshold", type=int, default=10, help="max Hamming distance (default 10)")
    parser.add_argument("--ssim-threshold", type=float, default=DEFAULT_SSIM_THRESHOLD,
                        help="min SSIM for candidate pairs (default 0.78)")
    parser.add_argument("--iou-threshold", type=float, default=DEFAULT_IOU_THRESHOLD,
                        help="min dark-mask IoU for candidate pairs (default 0.3)")
    parser.add_argument("--force", action="store_true", help="recompute hashes for all photos")
    args = parser.parse_args()

    ensure_schema()
    db = SessionLocal()
    try:
        photos = db.query(Photo).all()
        missing = photos if args.force else [p for p in photos if not p.perceptual_hash]
        for i, p in enumerate(missing):
            p.perceptual_hash = phash_hex(Path(p.path))
            if (i + 1) % BATCH_SIZE == 0:
                db.commit()
                print(f"  ...{i + 1}/{len(missing)} hashed")
        db.commit()
        print(f"hashed {len(missing)} photos ({len(photos)} total)")

        hashes = {p.id: int(p.perceptual_hash, 16) for p in photos}
        paths = {p.id: Path(p.path) for p in photos}
        accepted = rejected = 0

        def confirm(a: int, b: int) -> bool:
            nonlocal accepted, rejected
            if (
                ssim(paths[a], paths[b]) >= args.ssim_threshold
                and mask_iou(paths[a], paths[b]) >= args.iou_threshold
            ):
                accepted += 1
                return True
            rejected += 1
            return False

        groups = duplicate_groups(hashes, args.threshold, confirm=confirm)
        print(f"candidate pairs confirmed: {accepted}, rejected by SSIM: {rejected}")

        db.query(Photo).update({Photo.dup_group_id: None})
        db.commit()
        for gid, ids in enumerate(groups, start=1):
            db.query(Photo).filter(Photo.id.in_(ids)).update({Photo.dup_group_id: gid})
        db.commit()

        sizes = sorted((len(g) for g in groups), reverse=True)
        print(f"\n=== {len(groups)} duplicate groups (sizes: {sizes[:10]}{'...' if len(sizes) > 10 else ''}) ===")
        for group in groups[:5]:
            names = [Path(p.path).name for p in db.query(Photo).filter(Photo.id.in_(group))]
            print(f"  group of {len(group)}: {', '.join(names[:6])}")
        return 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
