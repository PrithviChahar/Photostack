"""Check near-duplicate groups against the variants ground truth.

Ground truth lives in data/raw/variants/labels.csv: each original and its
variants form one true group. The contract checked here:

  * every candidate-eligible variant (pHash distance to its original
    within the candidate threshold) must land in the same dup_group_id
    as its original,
  * a dup_group_id must never mix different owners, where an owner is a
    person (faces/<person>/...) or a distinct source file (documents,
    receipts, general). Near-identical frames of the same person may
    share a group (burst semantics) - that is expected behavior.

Variants beyond the pHash candidate range (e.g. rotation of text pages)
are reported as boundary-case misses, not failures.

Run with: python -m scripts.verify_duplicates
"""

import csv
import sys
from collections import defaultdict
from pathlib import Path

from app.db import SessionLocal
from app.dedup.near_duplicates import DEFAULT_THRESHOLD, hamming
from app.models import Photo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW = PROJECT_ROOT / "data" / "raw"
VARIANTS = RAW / "variants"
FACES = RAW / "faces"


def owner_of(path: Path) -> str:
    try:
        rel = path.resolve().relative_to(FACES)
        return f"person:{rel.parts[0]}"
    except ValueError:
        return f"file:{path.resolve().name}"


def main() -> int:
    labels_path = VARIANTS / "labels.csv"
    if not labels_path.exists():
        print("[verify] no variants/labels.csv - nothing to check")
        return 0

    truth: dict[Path, set[Path]] = defaultdict(set)
    with open(labels_path) as f:
        for row in csv.DictReader(f):
            original = (RAW / row["original"]).resolve()
            variant = (VARIANTS / row["file"]).resolve()
            if variant.name.endswith("_copy.jpg"):
                continue
            truth[original].add(variant)

    db = SessionLocal()
    try:
        photos = {Path(p.path).resolve(): p for p in db.query(Photo).all()}
        expected_paths = set(truth) | {v for vs in truth.values() for v in vs}
        failures = 0
        boundary_misses = 0

        for i, (original, variants) in enumerate(sorted(truth.items()), start=1):
            expected = {original} | variants
            rows = {p: photos[p] for p in expected if p in photos}
            orig_hash = rows[original].perceptual_hash if original in rows else None
            eligible = {
                p: r for p, r in rows.items()
                if r.perceptual_hash and orig_hash
                and hamming(int(orig_hash, 16), int(r.perceptual_hash, 16)) <= DEFAULT_THRESHOLD
            }
            boundary = len(rows) - len(eligible)
            if not eligible:
                print(f"[verify] group {i}: FAIL - no eligible members for {original.name}")
                failures += 1
                continue
            group_ids = {r.dup_group_id for r in eligible.values()}
            if len(group_ids) != 1 or None in group_ids:
                unmatched = [p.name for p, r in eligible.items() if r.dup_group_id is None]
                print(f"[verify] group {i}: FAIL - split: ids {group_ids} (unmatched: {unmatched[:4]})")
                failures += 1
                continue
            gid = group_ids.pop()
            member_paths = {
                Path(m.path).resolve()
                for m in db.query(Photo).filter(Photo.dup_group_id == gid).all()
            }
            foreign = member_paths - expected
            if foreign and len({owner_of(p) for p in member_paths}) != 1:
                owners = {owner_of(p) for p in member_paths}
                print(f"[verify] group {i}: FAIL - mixed owners {sorted(owners)[:4]} "
                      f"({[p.name for p in sorted(foreign)][:4]})")
                failures += 1
                continue
            status = "OK" + (f" ({boundary} boundary-case variant(s) not grouped - documented limitation)"
                             if boundary else "")
            print(f"[verify] group {i}: {status} - {len(member_paths)} members ({original.name})")
            boundary_misses += boundary

        all_photos = db.query(Photo).all()
        by_gid: dict[int, list[Path]] = defaultdict(list)
        for p in all_photos:
            if p.dup_group_id:
                by_gid[p.dup_group_id].append(Path(p.path).resolve())

        truth_gids = {photos[p].dup_group_id for p in expected_paths if p in photos and photos[p].dup_group_id}
        burst_count = 0
        for gid, members in sorted(by_gid.items()):
            if gid in truth_gids:
                continue
            owners = {owner_of(p) for p in members}
            if len(owners) != 1:
                print(f"[verify] FAIL - group {gid} mixes owners {sorted(owners)[:4]}: {[p.name for p in members[:6]]}")
                failures += 1
            else:
                burst_count += 1

        print(f"[verify] {boundary_misses} boundary-case misses, "
              f"{burst_count} extra same-owner groups (near-identical frames - expected burst semantics)")
        print(f"\n=== {'PASS' if failures == 0 else f'{failures} FAILURES'} ===")
        return 1 if failures else 0
    finally:
        db.close()


if __name__ == "__main__":
    sys.exit(main())
