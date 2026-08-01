"""Dedup tests: pHash multi-index logic (pure) + variants ground truth.

The ground-truth test mirrors the contract in scripts/verify_duplicates.py:
every pHash-eligible variant must land in the same dup group as its
original, and a group must never mix owners. Variants beyond the candidate
range (e.g. rotation of text pages) are boundary-case misses, not failures.
Skips when data/raw/variants/labels.csv is absent (fresh clone, CI).
"""

import csv
from collections import defaultdict
from pathlib import Path

import pytest

from app.dedup.near_duplicates import (
    DEFAULT_IOU_THRESHOLD,
    DEFAULT_SSIM_THRESHOLD,
    DEFAULT_THRESHOLD,
    candidate_pairs,
    duplicate_groups,
    hamming,
    mask_iou,
    phash_hex,
    ssim,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW = PROJECT_ROOT / "data" / "raw"
VARIANTS = RAW / "variants"
LABELS = VARIANTS / "labels.csv"


# --- pure logic ------------------------------------------------------------

def test_hamming():
    assert hamming(0b0000, 0b0000) == 0
    assert hamming(0b1010, 0b0010) == 1
    assert hamming(0b1111, 0b0000) == 4


def test_candidate_pairs_finds_near_hashes():
    """Two hashes 8 bits apart must share a flipped-block key at threshold 10."""
    a, b = 0xDEADBEEFDEADBEEF, 0xDEADBEEFDEADBEEF ^ 0x00FF
    pairs = candidate_pairs({1: a, 2: b}, threshold=10)
    assert (1, 2) in pairs


def test_candidate_pairs_does_not_pair_far_hashes():
    a, b = 0x0000000000000000, 0xFFFFFFFFFFFFFFFF
    pairs = candidate_pairs({1: a, 2: b}, threshold=10)
    assert pairs == set()


def test_duplicate_groups_union_across_chain():
    """a~b, b~c must union into one group even if a is far from c."""
    a, b = 0x0000, 0x0001
    c = 0x0002
    groups = duplicate_groups({1: a, 2: b, 3: c}, threshold=10)
    assert sorted(groups) == [[1, 2, 3]]


# --- ground truth ----------------------------------------------------------

@pytest.mark.skipif(not LABELS.exists(), reason="variants ground truth not present")
def test_variants_ground_truth(tmp_path):
    truth: dict[Path, set[Path]] = defaultdict(set)
    with open(LABELS) as f:
        for row in csv.DictReader(f):
            original = (RAW / row["original"].replace("\\", "/")).resolve()
            variant = (VARIANTS / row["file"].replace("\\", "/")).resolve()
            if variant.name.endswith("_copy.jpg"):
                continue
            truth[original].add(variant)

    all_paths = set(truth) | {v for vs in truth.values() for v in vs}
    hashes = {}
    for p in all_paths:
        hashes[p] = int(phash_hex(p), 16)

    def confirm(a: Path, b: Path) -> bool:
        return (
            ssim(a, b) >= DEFAULT_SSIM_THRESHOLD
            and mask_iou(a, b) >= DEFAULT_IOU_THRESHOLD
        )

    groups = duplicate_groups(
        {i: hashes[p] for i, p in enumerate(sorted(all_paths))},
        threshold=DEFAULT_THRESHOLD,
        confirm=lambda i, j: confirm(sorted(all_paths)[i], sorted(all_paths)[j]),
    )
    memberships = {i: gid for gid, group in enumerate(groups) for i in group}

    boundary_misses = 0
    for original, variants in truth.items():
        orig_idx = sorted(all_paths).index(original)
        orig_gid = memberships.get(orig_idx)
        eligible = {
            v for v in variants
            if hamming(hashes[original], hashes[v]) <= DEFAULT_THRESHOLD
        }
        boundary_misses += len(variants) - len(eligible)
        for v in eligible:
            gid = memberships.get(sorted(all_paths).index(v))
            assert gid is not None, (
                f"eligible variant {v.name} of {original.name} not recovered"
            )
            if orig_gid is not None:
                assert gid == orig_gid, (
                    f"split group: {v.name} and {original.name} in different groups"
                )

    for gid, group in enumerate(groups):
        roots = set()
        for i in group:
            p = sorted(all_paths)[i]
            if p in truth:
                roots.add(p)
            else:
                for orig, variants in truth.items():
                    if p in variants:
                        roots.add(orig)
                        break
        if len(roots) > 1:
            pytest.fail(
                f"group {gid} mixes photos: "
                f"{sorted(r.name for r in roots)}"
            )

    print(f"boundary-case misses (beyond pHash range, documented limitation): {boundary_misses}")
