"""Perceptual hashing and near-duplicate grouping.

Two stages:

1. pHash candidate generation. pHash fingerprints what an image looks
   like (unlike SHA-256, which fingerprints its bytes). Images within a
   small Hamming distance are candidate near-duplicates. Finding them
   without O(n^2) uses a multi-index: the 64-bit hash is split into four
   16-bit blocks, and any two hashes within `threshold` differing bits
   share a block differing in at most `threshold // 4` bits (pigeonhole),
   so we index every block with up to that many bits pre-flipped. Images
   landing on the same key are candidates, verified with the exact
   Hamming distance.

2. SSIM confirmation. Whole-image pHash groups structurally similar
   images (aligned faces, similar document layouts), so every candidate
   pair is confirmed with SSIM on 32x32 grayscale downscales, which
   compares local structure and only agrees when the pixels really match.
   Text-heavy pages (white-dominant) score high on SSIM regardless, so a
   second check compares the placement of dark content: the IoU of
   dark-pixel masks at 128x128 (text structure survives there). Both
   checks must pass for a pair to be confirmed.
"""

import itertools
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image
from scipy.signal import convolve2d

DEFAULT_THRESHOLD = 10
DEFAULT_SSIM_THRESHOLD = 0.78
DEFAULT_IOU_THRESHOLD = 0.3
SSIM_WINDOW = 7
MASK_SIZE = 128
MASK_THRESHOLD = 110


def phash_hex(path: Path) -> str:
    import imagehash

    with Image.open(path) as img:
        return str(imagehash.phash(img))


def hamming(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _gray32(path: Path) -> np.ndarray:
    img = Image.open(path).convert("L").resize((32, 32))
    return np.asarray(img, dtype=np.float32)


def ssim(path_a: Path, path_b: Path) -> float:
    a = _gray32(path_a)
    b = _gray32(path_b)
    k1, k2 = 0.01, 0.03
    c1, c2 = (k1 * 255) ** 2, (k2 * 255) ** 2
    kernel = np.ones((SSIM_WINDOW, SSIM_WINDOW), dtype=np.float32) / (SSIM_WINDOW * SSIM_WINDOW)
    ma, mb = convolve2d(a, kernel, mode="valid"), convolve2d(b, kernel, mode="valid")
    va = convolve2d(a * a, kernel, mode="valid") - ma * ma
    vb = convolve2d(b * b, kernel, mode="valid") - mb * mb
    vab = convolve2d(a * b, kernel, mode="valid") - ma * mb
    num = (2 * ma * mb + c1) * (2 * vab + c2)
    den = (ma * ma + mb * mb + c1) * (va + vb + c2)
    return float(np.mean(num / den))


def _dark_mask(path: Path) -> np.ndarray:
    img = Image.open(path).convert("L").resize((MASK_SIZE, MASK_SIZE), Image.LANCZOS)
    return np.asarray(img, dtype=np.float32) < MASK_THRESHOLD


def mask_iou(path_a: Path, path_b: Path) -> float:
    a = _dark_mask(path_a)
    b = _dark_mask(path_b)
    inter = (a & b).sum()
    union = (a | b).sum()
    return float(inter / union) if union else 1.0


def _flip_masks(width: int, n_flips: int) -> list[int]:
    masks = []
    for k in range(n_flips + 1):
        for bits in itertools.combinations(range(width), k):
            mask = 0
            for bit in bits:
                mask |= 1 << bit
            masks.append(mask)
    return masks


def candidate_pairs(hashes: dict[int, int], threshold: int = DEFAULT_THRESHOLD) -> set[tuple[int, int]]:
    blocks = 4
    per_block = threshold // blocks
    masks = _flip_masks(16, per_block)
    index: dict[tuple[int, int], list[int]] = defaultdict(list)
    for pid, value in hashes.items():
        for b in range(blocks):
            block = (value >> (16 * b)) & 0xFFFF
            for mask in masks:
                index[(b, block ^ mask)].append(pid)
    pairs = set()
    for ids in index.values():
        if len(ids) < 2:
            continue
        for a, b in itertools.combinations(ids, 2):
            pairs.add((min(a, b), max(a, b)))
    return pairs


class _DSU:
    def __init__(self):
        self.parent: dict[int, int] = {}

    def find(self, x: int) -> int:
        self.parent.setdefault(x, x)
        if self.parent[x] != x:
            self.parent[x] = self.find(self.parent[x])
        return self.parent[x]

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[ra] = rb


def duplicate_groups(
    hashes: dict[int, int],
    threshold: int = DEFAULT_THRESHOLD,
    confirm: Callable[[int, int], bool] | None = None,
) -> list[list[int]]:
    pairs = candidate_pairs(hashes, threshold)
    verified = [(a, b) for a, b in pairs if hamming(hashes[a], hashes[b]) <= threshold]
    if confirm is not None:
        verified = [(a, b) for a, b in verified if confirm(a, b)]
    dsu = _DSU()
    for a, b in verified:
        dsu.union(a, b)
    by_root: dict[int, list[int]] = defaultdict(list)
    for pid in hashes:
        by_root[dsu.find(pid)].append(pid)
    return [sorted(ids) for ids in by_root.values() if len(ids) > 1]
