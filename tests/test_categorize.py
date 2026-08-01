"""Categorization tests: keyword_evidence unit tests + ground-truth accuracy.

Accuracy contract: photos under data/raw/documents -> "documents",
data/raw/receipts -> "receipts", data/raw/prescriptions -> "prescriptions",
using the final score matrix scripts/categorize.py wrote to
data/processed/categories.npy (CLIP + OCR boost, the same numbers that were
written back to the photo table). Skips when the artifacts or the ground
truth are absent (fresh clone, CI), and when the CLIP index has no matching
photo rows in the database (e.g. an empty Postgres in a fresh container).
"""

from pathlib import Path

import numpy as np
import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from scripts.categorize import CATEGORIES, DOC_FAMILY, keyword_evidence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW = PROJECT_ROOT / "data" / "raw"
PROCESSED = PROJECT_ROOT / "data" / "processed"

IDS = PROCESSED / "clip" / "ids.npy"
CATEGORIES_NPY = PROCESSED / "categories.npy"


# --- keyword_evidence unit tests ------------------------------------------

def test_receipt_text_raises_receipts():
    ev = keyword_evidence("grand total $12.50 tax 0.75 total $13.25")
    assert ev["receipts"] == max(ev.values())


def test_prescription_text_raises_prescriptions():
    ev = keyword_evidence("rx: metformin 500 mg take one tablet twice daily refill pharmacy")
    assert ev["prescriptions"] == max(ev.values())
    assert ev["prescriptions"] > 0.3


def test_plain_long_text_gets_documents_floor():
    ev = keyword_evidence("this is a regular page with a few sentences of text about nothing in particular")
    assert ev["documents"] >= 0.5


def test_short_text_gets_no_floor():
    ev = keyword_evidence("ok done")
    assert ev["documents"] == 0.0


def test_receipt_evidence_gated_by_strong_markers():
    ev = keyword_evidence("total amount price $5.00")
    assert ev["receipts"] == 0.0


# --- ground-truth accuracy -------------------------------------------------

def _expected_category(path: Path) -> str | None:
    resolved = path.resolve()
    receipts = (RAW / "receipts").resolve()
    prescriptions = (RAW / "prescriptions").resolve()
    documents = (RAW / "documents").resolve()
    if receipts in resolved.parents:
        return "receipts"
    if prescriptions in resolved.parents:
        return "prescriptions"
    if documents in resolved.parents:
        return "documents"
    return None


def _prod_photo_paths() -> dict[int, Path]:
    """id -> path from the real database (read-only, untouched by test fixtures)."""
    from app.config import settings

    engine = create_engine(settings.database_url)
    try:
        session = sessionmaker(bind=engine)()
        try:
            from app.models import Photo

            return {p.id: Path(p.path) for p in session.query(Photo).all()}
        finally:
            session.close()
    finally:
        engine.dispose()


@pytest.mark.skipif(
    not (IDS.exists() and CATEGORIES_NPY.exists()),
    reason="CLIP artifacts not present (run scripts.embed_clip + scripts.categorize)",
)
def test_doc_family_accuracy():
    ids = np.load(IDS)
    scores = np.load(CATEGORIES_NPY)
    assert scores.shape[1] == len(CATEGORIES)
    labels = [CATEGORIES[int(i)] for i in scores.argmax(axis=1)]

    paths_by_id = _prod_photo_paths()
    resolved = [p for p in paths_by_id if p in ids]
    if not resolved:
        pytest.skip("CLIP index has no matching photo rows in the database")

    per_cat: dict[str, list[int]] = {"documents": [0, 0], "receipts": [0, 0], "prescriptions": [0, 0]}
    for pid in resolved:
        expected = _expected_category(paths_by_id[pid])
        if expected is None:
            continue
        per_cat[expected][1] += 1
        pos = int(np.where(ids == pid)[0][0])
        if labels[pos] == expected:
            per_cat[expected][0] += 1

    for cat, (correct, total) in per_cat.items():
        if total == 0:
            continue
        acc = correct / total
        assert acc >= 0.95, f"{cat}: {acc:.3f} ({correct}/{total})"
