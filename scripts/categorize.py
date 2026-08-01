"""Zero-shot categorization with CLIP + OCR boost for text-heavy categories.

Reuses the CLIP embeddings built by scripts/embed_clip: each photo's vector
is scored against 7 category prompts (documents, prescriptions, receipts,
people, travel, pets, other). Photos whose top-1 or top-2 CLIP category is
in the document family (documents/prescriptions/receipts) are additionally
OCR'd with Tesseract; keyword evidence (e.g. "Rx"/dosage, "Total"/"$")
adjusts the category scores so CLIP's tendency to confuse text-heavy
categories is corrected.

Writes the final category back to the photo table (category,
category_score) and saves the full score matrix to
data/processed/categories.npy for the evaluation script.

Usage:
    python -m scripts.categorize [--lambda 0.15] [--no-ocr]
"""

import argparse
import json
import re
import shutil
import sys
from pathlib import Path

import numpy as np

from app.db import SessionLocal, ensure_schema
from app.models import Photo

PROJECT_ROOT = Path(__file__).resolve().parent.parent
CLIP_DIR = PROJECT_ROOT / "data" / "processed" / "clip"
OCR_CACHE_PATH = PROJECT_ROOT / "data" / "processed" / "ocr_text.json"
CATEGORIES = ["documents", "prescriptions", "receipts", "people", "travel", "pets", "other"]
DOC_FAMILY = {"documents", "prescriptions", "receipts"}
AMBIGUITY_MARGIN = 0.02

PROMPTS = {
    "documents": "a printed document with text",
    "prescriptions": "a medical prescription label",
    "receipts": "a store receipt",
    "people": "a close-up portrait of a person",
    "travel": "a travel vacation photo of a destination",
    "pets": "a photo of a pet animal like a dog or cat",
    "other": "a random everyday photo",
}

OCR_EVIDENCE_SCALE = 4.0

RECEIPT_STRONG_MARKERS = (
    "subtotal", "receipt", "grand total", "happy shopping",
    "have a nice day", "fresh mart", "green valley",
)

KEYWORDS = {
    "prescriptions": {
        "rx": 3.0, "prescription": 3.0, "pharmacy": 2.0, "dosage": 2.0,
        "tablet": 1.5, "capsule": 1.5, "refill": 1.5, "patient": 1.0,
        "drug": 1.0, "mg": 1.0, "ml": 1.0, "mcg": 1.0, "sig": 1.0,
        "take": 0.5, "doctor": 0.5,
    },
    "receipts": {
        "grand total": 3.0, "subtotal": 2.0, "total": 2.0, "$": 2.0,
        "tax": 1.5, "cash": 1.5, "change": 1.5, "amount": 1.0,
        "price": 1.0, "item": 0.5, "receipt": 2.0,
    },
    "documents": {
        "invoice": 2.0, "budget": 1.5, "memo": 1.5, "questionnaire": 1.5,
        "resume": 1.5, "report": 1.0, "email": 1.0, "subject": 1.0,
        "account": 1.0, "department": 1.0, "amount": 0.5, "date": 0.5,
    },
}


def find_tesseract() -> str | None:
    env = shutil.which("tesseract")
    if env:
        return env
    conda = PROJECT_ROOT.parent / "anaconda3" / "envs" / "photostack" / "Library" / "bin" / "tesseract.exe"
    return str(conda) if conda.exists() else None


def ocr_text(path: Path, tesseract_cmd: str) -> str:
    import os

    import pytesseract
    from PIL import Image

    pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
    tessdata = Path(tesseract_cmd).parent / "tessdata"
    if (tessdata / "eng.traineddata").exists():
        os.environ["TESSDATA_PREFIX"] = str(tessdata)
    with Image.open(path) as img:
        img = img.convert("RGB")
        if max(img.size) < 1000:
            img = img.resize((img.width * 2, img.height * 2))
    return pytesseract.image_to_string(img, config="--psm 6").lower()


def keyword_evidence(text: str) -> dict[str, float]:
    hits = {"prescriptions": 0.0, "receipts": 0.0, "documents": 0.0}
    for cat, weights in KEYWORDS.items():
        for word, weight in weights.items():
            pattern = re.escape(word) if word.isalnum() else word
            matches = re.findall(rf"\b{pattern}\b", text)
            if matches:
                hits[cat] += weight * min(3, len(matches))
    if not any(marker in text for marker in RECEIPT_STRONG_MARKERS):
        hits["receipts"] = 0.0
    hits = {c: min(1.0, v / OCR_EVIDENCE_SCALE) for c, v in hits.items()}
    if len(text) > 20 and hits["prescriptions"] < 0.3 and hits["receipts"] < 0.3:
        hits["documents"] = max(hits["documents"], 0.5)
    return hits


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--lambda", dest="ocr_lambda", type=float, default=0.15,
                        help="weight of OCR evidence when combined with CLIP scores")
    parser.add_argument("--no-ocr", action="store_true", help="skip OCR boost (CLIP only)")
    args = parser.parse_args()

    try:
        import torch
        import torch.nn.functional as F
        from transformers import CLIPModel, CLIPProcessor
    except ImportError:
        print("missing dependency - run: pip install torch transformers")
        return 1

    ensure_schema()

    if not (CLIP_DIR / "vectors.npy").exists() or not (CLIP_DIR / "ids.npy").exists():
        print("CLIP artifacts missing - run scripts.embed_clip first")
        return 1

    vectors = np.load(CLIP_DIR / "vectors.npy")
    ids = np.load(CLIP_DIR / "ids.npy")

    db = SessionLocal()
    try:
        photos = db.query(Photo).all()
    finally:
        db.close()
    by_id = {p.id: p for p in photos}
    if len(by_id) != len(ids):
        print(f"warning: DB has {len(by_id)} photos but index has {len(ids)} - re-run embed_clip")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32").to(device).eval()
    processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
    print(f"embedding {len(CATEGORIES)} category prompts on {device}")
    with torch.inference_mode():
        inputs = processor(text=list(PROMPTS.values()), padding=True, truncation=True, return_tensors="pt").to(device)
        cat_emb = F.normalize(model.get_text_features(
            input_ids=inputs["input_ids"], attention_mask=inputs["attention_mask"]).pooler_output, dim=-1)
    cat_emb = cat_emb.cpu().numpy()

    clip_scores = vectors @ cat_emb.T  # (N, 7)
    n = len(vectors)
    order = clip_scores.argsort(axis=1)[:, ::-1]
    top1 = order[:, 0]
    top2 = order[:, 1]
    margin = clip_scores[np.arange(n), top1] - clip_scores[np.arange(n), top2]

    final = clip_scores.copy()
    ocr_stats = {"candidates": 0, "done": 0}

    if args.no_ocr:
        print("OCR boost disabled (--no-ocr)")
    else:
        tesseract_cmd = find_tesseract()
        if not tesseract_cmd:
            print("tesseract not found - install it or use --no-ocr")
            return 1

        candidates = [
            i for i in range(n)
            if CATEGORIES[top1[i]] in DOC_FAMILY
            or (CATEGORIES[top2[i]] in DOC_FAMILY and margin[i] < AMBIGUITY_MARGIN)
        ]
        ocr_stats["candidates"] = len(candidates)
        print(f"OCR candidates (top-1/top-2 in document family): {len(candidates)}")

        cache: dict[str, str] = {}
        if OCR_CACHE_PATH.exists():
            cache = json.loads(OCR_CACHE_PATH.read_text(encoding="utf-8"))

        fresh = 0
        for pos, i in enumerate(candidates):
            photo = by_id[int(ids[i])]
            path = Path(photo.path)
            text = cache.get(str(path))
            if text is None:
                try:
                    text = ocr_text(path, tesseract_cmd)
                except Exception as exc:
                    print(f"  ocr failed {path.name}: {exc}")
                    text = ""
                cache[str(path)] = text
                fresh += 1
            if pos % 25 == 0:
                print(f"  ...{pos}/{len(candidates)} OCR'd")
            if text:
                ev = keyword_evidence(text)
                for cat in DOC_FAMILY:
                    final[i, CATEGORIES.index(cat)] += args.ocr_lambda * ev[cat]
            ocr_stats["done"] += 1

        OCR_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        OCR_CACHE_PATH.write_text(json.dumps(cache, indent=1), encoding="utf-8")
        print(f"ocr done: {fresh} fresh, {len(cache) - fresh} from cache")

    labels_idx = final.argmax(axis=1)
    scores_sorted = np.sort(final, axis=1)[:, ::-1]
    confidence = scores_sorted[:, 0] - scores_sorted[:, 1]
    ambiguous = [i for i in range(n) if confidence[i] < AMBIGUITY_MARGIN]

    ensure_schema()
    db = SessionLocal()
    try:
        fresh = {p.id: p for p in db.query(Photo).all()}
        for i in range(n):
            photo = fresh.get(int(ids[i]))
            if photo is None:
                continue
            photo.category = CATEGORIES[int(labels_idx[i])]
            photo.category_score = float(scores_sorted[i, 0])
        db.commit()
    finally:
        db.close()

    np.save(PROJECT_ROOT / "data" / "processed" / "categories.npy", final)
    np.save(PROJECT_ROOT / "data" / "processed" / "clip_scores.npy", clip_scores)

    counts = {c: 0 for c in CATEGORIES}
    for lab in labels_idx:
        counts[CATEGORIES[int(lab)]] += 1
    print("\nassigned categories:")
    for c in CATEGORIES:
        print(f"  {c:14s} {counts[c]}")
    print(f"ambiguous (margin < {AMBIGUITY_MARGIN}): {len(ambiguous)}")
    print("wrote categories.npy and updated photo table (category, category_score)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
