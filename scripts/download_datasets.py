"""Download and assemble the test photo library under data/raw/.

Four independent sources:
  faces/      - LFW via scikit-learn (folder name = person identity)
  documents/  - RVL-CDIP sample via Hugging Face (labels.csv = class)
  receipts/   - synthetically drawn receipts (ground truth fully known)
  general/    - COCO sample via Hugging Face (everyday scenes)

Each source is optional; a failing source does not block the others.
Safe to re-run: sources that are already populated are skipped.

Run with: python -m scripts.download_datasets
"""

import random
import shutil
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW = PROJECT_ROOT / "data" / "raw"

N_FACE_PEOPLE = 40
DOCS_PER_CLASS = 5
N_COCO = 60
N_RECEIPTS = 30

RVL_CDIP_CLASSES = [
    "letter",
    "form",
    "email",
    "handwritten",
    "advertisement",
    "scientific_report",
    "scientific_publication",
    "specification",
    "file_folder",
    "news_article",
    "budget",
    "invoice",
    "presentation",
    "questionnaire",
    "resume",
    "memo",
]


def is_populated(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


def download_faces() -> int:
    target = RAW / "faces"
    if is_populated(target):
        count = len(list(target.glob("*/*.jpg")))
        print(f"[faces] already populated - skipping ({count} images)")
        return count
    try:
        from sklearn.datasets import fetch_lfw_people
    except ImportError:
        print("[faces] scikit-learn not installed - skipping")
        return 0

    data_home = RAW / "_lfw_home"
    print("[faces] downloading LFW (funneled) via scikit-learn (~230MB, can be slow) ...")
    fetch_lfw_people(
        data_home=data_home,
        funneled=True,
        resize=0.5,
        min_faces_per_person=20,
        color=False,
    )
    lfw_dir = data_home / "lfw_home" / "lfw_funneled"
    people = sorted((p for p in lfw_dir.iterdir() if p.is_dir()), key=lambda p: p.name)
    people.sort(key=lambda p: len(list(p.glob("*.jpg"))), reverse=True)

    copied = 0
    for person in people[:N_FACE_PEOPLE]:
        dest = target / person.name
        dest.mkdir(parents=True, exist_ok=True)
        for img in person.glob("*.jpg"):
            shutil.copy2(img, dest / img.name)
            copied += 1
    print(f"[faces] copied {copied} images of {min(N_FACE_PEOPLE, len(people))} people to {target}")
    return copied


def class_name(label, classes) -> str:
    if isinstance(label, str):
        return label.lower().replace(" ", "_")
    try:
        return classes[int(label)].replace(" ", "_")
    except (TypeError, ValueError, IndexError):
        return f"class_{label}"


def collect_documents(source, classes) -> list[tuple[str, object]]:
    per = {c: 0 for c in classes}
    collected = []
    for row in source:
        label_key = "label" if "label" in row else "labels"
        raw = row[label_key]
        raw = raw[0] if isinstance(raw, list) else raw
        cls = class_name(raw, classes)
        if per[cls] < DOCS_PER_CLASS:
            per[cls] += 1
            collected.append((cls, row["image"]))
        if all(v >= DOCS_PER_CLASS for v in per.values()):
            break
    return collected


def download_documents() -> int:
    target = RAW / "documents"
    if is_populated(target):
        count = len(list(target.rglob("*.jpg")))
        print(f"[documents] already populated - skipping ({count} images)")
        return count
    try:
        from datasets import load_dataset
    except ImportError:
        print("[documents] huggingface datasets not installed - skipping")
        return 0

    collected = []
    try:
        print("[documents] loading rvl_cdip_mini from Hugging Face ...")
        ds = load_dataset("dvgodoy/rvl_cdip_mini", split="train")
        collected = collect_documents(ds, RVL_CDIP_CLASSES)
    except Exception as exc:
        print(f"[documents] rvl_cdip_mini failed ({exc!r}) - falling back to aharley/rvl_cdip stream ...")
        try:
            ds = load_dataset("aharley/rvl_cdip", split="train", streaming=True)
            collected = collect_documents(ds, RVL_CDIP_CLASSES)
        except Exception as exc2:
            print(f"[documents] fallback also failed ({exc2!r}) - skipping")
            return 0

    saved = 0
    for i, (cls, image) in enumerate(collected):
        cls_dir = target / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        image.convert("RGB").save(cls_dir / f"{cls}_{i:04d}.jpg", quality=90)
        saved += 1
    print(f"[documents] saved {saved} images to {target}")
    return saved


def make_receipt(seed: int) -> tuple[Image.Image, str, int, float]:
    rng = random.Random(seed)
    stores = [
        "Whole Foods Market",
        "Fresh Mart",
        "Corner Grocery",
        "Green Valley Organics",
        "City Supermarket",
    ]
    items = [
        ("Organic Milk 2%", 3.99),
        ("Sourdough Bread", 4.49),
        ("Eggs (12)", 5.29),
        ("Coffee Beans 500g", 12.99),
        ("Cheddar Cheese", 6.49),
        ("Cherry Tomatoes", 3.29),
        ("Chicken Breast 1kg", 8.99),
        ("Bananas", 1.89),
        ("Olive Oil 750ml", 9.99),
        ("Greek Yogurt", 2.79),
        ("Spinach 200g", 2.49),
        ("Pasta 500g", 1.99),
    ]
    w, h = 420, 560
    img = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(img)
    font_small = ImageFont.load_default(size=16)
    font_med = ImageFont.load_default(size=22)
    font_big = ImageFont.load_default(size=30)

    store = rng.choice(stores)
    n_items = rng.randint(4, 8)
    chosen = rng.sample(items, n_items)

    d.text((w / 2 - 8 * len(store), 24), store, fill="black", font=font_big)
    d.text((140, 60), "RECEIPT", fill="black", font=font_med)
    d.text((150, 92), "123 Main Street", fill="gray", font=font_small)
    d.text((160, 112), "Anytown, USA", fill="gray", font=font_small)
    d.text((150, 136), f"Date: {rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2025", fill="gray", font=font_small)
    d.line([(20, 164), (w - 20, 164)], fill="black")

    y = 184
    subtotal = 0.0
    for name, price in chosen:
        d.text((24, y), name, fill="black", font=font_small)
        d.text((w - 90, y), f"{price:.2f}", fill="black", font=font_small)
        subtotal += price
        y += 28
    y += 8
    d.line([(20, y), (w - 20, y)], fill="black")
    y += 10
    tax = round(subtotal * 0.08, 2)
    total = round(subtotal + tax, 2)
    d.text((24, y), "Subtotal", fill="black", font=font_small)
    d.text((w - 90, y), f"{subtotal:.2f}", fill="black", font=font_small)
    d.text((24, y + 28), "Tax (8%)", fill="black", font=font_small)
    d.text((w - 90, y + 28), f"{tax:.2f}", fill="black", font=font_small)
    d.text((24, y + 56), "TOTAL", fill="black", font=font_med)
    d.text((w - 110, y + 56), f"{total:.2f}", fill="black", font=font_med)
    d.text((150, y + 110), "Thank you!", fill="gray", font=font_small)
    return img, store, n_items, total


def download_receipts() -> int:
    target = RAW / "receipts"
    if is_populated(target):
        count = len(list(target.glob("*.png")))
        print(f"[receipts] already populated - skipping ({count} images)")
        return count
    target.mkdir(parents=True, exist_ok=True)
    saved = 0
    with open(target / "labels.csv", "w") as f:
        f.write("file,store,items,total\n")
        for i in range(N_RECEIPTS):
            img, store, n_items, total = make_receipt(i)
            img.save(target / f"receipt_{i:04d}.png")
            f.write(f"receipt_{i:04d}.png,{store},{n_items},{total:.2f}\n")
            saved += 1
    print(f"[receipts] generated {saved} synthetic receipts in {target}")
    return saved


def download_general() -> int:
    target = RAW / "general"
    if is_populated(target):
        count = len(list(target.glob("*.jpg")))
        print(f"[general] already populated - skipping ({count} images)")
        return count
    target.mkdir(parents=True, exist_ok=True)
    try:
        from datasets import load_dataset
    except ImportError:
        print("[general] huggingface datasets not installed - skipping")
        return 0

    saved = _general_via_hf(target, load_dataset)
    if saved:
        print(f"[general] saved {saved} images to {target}")
        return saved

    print("[general] HF parquet failed - falling back to official COCO image server ...")
    try:
        saved = _general_via_urls(target)
    except Exception as exc:
        print(f"[general] COCO server fallback failed ({exc!r}) - skipping")
        return 0
    if saved:
        print(f"[general] saved {saved} images to {target}")
        return saved
    print("[general] all COCO sources failed - skipping")
    return 0


def _general_via_hf(target: Path, load_dataset) -> int:
    print("[general] loading COCO 2017 (val) parquet from Hugging Face ...")
    try:
        ds = load_dataset("phiyodr/coco2017", split="validation", streaming=True)
        saved = 0
        for row in ds:
            if saved >= N_COCO:
                break
            row["image"].convert("RGB").save(target / f"coco_{saved:04d}.jpg", quality=90)
            saved += 1
        return saved
    except Exception as exc:
        print(f"[general] HF parquet failed ({exc!r})")
        return 0


def _general_via_urls(target: Path) -> int:
    import json
    import io
    import random
    import zipfile

    import requests

    ann_url = "https://images.cocodataset.org/annotations/annotations_trainval2014.zip"
    print("[general] downloading COCO 2014 annotation index (~26MB) ...")
    resp = _fetch_with_ssl_fallback(ann_url)
    with zipfile.ZipFile(io.BytesIO(resp.content)) as z:
        names = z.namelist()
        idx = next(n for n in names if "instances_val2014.json" in n)
        val_ann = json.loads(z.read(idx))

    ids = random.Random(42).sample(val_ann["images"], N_COCO)
    saved = 0
    for info in ids:
        url = f"https://images.cocodataset.org/val2014/{info['file_name']}"
        img = _fetch_with_ssl_fallback(url)
        out = target / f"coco_{saved:04d}.jpg"
        out.write_bytes(img.content)
        saved += 1
    return saved


def _fetch_with_ssl_fallback(url: str) -> "requests.Response":
    import requests
    import urllib3

    urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)
    try:
        resp = requests.get(url, timeout=120)
        resp.raise_for_status()
        return resp
    except requests.exceptions.SSLError:
        print("[general] SSL cert mismatch on images.cocodataset.org - retrying with verification off")
        resp = requests.get(url, timeout=120, verify=False)
        resp.raise_for_status()
        return resp


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    results = {}
    results["faces"] = download_faces()
    results["documents"] = download_documents()
    results["receipts"] = download_receipts()
    results["general"] = download_general()
    print("\n=== Summary ===")
    total = 0
    for name, count in results.items():
        print(f"{name:12s}: {count} images")
        total += count
    print(f"total: {total} images under {RAW}")
    return 0 if all(v is not None for v in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
