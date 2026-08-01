"""Local folder scanner: hashes images, reads EXIF, builds thumbnails,
and ingests one metadata row per image into the database.

Re-scanning is idempotent: files whose content (sha256) is already in the
database are skipped, so running the scanner again only picks up new or
changed files. Pass force=True to re-process existing rows in place.
"""

import hashlib
import os
from datetime import datetime
from pathlib import Path

from PIL import ExifTags, Image, ImageOps
from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.models import Photo

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
THUMB_ROOT = PROJECT_ROOT / "data" / "processed" / "thumbs"

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
CHUNK_SIZE = 1024 * 1024
BATCH_SIZE = 250


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def local_tzinfo():
    return datetime.now().astimezone().tzinfo


def exif_taken_at(path: Path) -> datetime | None:
    try:
        with Image.open(path) as img:
            exif = img.getexif()
            raw = exif.get(ExifTags.Base.DateTimeOriginal)
            if raw is None:
                raw = exif.get(ExifTags.Base.DateTime)
            if raw is None:
                return None
            dt = datetime.strptime(raw, "%Y:%m:%d %H:%M:%S")
            return dt.replace(tzinfo=local_tzinfo())
    except Exception:
        return None


def image_metadata(path: Path) -> tuple[int, int, str]:
    with Image.open(path) as img:
        fmt = img.format
        img = ImageOps.exif_transpose(img)
        return img.width, img.height, f"image/{fmt.lower()}"


def thumbnail_for(path: Path, sha256: str) -> str:
    thumb_dir = THUMB_ROOT / sha256[:2]
    thumb_dir.mkdir(parents=True, exist_ok=True)
    out = thumb_dir / f"{sha256}.jpg"
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        img.thumbnail((320, 320))
        if img.mode not in ("RGB", "L"):
            img = img.convert("RGB")
        img.save(out, "JPEG", quality=80)
    return str(out.relative_to(PROJECT_ROOT))


def walk_files(root: Path):
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if not d.startswith("_")]
        for name in filenames:
            yield Path(dirpath) / name


def iter_images(root: Path):
    for p in walk_files(root):
        if p.suffix.lower() in IMAGE_SUFFIXES:
            yield p


def process_file(
    db: Session,
    path: Path,
    force: bool,
    source: str = "local",
    taken_at: datetime | None = None,
) -> dict:
    rel = str(path)
    existing = db.query(Photo).filter_by(path=rel).one_or_none()
    if existing is not None and not force:
        return {"skipped": 1}
    sha = sha256_of(path)
    if existing is None:
        duplicate = db.query(Photo).filter_by(sha256=sha).one_or_none()
        if duplicate is not None:
            return {"dup_sha_skipped": 1}
    stat = path.stat()
    if taken_at is None:
        taken_at = exif_taken_at(path)
        if taken_at is None:
            taken_at = datetime.fromtimestamp(stat.st_mtime, tz=local_tzinfo())
    width, height, content_type = image_metadata(path)
    thumb_rel = thumbnail_for(path, sha)
    if existing is not None:
        existing.sha256 = sha
        existing.file_size = stat.st_size
        existing.content_type = content_type
        existing.taken_at = taken_at
        existing.width = width
        existing.height = height
        existing.thumbnail_path = thumb_rel
        return {"updated": 1}
    db.add(
        Photo(
            source=source,
            path=rel,
            sha256=sha,
            file_size=stat.st_size,
            content_type=content_type,
            taken_at=taken_at,
            width=width,
            height=height,
            thumbnail_path=thumb_rel,
        )
    )
    return {"added": 1}


def scan(root: Path, force: bool = False, source: str = "local") -> dict:
    counts = {"added": 0, "updated": 0, "skipped": 0, "not_images": 0, "errors": 0}
    db = SessionLocal()
    try:
        root = root.resolve()
        all_files = list(walk_files(root))
        files = [p for p in all_files if p.suffix.lower() in IMAGE_SUFFIXES]
        counts["not_images"] = len(all_files) - len(files)
        for i, path in enumerate(files):
            try:
                for key, value in process_file(db, path, force, source=source).items():
                    counts[key] = counts.get(key, 0) + value
            except Exception as exc:
                counts["errors"] += 1
                print(f"  [error] {path}: {exc!r}")
            if (i + 1) % BATCH_SIZE == 0:
                db.commit()
                print(f"  ...{i + 1}/{len(files)} processed")
        db.commit()
        if len(files) % BATCH_SIZE != 0:
            print(f"  ...{len(files)}/{len(files)} processed")
        root_prefix = str(root) + "\\"
        seen = {str(p) for p in all_files}
        stale = (
            db.query(Photo)
            .filter(Photo.path.like(root_prefix + "%", escape="!"), Photo.path.notin_(seen))
            .all()
        )
        for p in stale:
            db.delete(p)
        db.commit()
        if stale:
            print(f"pruned {len(stale)} rows whose files no longer exist")
    finally:
        db.close()
    return counts
