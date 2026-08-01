"""Import a completed Picker session: download picked media and feed it into
the existing ingestion pipeline (same process_file used by the local scanner).

Photos are downloaded from their baseUrl (=d, original bytes) into
data/raw/google_photos/ as {sha12}_{original_filename}.jpg and ingested with
source="google_photos" so they can be told apart from local files later.
The item's createTime (capture time, more reliable than EXIF on Google files)
is passed as taken_at. Videos are skipped — the pipeline is image-only.
"""

import hashlib
import re
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy.orm import Session

from app.db import SessionLocal
from app.google import (
    delete_session,
    download_bytes,
    get_access_token,
    get_session,
    list_media_items,
)
from app.scanners.local import process_file

PROJECT_ROOT = Path(__file__).resolve().parent.parent
GOOGLE_RAW_DIR = PROJECT_ROOT / "data" / "raw" / "google_photos"

_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")


class PickerNotReady(Exception):
    """Raised when the import is attempted before the user finished picking."""


def _sanitize_filename(name: str) -> str:
    cleaned = _UNSAFE.sub("_", name).strip("._ ")
    return cleaned or "photo"


def _parse_rfc3339(value: str | None) -> datetime | None:
    if not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _store_item(item: dict, token: str) -> Path:
    """Download one picked photo to disk; returns the file path."""
    filename = _sanitize_filename(item["mediaFile"].get("filename") or "photo")
    data = download_bytes(item["mediaFile"]["baseUrl"], token)
    sha = hashlib.sha256(data).hexdigest()
    dest = GOOGLE_RAW_DIR / f"{sha[:12]}_{filename}"
    if not dest.exists():
        dest.write_bytes(data)
    return dest


def import_session(session_id: str, db: Session | None = None) -> dict:
    """Download and ingest all photos picked in the session.

    Returns a counts dict mirroring the scanner's keys. Deletes the remote
    session afterwards (recommended by Google to stay within session quota).
    """
    own = db is None
    if own:
        db = SessionLocal()
    try:
        token = get_access_token(db)
        info = get_session(token, session_id)
        if not info.get("mediaItemsSet"):
            raise PickerNotReady(
                "user has not finished picking yet — poll the session until "
                "mediaItemsSet is true, then retry"
            )
        GOOGLE_RAW_DIR.mkdir(parents=True, exist_ok=True)
        items = list_media_items(token, session_id)
        counts = {
            "added": 0,
            "updated": 0,
            "skipped": 0,
            "dup_sha_skipped": 0,
            "videos": 0,
            "errors": 0,
            "downloaded": 0,
        }
        for item in items:
            if item.get("type") != "PHOTO":
                counts["videos"] += 1
                continue
            try:
                path = _store_item(item, token)
                counts["downloaded"] += 1
                for key, value in process_file(
                    db,
                    path,
                    force=False,
                    source="google_photos",
                    taken_at=_parse_rfc3339(item.get("createTime")),
                ).items():
                    counts[key] = counts.get(key, 0) + value
            except Exception as exc:
                counts["errors"] += 1
                print(f"  [error] media {item.get('id')}: {exc!r}")
        db.commit()
        try:
            delete_session(token, session_id)
            counts["session_deleted"] = True
        except Exception:
            pass
        return counts
    finally:
        if own:
            db.close()
