from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Query
from sqlalchemy import func, select

from app.db import get_db
from app.models import Photo
from app.search import thumbnail_url

router = APIRouter(prefix="/clusters", tags=["clusters"])


@router.get("")
def list_clusters(db=Depends(get_db)):
    rows = (
        db.execute(
            select(Photo.face_cluster_id, func.count(Photo.id), func.min(Photo.id))
            .where(Photo.face_cluster_id.is_not(None))
            .group_by(Photo.face_cluster_id)
            .order_by(func.count(Photo.id).desc())
        )
        .all()
    )
    clusters = []
    for cid, n, rep_id in rows:
        rep = db.get(Photo, int(rep_id))
        clusters.append(
            {
                "cluster_id": cid,
                "photos": n,
                "representative": rep_id,
                "thumbnail": thumbnail_url(rep.thumbnail_path if rep else None),
            }
        )
    return {"count": len(clusters), "clusters": clusters}


@router.get("/{cluster_id}")
def cluster_photos(
    cluster_id: int, limit: int = Query(100, ge=1, le=1000), db=Depends(get_db)
):
    photos = (
        db.execute(
            select(Photo)
            .where(Photo.face_cluster_id == cluster_id)
            .order_by(Photo.id)
            .limit(limit)
        )
        .scalars()
        .all()
    )
    if not photos:
        raise HTTPException(status_code=404, detail="cluster not found")
    return {
        "cluster_id": cluster_id,
        "count": len(photos),
        "photos": [
            {
                "id": p.id,
                "path": p.path,
                "filename": Path(p.path).name,
                "category": p.category,
                "thumbnail": thumbnail_url(p.thumbnail_path),
            }
            for p in photos
        ],
    }
