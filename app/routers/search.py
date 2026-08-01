from fastapi import APIRouter, Depends, HTTPException, Query

from app.db import get_db
from app.search import search, search_similar

router = APIRouter(prefix="/search", tags=["search"])


@router.get("")
def search_photos(
    q: str = Query(..., description="free-text query"),
    k: int = Query(10, ge=1, le=100),
    category: str | None = Query(None, description="filter by category"),
    db=Depends(get_db),
):
    results = search(q, k=k, category=category, db=db)
    return {"query": q, "category": category, "count": len(results), "results": results}


@router.get("/similar/{photo_id}")
def similar_photos(photo_id: int, k: int = Query(10, ge=1, le=100), db=Depends(get_db)):
    results = search_similar(photo_id, k=k, db=db)
    if results is None:
        raise HTTPException(status_code=404, detail="photo not found in index")
    return {"photo_id": photo_id, "count": len(results), "results": results}
