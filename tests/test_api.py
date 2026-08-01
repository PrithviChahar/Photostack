"""API endpoint tests. Heavy model loads are mocked away: the search module's
CLIP/FAISS work is replaced with canned results, and /clusters is exercised
against seeded rows in the isolated test database.
"""

from app.models import Photo


def _canned(photo_id: int, category: str | None = "people"):
    return [{
        "id": photo_id,
        "path": f"C:/photos/{photo_id}.jpg",
        "filename": f"{photo_id}.jpg",
        "category": category,
        "score": 0.9,
        "thumbnail": "/thumbs/ab/abc.jpg",
    }]


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_search_mocked(client, monkeypatch):
    from app.routers import search as search_router

    calls = {}

    def fake_search(q, k=10, category=None, db=None):
        calls.update(q=q, k=k, category=category)
        return _canned(42, category)

    monkeypatch.setattr(search_router, "search", fake_search)
    r = client.get("/search", params={"q": "sunset", "k": 5, "category": "travel"})
    assert r.status_code == 200
    body = r.json()
    assert body["query"] == "sunset"
    assert body["count"] == 1
    assert calls == {"q": "sunset", "k": 5, "category": "travel"}
    assert body["results"][0]["id"] == 42


def test_search_k_validation(client, monkeypatch):
    from app.routers import search as search_router

    monkeypatch.setattr(search_router, "search", lambda q, k=10, category=None, db=None: [])
    assert client.get("/search", params={"q": "x", "k": 0}).status_code == 422
    assert client.get("/search", params={"q": "x", "k": 101}).status_code == 422
    assert client.get("/search").status_code == 422


def test_search_similar_mocked(client, monkeypatch):
    from app.routers import search as search_router

    monkeypatch.setattr(
        search_router,
        "search_similar",
        lambda photo_id, k=10, db=None: _canned(photo_id),
    )
    r = client.get("/search/similar/7", params={"k": 3})
    assert r.status_code == 200
    body = r.json()
    assert body["photo_id"] == 7
    assert body["results"][0]["id"] == 7


def test_search_similar_missing_is_404(client, monkeypatch):
    from app.routers import search as search_router

    monkeypatch.setattr(search_router, "search_similar", lambda photo_id, k=10, db=None: None)
    assert client.get("/search/similar/999").status_code == 404


def test_clusters_list(client, db):
    base = "C:/photos"
    db.add_all([
        Photo(source="local", path=f"{base}/a.jpg", thumbnail_path="thumbs/a.jpg",
              category="people", face_cluster_id=7),
        Photo(source="local", path=f"{base}/b.jpg", thumbnail_path="thumbs/b.jpg",
              category="people", face_cluster_id=7),
        Photo(source="local", path=f"{base}/c.jpg", thumbnail_path="thumbs/c.jpg",
              category="other", face_cluster_id=3),
        Photo(source="local", path=f"{base}/d.jpg", thumbnail_path="thumbs/d.jpg",
              category="people"),
    ])
    db.commit()

    r = client.get("/clusters")
    assert r.status_code == 200
    body = r.json()
    assert body["count"] == 2
    by_id = {c["cluster_id"]: c for c in body["clusters"]}
    assert by_id[7]["photos"] == 2
    assert by_id[7]["representative"] in {1, 2}
    assert by_id[3]["photos"] == 1


def test_cluster_photos(client, db):
    db.add_all([
        Photo(source="local", path="C:/photos/x.jpg", thumbnail_path="thumbs/x.jpg",
              category="people", face_cluster_id=7),
        Photo(source="local", path="C:/photos/y.jpg", thumbnail_path="thumbs/y.jpg",
              category="people", face_cluster_id=7),
    ])
    db.commit()

    r = client.get("/clusters/7")
    assert r.status_code == 200
    body = r.json()
    assert body["cluster_id"] == 7
    assert body["count"] == 2
    assert [p["filename"] for p in body["photos"]] == ["x.jpg", "y.jpg"]
    assert all(p["thumbnail"] for p in body["photos"])


def test_cluster_not_found(client):
    assert client.get("/clusters/999").status_code == 404
