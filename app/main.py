from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.routers import clusters, search

PROJECT_ROOT = Path(__file__).resolve().parent.parent

app = FastAPI(title="PhotoStack", version="0.2.0")


@app.get("/health")
def health():
    return {"status": "ok"}


app.include_router(search.router)
app.include_router(clusters.router)
app.mount(
    "/thumbs",
    StaticFiles(directory=str(PROJECT_ROOT / "data" / "processed" / "thumbs")),
    name="thumbs",
)
