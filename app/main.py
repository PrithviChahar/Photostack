from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.staticfiles import StaticFiles

from app.db import ensure_schema
from app.routers import auth, clusters, picker, search

PROJECT_ROOT = Path(__file__).resolve().parent.parent
THUMBS_DIR = PROJECT_ROOT / "data" / "processed" / "thumbs"


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_schema()
    yield


app = FastAPI(title="PhotoStack", version="0.2.0", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok"}


app.include_router(search.router)
app.include_router(clusters.router)
app.include_router(auth.router)
app.include_router(picker.router)
THUMBS_DIR.mkdir(parents=True, exist_ok=True)
app.mount(
    "/thumbs",
    StaticFiles(directory=str(THUMBS_DIR)),
    name="thumbs",
)
