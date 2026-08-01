from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, sessionmaker

from app.config import settings

engine = create_engine(settings.database_url)
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)


class Base(DeclarativeBase):
    pass


def ensure_schema() -> None:
    from app import models  # noqa: F401  - registers models on Base.metadata
    Base.metadata.create_all(engine)
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE photo ADD COLUMN IF NOT EXISTS perceptual_hash VARCHAR(16)"))
        conn.execute(text("ALTER TABLE photo ADD COLUMN IF NOT EXISTS dup_group_id INTEGER"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_photo_dup_group_id ON photo (dup_group_id)"))
        conn.execute(text("ALTER TABLE photo ADD COLUMN IF NOT EXISTS category VARCHAR(32)"))
        conn.execute(text("ALTER TABLE photo ADD COLUMN IF NOT EXISTS category_score FLOAT"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_photo_category ON photo (category)"))
        conn.execute(text("ALTER TABLE photo ADD COLUMN IF NOT EXISTS face_cluster_id INTEGER"))
        conn.execute(text("CREATE INDEX IF NOT EXISTS ix_photo_face_cluster ON photo (face_cluster_id)"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
