"""Shared fixtures: isolated test database + FastAPI test client.

The test database (photostack_test) is created/dropped on the same Postgres
server as the app's database, and app.db.engine/SessionLocal are patched to
point at it before any app code runs. Heavy model loads (CLIP, FAISS,
facenet) are never triggered: the API tests mock the search module.
"""

import psycopg
import pytest
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

TEST_DB = "photostack_test"


@pytest.fixture(scope="session", autouse=True)
def test_db():
    """Create photostack_test, point app.db at it, drop it afterwards."""
    import app.db  # noqa: F401 - registers app.db module before patching
    from app.config import settings

    parsed = make_url(settings.database_url)
    server = f"postgresql://{parsed.username}:{parsed.password}@{parsed.host}:{parsed.port}/postgres"
    with psycopg.connect(server) as conn:
        conn.autocommit = True
        conn.execute(f'DROP DATABASE IF EXISTS "{TEST_DB}" WITH (FORCE)')
        conn.execute(f'CREATE DATABASE "{TEST_DB}"')

    test_url = parsed.set(database=TEST_DB).render_as_string(hide_password=False)
    engine = create_engine(test_url)
    import app.db as appdb
    appdb.engine = engine
    appdb.SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)
    from app.db import ensure_schema
    ensure_schema()
    yield engine
    engine.dispose()
    with psycopg.connect(server) as conn:
        conn.autocommit = True
        conn.execute(f'DROP DATABASE IF EXISTS "{TEST_DB}" WITH (FORCE)')


@pytest.fixture()
def db(test_db):
    """A fresh session against the test database, rolled back on exit."""
    from app.db import SessionLocal

    session = SessionLocal()
    try:
        yield session
    finally:
        session.rollback()
        session.close()


@pytest.fixture()
def client(test_db):
    """TestClient with app.db pointing at the test database."""
    from fastapi.testclient import TestClient

    from app.db import SessionLocal, get_db
    from app.main import app

    def override_get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture(autouse=True)
def clean_photos(test_db):
    """Empty the photo table after each test (test database is session-scoped)."""
    yield
    from app.db import SessionLocal

    from app.models import Photo

    session = SessionLocal()
    try:
        session.query(Photo).delete()
        session.commit()
    finally:
        session.close()
