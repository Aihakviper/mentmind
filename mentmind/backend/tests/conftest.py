"""
Pytest configuration for MentMinds backend smoke tests.
Runs hermetically against an isolated in-memory SQLite database so tests never
mutate local or production PostgreSQL data.
"""
import os
import sys
from pathlib import Path

import pytest
import sqlalchemy
from sqlalchemy import JSON, create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

BACKEND_DIR = Path(__file__).resolve().parent.parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

# Configure safe isolated test environment BEFORE importing app modules
os.environ["DATABASE_URL"] = "sqlite:///:memory:"
os.environ["SECRET_KEY"] = "pytest-isolated-secret-key-do-not-use-in-prod"
os.environ["ALGORITHM"] = "HS256"
os.environ["SEED_SAMPLE_DATA"] = "false"
os.environ["DEBUG"] = "false"
os.environ["ML_MODELS_PATH"] = "ai_services/model"
os.environ["GROQ_API_KEY"] = ""
os.environ["XAI_API_KEY"] = ""
os.environ["OPENAI_API_KEY"] = ""
os.environ["AI_API_KEY"] = ""
os.environ["EMAIL_HOST_USER"] = ""
os.environ["EMAIL_HOST_PASSWORD"] = ""
os.environ["BREVO_API_KEY"] = ""
os.environ["RESEND_API_KEY"] = ""

# Map PostgreSQL ARRAY(...) to JSON when running on SQLite in tests
sqlalchemy.ARRAY = lambda *args, **kwargs: JSON()

import database  # noqa: E402

test_engine = create_engine(
    "sqlite:///:memory:",
    connect_args={"check_same_thread": False},
    poolclass=StaticPool,
)
TestingSessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=test_engine)

database.engine = test_engine
database.SessionLocal = TestingSessionLocal

from fastapi.testclient import TestClient  # noqa: E402
import main as app_main  # noqa: E402

app_main.engine = test_engine
app_main.SessionLocal = TestingSessionLocal


@pytest.fixture(scope="function")
def db_session():
    database.Base.metadata.drop_all(bind=test_engine)
    database.Base.metadata.create_all(bind=test_engine)
    session = TestingSessionLocal()
    try:
        yield session
    finally:
        session.close()


@pytest.fixture(scope="function")
def client(db_session):
    def _override_get_db():
        try:
            yield db_session
        finally:
            pass

    app_main.app.dependency_overrides[database.get_db] = _override_get_db
    with TestClient(app_main.app) as c:
        yield c
    app_main.app.dependency_overrides.clear()
