"""
database.py
────────────
SQLAlchemy engine + session setup for the Supabase Postgres database.

This file ONLY sets up the connection machinery. Table definitions live in
models.py (Phase 3). Nothing here touches the ML model, GradCAM, or /predict.
"""

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, declarative_base

from backend.config import settings

# ── Engine ──────────────────────────────────────────────────────────────
# pool_pre_ping=True: checks the connection is alive before using it from
# the pool — Supabase (and most cloud Postgres) can silently close idle
# connections, so this avoids random "connection closed" errors later.
engine = create_engine(
    settings.DATABASE_URL,
    pool_pre_ping=True,
)

# ── Session factory ─────────────────────────────────────────────────────
# Each request will get its own short-lived session via get_db() below.
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# ── Base class for ORM models (models.py will subclass this) ───────────
Base = declarative_base()


def get_db():
    """
    FastAPI dependency — yields a DB session for a single request,
    and always closes it afterward, even if the request raises an error.

    Usage in a route:
        @app.get("/something")
        def route(db: Session = Depends(get_db)):
            ...
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
