"""SQLAlchemy database engine and session management supporting SQLite and MySQL."""

from __future__ import annotations

from typing import Optional

from sqlalchemy import create_engine
from sqlalchemy.engine import Engine
from sqlalchemy.orm import declarative_base, sessionmaker

from app.config import get_settings
from app.logging_config import get_logger

logger = get_logger("logging_db.db")

Base = declarative_base()

_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker] = None


def get_engine(database_url: Optional[str] = None) -> Engine:
    """Create or return the cached SQLAlchemy engine."""
    global _engine
    if _engine is not None and database_url is None:
        return _engine

    url = database_url or get_settings().resolve_database_url()
    connect_args = {"check_same_thread": False} if url.startswith("sqlite") else {}

    if url.startswith("sqlite:///"):
        from pathlib import Path

        db_path = Path(url.replace("sqlite:///", "", 1))
        db_path.parent.mkdir(parents=True, exist_ok=True)

    engine = create_engine(
        url,
        pool_pre_ping=True,
        connect_args=connect_args,
    )
    if database_url is None:
        _engine = engine
    return engine


def get_session_factory(database_url: Optional[str] = None) -> sessionmaker:
    global _SessionLocal
    if _SessionLocal is not None and database_url is None:
        return _SessionLocal
    engine = get_engine(database_url)
    factory = sessionmaker(autocommit=False, autoflush=False, bind=engine)
    if database_url is None:
        _SessionLocal = factory
    return factory


def init_db(database_url: Optional[str] = None) -> bool:
    """Create tables if they do not exist; returns False safely if DB is unreachable."""
    try:
        from app.logging_db import models  # noqa: F401

        engine = get_engine(database_url)
        Base.metadata.create_all(bind=engine)
        return True
    except Exception as exc:
        logger.warning("Database initialization skipped (unreachable or misconfigured): %s", exc)
        return False
