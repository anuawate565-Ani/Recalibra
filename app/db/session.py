"""Database engine and session management (PostgreSQL / Supabase only).

The engine is created **lazily** on first use, so importing this module never opens a
connection (important for tests, tooling and fast startup).

Typical usage::

    # FastAPI dependency
    def route(db: Session = Depends(get_db)): ...

    # Scripts / background jobs
    with session_scope() as db:
        db.add(obj)          # commit on success, rollback on error
"""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.config import get_settings
from app.db.models import Base
from app.utils.logger import get_logger

logger = get_logger(__name__)


class DatabaseConnectionError(RuntimeError):
    """Raised when the database cannot be reached; the message explains likely fixes."""


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create (once) and return the shared SQLAlchemy engine.

    Settings worth knowing:
        * ``pool_pre_ping`` - silently replaces connections that the cloud DB dropped.
        * ``prepare_threshold=None`` - disables server-side prepared statements so the
          same code also works behind Supabase's PgBouncer *transaction* pooler.
        * TCP keepalives - stop idle connections being cut by cloud firewalls.
    """
    settings = get_settings()
    engine = create_engine(
        settings.database_url.get_secret_value(),
        echo=settings.db_echo,
        pool_pre_ping=True,
        pool_size=settings.db_pool_size,
        max_overflow=settings.db_max_overflow,
        pool_recycle=settings.db_pool_recycle_seconds,
        connect_args={
            "prepare_threshold": None,
            "connect_timeout": 10,
            "keepalives": 1,
            "keepalives_idle": 30,
            "keepalives_interval": 10,
            "keepalives_count": 5,
        },
    )
    logger.info("Database engine created", extra={"database": settings.safe_database_url})
    return engine


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    """Return the shared session factory (bound to :func:`get_engine`)."""
    return sessionmaker(bind=get_engine(), autoflush=False, expire_on_commit=False)


def get_db() -> Iterator[Session]:
    """FastAPI dependency: yields a session and always closes it.

    Route handlers decide when to ``commit()``; any unhandled exception rolls back.
    """
    db = get_session_factory()()
    try:
        yield db
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional scope for scripts and jobs: commit on success, rollback on error."""
    db = get_session_factory()()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def check_connection() -> str:
    """Verify the database is reachable.

    Returns:
        The PostgreSQL server version string.

    Raises:
        DatabaseConnectionError: with troubleshooting hints if the connection fails.
    """
    try:
        with get_engine().connect() as connection:
            version = connection.execute(text("SELECT version()")).scalar_one()
    except SQLAlchemyError as exc:
        logger.error("Database connection failed: %s", exc.__class__.__name__)
        raise DatabaseConnectionError(
            "Could not connect to the database. Check: (1) DATABASE_URL in .env, "
            "(2) the password is URL-encoded, (3) '?sslmode=require' is present for Supabase, "
            "(4) if you see 'network is unreachable', use the Supabase *Session pooler* "
            "string (your network may lack IPv6), (5) the Supabase project is not paused. "
            f"Original error: {exc.__class__.__name__}: {getattr(exc, 'orig', exc)}"
        ) from exc
    return str(version)


def init_db() -> list[str]:
    """Create all tables that do not exist yet (idempotent).

    Returns:
        Sorted list of table names defined by the models.
    """
    Base.metadata.create_all(bind=get_engine())
    tables = sorted(Base.metadata.tables)
    logger.info("Database schema ready", extra={"tables": tables})
    return tables


def dispose_engine() -> None:
    """Close all pooled connections (call on application shutdown)."""
    if get_engine.cache_info().currsize:
        get_engine().dispose()
        get_engine.cache_clear()
        get_session_factory.cache_clear()
        logger.info("Database engine disposed")
