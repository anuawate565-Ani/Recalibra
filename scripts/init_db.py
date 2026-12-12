"""Check configuration, verify the database connection and create all tables.

Run from the project root::

    python -m scripts.init_db
"""

from __future__ import annotations

import sys

from app import __version__
from app.config import ConfigurationError, get_app_config, get_settings
from app.db.session import DatabaseConnectionError, check_connection, dispose_engine, init_db
from app.utils.logger import configure_logging, get_logger


def main() -> int:
    """Entry point. Returns a process exit code (0 = success)."""
    try:
        settings = get_settings()
        configure_logging(settings.log_level, settings.log_format)
        logger = get_logger("scripts.init_db")
        app_config = get_app_config()
    except ConfigurationError as exc:
        print(f"[CONFIG ERROR] {exc}", file=sys.stderr)
        return 2

    logger.info("Recalibra %s | env=%s", __version__, settings.app_env)
    logger.info(
        "Config loaded | random_state=%s cv_folds=%s", app_config.random_state, app_config.cv_folds
    )

    settings.ensure_directories()
    logger.info("Artifact folders ready at %s", settings.artifacts_dir)

    try:
        version = check_connection()
        logger.info("Connected to: %s", version)
        tables = init_db()
    except DatabaseConnectionError as exc:
        logger.error("%s", exc)
        return 1
    finally:
        dispose_engine()

    logger.info("Tables ready (%d): %s", len(tables), ", ".join(tables))
    print(f"\nOK - {len(tables)} tables ready in the database.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
