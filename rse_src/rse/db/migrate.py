"""Additive migrations with an online SQLite backup before first legacy adoption."""

from __future__ import annotations

import os
import sqlite3
import threading
from pathlib import Path

from alembic import command
from alembic.config import Config
from filelock import FileLock
from sqlalchemy import inspect

from .connection import engine_for
from .schema import TABLES

_LOCK = threading.RLock()  # Alembic EnvironmentContext has process-global proxies.
_READY = set()


def upgrade_database(path: Path, kind: str):
    if kind not in TABLES:
        raise ValueError(f"Unknown database kind: {kind}")
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _LOCK:
        identity = (str(path), kind, path.stat().st_ino) if path.exists() else None
        if identity in _READY:
            return
        with FileLock(str(path) + ".migration.lock", timeout=30):
            engine = engine_for(str(path))
            with engine.connect() as connection:
                tables = inspect(connection).get_table_names()
                version_table = "alembic_version_" + kind
                if tables and version_table not in tables:
                    # SQLite backup includes committed WAL pages; never copy just the .sqlite3 file.
                    backup = Path(str(path) + ".pre-rse-v1.bak")
                    if not backup.exists():
                        temporary = Path(str(backup) + ".tmp")
                        fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
                        os.close(fd)
                        try:
                            from contextlib import closing

                            with closing(sqlite3.connect(path)) as source:
                                with closing(sqlite3.connect(temporary)) as target:
                                    source.backup(target)
                            os.replace(temporary, backup)
                        finally:
                            temporary.unlink(missing_ok=True)
                connection.rollback()
                config = Config()
                config.set_main_option("script_location", str(Path(__file__).parent / "migrations"))
                config.attributes.update(connection=connection, database_kind=kind)
                with connection.begin():
                    command.upgrade(config, "head")
            _READY.add((str(path), kind, path.stat().st_ino))


def main():
    import argparse

    from rse.config import AppConfig

    parser = argparse.ArgumentParser(description="Upgrade RSE databases, backing up legacy files")
    parser.add_argument("--config")
    args = parser.parse_args()
    paths = AppConfig.load(args.config).paths
    for kind in TABLES:
        path = getattr(paths, kind)
        upgrade_database(path, kind)
        print(f"{kind}: schema upgraded ({path})")


if __name__ == "__main__":
    main()
