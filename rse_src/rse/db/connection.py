from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from sqlalchemy import URL, create_engine, event
from sqlalchemy.pool import NullPool


@lru_cache(maxsize=32)
def engine_for(path: str, readonly: bool = False):
    if readonly:
        # Encode filename metacharacters before using SQLite's native URI mode.
        from urllib.parse import quote

        url = URL.create(
            "sqlite+pysqlite",
            database="file:" + quote(path, safe="/:"),
            query={"mode": "ro", "uri": "true"},
        )
    else:
        url = URL.create("sqlite+pysqlite", database=path)
    engine = create_engine(
        url, poolclass=NullPool, connect_args={"timeout": 5}, hide_parameters=True
    )

    @event.listens_for(engine, "connect")
    def configure(dbapi_connection, connection_record):
        # Explicit SQLAlchemy transactions also cover SELECT and SQLite DDL.
        dbapi_connection.isolation_level = None
        cursor = dbapi_connection.cursor()
        cursor.execute("PRAGMA busy_timeout=5000")
        if not readonly:
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA synchronous=FULL")
        cursor.close()

    @event.listens_for(engine, "begin")
    def begin(connection):
        connection.exec_driver_sql("BEGIN")

    return engine


class DatabaseConnection:
    """SQLAlchemy unit of work, preserving the existing repository connection API.

    SQL expressions use Core execute(); existing parameterized SQLite queries use
    exec_driver_sql(). `with connection` commits/rolls back but does not close;
    callers use contextlib.closing for deterministic connection ownership.
    """

    def __init__(self, connection):
        self.connection = connection

    def execute(self, statement, parameters=()):
        if isinstance(statement, str):
            return self.connection.exec_driver_sql(statement, tuple(parameters))
        return self.connection.execute(statement, parameters or {})

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        if exc_type is None:
            self.connection.commit()
        else:
            self.connection.rollback()

    def close(self):
        self.connection.close()


def connect_database(path: str | Path, kind: str | None = None, *, readonly=False):
    path = Path(path).expanduser().resolve()
    if readonly:
        if not path.is_file():
            raise FileNotFoundError(path)
    else:
        if kind is None:
            raise ValueError("Writable connections require a database kind")
        from .migrate import upgrade_database

        upgrade_database(path, kind)
    return DatabaseConnection(engine_for(str(path), readonly).connect())
