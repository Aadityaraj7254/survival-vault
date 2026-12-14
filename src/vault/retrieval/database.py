
from __future__ import annotations

import sqlite3
from pathlib import Path

import sqlite_vec


PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "index" / "vault.sqlite"

EMBEDDING_DIMENSIONS = 384


def connect_db(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> sqlite3.Connection:
    """Connect to the existing Survival Vault database."""

    db_path = Path(db_path)

    if not db_path.exists():
        raise FileNotFoundError(
            f"Database not found: {db_path}"
        )

    connection = sqlite3.connect(str(db_path))
    connection.row_factory = sqlite3.Row

    connection.enable_load_extension(True)
    try:
        sqlite_vec.load(connection)
    finally:
        connection.enable_load_extension(False)

    connection.execute("PRAGMA foreign_keys = ON")

    return connection


def initialize_database(
    db_path: str | Path = DEFAULT_DB_PATH,
) -> None:
    """
    Validate the existing database.

    Important:
    This function deliberately does not create or modify tables.
    The production index is built by scripts/build_index.py.
    """

    connection = connect_db(db_path)

    try:
        tables = {
            row["name"]: row["type"]
            for row in connection.execute("""
                SELECT name, type
                FROM sqlite_master
                WHERE name IN (
                    'chunks',
                    'chunks_fts',
                    'chunk_vectors',
                    'index_meta'
                )
            """)
        }

        required = {
            "chunks",
            "chunks_fts",
            "chunk_vectors",
            "index_meta",
        }

        missing = required - set(tables)

        if missing:
            raise RuntimeError(
                f"Database is missing tables: {sorted(missing)}"
            )

        # Verify chunks schema.
        chunk_columns = {
            row["name"]
            for row in connection.execute(
                "PRAGMA table_info(chunks)"
            )
        }

        required_chunk_columns = {
            "chunk_pk",
            "id",
            "text",
            "title",
            "breadcrumb",
            "source",
            "path",
            "domain",
            "license",
            "image_paths",
        }

        missing_columns = required_chunk_columns - chunk_columns

        if missing_columns:
            raise RuntimeError(
                "Unexpected chunks schema. Missing columns: "
                f"{sorted(missing_columns)}"
            )

        # Verify FTS5 definition.
        fts_definition = connection.execute("""
            SELECT sql
            FROM sqlite_master
            WHERE name = 'chunks_fts'
        """).fetchone()["sql"]

        if "using fts5" not in fts_definition.lower():
            raise RuntimeError(
                "chunks_fts is not an FTS5 virtual table."
            )

        if "content='chunks'" not in fts_definition.replace(" ", ""):
            raise RuntimeError(
                "chunks_fts is not linked to the chunks table."
            )

        # Verify sqlite-vec definition.
        vector_definition = connection.execute("""
            SELECT sql
            FROM sqlite_master
            WHERE name = 'chunk_vectors'
        """).fetchone()["sql"]

        if "using vec0" not in vector_definition.lower():
            raise RuntimeError(
                "chunk_vectors is not a sqlite-vec table."
            )

        if "float[384]" not in vector_definition.lower():
            raise RuntimeError(
                "Expected 384-dimensional vectors."
            )

        print("Database schema validation successful.")

    finally:
        connection.close()
