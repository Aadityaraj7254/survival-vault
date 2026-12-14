
import sqlite3
from pathlib import Path

import sqlite_vec

DB_PATH = Path("data/index/vault.sqlite")

conn = sqlite3.connect(DB_PATH)

try:
    # Load sqlite-vec BEFORE accessing virtual tables.
    conn.enable_load_extension(True)

    try:
        sqlite_vec.load(conn)
    finally:
        conn.enable_load_extension(False)

    print("=" * 60)
    print("SURVIVAL VAULT - VECTOR TABLE INSPECTION")
    print("=" * 60)

    print("\n1. VECTOR TABLE DEFINITION")

    result = conn.execute("""
        SELECT sql
        FROM sqlite_master
        WHERE name = 'chunk_vectors'
    """).fetchone()

    print(result[0] if result else "Table not found")

    print("\n2. VECTOR TABLE COLUMNS")

    for column in conn.execute(
        "PRAGMA table_info('chunk_vectors')"
    ).fetchall():
        print(column)

    print("\n3. VECTOR TABLE ROW COUNT")

    print(
        conn.execute(
            "SELECT COUNT(*) FROM chunk_vectors"
        ).fetchone()[0]
    )

    print("\n4. CHUNKS TABLE ROW COUNT")

    print(
        conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]
    )

    print("\n5. SQLITE-VEC VERSION")

    print(
        conn.execute(
            "SELECT vec_version()"
        ).fetchone()
    )

finally:
    conn.close()

print("\nInspection complete.")
