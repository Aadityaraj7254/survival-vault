
from pathlib import Path
import sqlite3

DATABASE_PATH = Path("data/index/vault.sqlite")

conn = sqlite3.connect(DATABASE_PATH)

try:
    print("=" * 70)
    print("SURVIVAL VAULT - FTS5 DIAGNOSTICS")
    print("=" * 70)

    print("\n1. FTS TABLE DEFINITION")

    result = conn.execute("""
        SELECT sql
        FROM sqlite_master
        WHERE name = 'chunks_fts'
    """).fetchone()

    print(result[0] if result else "FTS table not found!")

    print("\n2. FTS TABLE COLUMNS")

    columns = conn.execute(
        "PRAGMA table_info(chunks_fts)"
    ).fetchall()

    for column in columns:
        print(column)

    print("\n3. SAMPLE FTS RECORDS")

    rows = conn.execute("""
        SELECT rowid, title
        FROM chunks_fts
        LIMIT 3
    """).fetchall()

    for row in rows:
        print(row)

    print("\n4. FTS MATCH TEST")

    rows = conn.execute("""
        SELECT rowid, title
        FROM chunks_fts
        WHERE chunks_fts MATCH 'speaker'
        LIMIT 5
    """).fetchall()

    for row in rows:
        print(row)

    print("\n5. FTS RECORD COUNT")

    count = conn.execute(
        "SELECT COUNT(*) FROM chunks_fts"
    ).fetchone()[0]

    print(f"Total FTS records: {count:,}")

finally:
    conn.close()
