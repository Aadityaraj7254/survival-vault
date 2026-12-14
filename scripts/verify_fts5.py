
import sqlite3
from pathlib import Path

db_path = Path("data/index/vault.sqlite")
conn = sqlite3.connect(db_path)

try:
    print("=" * 65)
    print("SURVIVAL VAULT - FTS5 VERIFICATION")
    print("=" * 65)

    schema = conn.execute("""
        SELECT sql
        FROM sqlite_master
        WHERE name = 'chunks_fts'
    """).fetchone()

    print("\n1. TABLE DEFINITION")
    print(schema[0] if schema else "NOT FOUND")

    print("\n2. SEARCH TEST: speaker")

    results = conn.execute("""
        SELECT rowid, title, bm25(chunks_fts) AS score
        FROM chunks_fts
        WHERE chunks_fts MATCH ?
        ORDER BY score
        LIMIT 5
    """, ("speaker",)).fetchall()

    for row in results:
        print(f"\nRow ID: {row[0]}")
        print(f"Title: {row[1]}")
        print(f"BM25: {row[2]}")

    print("\n3. RECORD COUNTS")

    chunks = conn.execute(
        "SELECT COUNT(*) FROM chunks"
    ).fetchone()[0]

    fts = conn.execute(
        "SELECT COUNT(*) FROM chunks_fts"
    ).fetchone()[0]

    print(f"Chunks: {chunks:,}")
    print(f"FTS5:   {fts:,}")

    assert "VIRTUAL TABLE" in schema[0].upper()
    assert results, "FTS5 returned no speaker results."
    assert chunks == fts, "Record counts do not match."

    print("\nFTS5 VERIFICATION PASSED")

finally:
    conn.close()
