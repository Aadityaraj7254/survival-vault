
from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path

import sqlite_vec


PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATABASE_PATH = PROJECT_ROOT / "data" / "index" / "vault.sqlite"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384


def main():

    print("=" * 65)
    print("SURVIVAL VAULT - INDEX FINALIZATION")
    print("=" * 65)

    conn = sqlite3.connect(DATABASE_PATH)

    try:

        # Load sqlite-vec before accessing the virtual table.
        conn.enable_load_extension(True)

        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)

        # Ensure metadata table exists.
        conn.execute("""
            CREATE TABLE IF NOT EXISTS index_meta (
                key TEXT PRIMARY KEY,
                value TEXT
            )
        """)

        # Check for duplicate metadata keys.
        duplicates = conn.execute("""
            SELECT key, COUNT(*)
            FROM index_meta
            GROUP BY key
            HAVING COUNT(*) > 1
            LIMIT 10
        """).fetchall()

        if duplicates:
            raise RuntimeError(
                f"Duplicate metadata keys found: {duplicates}"
            )

        # Repair missing UNIQUE constraint.
        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS
            idx_index_meta_key_unique
            ON index_meta(key)
        """)

        # Read actual database counts.
        chunk_count = conn.execute("""
            SELECT COUNT(*) FROM chunks
        """).fetchone()[0]

        vector_count = conn.execute("""
            SELECT COUNT(*) FROM chunk_vectors
        """).fetchone()[0]

        fts_count = conn.execute("""
            SELECT COUNT(*) FROM chunks_fts
        """).fetchone()[0]

        print("\nDATABASE COUNTS")

        print(f"Chunks:  {chunk_count:,}")
        print(f"Vectors: {vector_count:,}")
        print(f"FTS5:    {fts_count:,}")

        # Verify all three indexes.
        if not (
            chunk_count == vector_count == fts_count
        ):
            raise RuntimeError(
                "Database consistency check failed. "
                "The three table counts do not match."
            )

        # Save metadata using the actual database count.
        metadata = {
            "model_name": MODEL_NAME,
            "embedding_dimension": str(EMBEDDING_DIMENSION),
            "total_chunks": str(chunk_count),
            "last_indexed": datetime.now(
                timezone.utc
            ).isoformat(),
            "database_version": "1",
        }

        for key, value in metadata.items():

            conn.execute("""
                INSERT INTO index_meta(key, value)
                VALUES (?, ?)
                ON CONFLICT(key)
                DO UPDATE SET value = excluded.value
            """, (key, value))

        conn.commit()

        # Verify metadata.
        print("\nSAVED METADATA")

        for row in conn.execute("""
            SELECT key, value
            FROM index_meta
            ORDER BY key
        """).fetchall():

            print(f"{row[0]}: {row[1]}")

        print("\n" + "=" * 65)
        print("INDEX FINALIZATION SUCCESSFUL")
        print("=" * 65)

        print(f"Total indexed chunks: {chunk_count:,}")
        print(f"Total vector entries: {vector_count:,}")
        print(f"Total FTS5 entries:    {fts_count:,}")

        print("\nYour Survival Vault index is ready.")

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


if __name__ == "__main__":
    main()
