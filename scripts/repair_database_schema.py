
import sqlite3
from pathlib import Path

DB_PATH = Path("data/index/vault.sqlite")

def main():
    if not DB_PATH.exists():
        raise FileNotFoundError(f"Database not found: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)

    try:
        print("=" * 60)
        print("SURVIVAL VAULT - DATABASE SCHEMA REPAIR")
        print("=" * 60)

        # Check existing chunks
        count = conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

        print(f"\nExisting chunks: {count}")

        # Check for duplicate IDs before creating a unique index
        duplicates = conn.execute("""
            SELECT id, COUNT(*)
            FROM chunks
            GROUP BY id
            HAVING COUNT(*) > 1
            LIMIT 10
        """).fetchall()

        if duplicates:
            raise RuntimeError(
                f"Duplicate chunk IDs found. Cannot safely create "
                f"unique index: {duplicates}"
            )

        # Create a unique index on the existing ID column.
        # This preserves the table and its existing data.
        conn.execute("""
            CREATE UNIQUE INDEX IF NOT EXISTS idx_chunks_id_unique
            ON chunks(id)
        """)

        conn.commit()

        # Verify
        indexes = conn.execute(
            "PRAGMA index_list('chunks')"
        ).fetchall()

        print("\nUpdated indexes:")

        for index in indexes:
            print(index)

        # Confirm SQLite recognizes the unique constraint
        index_info = conn.execute("""
            PRAGMA index_info('idx_chunks_id_unique')
        """).fetchall()

        print("\nUnique index columns:")
        print(index_info)

        print("\nSUCCESS: Unique index created.")
        print("The chunks table and its existing data were preserved.")

    except Exception:
        conn.rollback()
        raise

    finally:
        conn.close()


if __name__ == "__main__":
    main()
