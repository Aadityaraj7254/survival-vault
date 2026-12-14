
import sqlite3
from pathlib import Path

import sqlite_vec

DB_PATH = Path("data/index/vault.sqlite")
EMBEDDING_DIMENSION = 384


def main():
    conn = sqlite3.connect(DB_PATH)

    try:
        print("=" * 60)
        print("SURVIVAL VAULT - VECTOR TABLE REPAIR")
        print("=" * 60)

        # Enable sqlite-vec
        conn.enable_load_extension(True)
        sqlite_vec.load(conn)
        conn.enable_load_extension(False)

        # Check existing vector table
        result = conn.execute("""
            SELECT type, sql
            FROM sqlite_master
            WHERE name = 'chunk_vectors'
        """).fetchone()

        if result:
            print("\nExisting table:")
            print(result)

            table_type, table_sql = result

            if table_type == "table":
                if "CREATE VIRTUAL TABLE" not in (table_sql or "").upper():
                    print("\nRemoving incorrect regular SQLite table...")
                    conn.execute("DROP TABLE chunk_vectors")

        # Create the correct sqlite-vec virtual table
        conn.execute(f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vectors
            USING vec0(
                embedding FLOAT[{EMBEDDING_DIMENSION}]
            )
        """)

        conn.commit()

        # Verify
        result = conn.execute("""
            SELECT type, sql
            FROM sqlite_master
            WHERE name = 'chunk_vectors'
        """).fetchone()

        print("\nUpdated table:")
        print(result)

        print("\nColumns:")
        for column in conn.execute(
            "PRAGMA table_info('chunk_vectors')"
        ).fetchall():
            print(column)

        print("\nVector table row count:")
        print(
            conn.execute(
                "SELECT COUNT(*) FROM chunk_vectors"
            ).fetchone()[0]
        )

        print("\nSUCCESS: Vector table repaired.")

    except Exception:
        conn.rollback()
        raise

    finally:
        try:
            conn.enable_load_extension(False)
        except sqlite3.Error:
            pass

        conn.close()


if __name__ == "__main__":
    main()
