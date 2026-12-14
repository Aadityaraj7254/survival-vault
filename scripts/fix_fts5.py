
from pathlib import Path
import sqlite3

DATABASE_PATH = Path("data/index/vault.sqlite")


def main():
    print("=" * 70)
    print("SURVIVAL VAULT - FTS5 MIGRATION")
    print("=" * 70)

    conn = sqlite3.connect(DATABASE_PATH)

    try:
        # Check that the source chunks table exists.
        chunks_count = conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

        print(f"\nSource chunks: {chunks_count:,}")

        # Check the existing FTS table.
        existing = conn.execute("""
            SELECT type, sql
            FROM sqlite_master
            WHERE name = 'chunks_fts'
        """).fetchone()

        if not existing:
            raise RuntimeError("chunks_fts does not exist.")

        print(f"Existing table type: {existing[0]}")
        print(f"Existing definition: {existing[1]}")

        # Do not overwrite an earlier migration attempt.
        temporary = conn.execute("""
            SELECT type
            FROM sqlite_master
            WHERE name = 'chunks_fts_new'
        """).fetchone()

        if temporary:
            raise RuntimeError(
                "chunks_fts_new already exists. "
                "Inspect the database before continuing."
            )

        # Create a genuine FTS5 external-content table.
        print("\n1. Creating FTS5 virtual table...")

        conn.execute("""
            CREATE VIRTUAL TABLE chunks_fts_new
            USING fts5(
                title,
                breadcrumb,
                text,
                content='chunks',
                content_rowid='chunk_pk',
                tokenize='unicode61'
            )
        """)

        # Build the FTS index from existing chunks.
        print("2. Building FTS5 search index...")
        print("This may take a few minutes.")

        conn.execute("""
            INSERT INTO chunks_fts_new(chunks_fts_new)
            VALUES ('rebuild')
        """)

        conn.commit()

        # Verify actual keyword search.
        print("\n3. Testing keyword search...")

        results = conn.execute("""
            SELECT rowid, title
            FROM chunks_fts_new
            WHERE chunks_fts_new MATCH ?
            LIMIT 5
        """, ("speaker",)).fetchall()

        if not results:
            raise RuntimeError(
                "FTS5 was created, but the speaker search returned "
                "no results. Keeping the original table."
            )

        for rowid, title in results:
            print(f"{rowid}: {title}")

        # Verify that the source and FTS content counts match.
        fts_count = conn.execute("""
            SELECT COUNT(*)
            FROM chunks_fts_new
        """).fetchone()[0]

        print(f"\nChunks: {chunks_count:,}")
        print(f"FTS5:   {fts_count:,}")

        if chunks_count != fts_count:
            raise RuntimeError(
                "FTS5 count does not match chunks count. "
                "Keeping the original table."
            )

        # Only now replace the old ordinary table.
        print("\n4. Replacing the old table...")

        conn.execute("DROP TABLE chunks_fts")

        conn.execute("""
            ALTER TABLE chunks_fts_new
            RENAME TO chunks_fts
        """)

        conn.commit()

        # Final verification.
        definition = conn.execute("""
            SELECT sql
            FROM sqlite_master
            WHERE name = 'chunks_fts'
        """).fetchone()[0]

        print("\nFinal FTS5 definition:")
        print(definition)

        final_results = conn.execute("""
            SELECT rowid, title
            FROM chunks_fts
            WHERE chunks_fts MATCH ?
            LIMIT 5
        """, ("speaker",)).fetchall()

        print("\nFinal keyword search:")
        for rowid, title in final_results:
            print(f"{rowid}: {title}")

        print("\n" + "=" * 70)
        print("FTS5 MIGRATION SUCCESSFUL")
        print("=" * 70)

    finally:
        conn.close()


if __name__ == "__main__":
    main()
