
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
import time

from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import sqlite_vec

from sentence_transformers import SentenceTransformer


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLEAN_DIR = PROJECT_ROOT / "data" / "clean"
DATABASE_PATH = PROJECT_ROOT / "data" / "index" / "vault.sqlite"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384

BATCH_SIZE = 64


# ============================================================
# FIND CORPUS FILES
# ============================================================

def find_corpus_files(paths: list[str] | None) -> list[Path]:

    if paths:
        return [Path(p).resolve() for p in paths]

    return sorted(
        p for p in CLEAN_DIR.glob("*.jsonl")
        if p.name.lower() != "prototype.jsonl"
    )


# ============================================================
# LOAD JSONL CHUNKS
# ============================================================

def load_chunks(files: list[Path]):

    required = {
        "id",
        "text",
        "title",
        "breadcrumb",
        "source",
        "path",
        "domain",
        "license",
    }

    for file_path in files:

        if not file_path.exists():
            raise FileNotFoundError(file_path)

        with file_path.open("r", encoding="utf-8-sig") as f:

            for line_number, line in enumerate(f, start=1):

                if not line.strip():
                    continue

                try:
                    chunk = json.loads(line)

                except json.JSONDecodeError as exc:
                    raise ValueError(
                        f"Invalid JSON: {file_path}:{line_number}"
                    ) from exc

                if not isinstance(chunk, dict):
                    raise ValueError(
                        f"Expected JSON object: "
                        f"{file_path}:{line_number}"
                    )

                missing = required - chunk.keys()

                if missing:
                    raise ValueError(
                        f"Missing fields {missing}: "
                        f"{file_path}:{line_number}"
                    )

                if (
                    not isinstance(chunk["id"], str)
                    or not chunk["id"].strip()
                ):
                    raise ValueError(
                        f"Invalid chunk ID: {file_path}:{line_number}"
                    )

                if (
                    not isinstance(chunk["text"], str)
                    or not chunk["text"].strip()
                ):
                    raise ValueError(
                        f"Empty chunk text: {chunk['id']}"
                    )

                yield chunk


# ============================================================
# DATABASE INITIALIZATION
# ============================================================

def initialize_database(conn: sqlite3.Connection):

    print("\nInitializing SQLite database...")

    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")

    # Load sqlite-vec extension.
    conn.enable_load_extension(True)

    try:
        sqlite_vec.load(conn)

    finally:
        conn.enable_load_extension(False)

    # Create core tables.
    conn.executescript("""

        CREATE TABLE IF NOT EXISTS chunks (

            chunk_pk INTEGER PRIMARY KEY,

            id TEXT UNIQUE NOT NULL,

            text TEXT NOT NULL,

            title TEXT,

            breadcrumb TEXT,

            source TEXT,

            path TEXT,

            domain TEXT,

            license TEXT,

            image_paths TEXT
        );


        CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts

        USING fts5(

            title,

            breadcrumb,

            text

        );


        CREATE TABLE IF NOT EXISTS index_meta (

            key TEXT PRIMARY KEY,

            value TEXT

        );

    """)

    # Ensure existing chunks tables also have a unique ID index.
    # This is necessary because CREATE TABLE IF NOT EXISTS
    # does not modify previously existing tables.

    conn.execute("""

        CREATE UNIQUE INDEX IF NOT EXISTS idx_chunks_id_unique

        ON chunks(id)

    """)

    # --------------------------------------------------------
    # REPAIR / CREATE VECTOR TABLE
    # --------------------------------------------------------

    existing = conn.execute("""

        SELECT sql

        FROM sqlite_master

        WHERE name = 'chunk_vectors'

    """).fetchone()

    if existing:

        existing_sql = (existing[0] or "").upper()

        correct_definition = (
            "USING VEC0" in existing_sql
            and "EMBEDDING FLOAT[384]" in existing_sql
            and "CHUNK_PK" not in existing_sql
        )

        if not correct_definition:

            existing_count = conn.execute("""

                SELECT COUNT(*)

                FROM chunk_vectors

            """).fetchone()[0]

            if existing_count > 0:

                raise RuntimeError(
                    "The existing chunk_vectors table has an "
                    "incorrect schema and contains data. "
                    "Refusing to delete it automatically."
                )

            print(
                "Removing incorrect empty chunk_vectors table..."
            )

            conn.execute("DROP TABLE chunk_vectors")

    # sqlite-vec uses its built-in rowid.
    # rowid corresponds to chunks.chunk_pk.

    conn.execute("""

        CREATE VIRTUAL TABLE IF NOT EXISTS chunk_vectors

        USING vec0(

            embedding FLOAT[384]

        )

    """)

    conn.commit()

    print("Database initialization complete.")


# ============================================================
# INSERT / UPDATE BATCH
# ============================================================

def insert_batch(
    conn: sqlite3.Connection,
    chunks: list[dict],
    embeddings: np.ndarray,
):

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings does not match."
        )

    for chunk, embedding in zip(chunks, embeddings):

        # ----------------------------------------------------
        # PREPARE IMAGE PATHS
        # ----------------------------------------------------

        image_paths = chunk.get("image_paths", [])

        if not isinstance(image_paths, str):

            image_paths = json.dumps(
                image_paths,
                ensure_ascii=False,
            )

        # ----------------------------------------------------
        # INSERT / UPDATE CHUNK
        # ----------------------------------------------------

        values = (

            chunk["id"],

            chunk["text"],

            chunk.get("title", ""),

            chunk.get("breadcrumb", ""),

            chunk.get("source", ""),

            chunk.get("path", ""),

            chunk.get("domain", ""),

            chunk.get("license", "UNKNOWN"),

            image_paths,

        )

        conn.execute("""

            INSERT INTO chunks (

                id,

                text,

                title,

                breadcrumb,

                source,

                path,

                domain,

                license,

                image_paths

            )

            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)

            ON CONFLICT(id) DO UPDATE SET

                text = excluded.text,

                title = excluded.title,

                breadcrumb = excluded.breadcrumb,

                source = excluded.source,

                path = excluded.path,

                domain = excluded.domain,

                license = excluded.license,

                image_paths = excluded.image_paths

        """, values)

        # Get the actual SQLite primary key.
        chunk_pk = conn.execute("""

            SELECT chunk_pk

            FROM chunks

            WHERE id = ?

        """, (chunk["id"],)).fetchone()[0]

        # ----------------------------------------------------
        # MAINTAIN FTS5 INDEX
        # ----------------------------------------------------

        conn.execute("""

            DELETE FROM chunks_fts

            WHERE rowid = ?

        """, (chunk_pk,))

        conn.execute("""

            INSERT INTO chunks_fts (

                rowid,

                title,

                breadcrumb,

                text

            )

            VALUES (?, ?, ?, ?)

        """, (

            chunk_pk,

            chunk.get("title", ""),

            chunk.get("breadcrumb", ""),

            chunk["text"],

        ))

        # ----------------------------------------------------
        # MAINTAIN SQLITE-VEC INDEX
        # ----------------------------------------------------

        vector = np.asarray(
            embedding,
            dtype=np.float32,
        )

        if vector.shape != (EMBEDDING_DIMENSION,):
            raise ValueError(
                f"Invalid embedding shape for {chunk['id']}: "
                f"{vector.shape}"
            )

        vector_blob = vector.tobytes()

        # sqlite-vec uses rowid, NOT chunk_pk.
        # We use the chunks table's primary key as that rowid.

        conn.execute("""

            DELETE FROM chunk_vectors

            WHERE rowid = ?

        """, (chunk_pk,))

        conn.execute("""

            INSERT INTO chunk_vectors (

                rowid,

                embedding

            )

            VALUES (?, ?)

        """, (

            chunk_pk,

            vector_blob,

        ))

    conn.commit()


# ============================================================
# SAVE DATABASE METADATA
# ============================================================

def save_metadata(
    conn: sqlite3.Connection,
    total: int,
    model_name: str,
):

    metadata = {

        "model_name": model_name,

        "embedding_dimension": str(EMBEDDING_DIMENSION),

        "total_chunks": str(total),

        "last_indexed": datetime.now(
            timezone.utc
        ).isoformat(),

        "database_version": "1",

    }

    for key, value in metadata.items():

        conn.execute("""

            INSERT INTO index_meta (

                key,

                value

            )

            VALUES (?, ?)

            ON CONFLICT(key) DO UPDATE SET

                value = excluded.value

        """, (key, value))

    conn.commit()


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(

        description="Build the Survival Vault SQLite index."

    )

    parser.add_argument(

        "--input",

        action="append",

        help="JSONL input file. Can be supplied multiple times."

    )

    parser.add_argument(

        "--batch-size",

        type=int,

        default=BATCH_SIZE,

    )

    parser.add_argument(

        "--model",

        default=MODEL_NAME,

    )

    args = parser.parse_args()

    if args.batch_size < 1:

        parser.error(
            "--batch-size must be greater than zero"
        )

    files = find_corpus_files(args.input)

    if not files:

        print(
            "ERROR: No JSONL files found in data/clean."
        )

        sys.exit(1)

    # --------------------------------------------------------
    # DISPLAY CONFIGURATION
    # --------------------------------------------------------

    print("=" * 65)

    print("SURVIVAL VAULT - INDEX BUILDER")

    print("=" * 65)

    print("\nInput files:")

    for file_path in files:

        print(f"  {file_path}")

    print(f"\nDatabase: {DATABASE_PATH}")

    print(f"Embedding model: {args.model}")

    # --------------------------------------------------------
    # LOAD EMBEDDING MODEL
    # --------------------------------------------------------

    print("\nLoading embedding model...")

    model = SentenceTransformer(args.model)

    actual_dimension = model.get_embedding_dimension()

    if actual_dimension != EMBEDDING_DIMENSION:

        raise ValueError(

            f"Expected {EMBEDDING_DIMENSION} dimensions, "

            f"got {actual_dimension}"

        )

    # --------------------------------------------------------
    # DATABASE CONNECTION
    # --------------------------------------------------------

    DATABASE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    conn = sqlite3.connect(DATABASE_PATH)

    total = 0

    batch = []

    started = time.time()

    try:

        initialize_database(conn)

        print(
            "\nGenerating embeddings and inserting chunks..."
        )

        # ----------------------------------------------------
        # PROCESS CORPUS
        # ----------------------------------------------------

        for chunk in load_chunks(files):

            batch.append(chunk)

            if len(batch) >= args.batch_size:

                # BGE passage embeddings:
                # Encode passage text without the query instruction.
                texts = [
                    item["text"]
                    for item in batch
                ]

                embeddings = model.encode(

                    texts,

                    batch_size=args.batch_size,

                    normalize_embeddings=True,

                    convert_to_numpy=True,

                    show_progress_bar=False,

                )

                insert_batch(
                    conn,
                    batch,
                    embeddings,
                )

                total += len(batch)

                print(
                    f"Indexed: {total:,} chunks"
                )

                batch.clear()

        # ----------------------------------------------------
        # PROCESS REMAINING CHUNKS
        # ----------------------------------------------------

        if batch:

            texts = [
                item["text"]
                for item in batch
            ]

            embeddings = model.encode(

                texts,

                batch_size=args.batch_size,

                normalize_embeddings=True,

                convert_to_numpy=True,

                show_progress_bar=False,

            )

            insert_batch(
                conn,
                batch,
                embeddings,
            )

            total += len(batch)

            print(
                f"Indexed: {total:,} chunks"
            )

        # ----------------------------------------------------
        # SAVE METADATA
        # ----------------------------------------------------

        save_metadata(
            conn,
            total,
            args.model,
        )

        # ----------------------------------------------------
        # VERIFY DATABASE
        # ----------------------------------------------------

        chunk_count = conn.execute("""

            SELECT COUNT(*)

            FROM chunks

        """).fetchone()[0]

        vector_count = conn.execute("""

            SELECT COUNT(*)

            FROM chunk_vectors

        """).fetchone()[0]

        fts_count = conn.execute("""

            SELECT COUNT(*)

            FROM chunks_fts

        """).fetchone()[0]

        # ----------------------------------------------------
        # FINAL REPORT
        # ----------------------------------------------------

        print("\n" + "=" * 65)

        print("INDEX BUILD COMPLETE")

        print("=" * 65)

        print(f"Processed chunks: {total:,}")

        print(f"Database chunks:  {chunk_count:,}")

        print(f"Vector entries:   {vector_count:,}")

        print(f"FTS entries:      {fts_count:,}")

        print(
            f"Time:             {time.time() - started:.2f} seconds"
        )

        if not (
            chunk_count == vector_count == fts_count
        ):

            raise RuntimeError(

                "Index consistency check failed. "

                "Chunks, vectors, and FTS counts differ."

            )

        print(
            "\nSUCCESS: SQLite index is ready."
        )

    finally:

        conn.close()


if __name__ == "__main__":

    main()
