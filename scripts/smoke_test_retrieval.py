
from __future__ import annotations

import argparse
import re
import sqlite3
import traceback
from pathlib import Path

import numpy as np
import sqlite_vec
from sentence_transformers import SentenceTransformer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATABASE_PATH = PROJECT_ROOT / "data" / "index" / "vault.sqlite"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSION = 384

DEFAULT_K = 5
RRF_CONSTANT = 60



def get_connection():
    if not DATABASE_PATH.exists():
        raise FileNotFoundError(
            f"Database not found: {DATABASE_PATH}\n"
            "Run build_index.py first."
        )

    conn = sqlite3.connect(DATABASE_PATH)
    conn.row_factory = sqlite3.Row

    try:
        # Enable SQLite extension loading.
        conn.enable_load_extension(True)

        # Load sqlite-vec.
        sqlite_vec.load(conn)

        print("SQLite-Vec extension loaded successfully.")

    except Exception:
        conn.close()
        raise

    finally:
        # Disable extension loading after loading sqlite-vec.
        conn.enable_load_extension(False)

    return conn



def encode_query(model, query: str) -> bytes:
    text = (
        "Represent this sentence for searching relevant passages: "
        + query
    )

    embedding = model.encode(
        text,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )

    if len(embedding) != EMBEDDING_DIMENSION:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSION} dimensions, "
            f"received {len(embedding)}."
        )

    return np.asarray(
        embedding,
        dtype=np.float32,
    ).tobytes()


def keyword_search(conn, query: str, domain: str | None, k: int):
    tokens = re.findall(r"[\w]+", query)

    if not tokens:
        return []

    fts_query = " OR ".join(
        '"' + token.replace('"', '""') + '"'
        for token in tokens
    )

    sql = """
        SELECT
            c.chunk_pk,
            c.id,
            c.title,
            c.breadcrumb,
            c.source,
            c.domain,
            c.text,
            bm25(chunks_fts) AS score
        FROM chunks_fts
        JOIN chunks c ON c.chunk_pk = chunks_fts.rowid
        WHERE chunks_fts MATCH ?
    """

    params = [fts_query]

    if domain:
        sql += " AND c.domain = ?"
        params.append(domain)

    sql += " ORDER BY score LIMIT ?"
    params.append(k)

    try:
        rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]

    except sqlite3.OperationalError as exc:
        print(f"FTS search warning: {exc}")
        return []


def vector_search(
    conn,
    query_embedding: bytes,
    domain: str | None,
    k: int,
):
    candidate_limit = k * 10 if domain else k

    rows = conn.execute(
        """
        SELECT
            rowid,
            distance
        FROM chunk_vectors
        WHERE embedding MATCH ?
          AND k = ?
        ORDER BY distance
        """,
        (query_embedding, candidate_limit),
    ).fetchall()

    results = []

    for row in rows:
        chunk = conn.execute(
            """
            SELECT
                chunk_pk,
                id,
                title,
                breadcrumb,
                source,
                domain,
                text
            FROM chunks
            WHERE chunk_pk = ?
            """,
            (row["rowid"],),
        ).fetchone()

        if chunk is None:
            continue

        result = dict(chunk)
        result["distance"] = row["distance"]

        if domain and result["domain"] != domain:
            continue

        results.append(result)

        if len(results) >= k:
            break

    return results


def hybrid_search(keyword_results, vector_results, k: int):
    scores = {}
    documents = {}

    for ranking in (keyword_results, vector_results):
        for rank, document in enumerate(ranking, start=1):
            chunk_id = document["id"]

            scores[chunk_id] = scores.get(chunk_id, 0.0) + (
                1.0 / (RRF_CONSTANT + rank)
            )

            documents[chunk_id] = document

    ranked = sorted(
        documents.values(),
        key=lambda item: scores[item["id"]],
        reverse=True,
    )

    for document in ranked:
        document["rrf_score"] = scores[document["id"]]

    return ranked[:k]


def display_results(title: str, results: list[dict]):
    print("\n" + "=" * 75)
    print(title)
    print("=" * 75)

    if not results:
        print("No results found.")
        return

    for index, result in enumerate(results, start=1):
        print(f"\n[{index}] {result['title']}")
        print(f"ID: {result['id']}")
        print(f"Source: {result['source']}")
        print(f"Domain: {result['domain']}")
        print(f"Breadcrumb: {result['breadcrumb']}")

        if "distance" in result:
            print(f"Vector distance: {result['distance']:.5f}")

        if "score" in result:
            print(f"FTS BM25 score: {result['score']:.5f}")

        if "rrf_score" in result:
            print(f"RRF score: {result['rrf_score']:.6f}")

        text = result["text"].replace("\n", " ")
        print(f"Text: {text[:350]}...")


def main():
    parser = argparse.ArgumentParser(
        description="Test Survival Vault retrieval."
    )

    parser.add_argument(
        "--query",
        default="How do I treat a wound safely?",
    )

    parser.add_argument(
        "--domain",
        choices=["medical", "repair"],
        default=None,
    )

    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
    )

    parser.add_argument(
        "--model",
        default=MODEL_NAME,
    )

    args = parser.parse_args()

    if args.k < 1:
        parser.error("--k must be greater than zero")

    print("=" * 75)
    print("SURVIVAL VAULT - RETRIEVAL SMOKE TEST")
    print("=" * 75)

    print(f"\nQuery: {args.query}")
    print(f"Domain: {args.domain or 'all'}")
    print(f"Top K: {args.k}")

    conn = None

    try:
        print("\nLoading embedding model...")

        model = SentenceTransformer(args.model)

        print("\nConnecting to SQLite database...")

        conn = get_connection()

        print("SQLite connection successful.")

        chunk_count = conn.execute(
            "SELECT COUNT(*) FROM chunks"
        ).fetchone()[0]

        vector_count = conn.execute(
            "SELECT COUNT(*) FROM chunk_vectors"
        ).fetchone()[0]

        fts_count = conn.execute(
            "SELECT COUNT(*) FROM chunks_fts"
        ).fetchone()[0]

        print("\nDatabase statistics:")
        print(f"Chunks:  {chunk_count:,}")
        print(f"Vectors: {vector_count:,}")
        print(f"FTS:     {fts_count:,}")

        if not chunk_count:
            raise RuntimeError("Database contains no chunks.")

        if chunk_count != vector_count:
            raise RuntimeError("Chunk/vector count mismatch.")

        if chunk_count != fts_count:
            raise RuntimeError("Chunk/FTS count mismatch.")

        print("\nGenerating query embedding...")

        query_embedding = encode_query(model, args.query)

        print("Query embedding generated successfully.")

        print("\nRunning FTS5 keyword search...")

        keyword_results = keyword_search(
            conn,
            args.query,
            args.domain,
            args.k,
        )

        print("\nRunning SQLite-Vec vector search...")

        vector_results = vector_search(
            conn,
            query_embedding,
            args.domain,
            args.k,
        )

        print("\nCombining retrieval results...")

        hybrid_results = hybrid_search(
            keyword_results,
            vector_results,
            args.k,
        )

        display_results("KEYWORD SEARCH - FTS5", keyword_results)
        display_results("VECTOR SEARCH - SQLITE-VEC", vector_results)
        display_results("HYBRID SEARCH - RRF", hybrid_results)

        if not keyword_results:
            print("\nWARNING: Keyword search returned no results.")

        if not vector_results:
            print("\nWARNING: Vector search returned no results.")

        if not hybrid_results:
            raise RuntimeError("Hybrid retrieval returned no results.")

        print("\n" + "=" * 75)
        print("SMOKE TEST PASSED")
        print("=" * 75)

    except Exception as e:
        print(
            f"\nSMOKE TEST FAILED: "
            f"{type(e).__name__}: {e}"
        )

        traceback.print_exc()
        raise

    finally:
        if conn is not None:
            conn.close()


if __name__ == "__main__":
    main()
