
from __future__ import annotations

import sqlite3
from typing import Any

from vault.retrieval.embeddings import (
    embed_query,
    embedding_to_bytes,
)


def vector_search(
    connection: sqlite3.Connection,
    query: str,
    domain: str | None = None,
    k: int = 5,
) -> list[dict[str, Any]]:
    """
    Search using sqlite-vec.

    chunk_vectors.rowid corresponds to chunks.chunk_pk.
    """

    if k <= 0:
        return []

    query_embedding = embed_query(query)
    query_bytes = embedding_to_bytes(query_embedding)

    # Oversample because domain filtering happens after vector search.
    candidate_limit = max(k * 20, 100)

    rows = connection.execute(
        """
        SELECT
            rowid,
            distance

        FROM chunk_vectors

        WHERE embedding MATCH ?
          AND k = ?

        ORDER BY distance
        """,
        (
            query_bytes,
            candidate_limit,
        ),
    ).fetchall()

    results = []

    for row in rows:
        chunk = connection.execute(
            """
            SELECT *
            FROM chunks
            WHERE chunk_pk = ?
            """,
            (row["rowid"],),
        ).fetchone()

        if chunk is None:
            continue

        item = dict(chunk)

        if domain and item["domain"] != domain:
            continue

        item["vector_score"] = float(row["distance"])

        results.append(item)

        if len(results) >= k:
            break

    return results
