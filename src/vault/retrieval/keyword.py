
from __future__ import annotations

import re
import sqlite3
from typing import Any


STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were",
    "do", "does", "did", "how", "what", "when",
    "where", "why", "who", "which", "can", "could",
    "would", "should", "will", "to", "of", "in",
    "on", "at", "for", "from", "with", "by",
    "and", "or", "but", "i", "me", "my", "we",
    "you", "your", "it", "this", "that", "these",
    "those", "be", "been", "being", "have", "has",
    "had", "as", "if", "then", "than",
}


def build_fts_query(query: str) -> str:
    """Convert a natural-language query into an FTS5 OR query."""

    tokens = re.findall(r"[A-Za-z0-9]+", query.lower())

    meaningful_tokens = [
        token
        for token in tokens
        if token not in STOPWORDS and len(token) > 1
    ]

    # Remove duplicate terms while preserving order.
    meaningful_tokens = list(dict.fromkeys(meaningful_tokens))

    if not meaningful_tokens:
        return ""

    return " OR ".join(
        f'"{token}"'
        for token in meaningful_tokens
    )


def keyword_search(
    connection: sqlite3.Connection,
    query: str,
    domain: str | None = None,
    k: int = 5,
) -> list[dict[str, Any]]:
    """
    Search using FTS5 BM25.

    FTS rowid corresponds to chunks.chunk_pk.
    """

    if k <= 0:
        return []

    fts_query = build_fts_query(query)

    if not fts_query:
        return []

    sql = """
        SELECT
            chunks.*,
            bm25(
                chunks_fts,
                5.0,
                3.0,
                1.0
            ) AS keyword_score

        FROM chunks_fts

        JOIN chunks
            ON chunks.chunk_pk = chunks_fts.rowid

        WHERE chunks_fts MATCH ?
    """

    parameters: list[Any] = [fts_query]

    if domain:
        sql += " AND chunks.domain = ?"
        parameters.append(domain)

    sql += """
        ORDER BY keyword_score ASC
        LIMIT ?
    """

    parameters.append(k)

    rows = connection.execute(
        sql,
        parameters,
    ).fetchall()

    return [dict(row) for row in rows]
