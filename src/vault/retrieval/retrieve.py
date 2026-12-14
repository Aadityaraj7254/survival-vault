
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vault.retrieval.database import (
    DEFAULT_DB_PATH,
    connect_db,
    initialize_database,
)

from vault.retrieval.hybrid import hybrid_search
from vault.retrieval.reranker import rerank_results


@dataclass
class RetrievedChunk:
    """Standard result returned by Survival Vault retrieval."""

    id: str
    text: str
    title: str
    breadcrumb: str
    source: str
    path: str
    domain: str
    license: str
    image_paths: list[str]

    score: float
    method: str

    keyword_rank: int | None = None
    vector_rank: int | None = None
    rerank_score: float | None = None


def convert_to_retrieved_chunk(
    item: dict[str, Any],
) -> RetrievedChunk:
    """Convert a database result into a RetrievedChunk."""

    image_paths = item.get("image_paths", [])

    if isinstance(image_paths, str):
        try:
            image_paths = json.loads(image_paths)
        except json.JSONDecodeError:
            image_paths = []

    return RetrievedChunk(
        id=item["id"],
        text=item["text"],
        title=item.get("title", ""),
        breadcrumb=item.get("breadcrumb", ""),
        source=item.get("source", ""),
        path=item.get("path", ""),
        domain=item.get("domain", ""),
        license=item.get("license", ""),
        image_paths=image_paths or [],
        score=float(item.get("score", 0.0)),
        method=item.get("method", "hybrid"),
        keyword_rank=item.get("keyword_rank"),
        vector_rank=item.get("vector_rank"),
    )


def retrieve(
    query: str,
    domain: str | None = None,
    k: int = 5,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[RetrievedChunk]:
    """
    Main public retrieval function.

    Pipeline:
        1. Validate query and database.
        2. Retrieve hybrid candidates.
        3. Convert candidates into RetrievedChunk objects.
        4. Rerank using the cross-encoder.
        5. Return the best k results.
    """

    query = query.strip()

    if not query:
        raise ValueError("Search query cannot be empty.")

    if k <= 0:
        raise ValueError("k must be greater than zero.")

    if domain is not None and domain not in {"medical", "repair"}:
        raise ValueError(
            "domain must be 'medical', 'repair', or None."
        )

    # Retrieve more candidates than the final result count.
    candidate_k = max(k * 10, 50)

    # Validate, but do not modify, the existing database.
    initialize_database(db_path)

    connection = connect_db(db_path)

    try:
        raw_results = hybrid_search(
            connection=connection,
            query=query,
            domain=domain,
            k=candidate_k,
            candidate_k=candidate_k,
        )

        candidates = [
            convert_to_retrieved_chunk(item)
            for item in raw_results
        ]

    finally:
        connection.close()

    # Reranking happens after the database connection is closed.
    final_results = rerank_results(
        query=query,
        results=candidates,
        top_k=k,
    )

    return final_results
