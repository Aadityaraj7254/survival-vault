
from __future__ import annotations

from typing import Any

from vault.retrieval.keyword import keyword_search
from vault.retrieval.vector import vector_search


RRF_CONSTANT = 60


def reciprocal_rank_fusion(
    keyword_results: list[dict[str, Any]],
    vector_results: list[dict[str, Any]],
    k: int = 5,
    rrf_constant: int = RRF_CONSTANT,
) -> list[dict[str, Any]]:
    """Combine keyword and vector rankings using RRF."""

    if k <= 0:
        return []

    if rrf_constant <= 0:
        raise ValueError("rrf_constant must be positive.")

    combined: dict[str, dict[str, Any]] = {}

    def add_results(
        results: list[dict[str, Any]],
        method: str,
    ) -> None:

        for rank, item in enumerate(results, start=1):
            chunk_id = item["id"]

            if chunk_id not in combined:
                combined[chunk_id] = {
                    **item,
                    "score": 0.0,
                    "method": method,
                    "keyword_rank": None,
                    "vector_rank": None,
                }

            result = combined[chunk_id]

            if method == "keyword":
                result["keyword_rank"] = rank
            else:
                result["vector_rank"] = rank

            result["score"] += (
                1.0 / (rrf_constant + rank)
            )

            if (
                result["keyword_rank"] is not None
                and result["vector_rank"] is not None
            ):
                result["method"] = "hybrid"

    add_results(keyword_results, "keyword")
    add_results(vector_results, "vector")

    ranked = sorted(
        combined.values(),
        key=lambda item: item["score"],
        reverse=True,
    )

    return ranked[:k]


def hybrid_search(
    connection,
    query: str,
    domain: str | None = None,
    k: int = 5,
    candidate_k: int | None = None,
) -> list[dict[str, Any]]:
    """
    Perform BM25 + vector retrieval and combine using RRF.

    k:
        Number of hybrid results to return.

    candidate_k:
        Number of candidates to request from each search engine.
        If omitted, uses the previous default behaviour.
    """

    if k <= 0:
        return []

    if candidate_k is None:
        candidate_k = max(k * 10, 50)

    if candidate_k <= 0:
        raise ValueError("candidate_k must be positive.")

    candidate_k = max(candidate_k, k)

    keyword_results = keyword_search(
        connection=connection,
        query=query,
        domain=domain,
        k=candidate_k,
    )

    vector_results = vector_search(
        connection=connection,
        query=query,
        domain=domain,
        k=candidate_k,
    )

    return reciprocal_rank_fusion(
        keyword_results=keyword_results,
        vector_results=vector_results,
        k=k,
    )
