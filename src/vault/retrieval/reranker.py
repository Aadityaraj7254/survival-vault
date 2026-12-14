
from functools import lru_cache
from typing import Any

from sentence_transformers import CrossEncoder


RERANKER_MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


@lru_cache(maxsize=1)
def get_reranker() -> CrossEncoder:
    """
    Load the cross-encoder once and reuse it.
    """
    print(f"Loading reranker: {RERANKER_MODEL_NAME}")

    return CrossEncoder(
        RERANKER_MODEL_NAME,
        max_length=512,
    )


def build_passage(chunk: Any) -> str:
    """
    Combine useful chunk metadata and text into one passage.
    """

    title = getattr(chunk, "title", "") or ""
    breadcrumb = getattr(chunk, "breadcrumb", "") or ""
    text = getattr(chunk, "text", "") or ""

    return (
        f"Title: {title}\n"
        f"Section: {breadcrumb}\n"
        f"Content: {text}"
    )


def rerank_results(
    query: str,
    results: list,
    top_k: int = 5,
) -> list:
    """
    Rerank hybrid retrieval results using a cross-encoder.

    Args:
        query: User's search question.
        results: Candidate chunks returned by hybrid retrieval.
        top_k: Number of final results to return.

    Returns:
        Chunks sorted by cross-encoder relevance score.
    """

    if not results:
        return []

    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    model = get_reranker()

    passages = [
        build_passage(chunk)
        for chunk in results
    ]

    pairs = [
        (query, passage)
        for passage in passages
    ]

    scores = model.predict(
        pairs,
        batch_size=16,
        show_progress_bar=False,
    )

    ranked_results = []

    for chunk, score in zip(results, scores):
        ranked_results.append(
            (chunk, float(score))
        )

    ranked_results.sort(
        key=lambda item: item[1],
        reverse=True,
    )

    final_results = []

    for chunk, rerank_score in ranked_results[:top_k]:
        # Preserve the original RRF score separately.
        chunk.rerank_score = rerank_score
        chunk.method = "hybrid+cross-encoder"

        final_results.append(chunk)

    return final_results
