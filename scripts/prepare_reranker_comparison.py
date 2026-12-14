
from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vault.retrieval.database import (
    DEFAULT_DB_PATH,
    connect_db,
    initialize_database,
)
from vault.retrieval.hybrid import hybrid_search
from vault.retrieval.retrieve import convert_to_retrieved_chunk
from vault.retrieval.reranker import rerank_results


QUERIES = [
    {
        "query": "How do I treat a wound safely?",
        "domain": "medical",
    },
    {
        "query": "How should I manage a severe burn?",
        "domain": "medical",
    },
    {
        "query": "What should I do when someone is choking?",
        "domain": "medical",
    },
    {
        "query": "How do I recognize symptoms of dehydration?",
        "domain": "medical",
    },
    {
        "query": "How should I respond to a suspected snake bite?",
        "domain": "medical",
    },
    {
        "query": "How do I replace a laptop speaker?",
        "domain": "repair",
    },
    {
        "query": "How do I replace a damaged laptop battery?",
        "domain": "repair",
    },
    {
        "query": "How can I troubleshoot a laptop that will not turn on?",
        "domain": "repair",
    },
    {
        "query": "How do I repair a broken smartphone charging port?",
        "domain": "repair",
    },
    {
        "query": "How do I replace a cracked smartphone screen?",
        "domain": "repair",
    },
]

CANDIDATE_K = 50

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "reranker_comparison.csv"
)


def main():

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    initialize_database(DEFAULT_DB_PATH)
    connection = connect_db(DEFAULT_DB_PATH)

    rows = []

    try:
        for query_number, item in enumerate(QUERIES, start=1):

            query = item["query"]
            domain = item["domain"]

            print(f"\n[{query_number}/{len(QUERIES)}] {query}")

            raw_results = hybrid_search(
                connection=connection,
                query=query,
                domain=domain,
                k=CANDIDATE_K,
                candidate_k=CANDIDATE_K,
            )

            candidates = [
                convert_to_retrieved_chunk(result)
                for result in raw_results
            ]

            # Baseline RRF ranking.
            baseline_ranks = {
                chunk.id: rank
                for rank, chunk in enumerate(
                    candidates,
                    start=1,
                )
            }

            # Cross-Encoder ranking over the same candidates.
            reranked = rerank_results(
                query=query,
                results=candidates,
                top_k=len(candidates),
            )

            reranked_ranks = {
                chunk.id: rank
                for rank, chunk in enumerate(
                    reranked,
                    start=1,
                )
            }

            for chunk in candidates:
                rows.append({
                    "query_number": query_number,
                    "query": query,
                    "domain": domain,
                    "chunk_id": chunk.id,
                    "title": chunk.title,
                    "source": chunk.source,
                    "path": chunk.path,
                    "baseline_rank": baseline_ranks[chunk.id],
                    "rerank_rank": reranked_ranks[chunk.id],
                    "relevance": "",
                })

            print(f"Candidates: {len(candidates)}")

    finally:
        connection.close()

    fieldnames = [
        "query_number",
        "query",
        "domain",
        "chunk_id",
        "title",
        "source",
        "path",
        "baseline_rank",
        "rerank_rank",
        "relevance",
    ]

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n" + "=" * 70)
    print("RERANKER COMPARISON DATASET CREATED")
    print("=" * 70)
    print(f"Queries: {len(QUERIES)}")
    print(f"Candidate rows: {len(rows)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
