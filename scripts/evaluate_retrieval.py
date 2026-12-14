
import csv
import sys
from pathlib import Path

# Ensure the project root is available.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vault.retrieval.retrieve import retrieve


TOP_K = 10

BENCHMARK_QUERIES = [
    # Medical questions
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

    # Repair questions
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


OUTPUT_DIR = PROJECT_ROOT / "data" / "evaluation"
OUTPUT_FILE = OUTPUT_DIR / "retrieval_results.csv"


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_results = []

    print("=" * 75)
    print("SURVIVAL VAULT - RETRIEVAL EVALUATION")
    print("=" * 75)

    for query_number, item in enumerate(BENCHMARK_QUERIES, start=1):
        query = item["query"]
        domain = item["domain"]

        print()
        print(f"[{query_number}/{len(BENCHMARK_QUERIES)}]")
        print(f"Query: {query}")
        print(f"Domain: {domain}")

        results = retrieve(
            query=query,
            domain=domain,
            k=TOP_K,
        )

        print(f"Retrieved: {len(results)} results")

        for rank, chunk in enumerate(results, start=1):
            result = {
                "query_number": query_number,
                "query": query,
                "domain": domain,
                "rank": rank,
                "chunk_id": chunk.id,
                "title": chunk.title,
                "breadcrumb": chunk.breadcrumb,
                "source": chunk.source,
                "path": chunk.path,
                "score": chunk.score,
                "method": chunk.method,
                "relevance": "",
            }

            all_results.append(result)

            print(f"\n  Rank {rank}: {chunk.title}")
            print(f"  Source: {chunk.source}")
            print(f"  Score: {chunk.score:.6f}")
            print(f"  ID: {chunk.id}")

    fieldnames = [
        "query_number",
        "query",
        "domain",
        "rank",
        "chunk_id",
        "title",
        "breadcrumb",
        "source",
        "path",
        "score",
        "method",
        "relevance",
    ]

    with OUTPUT_FILE.open(
        "w",
        newline="",
        encoding="utf-8-sig",
    ) as csvfile:

        writer = csv.DictWriter(
            csvfile,
            fieldnames=fieldnames,
        )

        writer.writeheader()
        writer.writerows(all_results)

    print()
    print("=" * 75)
    print("EVALUATION EXPORT COMPLETED")
    print("=" * 75)

    print(f"Queries evaluated: {len(BENCHMARK_QUERIES)}")
    print(f"Total results: {len(all_results)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
