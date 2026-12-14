
from vault.retrieval.retrieve import retrieve


def main():
    print("=" * 75)
    print("SURVIVAL VAULT - CROSS ENCODER RERANKER TEST")
    print("=" * 75)

    query = "How do I replace a laptop speaker?"

    print(f"\nQuery: {query}")
    print("Domain: repair")
    print("\nRunning retrieval with reranking...\n")

    results = retrieve(
        query=query,
        domain="repair",
        k=5,
    )

    if not results:
        raise RuntimeError("No results returned.")

    for rank, chunk in enumerate(results, start=1):
        print("-" * 75)
        print(f"Rank: {rank}")
        print(f"Title: {chunk.title}")
        print(f"Source: {chunk.source}")
        print(f"Original RRF score: {chunk.score:.6f}")
        print(f"Rerank score: {chunk.rerank_score:.6f}")
        print(f"Method: {chunk.method}")
        print(f"Chunk ID: {chunk.id}")

    print("\n" + "=" * 75)
    print("RERANKER TEST PASSED")
    print("=" * 75)


if __name__ == "__main__":
    main()
