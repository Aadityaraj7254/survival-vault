
from vault.retrieval.retrieve import retrieve


def main():
    query = "How do I replace a laptop speaker?"

    print("=" * 75)
    print("SURVIVAL VAULT - PUBLIC RETRIEVAL API TEST")
    print("=" * 75)

    print(f"\nQuery: {query}")
    print("Domain: repair")
    print("Top K: 5")

    results = retrieve(
        query=query,
        domain="repair",
        k=5,
    )

    print(f"\nResults returned: {len(results)}")

    if not results:
        raise RuntimeError("Retrieval returned no results.")

    for index, result in enumerate(results, start=1):
        print("\n" + "-" * 75)
        print(f"[{index}] {result.title}")
        print(f"ID: {result.id}")
        print(f"Domain: {result.domain}")
        print(f"Source: {result.source}")
        print(f"Method: {result.method}")
        print(f"RRF score: {result.score:.6f}")
        print(f"Keyword rank: {result.keyword_rank}")
        print(f"Vector rank: {result.vector_rank}")
        print(f"Breadcrumb: {result.breadcrumb}")

        print("\nText:")
        print(result.text[:700])

        if result.domain != "repair":
            raise RuntimeError(
                f"Domain filter failed for {result.id}"
            )

    print("\n" + "=" * 75)
    print("PUBLIC RETRIEVAL API TEST PASSED")
    print("=" * 75)


if __name__ == "__main__":
    main()
