
from __future__ import annotations

import argparse

from vault.generation.answer import answer_question


def main():

    parser = argparse.ArgumentParser(
        description="Ask Survival Vault a question."
    )

    parser.add_argument(
        "--query",
        required=True,
        help="Question to ask.",
    )

    parser.add_argument(
        "--domain",
        choices=["medical", "repair", "all"],
        default="all",
    )

    parser.add_argument(
        "--k",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--model",
        default="qwen2.5:3b",
    )

    args = parser.parse_args()

    domain = (
        None
        if args.domain == "all"
        else args.domain
    )

    result = answer_question(
        query=args.query,
        domain=domain,
        k=args.k,
        model=args.model,
    )

    print("\n" + "=" * 75)
    print("SURVIVAL VAULT ANSWER")
    print("=" * 75)

    print("\nQUESTION:")
    print(result.query)

    print("\nANSWER:")
    print(result.answer)

    print("\n" + "-" * 75)
    print("SOURCES")
    print("-" * 75)

    for source in result.sources:
        print(f"\n[{source.citation_id}] {source.title}")
        print(f"Source: {source.source}")
        print(f"Domain: {source.domain}")
        print(f"Article path: {source.path}")
        print(f"Chunk ID: {source.chunk_id}")
        print(f"License: {source.license}")

    print("\n" + "-" * 75)
    print("GENERATION INFORMATION")
    print("-" * 75)

    print(f"Model: {result.model}")
    print(f"Context chunks: {result.context_chunks}")
    print(f"Estimated context tokens: {result.estimated_context_tokens}")
    print(f"Citations used: {result.citations_used}")
    print(f"Invalid citations: {result.invalid_citations}")

    if result.invalid_citations:
        print(
            "\nWARNING: The model produced citation IDs "
            "that were not present in the supplied context."
        )


if __name__ == "__main__":
    main()
