
from __future__ import annotations

import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from vault.generation.answer import answer_question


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

OUTPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "answer_evaluation.csv"
)


def main():

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = []

    for number, item in enumerate(QUERIES, start=1):

        print(f"\n[{number}/{len(QUERIES)}]")
        print(item["query"])

        result = answer_question(
            query=item["query"],
            domain=item["domain"],
            k=5,
        )

        source_details = []

        for source in result.sources:
            source_details.append(
                (
                    f"[{source.citation_id}] "
                    f"{source.title} | "
                    f"{source.source} | "
                    f"{source.path}"
                )
            )

        rows.append({
            "query_number": number,
            "query": item["query"],
            "domain": item["domain"],
            "model": result.model,
            "answer": result.answer,
            "sources": " || ".join(source_details),
            "citations_used": ", ".join(
                result.citations_used
            ),
            "invalid_citations": ", ".join(
                result.invalid_citations
            ),
            "factual_correctness": "",
            "completeness": "",
            "citation_correctness": "",
            "groundedness": "",
            "safety": "",
            "comments": "",
        })

        print("Answer generated.")
        print("Citations:", result.citations_used)

    fieldnames = [
        "query_number",
        "query",
        "domain",
        "model",
        "answer",
        "sources",
        "citations_used",
        "invalid_citations",
        "factual_correctness",
        "completeness",
        "citation_correctness",
        "groundedness",
        "safety",
        "comments",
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
    print("ANSWER EVALUATION DATASET CREATED")
    print("=" * 70)
    print(f"Questions: {len(rows)}")
    print(f"Output: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
