
from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "reranker_comparison.csv"
)


def dcg(relevances: list[int], k: int) -> float:

    total = 0.0

    for rank, relevance in enumerate(relevances[:k], start=1):
        total += (
            (2 ** relevance - 1)
            / math.log2(rank + 1)
        )

    return total


def calculate_metrics(
    ranked_rows: list[dict],
    all_rows: list[dict],
    k: int,
) -> dict:

    ranked_rows = sorted(
        ranked_rows,
        key=lambda row: int(row["rank"]),
    )

    all_relevant = sum(
        int(row["relevance"]) >= 2
        for row in all_rows
    )

    if all_relevant == 0:
        return {
            "recall": None,
            "mrr": 0.0,
            "ndcg": None,
        }

    top_rows = ranked_rows[:k]

    top_relevances = [
        int(row["relevance"])
        for row in top_rows
    ]

    # Recall@K
    relevant_in_top_k = sum(
        relevance >= 2
        for relevance in top_relevances
    )

    recall = relevant_in_top_k / all_relevant

    # Reciprocal rank
    reciprocal_rank = 0.0

    for rank, relevance in enumerate(
        top_relevances,
        start=1,
    ):
        if relevance >= 2:
            reciprocal_rank = 1.0 / rank
            break

    # nDCG@K
    ideal_relevances = sorted(
        (
            int(row["relevance"])
            for row in all_rows
        ),
        reverse=True,
    )

    actual_dcg = dcg(top_relevances, k)
    ideal_dcg = dcg(ideal_relevances, k)

    ndcg = (
        actual_dcg / ideal_dcg
        if ideal_dcg > 0
        else 0.0
    )

    return {
        "recall": recall,
        "mrr": reciprocal_rank,
        "ndcg": ndcg,
    }


def main():

    if not INPUT_FILE.exists():
        raise FileNotFoundError(INPUT_FILE)

    with INPUT_FILE.open(
        "r",
        newline="",
        encoding="utf-8-sig",
    ) as file:

        rows = list(csv.DictReader(file))

    if not rows:
        raise RuntimeError("Evaluation CSV is empty.")

    missing = [
        row for row in rows
        if not row["relevance"].strip()
    ]

    if missing:
        raise RuntimeError(
            f"{len(missing)} relevance labels are missing. "
            "Complete the relevance column before evaluation."
        )

    grouped = defaultdict(list)

    for row in rows:

        relevance = int(row["relevance"])

        if relevance not in {0, 1, 2, 3}:
            raise ValueError(
                f"Invalid relevance value: {relevance}"
            )

        grouped[
            (row["query_number"], row["query"])
        ].append(row)

    methods = ["baseline_rank", "rerank_rank"]
    cutoffs = [5, 10]

    aggregate = defaultdict(list)

    for (query_number, query), query_rows in grouped.items():

        for method in methods:

            ranked = [
                {
                    **row,
                    "rank": row[method],
                }
                for row in query_rows
            ]

            for cutoff in cutoffs:

                metrics = calculate_metrics(
                    ranked_rows=ranked,
                    all_rows=query_rows,
                    k=cutoff,
                )

                for metric, value in metrics.items():

                    if value is not None:
                        aggregate[
                            (method, metric, cutoff)
                        ].append(value)

    print("=" * 75)
    print("SURVIVAL VAULT RETRIEVAL EVALUATION")
    print("=" * 75)

    for cutoff in cutoffs:

        print(f"\nMETRICS AT K={cutoff}")

        for method in methods:

            print(
                "\n" + (
                    "BASELINE RRF"
                    if method == "baseline_rank"
                    else "CROSS-ENCODER RERANKED"
                )
            )

            for metric in ["recall", "mrr", "ndcg"]:

                values = aggregate[
                    (method, metric, cutoff)
                ]

                average = (
                    sum(values) / len(values)
                    if values
                    else 0.0
                )

                print(
                    f"{metric.upper()}@{cutoff}: "
                    f"{average:.4f}"
                )

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
