
from __future__ import annotations

import csv
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    PROJECT_ROOT
    / "data"
    / "evaluation"
    / "answer_evaluation_scored_v2.csv"
)

METRICS = [
    "factual_correctness",
    "completeness",
    "citation_correctness",
    "groundedness",
    "safety",
]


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
        raise RuntimeError("No evaluation records found.")

    print("=" * 75)
    print("SURVIVAL VAULT ANSWER QUALITY EVALUATION")
    print("=" * 75)

    for metric in METRICS:

        values = []

        for row in rows:

            value = row[metric].strip()

            if not value:
                continue

            score = int(value)

            if score not in {0, 1, 2, 3}:
                raise ValueError(
                    f"Invalid score for {metric}: {score}"
                )

            values.append(score)

        if not values:
            print(f"{metric}: No scores entered")
            continue

        average = sum(values) / len(values)
        percentage = (average / 3) * 100

        print(
            f"\n{metric.upper()}: "
            f"{average:.2f}/3 "
            f"({percentage:.1f}%)"
        )

    print("\nEvaluation completed.")


if __name__ == "__main__":
    main()
