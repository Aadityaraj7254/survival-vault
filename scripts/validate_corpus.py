
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLEAN_DIR = PROJECT_ROOT / "data" / "clean"

REQUIRED_FIELDS = {
    "id",
    "text",
    "title",
    "breadcrumb",
    "source",
    "path",
    "domain",
    "license",
}

VALID_SOURCES = {"wikem", "ifixit"}
VALID_DOMAINS = {"medical", "repair"}

MIN_TEXT_LENGTH = 20
MAX_TEXT_LENGTH = 12000


def find_corpus_files(paths: list[str] | None) -> list[Path]:
    if paths:
        return [Path(p).resolve() for p in paths]

    return sorted(
        p for p in CLEAN_DIR.glob("*.jsonl")
        if p.name.lower() != "prototype.jsonl"
    )


def validate_corpus(files: list[Path]) -> bool:
    if not files:
        print("ERROR: No JSONL corpus files found.")
        return False

    seen_ids = set()
    source_counts = Counter()
    domain_counts = Counter()

    total = 0
    errors = 0
    warnings = 0
    empty_chunks = 0
    duplicate_ids = 0
    invalid_json = 0

    print("=" * 65)
    print("SURVIVAL VAULT - CORPUS VALIDATION")
    print("=" * 65)

    for file_path in files:
        print(f"\nChecking: {file_path.name}")

        if not file_path.exists():
            print(f"ERROR: File does not exist: {file_path}")
            errors += 1
            continue

        file_count = 0

        with file_path.open("r", encoding="utf-8-sig") as f:
            for line_number, line in enumerate(f, start=1):
                if not line.strip():
                    continue

                total += 1
                file_count += 1

                try:
                    chunk = json.loads(line)
                except json.JSONDecodeError as exc:
                    print(
                        f"ERROR: Invalid JSON at "
                        f"{file_path.name}:{line_number}: {exc}"
                    )
                    errors += 1
                    invalid_json += 1
                    continue

                if not isinstance(chunk, dict):
                    print(
                        f"ERROR: Expected JSON object at "
                        f"{file_path.name}:{line_number}"
                    )
                    errors += 1
                    continue

                missing = REQUIRED_FIELDS - chunk.keys()

                if missing:
                    print(
                        f"ERROR: Missing fields at "
                        f"{file_path.name}:{line_number}: "
                        f"{sorted(missing)}"
                    )
                    errors += 1
                    continue

                chunk_id = chunk["id"]
                text = chunk["text"]
                title = chunk["title"]
                source = chunk["source"]
                domain = chunk["domain"]

                if not isinstance(chunk_id, str) or not chunk_id.strip():
                    print(f"ERROR: Invalid ID at line {line_number}")
                    errors += 1
                    continue

                if chunk_id in seen_ids:
                    print(f"ERROR: Duplicate ID: {chunk_id}")
                    errors += 1
                    duplicate_ids += 1
                else:
                    seen_ids.add(chunk_id)

                if not isinstance(text, str) or not text.strip():
                    empty_chunks += 1
                    errors += 1
                    print(f"ERROR: Empty text: {chunk_id}")
                    continue

                if not isinstance(title, str) or not title.strip():
                    print(f"ERROR: Empty title: {chunk_id}")
                    errors += 1

                if not isinstance(source, str) or not source.strip():
                    print(f"ERROR: Empty source: {chunk_id}")
                    errors += 1
                elif source not in VALID_SOURCES:
                    print(
                        f"WARNING: Unknown source '{source}': {chunk_id}"
                    )
                    warnings += 1

                if not isinstance(domain, str) or not domain.strip():
                    print(f"ERROR: Empty domain: {chunk_id}")
                    errors += 1
                elif domain not in VALID_DOMAINS:
                    print(
                        f"WARNING: Unknown domain '{domain}': {chunk_id}"
                    )
                    warnings += 1

                if len(text) < MIN_TEXT_LENGTH:
                    print(
                        f"WARNING: Very short chunk "
                        f"({len(text)} chars): {chunk_id}"
                    )
                    warnings += 1

                if len(text) > MAX_TEXT_LENGTH:
                    print(
                        f"WARNING: Long chunk "
                        f"({len(text)} chars): {chunk_id}"
                    )
                    warnings += 1

                # Detect common UTF-8 decoding mistakes.
                if any(
                    marker in text
                    for marker in ("Ã", "Â", "â€", "ï»¿", "\ufffd")
                ):
                    print(
                        f"WARNING: Possible encoding corruption: "
                        f"{chunk_id}"
                    )
                    warnings += 1

                image_paths = chunk.get("image_paths", [])

                if not isinstance(image_paths, (list, str)):
                    print(
                        f"WARNING: Invalid image_paths: {chunk_id}"
                    )
                    warnings += 1

                source_counts[source] += 1
                domain_counts[domain] += 1

        print(f"Records checked: {file_count}")

    print("\n" + "=" * 65)
    print("VALIDATION SUMMARY")
    print("=" * 65)

    print(f"Total chunks:       {total}")
    print(f"Unique IDs:         {len(seen_ids)}")
    print(f"Empty chunks:       {empty_chunks}")
    print(f"Duplicate IDs:      {duplicate_ids}")
    print(f"Invalid JSON:       {invalid_json}")
    print(f"Errors:             {errors}")
    print(f"Warnings:           {warnings}")

    print("\nSources:")
    for source, count in sorted(source_counts.items()):
        print(f"  {source}: {count}")

    print("\nDomains:")
    for domain, count in sorted(domain_counts.items()):
        print(f"  {domain}: {count}")

    print("\n" + "=" * 65)

    if errors:
        print("RESULT: FAILED - Fix errors before indexing.")
        return False

    print("RESULT: PASSED - Corpus is ready for indexing.")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="Validate Survival Vault JSONL corpus."
    )

    parser.add_argument(
        "--input",
        action="append",
        help="JSONL file to validate. Can be supplied multiple times."
    )

    args = parser.parse_args()

    files = find_corpus_files(args.input)
    success = validate_corpus(files)

    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
