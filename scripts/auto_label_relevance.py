
from __future__ import annotations

import argparse
import csv
import json
import re
import shutil
import sqlite3
import time
import urllib.error
import urllib.request

from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

CSV_PATH = (
    ROOT / "data" / "evaluation" / "reranker_comparison.csv"
)

DB_PATH = (
    ROOT / "data" / "index" / "vault.sqlite"
)

OLLAMA_URL = "http://localhost:11434/api/chat"

DEFAULT_MODEL = "qwen2.5:3b"

DEFAULT_TIMEOUT = 240

MAX_CHUNK_CHARS = 3500


# ============================================================
# CSV FUNCTIONS
# ============================================================

def read_csv(
    path: Path,
) -> tuple[list[dict[str, str]], list[str]]:

    if not path.exists():
        raise FileNotFoundError(
            f"Evaluation CSV not found: {path}"
        )

    with path.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:

        reader = csv.DictReader(file)

        if not reader.fieldnames:
            raise RuntimeError(
                "Evaluation CSV has no header."
            )

        fieldnames = list(reader.fieldnames)
        rows = list(reader)

    return rows, fieldnames


def write_csv_atomic(
    path: Path,
    rows: list[dict[str, str]],
    fieldnames: list[str],
) -> None:

    temp_path = path.with_name(
        path.stem + ".tmp" + path.suffix
    )

    try:
        with temp_path.open(
            "w",
            encoding="utf-8-sig",
            newline="",
        ) as file:

            writer = csv.DictWriter(
                file,
                fieldnames=fieldnames,
                extrasaction="ignore",
            )

            writer.writeheader()
            writer.writerows(rows)

        temp_path.replace(path)

    except PermissionError as exc:
        raise PermissionError(
            "Windows cannot replace the evaluation CSV. "
            "Close Excel or any application using the CSV "
            "and temporarily pause OneDrive synchronization."
        ) from exc


def is_blank(value: Any) -> bool:

    return (
        value is None
        or str(value).strip() == ""
    )


def ensure_column(
    rows: list[dict[str, str]],
    fieldnames: list[str],
    column: str,
) -> None:

    if column not in fieldnames:
        fieldnames.append(column)

    for row in rows:
        row.setdefault(column, "")


# ============================================================
# DATABASE FUNCTIONS
# ============================================================

def fetch_chunk(
    connection: sqlite3.Connection,
    chunk_id: str,
) -> dict[str, str] | None:

    result = connection.execute(
        """
        SELECT
            id,
            text,
            title,
            breadcrumb,
            domain
        FROM chunks
        WHERE id = ?
        LIMIT 1
        """,
        (chunk_id,),
    ).fetchone()

    if result is None:
        return None

    return {
        "chunk_id": str(result["id"]),
        "text": str(result["text"] or ""),
        "title": str(result["title"] or ""),
        "breadcrumb": str(result["breadcrumb"] or ""),
        "domain": str(result["domain"] or ""),
    }


def connect_database() -> sqlite3.Connection:

    if not DB_PATH.exists():
        raise FileNotFoundError(
            f"SQLite database not found: {DB_PATH}"
        )

    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row

    columns = {
        row["name"]
        for row in connection.execute(
            "PRAGMA table_info(chunks)"
        ).fetchall()
    }

    required = {
        "id",
        "text",
        "title",
        "breadcrumb",
        "domain",
    }

    if not required.issubset(columns):
        connection.close()

        raise RuntimeError(
            "Unexpected chunks table schema. "
            f"Missing columns: {required - columns}"
        )

    return connection


# ============================================================
# OLLAMA STRUCTURED OUTPUT SCHEMA
# ============================================================

JUDGMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "judgments": {
            "type": "array",
            "minItems": 1,
            "maxItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "chunk_id": {
                        "type": "string"
                    },
                    "relevance": {
                        "type": "integer",
                        "enum": [0, 1, 2, 3],
                    },
                    "reason": {
                        "type": "string"
                    },
                },
                "required": [
                    "chunk_id",
                    "relevance",
                    "reason",
                ],
                "additionalProperties": False,
            },
        }
    },
    "required": ["judgments"],
    "additionalProperties": False,
}


# ============================================================
# OLLAMA REQUEST
# ============================================================

def call_ollama(
    model: str,
    query: str,
    candidate: dict[str, str],
    timeout: int,
) -> str:

    chunk_id = candidate["chunk_id"]

    prompt = f"""
You are evaluating the relevance of a knowledge-base passage.

USER QUESTION:
{query}

CHUNK ID:
{chunk_id}

TITLE:
{candidate['title']}

BREADCRUMB:
{candidate['breadcrumb']}

DOMAIN:
{candidate['domain']}

PASSAGE:
{candidate['text']}

Assign exactly one relevance score.

SCORING:

3 = Directly answers the user's question.
2 = Contains highly relevant supporting information.
1 = Related to the topic but not sufficiently useful.
0 = Irrelevant to the question.

EVALUATION RULES:

1. Judge the actual information in the passage.
2. Do not rely only on matching keywords.
3. A title mentioning the topic is not sufficient.
4. Judge this chunk independently.
5. Do not invent information.
6. Return the exact supplied chunk ID.
7. Return exactly one judgment.

Keep the reason short and specific.
"""

    payload = {
        "model": model,

        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a precise information retrieval "
                    "relevance evaluator. Follow the JSON schema."
                ),
            },
            {
                "role": "user",
                "content": prompt,
            },
        ],

        "stream": False,

        "format": JUDGMENT_SCHEMA,

        "options": {
            "temperature": 0,
            "num_ctx": 8192,
            "num_predict": 200,
        },
    }

    request = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json"
        },
        method="POST",
    )

    try:
        with urllib.request.urlopen(
            request,
            timeout=timeout,
        ) as response:

            response_data = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as exc:

        details = exc.read().decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(
            f"Ollama HTTP {exc.code}: {details}"
        ) from exc

    except urllib.error.URLError as exc:

        raise RuntimeError(
            f"Cannot connect to Ollama: {exc}"
        ) from exc

    except TimeoutError as exc:

        raise RuntimeError(
            "Ollama request timed out."
        ) from exc

    content = (
        response_data
        .get("message", {})
        .get("content", "")
    )

    if not content:
        raise RuntimeError(
            "Ollama returned an empty response."
        )

    return content


# ============================================================
# VALIDATE OLLAMA JUDGMENT
# ============================================================

def parse_judgment(
    response_text: str,
    expected_chunk_id: str,
) -> dict[str, Any]:

    text = response_text.strip()

    text = re.sub(
        r"^```(?:json)?\s*",
        "",
        text,
    )

    text = re.sub(
        r"\s*```$",
        "",
        text,
    )

    try:
        data = json.loads(text)

    except json.JSONDecodeError as exc:

        raise RuntimeError(
            f"Invalid JSON from Ollama: {exc}"
        ) from exc

    judgments = data.get("judgments")

    if not isinstance(judgments, list):
        raise RuntimeError(
            "Missing judgments array."
        )

    if len(judgments) != 1:
        raise RuntimeError(
            "Expected exactly one judgment."
        )

    item = judgments[0]

    if not isinstance(item, dict):
        raise RuntimeError(
            "Invalid judgment object."
        )

    returned_id = str(
        item.get("chunk_id", "")
    ).strip()

    if returned_id != expected_chunk_id:
        raise RuntimeError(
            f"Incorrect chunk ID returned: {returned_id}"
        )

    score = item.get("relevance")

    if (
        isinstance(score, bool)
        or not isinstance(score, int)
        or score not in (0, 1, 2, 3)
    ):
        raise RuntimeError(
            f"Invalid relevance score: {score}"
        )

    reason = str(
        item.get("reason", "")
    ).strip()

    if not reason:
        reason = "No explanation provided."

    return {
        "relevance": score,
        "reason": reason,
        "method": "ollama",
    }


# ============================================================
# HEURISTIC FALLBACK
# ============================================================

def heuristic_fallback(
    query: str,
    candidate: dict[str, str],
    failure_reason: str,
) -> dict[str, Any]:

    stop_words = {
        "how", "do", "i", "a", "an", "the",
        "is", "are", "to", "of", "in", "on",
        "for", "and", "or", "what", "should",
        "can", "when", "with", "my", "about",
        "does", "someone", "that", "safely",
        "this", "it", "be", "by", "from",
        "your", "their", "they", "which",
    }

    def tokenize(value: str) -> set[str]:

        words = re.findall(
            r"[a-z0-9]+",
            value.lower(),
        )

        return {
            word
            for word in words
            if len(word) > 2
            and word not in stop_words
        }

    query_terms = tokenize(query)

    title_terms = tokenize(
        candidate.get("title", "")
        + " "
        + candidate.get("breadcrumb", "")
    )

    text_terms = tokenize(
        candidate.get("text", "")
    )

    if not query_terms:

        score = 0

    else:

        title_overlap = (
            len(query_terms & title_terms)
            / len(query_terms)
        )

        text_overlap = (
            len(query_terms & text_terms)
            / len(query_terms)
        )

        weighted_overlap = (
            0.65 * title_overlap
            + 0.35 * text_overlap
        )

        if weighted_overlap >= 0.65:
            score = 3

        elif weighted_overlap >= 0.40:
            score = 2

        elif weighted_overlap >= 0.15:
            score = 1

        else:
            score = 0

    return {
        "relevance": score,

        "reason": (
            "HEURISTIC FALLBACK: "
            f"{failure_reason}. "
            "Score estimated using title, breadcrumb "
            "and passage keyword overlap. "
            "Not an LLM judgment."
        ),

        "method": "heuristic_fallback",
    }


# ============================================================
# EVALUATE ONE CHUNK
# ============================================================

def evaluate_chunk(
    model: str,
    query: str,
    candidate: dict[str, str],
    timeout: int,
) -> dict[str, Any]:

    try:

        response = call_ollama(
            model=model,
            query=query,
            candidate=candidate,
            timeout=timeout,
        )

        return parse_judgment(
            response_text=response,
            expected_chunk_id=candidate["chunk_id"],
        )

    except Exception as exc:

        print(
            f"      Ollama unavailable: {exc}"
        )

        return heuristic_fallback(
            query=query,
            candidate=candidate,
            failure_reason=str(exc),
        )


# ============================================================
# MAIN
# ============================================================

def main() -> None:

    parser = argparse.ArgumentParser(
        description=(
            "Automatically label retrieval relevance "
            "using local Ollama."
        )
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help=(
            "Accepted for compatibility. "
            "Each chunk is evaluated individually."
        ),
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-evaluate existing labels.",
    )

    args = parser.parse_args()

    print("=" * 70)
    print("SURVIVAL VAULT - AUTOMATIC RELEVANCE LABELING")
    print("=" * 70)

    rows, fieldnames = read_csv(CSV_PATH)

    chunk_id_column = (
        "chunk_id"
        if "chunk_id" in fieldnames
        else "id"
    )

    required_columns = {
        "query",
        chunk_id_column,
    }

    missing_columns = (
        required_columns - set(fieldnames)
    )

    if missing_columns:
        raise RuntimeError(
            f"Missing CSV columns: {missing_columns}"
        )

    ensure_column(
        rows,
        fieldnames,
        "relevance",
    )

    ensure_column(
        rows,
        fieldnames,
        "judge_reason",
    )

    ensure_column(
        rows,
        fieldnames,
        "judge_method",
    )

    # --------------------------------------------------------
    # Backup original CSV
    # --------------------------------------------------------

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    backup_path = CSV_PATH.with_name(
        f"{CSV_PATH.stem}.backup_{timestamp}{CSV_PATH.suffix}"
    )

    shutil.copy2(
        CSV_PATH,
        backup_path,
    )

    print(f"CSV rows: {len(rows)}")
    print(f"Model: {args.model}")
    print("Evaluation mode: One chunk per request")
    print("Retry mechanism: Disabled")
    print(f"Backup: {backup_path.name}")

    # --------------------------------------------------------
    # Connect to database
    # --------------------------------------------------------

    connection = connect_database()

    try:

        # ----------------------------------------------------
        # Group pending rows by query and domain
        # ----------------------------------------------------

        groups = defaultdict(list)

        for index, row in enumerate(rows):

            if (
                not args.overwrite
                and not is_blank(row.get("relevance"))
            ):
                continue

            query = str(
                row.get("query", "")
            ).strip()

            chunk_id = str(
                row.get(chunk_id_column, "")
            ).strip()

            domain = str(
                row.get("domain", "")
            ).strip()

            if not query or not chunk_id:

                print(
                    f"Invalid CSV row {index + 2}; "
                    "assigning fallback."
                )

                rows[index]["relevance"] = "0"

                rows[index]["judge_reason"] = (
                    "Fallback: missing query or chunk ID."
                )

                rows[index]["judge_method"] = (
                    "invalid_csv_row"
                )

                continue

            groups[(query, domain)].append(index)

        total_pending = sum(
            len(indices)
            for indices in groups.values()
        )

        print(
            f"Pending judgments: {total_pending}"
        )

        if total_pending == 0:

            print(
                "No missing relevance labels found."
            )

            return

        # ----------------------------------------------------
        # Evaluation counters
        # ----------------------------------------------------

        completed = 0
        ollama_count = 0
        fallback_count = 0
        missing_chunk_count = 0

        # ----------------------------------------------------
        # Evaluate queries
        # ----------------------------------------------------

        for (query, domain), indices in groups.items():

            print("\n" + "-" * 70)

            print(f"Query: {query}")
            print(f"Domain: {domain or 'all'}")
            print(f"Chunks: {len(indices)}")

            for position, index in enumerate(
                indices,
                start=1,
            ):

                row = rows[index]

                chunk_id = str(
                    row[chunk_id_column]
                ).strip()

                print(
                    f"\n  Chunk {position}/{len(indices)}:"
                )

                print(f"  ID: {chunk_id}")

                # Fetch original passage from SQLite.
                candidate = fetch_chunk(
                    connection,
                    chunk_id,
                )

                if candidate is None:

                    missing_chunk_count += 1

                    candidate = {
                        "chunk_id": chunk_id,
                        "title": row.get("title", ""),
                        "breadcrumb": "",
                        "domain": domain,
                        "text": row.get("text", ""),
                    }

                    judgment = {
                        "relevance": 0,
                        "reason": (
                            "Chunk ID was not found in SQLite. "
                            "Unable to verify passage relevance."
                        ),
                        "method": "missing_chunk",
                    }

                else:

                    # Limit passage length.
                    candidate["text"] = (
                        candidate["text"][:MAX_CHUNK_CHARS]
                    )

                    judgment = evaluate_chunk(
                        model=args.model,
                        query=query,
                        candidate=candidate,
                        timeout=args.timeout,
                    )

                # Save judgment.
                row["relevance"] = str(
                    judgment["relevance"]
                )

                row["judge_reason"] = (
                    judgment["reason"]
                )

                row["judge_method"] = (
                    judgment["method"]
                )

                completed += 1

                if judgment["method"] == "ollama":

                    ollama_count += 1

                elif judgment["method"] == "heuristic_fallback":

                    fallback_count += 1

                # Save immediately after each chunk.
                write_csv_atomic(
                    CSV_PATH,
                    rows,
                    fieldnames,
                )

                print(
                    f"  Relevance: {judgment['relevance']}"
                )

                print(
                    f"  Method: {judgment['method']}"
                )

                print(
                    f"  Progress: {completed}/{total_pending}"
                )

                # Small pause to avoid overwhelming local Ollama.
                time.sleep(0.2)

        # ----------------------------------------------------
        # Final summary
        # ----------------------------------------------------

        remaining = sum(
            1
            for row in rows
            if is_blank(row.get("relevance"))
        )

        print("\n" + "=" * 70)
        print("AUTOMATIC LABELING SUMMARY")
        print("=" * 70)

        print(f"Successfully labeled: {completed}")

        print(f"Ollama judgments: {ollama_count}")

        print(f"Heuristic fallback labels: {fallback_count}")

        print(f"Missing database chunks: {missing_chunk_count}")

        print(f"Remaining blank labels: {remaining}")

        print(f"CSV: {CSV_PATH}")

        if remaining == 0:

            print("\nAll relevance labels are populated.")

        else:

            print(
                "\nSome rows remain blank. "
                "Check the CSV for invalid input rows."
            )

        print("\nJudgment quality warning:")

        print(
            "Heuristic fallback scores are not equivalent "
            "to LLM or human relevance judgments."
        )

    finally:

        connection.close()


if __name__ == "__main__":
    main()
