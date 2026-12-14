
from __future__ import annotations

import argparse
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

from libzim.reader import Archive

from vault.language import is_english_article
from vault.prototype import chunk_article, clean_article


ROOT = Path(__file__).resolve().parents[2]

SOURCES = {
    "wikem": {
        "archive": ROOT / "data" / "raw" / "wikem.zim",
        "domain": "medical",
    },
    "ifixit": {
        "archive": ROOT / "data" / "raw" / "ifixit.zim",
        "domain": "repair",
    },
}

OUTPUT_DIR = ROOT / "data" / "clean"
CHECKPOINT_DIR = ROOT / "data" / "processed" / "checkpoints"
LOG_DIR = ROOT / "data" / "processed" / "logs"

CHECKPOINT_INTERVAL = 100
MIN_ARTICLE_TEXT_LENGTH = 100


def save_checkpoint(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(".tmp")

    with temporary_path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)
        file.flush()
        os.fsync(file.fileno())

    last_error = None

    for attempt in range(5):
        try:
            os.replace(temporary_path, path)
            return
        except PermissionError as error:
            last_error = error
            time.sleep(1 + attempt)

    raise PermissionError(
        f"Cannot update checkpoint: {path}. "
        "Another process may be locking the file."
    ) from last_error


def load_checkpoint(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None

    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(f"Invalid checkpoint format: {path}")

    return data


def make_logger(source: str) -> logging.Logger:
    LOG_DIR.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(f"vault.full_extract.{source}")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    handler = logging.FileHandler(
        LOG_DIR / f"{source}_extract.log",
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    )
    logger.addHandler(handler)

    return logger


def process_source(
    source: str,
    reset: bool = False,
    limit: int | None = None,
) -> None:
    if source not in SOURCES:
        raise ValueError(f"Unknown source: {source}")

    if limit is not None and limit < 1:
        raise ValueError("--limit must be a positive integer.")

    config = SOURCES[source]
    archive_path: Path = config["archive"]
    domain: str = config["domain"]

    output_path = OUTPUT_DIR / f"{source}_chunks.jsonl"
    checkpoint_path = CHECKPOINT_DIR / f"{source}.json"
    logger = make_logger(source)

    if not archive_path.exists():
        raise FileNotFoundError(f"Archive not found: {archive_path}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

    if reset:
        for path in (output_path, checkpoint_path):
            if path.exists():
                path.unlink()
        print(f"[{source}] Existing output and checkpoint reset.")

    checkpoint = load_checkpoint(checkpoint_path)

    if checkpoint is not None and not output_path.exists():
        raise RuntimeError(
            f"Checkpoint exists but output is missing: {output_path}. "
            "Use --reset to start over."
        )

    archive = Archive(str(archive_path))

    try:
        total_entries = archive.entry_count
        target_entries = (
            min(total_entries, limit)
            if limit is not None
            else total_entries
        )

        print(f"\nSource: {source}")
        print(f"Archive: {archive_path}")
        print(f"Total user entries: {total_entries:,}")
        print(f"Entry range target: {target_entries:,}")
        print(f"Output: {output_path}")

        if checkpoint is None:
            next_entry_id = 0
            output_offset = 0
        else:
            if checkpoint.get("source") != source:
                raise RuntimeError("Checkpoint source does not match.")

            next_entry_id = int(checkpoint["next_entry_id"])
            output_offset = int(checkpoint["output_offset"])

        if not 0 <= next_entry_id <= total_entries:
            raise RuntimeError(
                f"Checkpoint entry ID is invalid: {next_entry_id}"
            )

        if output_offset < 0:
            raise RuntimeError(
                f"Checkpoint output offset is invalid: {output_offset}"
            )

        if next_entry_id > target_entries:
            print(
                "The saved checkpoint is beyond this run's limit. "
                "Nothing to process. Increase --limit or omit it to continue."
            )
            return

        mode = "r+b" if output_path.exists() else "w+b"

        with output_path.open(mode) as output_file:
            output_file.seek(0, os.SEEK_END)
            actual_size = output_file.tell()

            if output_offset > actual_size:
                raise RuntimeError(
                    "Checkpoint points beyond the output file. "
                    "Use --reset to rebuild this source."
                )

            # Discard data written after the most recent checkpoint.
            output_file.truncate(output_offset)
            output_file.seek(output_offset)

            processed = next_entry_id
            chunks_written = 0
            redirects_skipped = 0
            non_html_skipped = 0
            non_english_skipped = 0
            short_articles_skipped = 0
            errors = 0
            started_at = time.time()

            print(f"Resuming at entry ID: {next_entry_id:,}")

            while processed < target_entries:
                entry_id = processed

                try:
                    entry = archive._get_entry_by_id(entry_id)

                    if entry.is_redirect:
                        redirects_skipped += 1
                    else:
                        item = entry.get_item()
                        mime_type = str(item.mimetype).lower()

                        if "text/html" not in mime_type:
                            non_html_skipped += 1
                        else:
                            html = bytes(item.content).decode(
                                "utf-8",
                                errors="replace",
                            )

                            soup, title, license_name, image_paths = (
                                clean_article(html)
                            )
                            article_text = soup.get_text(
                                " ",
                                strip=True,
                            )

                            if len(article_text) < MIN_ARTICLE_TEXT_LENGTH:
                                short_articles_skipped += 1

                            elif not is_english_article(
                                entry.path,
                                article_text,
                            ):
                                non_english_skipped += 1

                            else:
                                chunks = chunk_article(
                                    html=html,
                                    path=entry.path,
                                    source=source,
                                    domain=domain,
                                )

                                for chunk in chunks:
                                    # Preserve source metadata on every chunk.
                                    chunk.title = title or chunk.title
                                    chunk.license = (
                                        license_name or "UNKNOWN"
                                    )
                                    chunk.image_paths = image_paths

                                    line = chunk.model_dump_json() + "\n"
                                    output_file.write(line.encode("utf-8"))
                                    chunks_written += 1

                except Exception:
                    errors += 1
                    logger.exception(
                        "Failed entry_id=%s", entry_id
                    )

                processed += 1

                if processed % CHECKPOINT_INTERVAL == 0:
                    output_file.flush()
                    os.fsync(output_file.fileno())

                    save_checkpoint(
                        checkpoint_path,
                        {
                            "source": source,
                            "next_entry_id": processed,
                            "output_offset": output_file.tell(),
                        },
                    )

                    elapsed = max(time.time() - started_at, 0.001)
                    rate = (processed - next_entry_id) / elapsed
                    percent = (
                        processed / target_entries * 100
                        if target_entries
                        else 100.0
                    )

                    print(
                        f"\r[{source}] {processed:,}/{target_entries:,} "
                        f"({percent:.1f}%) | "
                        f"{rate:.1f} entries/sec | "
                        f"chunks this run: {chunks_written:,}",
                        end="",
                        flush=True,
                    )

            output_file.flush()
            os.fsync(output_file.fileno())

            save_checkpoint(
                checkpoint_path,
                {
                    "source": source,
                    "next_entry_id": processed,
                    "output_offset": output_file.tell(),
                },
            )

        elapsed = max(time.time() - started_at, 0.001)

        print(f"\n\n[{source}] Run finished.")
        print(f"Entries processed this run: {processed - next_entry_id:,}")
        print(f"Next entry ID: {processed:,}")
        print(f"Chunks written this run: {chunks_written:,}")
        print(f"Redirects skipped: {redirects_skipped:,}")
        print(f"Non-HTML entries skipped: {non_html_skipped:,}")
        print(f"Non-English articles skipped: {non_english_skipped:,}")
        print(f"Short articles skipped: {short_articles_skipped:,}")
        print(f"Entry errors: {errors:,}")
        print(f"Elapsed time: {elapsed:.1f} seconds")
        print(f"Output: {output_path}")
        print(f"Checkpoint: {checkpoint_path}")
        print(f"Error log: {LOG_DIR / f'{source}_extract.log'}")

        if errors:
            print(
                "Some entries failed. Review the error log before "
                "considering this corpus complete."
            )

        if processed < total_entries:
            print(
                "More entries remain. Rerun without --limit to continue."
            )

    finally:
        close = getattr(archive, "close", None)
        if callable(close):
            close()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract and chunk articles from ZIM archives."
    )
    parser.add_argument(
        "--source",
        choices=["wikem", "ifixit", "all"],
        default="wikem",
        help="Archive to process.",
    )
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Delete existing output and checkpoint before processing.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Maximum entry ID range for a pilot run.",
    )

    args = parser.parse_args()
    sources = (
        ["wikem", "ifixit"]
        if args.source == "all"
        else [args.source]
    )

    for source in sources:
        process_source(
            source,
            reset=args.reset,
            limit=args.limit,
        )


if __name__ == "__main__":
    main()
