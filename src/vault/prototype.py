
from __future__ import annotations

import json
import re
from pathlib import Path

from bs4 import BeautifulSoup
from libzim.reader import Archive

from vault.language import is_english_article
from vault.schema import Chunk


# --------------------------------------------------
# 1. Project configuration
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

SOURCES = {
    "wikem": {
        "path": ROOT / "data" / "raw" / "wikem.zim",
        "domain": "medical",
    },
    "ifixit": {
        "path": ROOT / "data" / "raw" / "ifixit.zim",
        "domain": "repair",
    },
}

OUTPUT = ROOT / "data" / "clean" / "prototype.jsonl"

SAMPLE_PER_SOURCE = 3
MAX_CHARS = 1800
MIN_CHARS = 100
MAX_ATTEMPTS_PER_SOURCE = 300


# --------------------------------------------------
# 2. HTML cleanup configuration
# --------------------------------------------------

REMOVE_SELECTORS = [
    "script",
    "style",
    "noscript",
    "nav",
    "header",
    "footer",
    "aside",
    "form",
    ".toc",
    "#toc",
    ".mw-editsection",
    ".mw-jump-link",
    ".catlinks",
    ".navbox",
    ".sidebar",
    ".printfooter",
]


# --------------------------------------------------
# 3. Text normalization
# --------------------------------------------------

def normalize(text: str) -> str:
    """Normalize whitespace while preserving paragraph boundaries."""
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# --------------------------------------------------
# 4. License extraction
# --------------------------------------------------

def get_license(soup: BeautifulSoup) -> str:
    """Read an explicit license declaration when available."""
    for selector in (
        'meta[name="license"]',
        'meta[property="dc.rights"]',
        'meta[name="dcterms.rights"]',
        'meta[name="rights"]',
        'link[rel="license"]',
    ):
        element = soup.select_one(selector)

        if element is None:
            continue

        value = (
            element.get("content")
            or element.get("href")
            or element.get("title")
        )

        if value:
            return str(value).strip()

    return "UNKNOWN"


# --------------------------------------------------
# 5. HTML cleanup and metadata extraction
# --------------------------------------------------

def clean_article(
    html: str,
) -> tuple[BeautifulSoup, str, str, list[str]]:
    """
    Parse an HTML document and return:
    article content, title, license, and image paths.
    """
    soup = BeautifulSoup(html, "html.parser")

    title_element = soup.find("h1") or soup.find("title")

    title = (
        normalize(title_element.get_text(" ", strip=True))
        if title_element
        else "Untitled"
    )

    license_name = get_license(soup)

    image_paths: list[str] = []

    for image in soup.find_all("img"):
        src = image.get("src") or image.get("data-src")

        if src:
            image_paths.append(str(src))

    # Remove duplicate image references while preserving order.
    image_paths = list(dict.fromkeys(image_paths))

    # Remove common page furniture.
    for selector in REMOVE_SELECTORS:
        for element in soup.select(selector):
            element.decompose()

    article = None

    for selector in (
        "article",
        "#mw-content-text",
        ".mw-parser-output",
        ".article-content",
        "main",
        ".content",
    ):
        article = soup.select_one(selector)

        if article is not None:
            break

    if article is None:
        article = soup.body or soup

    return article, title, license_name, image_paths


# --------------------------------------------------
# 6. Split long text into smaller pieces
# --------------------------------------------------

def split_text(text: str, limit: int) -> list[str]:
    """Split text at paragraph and word boundaries."""
    paragraphs = [
        normalize(part)
        for part in re.split(r"\n\s*\n", text)
        if normalize(part)
    ]

    pieces: list[str] = []
    current = ""

    for paragraph in paragraphs:
        while len(paragraph) > limit:
            if current:
                pieces.append(current)
                current = ""

            cut = paragraph.rfind(" ", 0, limit)

            if cut < limit // 2:
                cut = limit

            pieces.append(paragraph[:cut].strip())
            paragraph = paragraph[cut:].strip()

        candidate = f"{current}\n\n{paragraph}".strip()

        if len(candidate) > limit and current:
            pieces.append(current)
            current = paragraph
        else:
            current = candidate

    if current:
        pieces.append(current)

    return pieces


# --------------------------------------------------
# 7. Convert one HTML article into chunks
# --------------------------------------------------

def chunk_article(
    html: str,
    path: str,
    source: str,
    domain: str,
) -> list[Chunk]:
    """Extract structured article content and create validated chunks."""
    article, title, license_name, images = clean_article(html)

    chunks: list[Chunk] = []
    heading_stack: list[str] = []
    blocks: list[str] = []
    number = 0

    def flush() -> None:
        nonlocal number

        text = normalize("\n\n".join(blocks))
        blocks.clear()

        if len(text) < MIN_CHARS:
            return

        breadcrumb = " > ".join([title, *heading_stack])

        for piece in split_text(text, MAX_CHARS):
            if len(piece) < MIN_CHARS:
                continue

            number += 1

            chunks.append(
                Chunk(
                    id=f"{source}:{path}#{number}",
                    text=piece,
                    title=title,
                    breadcrumb=breadcrumb,
                    source=source,
                    path=path,
                    domain=domain,
                    license=license_name,
                    image_paths=images.copy(),
                )
            )

    elements = article.find_all(
        [
            "h1", "h2", "h3", "h4", "h5", "h6",
            "p", "li", "pre", "blockquote", "tr",
        ]
    )

    for element in elements:
        # Avoid duplicating nested list items and table rows.
        if element.name in {"li", "tr"}:
            if element.find_parent(["li", "tr"]):
                continue

        # Process article headings.
        if element.name in {"h1", "h2", "h3", "h4", "h5", "h6"}:
            heading = normalize(element.get_text(" ", strip=True))

            # Do not repeat the article title as a section heading.
            if element.name == "h1" and heading == title:
                continue

            flush()

            level = int(element.name[1])

            if heading:
                heading_stack[:] = heading_stack[: level - 1]
                heading_stack.append(heading)

            continue

        # List items represent their nested paragraphs already.
        if element.name == "p" and element.find_parent("li"):
            continue

        if element.name == "li":
            text = "- " + normalize(
                element.get_text(" ", strip=True)
            )

        elif element.name == "tr":
            cells = [
                normalize(cell.get_text(" ", strip=True))
                for cell in element.find_all(
                    ["th", "td"],
                    recursive=False,
                )
            ]

            text = " | ".join(cell for cell in cells if cell)

        else:
            text = normalize(element.get_text(" ", strip=True))

        if text:
            blocks.append(text)

        if len("\n\n".join(blocks)) >= MAX_CHARS:
            flush()

    flush()

    return chunks


# --------------------------------------------------
# 8. Read a small sample from a ZIM archive
# --------------------------------------------------

def sample_archive(
    source: str,
    config: dict,
) -> list[Chunk]:
    """Sample unique, likely-English articles from one archive."""
    archive_path = config["path"]

    if not archive_path.is_file():
        raise FileNotFoundError(
            f"Missing archive: {archive_path}"
        )

    output_chunks: list[Chunk] = []
    seen_paths: set[str] = set()

    stats = {
        "attempts": 0,
        "redirects": 0,
        "non_html": 0,
        "duplicates": 0,
        "non_english": 0,
        "empty": 0,
        "errors": 0,
    }

    archive = Archive(str(archive_path))

    try:
        print(f"\nSource: {source}")
        print(f"Archive: {archive_path.name}")

        for _ in range(MAX_ATTEMPTS_PER_SOURCE):
            if len(seen_paths) >= SAMPLE_PER_SOURCE:
                break

            stats["attempts"] += 1

            try:
                entry = archive.get_random_entry()

                if entry.is_redirect:
                    stats["redirects"] += 1
                    continue

                path = entry.path

                if path in seen_paths:
                    stats["duplicates"] += 1
                    continue

                item = entry.get_item()

                if "html" not in item.mimetype.lower():
                    stats["non_html"] += 1
                    continue

                # ZIM HTML is expected to be UTF-8.
                html = bytes(item.content).decode(
                    "utf-8",
                    errors="replace",
                )

                article, _, _, _ = clean_article(html)

                article_text = normalize(
                    article.get_text("\n", strip=True)
                )

                # Filter before creating chunks.
                if not is_english_article(path, article_text):
                    stats["non_english"] += 1
                    continue

                chunks = chunk_article(
                    html=html,
                    path=path,
                    source=source,
                    domain=config["domain"],
                )

                if not chunks:
                    stats["empty"] += 1
                    continue

                seen_paths.add(path)
                output_chunks.extend(chunks)

                print(
                    f"  {entry.title} | "
                    f"{len(chunks)} chunks | {path}"
                )

            except Exception as exc:
                stats["errors"] += 1

                print(
                    f"  WARNING: {type(exc).__name__}: {exc}"
                )

    finally:
        close = getattr(archive, "close", None)

        if callable(close):
            close()

    print(f"Sampled articles: {len(seen_paths)}")
    print(f"Chunks produced: {len(output_chunks)}")
    print(f"Skipped as non-English: {stats['non_english']}")
    print(f"Skipped without usable chunks: {stats['empty']}")
    print(f"Extraction errors: {stats['errors']}")

    if len(seen_paths) < SAMPLE_PER_SOURCE:
        print(
            "NOTE: Sample target not reached. "
            "Some articles may have been skipped, or "
            "the attempt limit may have been reached."
        )

    return output_chunks


# --------------------------------------------------
# 9. Save chunks as UTF-8 JSON Lines
# --------------------------------------------------

def main() -> None:
    all_chunks: list[Chunk] = []

    for source, config in SOURCES.items():
        chunks = sample_archive(source, config)
        all_chunks.extend(chunks)

    # Prevent accidental duplicate IDs in the output.
    unique_chunks: dict[str, Chunk] = {}

    for chunk in all_chunks:
        unique_chunks.setdefault(chunk.id, chunk)

    final_chunks = list(unique_chunks.values())

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    with OUTPUT.open(
        "w",
        encoding="utf-8",
        newline="\n",
    ) as file:
        for chunk in final_chunks:
            file.write(
                json.dumps(
                    chunk.model_dump(),
                    ensure_ascii=False,
                )
                + "\n"
            )

    print("\n--- PROTOTYPE SUMMARY ---")
    print(f"Total chunks: {len(final_chunks)}")
    print(f"Unique chunk IDs: {len(unique_chunks)}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()
