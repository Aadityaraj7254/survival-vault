
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Any


@dataclass
class ContextSource:
    """Source information associated with a context passage."""

    citation_id: str
    chunk_id: str
    title: str
    source: str
    path: str
    domain: str
    license: str


@dataclass
class AssembledContext:
    """Final context package supplied to the language model."""

    context_text: str
    sources: list[ContextSource]
    included_chunks: int
    removed_duplicates: int
    omitted_chunks: int
    estimated_tokens: int


def normalize_text(text: str) -> str:
    """Normalize text for duplicate detection."""

    text = text.lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def estimate_tokens(text: str) -> int:
    """
    Approximate token count.

    This is a conservative character-based estimate,
    not an exact tokenizer count.
    """

    return max(1, len(text) // 4)


def get_text_hash(text: str) -> str:
    """Generate a stable hash for duplicate detection."""

    normalized = normalize_text(text)

    return hashlib.sha256(
        normalized.encode("utf-8")
    ).hexdigest()


def assemble_context(
    results: list[Any],
    max_chunks: int = 8,
    max_context_chars: int = 18000,
    max_chunk_chars: int = 3000,
) -> AssembledContext:
    """
    Build an LLM-ready context from retrieved passages.

    Results should already be sorted by relevance.
    """

    if max_chunks < 1:
        raise ValueError("max_chunks must be at least 1.")

    if max_context_chars < 1:
        raise ValueError("max_context_chars must be positive.")

    if max_chunk_chars < 1:
        raise ValueError("max_chunk_chars must be positive.")

    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()

    selected = []
    removed_duplicates = 0

    # Remove duplicate IDs and identical passage text.
    for chunk in results:

        chunk_id = str(chunk.id)
        text = (chunk.text or "").strip()

        if not text:
            continue

        text_hash = get_text_hash(text)

        if chunk_id in seen_ids or text_hash in seen_hashes:
            removed_duplicates += 1
            continue

        seen_ids.add(chunk_id)
        seen_hashes.add(text_hash)

        selected.append(chunk)

    context_parts = []
    sources = []

    current_length = 0
    omitted_chunks = 0

    for chunk in selected:

        if len(sources) >= max_chunks:
            omitted_chunks += 1
            continue

        citation_id = f"S{len(sources) + 1}"

        title = chunk.title or "Untitled"
        breadcrumb = chunk.breadcrumb or ""
        text = (chunk.text or "").strip()

        text = text[:max_chunk_chars]

        passage = (
            f"[{citation_id}]\n"
            f"Title: {title}\n"
            f"Section: {breadcrumb}\n"
            f"Domain: {chunk.domain}\n"
            f"Content:\n{text}\n"
        )

        separator_length = 2 if context_parts else 0

        if (
            current_length
            + separator_length
            + len(passage)
            > max_context_chars
        ):
            omitted_chunks += 1
            continue

        context_parts.append(passage)
        current_length += separator_length + len(passage)

        sources.append(
            ContextSource(
                citation_id=citation_id,
                chunk_id=chunk.id,
                title=title,
                source=chunk.source,
                path=chunk.path,
                domain=chunk.domain,
                license=chunk.license,
            )
        )

    context_text = "\n\n".join(context_parts)

    return AssembledContext(
        context_text=context_text,
        sources=sources,
        included_chunks=len(sources),
        removed_duplicates=removed_duplicates,
        omitted_chunks=omitted_chunks,
        estimated_tokens=estimate_tokens(context_text),
    )
