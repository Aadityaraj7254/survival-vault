from __future__ import annotations

from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer


MODEL_NAME = "BAAI/bge-small-en-v1.5"

EMBEDDING_DIMENSIONS = 384

QUERY_PREFIX = (
    "Represent this sentence for searching relevant passages: "
)


@lru_cache(maxsize=1)
def get_embedding_model() -> SentenceTransformer:
    """
    Load the embedding model once and reuse it.
    """

    return SentenceTransformer(MODEL_NAME)


def embed_documents(
    texts: list[str],
    batch_size: int = 32,
) -> np.ndarray:
    """
    Generate embeddings for document chunks.

    Documents do not use the query prefix.
    """

    if not texts:
        return np.empty(
            (0, EMBEDDING_DIMENSIONS),
            dtype=np.float32,
        )

    model = get_embedding_model()

    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embeddings = np.asarray(
        embeddings,
        dtype=np.float32,
    )

    if embeddings.shape[1] != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Expected {EMBEDDING_DIMENSIONS} dimensions, "
            f"received {embeddings.shape[1]}"
        )

    return embeddings


def embed_query(query: str) -> np.ndarray:
    """
    Generate an embedding for a search query.
    """

    query = query.strip()

    if not query:
        raise ValueError("Query cannot be empty.")

    model = get_embedding_model()

    embedding = model.encode(
        QUERY_PREFIX + query,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    embedding = np.asarray(
        embedding,
        dtype=np.float32,
    )

    if embedding.shape != (EMBEDDING_DIMENSIONS,):
        raise ValueError(
            f"Unexpected query embedding shape: {embedding.shape}"
        )

    return embedding


def embedding_to_bytes(
    embedding: np.ndarray,
) -> bytes:
    """
    Convert an embedding to float32 bytes for sqlite-vec.
    """

    embedding = np.asarray(
        embedding,
        dtype=np.float32,
    )

    if embedding.shape != (EMBEDDING_DIMENSIONS,):
        raise ValueError(
            f"Expected vector shape ({EMBEDDING_DIMENSIONS},), "
            f"received {embedding.shape}"
        )

    return embedding.tobytes()