import os
from functools import lru_cache
from typing import Iterable, List

from sentence_transformers import SentenceTransformer


EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME",
    "sentence-transformers/all-MiniLM-L6-v2",
)


@lru_cache(maxsize=1)
def get_embedder() -> SentenceTransformer:
    """
    Load the embedding model once and reuse it for all requests.
    """
    return SentenceTransformer(EMBEDDING_MODEL_NAME)


def embed_texts(texts: Iterable[str]) -> List[List[float]]:
    """
    Convert a collection of text values into normalized embedding vectors.
    """
    cleaned_texts = [
        str(text).strip()
        for text in texts
        if str(text).strip()
    ]

    if not cleaned_texts:
        return []

    embeddings = get_embedder().encode(
        cleaned_texts,
        batch_size=32,
        show_progress_bar=False,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )

    return embeddings.tolist()