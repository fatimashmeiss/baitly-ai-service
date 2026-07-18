import os
from pathlib import Path
from typing import Any, Dict, List

import chromadb

from rag.embeddings import embed_texts


CHROMA_PERSIST_DIRECTORY = os.getenv(
    "CHROMA_PERSIST_DIRECTORY",
    "./chroma_persist",
)

CHROMA_COLLECTION_NAME = os.getenv(
    "CHROMA_COLLECTION_NAME",
    "baitly_knowledge",
)

_vector_db_client = None
_vector_db_collection = None


def get_vector_db_client():
    """
    Create and reuse a persistent local ChromaDB client.
    """
    global _vector_db_client

    if _vector_db_client is None:
        persist_path = Path(CHROMA_PERSIST_DIRECTORY)
        persist_path.mkdir(parents=True, exist_ok=True)

        _vector_db_client = chromadb.PersistentClient(
            path=str(persist_path)
        )

    return _vector_db_client


def get_db_collection():
    """
    Get or create the Baitly RAG collection.

    Embeddings are generated manually using SentenceTransformers,
    so no Chroma embedding function is attached to the collection.
    """
    global _vector_db_collection

    if _vector_db_collection is None:
        client = get_vector_db_client()

        _vector_db_collection = client.get_or_create_collection(
            name=CHROMA_COLLECTION_NAME,
            embedding_function=None,
            metadata={
                "description": (
                    "Baitly dorm, room, facility, review, "
                    "and website knowledge chunks"
                ),
            },
            configuration={
                "hnsw": {
                    "space": "cosine",
                }
            },
        )

    return _vector_db_collection


def reset_collection():
    """
    Delete the current collection and create a fresh empty collection.

    This is useful when dorm data changes and the complete RAG index
    must be rebuilt.
    """
    global _vector_db_collection

    client = get_vector_db_client()

    try:
        client.delete_collection(
            name=CHROMA_COLLECTION_NAME
        )
    except Exception:
        pass

    _vector_db_collection = client.create_collection(
        name=CHROMA_COLLECTION_NAME,
        embedding_function=None,
        metadata={
            "description": (
                "Baitly dorm, room, facility, review, "
                "and website knowledge chunks"
            ),
        },
        configuration={
            "hnsw": {
                "space": "cosine",
            }
        },
    )

    return _vector_db_collection


def validate_chunks(
    chunks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Remove incomplete chunks and duplicate IDs.
    """
    valid_chunks: List[Dict[str, Any]] = []
    used_ids = set()

    for chunk in chunks:
        chunk_id = str(chunk.get("id") or "").strip()
        text = str(chunk.get("text") or "").strip()
        metadata = chunk.get("metadata") or {}

        if not chunk_id or not text:
            continue

        if chunk_id in used_ids:
            continue

        if not isinstance(metadata, dict):
            metadata = {}

        valid_chunks.append({
            "id": chunk_id,
            "text": text,
            "metadata": metadata,
        })

        used_ids.add(chunk_id)

    return valid_chunks


def upsert_chunks(
    chunks: List[Dict[str, Any]],
) -> int:
    """
    Generate embeddings and insert or update chunks in ChromaDB.
    """
    valid_chunks = validate_chunks(chunks)

    if not valid_chunks:
        return 0

    ids = [
        chunk["id"]
        for chunk in valid_chunks
    ]

    documents = [
        chunk["text"]
        for chunk in valid_chunks
    ]

    metadatas = [
        chunk["metadata"]
        for chunk in valid_chunks
    ]

    embeddings = embed_texts(documents)

    collection = get_db_collection()

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    return collection.count()


def replace_collection_chunks(
    chunks: List[Dict[str, Any]],
) -> int:
    """
    Rebuild the full collection using the supplied Baitly chunks.
    """
    valid_chunks = validate_chunks(chunks)

    if not valid_chunks:
        reset_collection()
        return 0

    collection = reset_collection()

    ids = [
        chunk["id"]
        for chunk in valid_chunks
    ]

    documents = [
        chunk["text"]
        for chunk in valid_chunks
    ]

    metadatas = [
        chunk["metadata"]
        for chunk in valid_chunks
    ]

    embeddings = embed_texts(documents)

    collection.upsert(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    return collection.count()


def get_collection_count() -> int:
    """
    Return the number of indexed Baitly chunks.
    """
    return get_db_collection().count()