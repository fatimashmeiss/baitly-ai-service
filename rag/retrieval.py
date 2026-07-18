from typing import Any, Dict, List

from rag.embeddings import embed_texts
from rag.vector_store import (
    get_collection_count,
    get_db_collection,
)


def retrieve_relevant_chunks(
    query: str,
    top_k: int = 5,
    minimum_similarity: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Embed the user's question and retrieve the most semantically
    relevant Baitly chunks from ChromaDB.
    """
    cleaned_query = str(query or "").strip()

    if not cleaned_query:
        return []

    collection_count = get_collection_count()

    if collection_count <= 0:
        return []

    query_embeddings = embed_texts([cleaned_query])

    if not query_embeddings:
        return []

    safe_top_k = max(1, min(int(top_k), collection_count))

    collection = get_db_collection()

    results = collection.query(
        query_embeddings=query_embeddings,
        n_results=safe_top_k,
        include=[
            "documents",
            "metadatas",
            "distances",
        ],
    )

    ids = (results.get("ids") or [[]])[0]
    documents = (results.get("documents") or [[]])[0]
    metadatas = (results.get("metadatas") or [[]])[0]
    distances = (results.get("distances") or [[]])[0]

    retrieved_chunks: List[Dict[str, Any]] = []

    for index, document in enumerate(documents):
        if not document:
            continue

        chunk_id = (
            ids[index]
            if index < len(ids)
            else f"retrieved_chunk_{index}"
        )

        metadata = (
            metadatas[index]
            if index < len(metadatas) and metadatas[index]
            else {}
        )

        distance = (
            float(distances[index])
            if index < len(distances) and distances[index] is not None
            else 1.0
        )

        similarity = max(0.0, min(1.0, 1.0 - distance))

        if similarity < minimum_similarity:
            continue

        retrieved_chunks.append({
            "id": chunk_id,
            "text": document,
            "metadata": metadata,
            "distance": distance,
            "similarity": similarity,
        })

    return retrieved_chunks


def format_retrieved_context(
    retrieved_chunks: List[Dict[str, Any]],
) -> str:
    """
    Convert retrieved chunks into labeled context sections
    that can later be placed inside the LLM prompt.
    """
    if not retrieved_chunks:
        return "No relevant Baitly context was retrieved."

    context_sections: List[str] = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        metadata = chunk.get("metadata") or {}

        source = metadata.get("source", "Baitly knowledge")
        section = metadata.get("section", "general")
        similarity = float(chunk.get("similarity") or 0)

        context_sections.append(
            f"[Context {index}]\n"
            f"Source: {source}\n"
            f"Section: {section}\n"
            f"Similarity: {similarity:.3f}\n"
            f"{chunk['text']}"
        )

    return "\n\n".join(context_sections)