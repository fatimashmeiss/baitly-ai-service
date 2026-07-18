import hashlib
import json
import threading
from typing import Any, Dict, List, Optional

from rag.documents import build_dorm_chunks
from rag.knowledge_loader import load_static_knowledge_chunks
from rag.llm_service import generate_answer
from rag.prompt_builder import prepare_prompt
from rag.retrieval import retrieve_relevant_chunks
from rag.vector_store import (
    get_collection_count,
    replace_collection_chunks,
)


_index_lock = threading.Lock()
_last_index_fingerprint: Optional[str] = None


def create_index_fingerprint(
    dorms: List[Dict[str, Any]],
    knowledge_chunks: List[Dict[str, Any]],
) -> str:
    """
    Create a fingerprint representing both live dorm data
    and static Baitly website knowledge.
    """
    knowledge_data = [
        {
            "id": chunk.get("id"),
            "text": chunk.get("text"),
            "metadata": chunk.get("metadata"),
        }
        for chunk in knowledge_chunks
    ]

    combined_data = {
        "dorms": dorms,
        "knowledge": knowledge_data,
    }

    serialized_data = json.dumps(
        combined_data,
        sort_keys=True,
        ensure_ascii=False,
        default=str,
        separators=(",", ":"),
    )

    return hashlib.sha256(
        serialized_data.encode("utf-8")
    ).hexdigest()


def ensure_knowledge_index(
    dorms: List[Dict[str, Any]],
) -> int:
    """
    Build or refresh the complete Baitly RAG index.

    The index contains:
    - Live dorm and room information
    - Static Baitly platform guidance
    """
    global _last_index_fingerprint

    static_chunks = load_static_knowledge_chunks()

    dorm_chunks = (
        build_dorm_chunks(dorms)
        if dorms
        else []
    )

    all_chunks = static_chunks + dorm_chunks

    if not all_chunks:
        return 0

    current_fingerprint = create_index_fingerprint(
        dorms=dorms,
        knowledge_chunks=static_chunks,
    )

    if (
        current_fingerprint == _last_index_fingerprint
        and get_collection_count() > 0
    ):
        return get_collection_count()

    with _index_lock:
        if (
            current_fingerprint == _last_index_fingerprint
            and get_collection_count() > 0
        ):
            return get_collection_count()

        indexed_count = replace_collection_chunks(
            all_chunks
        )

        _last_index_fingerprint = current_fingerprint

        print(
            "Baitly RAG index refreshed successfully. "
            f"Static chunks: {len(static_chunks)}, "
            f"Dorm chunks: {len(dorm_chunks)}, "
            f"Total chunks: {indexed_count}"
        )

        return indexed_count


def get_retrieved_sources(
    retrieved_chunks: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Return source details without exposing embedding vectors.
    """
    sources: List[Dict[str, Any]] = []

    for chunk in retrieved_chunks:
        metadata = chunk.get("metadata") or {}

        sources.append({
            "chunk_id": chunk.get("id"),
            "source_type": metadata.get("source_type"),
            "source": metadata.get("source"),
            "section": metadata.get("section"),
            "dorm_id": metadata.get("dorm_id"),
            "dorm_name": metadata.get("dorm_name"),
            "room_id": metadata.get("room_id"),
            "similarity": round(
                float(chunk.get("similarity") or 0),
                4,
            ),
        })

    return sources


def generate_rag_response(
    query: str,
    dorms: Optional[List[Dict[str, Any]]] = None,
    preferences: Optional[Dict[str, Any]] = None,
    ranked_dorms: Optional[List[Dict[str, Any]]] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """
    Run the complete hybrid Baitly RAG pipeline.

    The pipeline combines:
    - Static Baitly website knowledge
    - Live dorm and room information
    - Semantic retrieval from ChromaDB
    - Verified rule-based dorm recommendations
    - DeepSeek answer generation
    """
    cleaned_query = str(query or "").strip()
    available_dorms = dorms or []
    verified_matches = ranked_dorms or []

    result: Dict[str, Any] = {
        "answer": None,
        "used_rag": False,
        "indexed_chunks": 0,
        "retrieved_chunks_count": 0,
        "retrieved_sources": [],
        "verified_matches_count": len(
            verified_matches
        ),
    }

    if not cleaned_query:
        result["reason"] = (
            "The user question was empty."
        )
        return result

    try:
        indexed_count = ensure_knowledge_index(
            available_dorms
        )

        result["indexed_chunks"] = indexed_count

        if indexed_count <= 0:
            result["reason"] = (
                "No Baitly knowledge was available "
                "for indexing."
            )
            return result

        retrieved_chunks = retrieve_relevant_chunks(
            query=cleaned_query,
            top_k=top_k,
            minimum_similarity=0.0,
        )

        result["retrieved_chunks_count"] = len(
            retrieved_chunks
        )

        result["retrieved_sources"] = (
            get_retrieved_sources(
                retrieved_chunks
            )
        )

        if not retrieved_chunks:
            result["reason"] = (
                "No relevant Baitly information "
                "was retrieved."
            )
            return result

        prompt = prepare_prompt(
            query=cleaned_query,
            retrieved_chunks=retrieved_chunks,
            preferences=preferences,
            ranked_dorms=verified_matches,
        )

        answer = generate_answer(prompt)

        if not answer:
            result["reason"] = (
                "DeepSeek was unavailable, so the "
                "existing rule-based fallback should "
                "be used."
            )
            return result

        result["answer"] = answer
        result["used_rag"] = True

        return result

    except Exception as error:
        print(
            f"Baitly RAG process failed: {error}"
        )

        result["reason"] = str(error)

        return result