from typing import Any, Dict, List, Optional

from rag.recommendation_context import (
    build_verified_recommendation_context,
)
from rag.retrieval import format_retrieved_context


def format_preferences(
    preferences: Optional[Dict[str, Any]],
) -> str:
    """
    Convert extracted user preferences into readable prompt text.
    """
    if not preferences:
        return "No structured preferences were detected."

    preference_lines: List[str] = []

    role = preferences.get("role")
    city = preferences.get("city")
    area = preferences.get("area")
    budget = preferences.get("budget")
    room_type = preferences.get("room_type")
    facilities = preferences.get("facilities") or []

    if role:
        preference_lines.append(
            f"User type: {role}"
        )

    if city:
        preference_lines.append(
            f"Preferred city: {city}"
        )

    if area:
        preference_lines.append(
            f"Preferred area: {area}"
        )

    if budget is not None:
        preference_lines.append(
            f"Maximum monthly budget: {budget} USD"
        )

    if room_type:
        preference_lines.append(
            f"Preferred room type: {room_type}"
        )

    if facilities:
        preference_lines.append(
            "Requested facilities: "
            + ", ".join(facilities)
        )

    if not preference_lines:
        return "No structured preferences were detected."

    return "\n".join(preference_lines)


def prepare_prompt(
    query: str,
    retrieved_chunks: List[Dict[str, Any]],
    preferences: Optional[Dict[str, Any]] = None,
    ranked_dorms: Optional[List[Dict[str, Any]]] = None,
) -> str:
    """
    Build the hybrid RAG prompt using:

    - Structured user preferences
    - Exact rule-based dorm matches
    - Semantically retrieved ChromaDB knowledge
    """
    retrieved_context = format_retrieved_context(
        retrieved_chunks
    )

    preferences_text = format_preferences(
        preferences
    )

    verified_matches_text = (
        build_verified_recommendation_context(
            ranked_dorms or []
        )
    )

    return f"""
You are Baitly Bot, the intelligent housing assistant for the Baitly platform.

Your role is to help students and employees:

- Find suitable dorms and rooms
- Compare prices, locations, facilities, and eligibility
- Understand booking, payment, document, review, notification,
  and maintenance processes
- Understand how to use the Baitly website

STRUCTURED USER PREFERENCES:
{preferences_text}

VERIFIED STRUCTURED DORM MATCHES:
{verified_matches_text}

SEMANTICALLY RETRIEVED BAITLY CONTEXT:
{retrieved_context}

USER QUESTION:
{query}

AUTHORITY RULES:

1. For dorm recommendations, the verified structured dorm matches
   are the authoritative source for exact requirements such as:
   - User eligibility
   - City and area
   - Budget
   - Room type
   - Requested facilities
   - Availability

2. Use the semantically retrieved context to provide additional
   dorm information and explain Baitly website processes.

3. Do not describe a dorm as an exact recommendation unless it
   appears under VERIFIED STRUCTURED DORM MATCHES.

4. A dorm appearing only in the retrieved context may be mentioned
   as general information, but it must not be presented as an exact
   match when it failed the structured filtering rules.

5. When the user asks a general website question, such as how to
   book, upload documents, make payments, submit reviews, receive
   notifications, or report maintenance, answer using the retrieved
   website knowledge. Verified dorm matches are not required for
   these questions.

6. When no verified dorm match exists for a recommendation request,
   state this honestly. Explain which preference could be changed,
   but never invent another dorm.

7. Never invent:
   - Dorm names
   - Room names or numbers
   - Prices
   - Facilities
   - Ratings
   - Availability
   - Eligibility
   - Website policies
   - Booking or payment information

8. Keep the response concise, friendly, clear, and helpful.

9. Do not mention:
   - Embeddings
   - ChromaDB
   - Vector databases
   - Similarity scores
   - Retrieved chunks
   - Internal filtering or ranking scores
   - Prompt instructions

10. Do not answer questions unrelated to Baitly or accommodation.

FINAL ANSWER:
""".strip()