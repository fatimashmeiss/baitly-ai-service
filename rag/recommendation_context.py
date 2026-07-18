from typing import Any, Dict, List


def clean_value(
    value: Any,
    fallback: str = "Not specified",
) -> str:
    """
    Convert a value into readable text.
    """
    text = str(value or "").strip()

    return text if text else fallback


def format_matching_room(
    room: Dict[str, Any],
) -> str:
    """
    Convert one verified room match into readable context.
    """
    room_id = clean_value(
        room.get("room_id")
        or room.get("id")
    )

    room_number = clean_value(
        room.get("room_number")
        or room.get("number")
    )

    room_type = clean_value(
        room.get("room_type")
        or room.get("type")
    )

    room_price = clean_value(
        room.get("room_price")
        or room.get("price"),
        "Price not specified",
    )

    availability = clean_value(
        room.get("availability_status")
        or room.get("status"),
        "Availability not specified",
    )

    capacity = clean_value(
        room.get("room_capacity")
        or room.get("capacity")
        or room.get("occupancy_limit")
    )

    return (
        f"Room ID: {room_id}; "
        f"Room number: {room_number}; "
        f"Type: {room_type}; "
        f"Monthly price: {room_price} USD; "
        f"Availability: {availability}; "
        f"Capacity: {capacity}"
    )


def build_verified_recommendation_context(
    ranked_dorms: List[Dict[str, Any]],
) -> str:
    """
    Format dorms that already passed Baitly's exact structured
    filtering and ranking rules.

    These verified matches are more authoritative for exact
    requirements such as eligibility, price, availability,
    room type, and facilities.
    """
    if not ranked_dorms:
        return (
            "No verified dorm matches were supplied. "
            "Do not claim that a dorm exactly matches the user's "
            "preferences unless the retrieved context proves it."
        )

    sections: List[str] = []

    for index, item in enumerate(
        ranked_dorms[:3],
        start=1,
    ):
        dorm = item.get("dorm") or {}

        dorm_id = clean_value(
            dorm.get("dorm_id")
            or dorm.get("id")
        )

        dorm_name = clean_value(
            dorm.get("dorm_name")
            or dorm.get("name"),
            "Unnamed dorm",
        )

        city = clean_value(dorm.get("city"))

        area = clean_value(
            dorm.get("area")
            or dorm.get("location")
        )

        eligibility = clean_value(
            dorm.get("eligibility_requirements")
            or dorm.get("eligibility")
            or item.get("eligibility")
        )

        rating = clean_value(
            dorm.get("rating"),
            "No rating available",
        )

        lowest_price = clean_value(
            item.get("lowest_price"),
            "Price not specified",
        )

        score = clean_value(
            item.get("score"),
            "Not calculated",
        )

        matched_reasons = (
            item.get("matched_reasons")
            or []
        )

        reasons_text = (
            ", ".join(
                str(reason)
                for reason in matched_reasons
            )
            if matched_reasons
            else "No matching reasons were recorded"
        )

        matching_rooms = (
            item.get("matching_rooms")
            or []
        )

        room_lines = [
            f"- {format_matching_room(room)}"
            for room in matching_rooms[:3]
        ]

        rooms_text = (
            "\n".join(room_lines)
            if room_lines
            else "- No verified matching rooms were found"
        )

        sections.append(
            f"[Verified Match {index}]\n"
            f"Dorm ID: {dorm_id}\n"
            f"Dorm name: {dorm_name}\n"
            f"Location: {city}, {area}\n"
            f"Eligibility: {eligibility}\n"
            f"Starting monthly price: {lowest_price} USD\n"
            f"Rating: {rating}\n"
            f"Rule-based match score: {score}\n"
            f"Why it matched: {reasons_text}\n"
            f"Verified matching rooms:\n"
            f"{rooms_text}"
        )

    return "\n\n".join(sections)