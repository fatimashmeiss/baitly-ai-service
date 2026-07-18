from typing import Any, Dict, List


def clean_value(value: Any, fallback: str = "Not specified") -> str:
    """
    Convert a value into clean readable text.
    """
    text = str(value or "").strip()
    return text if text else fallback


def normalize_facility_name(facility: Any) -> str:
    """
    Extract a readable facility name from either a dictionary or string.
    """
    if isinstance(facility, dict):
        return clean_value(
            facility.get("facility_name")
            or facility.get("name")
            or facility.get("title")
        )

    return clean_value(facility)


def collect_dorm_facilities(dorm: Dict[str, Any]) -> List[str]:
    """
    Collect unique facilities from the dorm and its rooms.
    """
    facilities: List[str] = []

    for facility in dorm.get("facilities", []) or []:
        name = normalize_facility_name(facility)

        if name != "Not specified":
            facilities.append(name)

    for room in dorm.get("rooms", []) or []:
        for facility in room.get("facilities", []) or []:
            name = normalize_facility_name(facility)

            if name != "Not specified":
                facilities.append(name)

    return list(dict.fromkeys(facilities))


def build_general_dorm_chunk(
    dorm: Dict[str, Any],
    dorm_id: str,
) -> Dict[str, Any]:
    """
    Create a chunk containing the dorm's general information.
    """
    dorm_name = clean_value(
        dorm.get("dorm_name") or dorm.get("name"),
        "Unnamed dorm",
    )

    city = clean_value(dorm.get("city"))
    area = clean_value(dorm.get("area") or dorm.get("location"))
    street = clean_value(dorm.get("street"))
    building_number = clean_value(dorm.get("building_number"))
    description = clean_value(
        dorm.get("dorm_description") or dorm.get("description")
    )
    eligibility = clean_value(
        dorm.get("eligibility_requirements")
        or dorm.get("eligibility"),
        "Students and employees",
    )
    rating = clean_value(dorm.get("rating"), "No rating available")
    availability = clean_value(
        dorm.get("availability_status")
        or dorm.get("status"),
        "Availability not specified",
    )
    contact_email = clean_value(dorm.get("contact_email"))
    contact_phone = clean_value(dorm.get("contact_phone"))

    text = (
        f"Dorm name: {dorm_name}\n"
        f"Dorm ID: {dorm_id}\n"
        f"City: {city}\n"
        f"Area: {area}\n"
        f"Street: {street}\n"
        f"Building number: {building_number}\n"
        f"Eligibility: {eligibility}\n"
        f"Availability: {availability}\n"
        f"Rating: {rating}\n"
        f"Description: {description}\n"
        f"Contact email: {contact_email}\n"
        f"Contact phone: {contact_phone}"
    )

    return {
        "id": f"dorm_{dorm_id}_general",
        "text": text,
        "metadata": {
            "source_type": "dorm",
            "source": f"dorm_{dorm_id}",
            "dorm_id": str(dorm_id),
            "dorm_name": dorm_name,
            "section": "general_information",
        },
    }


def build_facilities_chunk(
    dorm: Dict[str, Any],
    dorm_id: str,
) -> Dict[str, Any]:
    """
    Create a chunk containing dorm facilities and eligibility.
    """
    dorm_name = clean_value(
        dorm.get("dorm_name") or dorm.get("name"),
        "Unnamed dorm",
    )

    eligibility = clean_value(
        dorm.get("eligibility_requirements")
        or dorm.get("eligibility"),
        "Students and employees",
    )

    facilities = collect_dorm_facilities(dorm)

    facilities_text = (
        ", ".join(facilities)
        if facilities
        else "No facilities were specified"
    )

    text = (
        f"Dorm name: {dorm_name}\n"
        f"Dorm ID: {dorm_id}\n"
        f"Eligibility requirements: {eligibility}\n"
        f"Available facilities: {facilities_text}"
    )

    return {
        "id": f"dorm_{dorm_id}_facilities",
        "text": text,
        "metadata": {
            "source_type": "dorm",
            "source": f"dorm_{dorm_id}",
            "dorm_id": str(dorm_id),
            "dorm_name": dorm_name,
            "section": "facilities_and_eligibility",
        },
    }


def build_room_chunks(
    dorm: Dict[str, Any],
    dorm_id: str,
) -> List[Dict[str, Any]]:
    """
    Create one meaningful RAG chunk for every room.
    """
    chunks: List[Dict[str, Any]] = []

    dorm_name = clean_value(
        dorm.get("dorm_name") or dorm.get("name"),
        "Unnamed dorm",
    )

    city = clean_value(dorm.get("city"))
    area = clean_value(dorm.get("area") or dorm.get("location"))

    for index, room in enumerate(dorm.get("rooms", []) or [], start=1):
        room_id = str(
            room.get("room_id")
            or room.get("id")
            or f"{dorm_id}_{index}"
        )

        room_number = clean_value(
            room.get("room_number") or room.get("number")
        )
        room_type = clean_value(
            room.get("room_type") or room.get("type")
        )
        room_price = clean_value(
            room.get("room_price") or room.get("price"),
            "Price not specified",
        )
        room_capacity = clean_value(
            room.get("room_capacity") or room.get("capacity")
        )
        occupancy_limit = clean_value(
            room.get("occupancy_limit")
            or room.get("room_capacity")
            or room.get("capacity")
        )
        current_occupancy = clean_value(
            room.get("current_occupancy"),
            "0",
        )
        availability = clean_value(
            room.get("availability_status")
            or room.get("status"),
            "Availability not specified",
        )
        available_from = clean_value(room.get("available_from"))
        available_to = clean_value(room.get("available_to"))

        room_facilities = [
            normalize_facility_name(facility)
            for facility in room.get("facilities", []) or []
        ]

        room_facilities = [
            facility
            for facility in room_facilities
            if facility != "Not specified"
        ]

        facilities_text = (
            ", ".join(list(dict.fromkeys(room_facilities)))
            if room_facilities
            else "No room facilities were specified"
        )

        text = (
            f"Dorm name: {dorm_name}\n"
            f"Dorm ID: {dorm_id}\n"
            f"Location: {city}, {area}\n"
            f"Room ID: {room_id}\n"
            f"Room number: {room_number}\n"
            f"Room type: {room_type}\n"
            f"Monthly price: {room_price} USD\n"
            f"Room capacity: {room_capacity}\n"
            f"Occupancy limit: {occupancy_limit}\n"
            f"Current occupancy: {current_occupancy}\n"
            f"Availability status: {availability}\n"
            f"Available from: {available_from}\n"
            f"Available to: {available_to}\n"
            f"Room facilities: {facilities_text}"
        )

        chunks.append({
            "id": f"dorm_{dorm_id}_room_{room_id}",
            "text": text,
            "metadata": {
                "source_type": "room",
                "source": f"dorm_{dorm_id}",
                "dorm_id": str(dorm_id),
                "dorm_name": dorm_name,
                "room_id": room_id,
                "section": "room_price_and_availability",
            },
        })

    return chunks


def build_reviews_chunk(
    dorm: Dict[str, Any],
    dorm_id: str,
) -> Dict[str, Any] | None:
    """
    Create one chunk summarizing the dorm's visible review information.
    """
    reviews = dorm.get("reviews", []) or []

    if not reviews:
        return None

    dorm_name = clean_value(
        dorm.get("dorm_name") or dorm.get("name"),
        "Unnamed dorm",
    )

    review_lines: List[str] = []

    for index, review in enumerate(reviews[:10], start=1):
        rating = clean_value(review.get("rating"), "No rating")
        comment = clean_value(
            review.get("review_comment")
            or review.get("comment"),
            "No written comment",
        )

        review_lines.append(
            f"Review {index}: Rating {rating}/5. Comment: {comment}"
        )

    text = (
        f"Dorm name: {dorm_name}\n"
        f"Dorm ID: {dorm_id}\n"
        f"Resident reviews:\n"
        + "\n".join(review_lines)
    )

    return {
        "id": f"dorm_{dorm_id}_reviews",
        "text": text,
        "metadata": {
            "source_type": "review",
            "source": f"dorm_{dorm_id}",
            "dorm_id": str(dorm_id),
            "dorm_name": dorm_name,
            "section": "resident_reviews",
        },
    }


def build_dorm_chunks(
    dorms: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Convert Laravel dorm records into logical RAG chunks.
    """
    all_chunks: List[Dict[str, Any]] = []

    for index, dorm in enumerate(dorms, start=1):
        dorm_id = str(
            dorm.get("dorm_id")
            or dorm.get("id")
            or index
        )

        all_chunks.append(
            build_general_dorm_chunk(dorm, dorm_id)
        )

        all_chunks.append(
            build_facilities_chunk(dorm, dorm_id)
        )

        all_chunks.extend(
            build_room_chunks(dorm, dorm_id)
        )

        reviews_chunk = build_reviews_chunk(dorm, dorm_id)

        if reviews_chunk:
            all_chunks.append(reviews_chunk)

    return all_chunks