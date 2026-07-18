from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import requests
import re
from typing import List, Dict, Any, Optional
import os

from rag.rag_service import generate_rag_response


app = FastAPI(title="Baitly AI Dorm Recommendation Service")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

LARAVEL_API_BASE_URL = os.getenv(
    "LARAVEL_API_BASE_URL",
    "http://127.0.0.1:8000/api",
).rstrip("/")

OUT_OF_SCOPE_REPLY = (
    "Sorry, I can only help with Baitly dorm-related questions and website actions. "
    "You can ask me about finding a dorm, room prices, booking steps, payments, "
    "reviews, maintenance requests, notifications, or how to use Baitly."
)

GREETING_REPLY = (
    "Hi! I’m Baitly Bot 🤖 I can help you find suitable dorms, compare room prices, "
    "understand booking steps, payments, reviews, maintenance requests, and other "
    "Baitly website actions."
)


class ChatRequest(BaseModel):
    message: str
    user_type: Optional[str] = None
    resident_id: Optional[str] = None
    dorms: Optional[List[Dict[str, Any]]] = None


def normalize_text(value: Any) -> str:
    return str(value or "").strip().lower()


def clean_message(value: Any) -> str:
    text = normalize_text(value)
    text = re.sub(r"[^\w\s\u0600-\u06FF$-]", "", text)
    return text.strip()


def is_greeting_only(message: str) -> bool:
    text = clean_message(message)

    greetings = {
        "hi",
        "hello",
        "hey",
        "salam",
        "مرحبا",
        "اهلا",
        "أهلا",
        "هلا",
        "hi bot",
        "hello bot",
        "hi baitly",
        "hello baitly",
        "what can you do",
        "how can you help",
        "help",
    }

    return text in greetings


def is_baitly_scope_message(message: str) -> bool:
    text = normalize_text(message)

    allowed_keywords = [
        "baitly",
        "dorm",
        "dorms",
        "housing",
        "house",
        "room",
        "rooms",
        "stay",
        "accommodation",
        "student",
        "students",
        "employee",
        "employees",
        "worker",
        "university",
        "campus",
        "city",
        "area",
        "location",
        "beirut",
        "hamra",
        "hadath",
        "fanar",
        "byblos",
        "jbeil",
        "tripoli",
        "saida",
        "sidon",
        "zahle",
        "zgharta",
        "ghobeiry",
        "ras maska",
        "budget",
        "price",
        "prices",
        "cost",
        "cheap",
        "affordable",
        "expensive",
        "single",
        "double",
        "triple",
        "shared",
        "studio",
        "apartment",
        "private",
        "available",
        "availability",
        "facilities",
        "facility",
        "wifi",
        "wi-fi",
        "laundry",
        "parking",
        "kitchen",
        "study",
        "booking",
        "book",
        "reserve",
        "reservation",
        "check-in",
        "check out",
        "check-out",
        "document",
        "documents",
        "upload",
        "payment",
        "payments",
        "pay",
        "stripe",
        "review",
        "reviews",
        "rating",
        "ratings",
        "maintenance",
        "request",
        "requests",
        "notification",
        "notifications",
        "login",
        "log in",
        "register",
        "registration",
        "account",
        "profile",
        "dashboard",
        "admin",
        "resident",
        "حجز",
        "سكن",
        "غرفة",
        "غرف",
        "طالب",
        "موظف",
        "جامعة",
        "دفع",
        "صيانة",
        "مراجعة",
        "تقييم",
        "اشعار",
        "إشعار",
        "تسجيل",
    ]

    for keyword in allowed_keywords:
        if keyword in text:
            return True

    has_number = re.search(r"\b\d{2,5}\b", text) is not None

    has_housing_clue = (
        "$" in text
        or "under" in text
        or "below" in text
        or "around" in text
        or "near" in text
        or "looking for" in text
    )

    return bool(has_number and has_housing_clue)


def normalize_eligibility(value: Any) -> str:
    text = normalize_text(value)

    if not text:
        return "both"

    if (
        "both" in text
        or "all" in text
        or "student and employee" in text
        or "students and employees" in text
        or ("student" in text and "employee" in text)
    ):
        return "both"

    if "employee" in text or "work" in text:
        return "employee"

    if "student" in text or "university" in text:
        return "student"

    return "both"


def readable_eligibility(value: str) -> str:
    if value == "student":
        return "Students Only"

    if value == "employee":
        return "Employees Only"

    return "Students and Employees"


def normalize_room_type(value: Any) -> str:
    text = normalize_text(value)

    if "single" in text or "private" in text:
        return "single"

    if "shared" in text or "double" in text or "triple" in text:
        return "shared"

    if "studio" in text:
        return "studio"

    if "apartment" in text:
        return "apartment"

    return text


def extract_budget(message: str) -> Optional[float]:
    patterns = [
        r"(?:budget|price|around|under|less than|max|maximum|below)\s*\$?\s*(\d+)",
        r"\$\s*(\d+)",
        r"(\d+)\s*(?:dollar|dollars|usd|\$)",
    ]

    for pattern in patterns:
        match = re.search(pattern, message)

        if match:
            return float(match.group(1))

    return None


def extract_preferences(
    message: str,
    user_type: Optional[str],
) -> Dict[str, Any]:
    text = normalize_text(message)
    user_type_text = normalize_text(user_type)

    preferences = {
        "role": None,
        "city": None,
        "area": None,
        "budget": None,
        "room_type": None,
        "facilities": [],
    }

    if "student" in user_type_text:
        preferences["role"] = "student"

    if "employee" in user_type_text:
        preferences["role"] = "employee"

    if "student" in text:
        preferences["role"] = "student"

    if "employee" in text or "worker" in text or "work" in text:
        preferences["role"] = "employee"

    known_cities = [
        "beirut",
        "byblos",
        "jbeil",
        "tripoli",
        "saida",
        "sidon",
        "tyre",
        "sour",
        "zahle",
        "baalbek",
        "nabatieh",
        "aley",
        "jounieh",
        "bekaa",
        "hadath",
        "fanar",
        "zgharta",
        "ghobeiry",
    ]

    for city in known_cities:
        if city in text:
            preferences["city"] = city
            break

    known_areas = [
        "hamra",
        "achrafieh",
        "ashrafieh",
        "verdun",
        "mar mikhael",
        "gemmayze",
        "furn el chebbak",
        "hazmieh",
        "hadath",
        "chiyah",
        "badaro",
        "kaslik",
        "bliss",
        "ras maska",
    ]

    for area in known_areas:
        if area in text:
            preferences["area"] = area
            break

    preferences["budget"] = extract_budget(text)

    if "single" in text or "private room" in text:
        preferences["room_type"] = "single"

    elif "double" in text or "triple" in text or "shared" in text:
        preferences["room_type"] = "shared"

    elif "studio" in text:
        preferences["room_type"] = "studio"

    elif "apartment" in text:
        preferences["room_type"] = "apartment"

    facilities = []

    if "wifi" in text or "wi-fi" in text:
        facilities.append("wifi")

    if "laundry" in text:
        facilities.append("laundry")

    if "parking" in text:
        facilities.append("parking")

    if "kitchen" in text:
        facilities.append("kitchen")

    if "study" in text:
        facilities.append("study")

    if (
        "air conditioning" in text
        or "a/c" in text
        or " ac " in f" {text} "
    ):
        facilities.append("air conditioning")

    preferences["facilities"] = list(set(facilities))

    return preferences


def load_dorms_from_laravel() -> List[Dict[str, Any]]:
    try:
        response = requests.get(
            f"{LARAVEL_API_BASE_URL}/dorms",
            timeout=10,
        )

        response.raise_for_status()
        data = response.json()

        if isinstance(data, list):
            return data

        if isinstance(data, dict):
            if isinstance(data.get("data"), list):
                return data["data"]

            if isinstance(data.get("dorms"), list):
                return data["dorms"]

        return []

    except Exception as error:
        print("Failed to load dorms from Laravel:", error)
        return []


def get_dorm_facility_text(dorm: Dict[str, Any]) -> str:
    facility_parts = []

    for facility in dorm.get("facilities", []) or []:
        if isinstance(facility, dict):
            facility_parts.append(
                normalize_text(
                    facility.get("facility_name")
                    or facility.get("name")
                    or facility.get("title")
                )
            )

        else:
            facility_parts.append(
                normalize_text(facility)
            )

    for room in dorm.get("rooms", []) or []:
        for facility in room.get("facilities", []) or []:
            if isinstance(facility, dict):
                facility_parts.append(
                    normalize_text(
                        facility.get("facility_name")
                        or facility.get("name")
                        or facility.get("title")
                    )
                )

            else:
                facility_parts.append(
                    normalize_text(facility)
                )

    return " ".join(facility_parts)


def matches_facilities(
    dorm: Dict[str, Any],
    requested_facilities: List[str],
) -> bool:
    if not requested_facilities:
        return True

    facility_text = get_dorm_facility_text(dorm)

    for facility in requested_facilities:
        if facility == "wifi":
            if (
                "wifi" not in facility_text
                and "wi-fi" not in facility_text
            ):
                return False

        elif facility == "air conditioning":
            if (
                "air conditioning" not in facility_text
                and "a/c" not in facility_text
                and "ac" not in facility_text
            ):
                return False

        elif facility not in facility_text:
            return False

    return True


def matches_eligibility(
    dorm_eligibility: str,
    role: Optional[str],
) -> bool:
    if not role:
        return True

    if dorm_eligibility == "both":
        return True

    return dorm_eligibility == role


def get_lowest_price(dorm: Dict[str, Any]) -> float:
    prices = []

    for room in dorm.get("rooms", []) or []:
        try:
            price = float(
                room.get("room_price")
                or room.get("price")
                or 0
            )

            if price > 0:
                prices.append(price)

        except Exception:
            pass

    if prices:
        return min(prices)

    try:
        return float(
            dorm.get("base_price")
            or dorm.get("price")
            or 0
        )

    except Exception:
        return 0


def get_matching_rooms(
    dorm: Dict[str, Any],
    preferences: Dict[str, Any],
) -> List[Dict[str, Any]]:
    matching_rooms = []

    for room in dorm.get("rooms", []) or []:
        room_type = normalize_room_type(
            room.get("room_type")
            or room.get("type")
        )

        availability = normalize_text(
            room.get("availability_status")
            or room.get("status")
            or "available"
        )

        try:
            price = float(
                room.get("room_price")
                or room.get("price")
                or 0
            )

        except Exception:
            price = 0

        if (
            preferences["budget"]
            and price > preferences["budget"]
        ):
            continue

        if (
            preferences["room_type"]
            and room_type != preferences["room_type"]
        ):
            continue

        if availability and "available" not in availability:
            continue

        matching_rooms.append(room)

    return matching_rooms


def rank_dorms(
    dorms: List[Dict[str, Any]],
    preferences: Dict[str, Any],
) -> List[Dict[str, Any]]:
    ranked = []

    for dorm in dorms:
        score = 0
        reasons = []

        city = normalize_text(dorm.get("city"))

        area = normalize_text(
            dorm.get("area")
            or dorm.get("location")
        )

        eligibility = normalize_eligibility(
            dorm.get("eligibility_requirements")
            or dorm.get("eligibility")
        )

        if not matches_eligibility(
            eligibility,
            preferences["role"],
        ):
            continue

        if preferences["role"]:
            score += 25
            reasons.append("matches your account type")

        if (
            preferences["city"]
            and preferences["city"] in city
        ):
            score += 30
            reasons.append("matches your preferred city")

        if (
            preferences["area"]
            and preferences["area"] in area
        ):
            score += 20
            reasons.append("matches your preferred area")

        matching_rooms = get_matching_rooms(
            dorm,
            preferences,
        )

        if matching_rooms:
            score += 30
            reasons.append(
                "has available rooms matching your budget or room type"
            )

        lowest_price = get_lowest_price(dorm)

        if (
            preferences["budget"]
            and lowest_price
            and lowest_price <= preferences["budget"]
        ):
            score += 20
            reasons.append("fits your budget")

        if (
            preferences["room_type"]
            and matching_rooms
        ):
            score += 15
            reasons.append("has your preferred room type")

        if not matches_facilities(
            dorm,
            preferences["facilities"],
        ):
            continue

        if preferences["facilities"]:
            score += 15
            reasons.append(
                "includes your requested facilities"
            )

        availability = normalize_text(
            dorm.get("availability_status")
            or dorm.get("status")
        )

        if "available" in availability:
            score += 10
            reasons.append("is currently available")

        if score > 0:
            ranked.append({
                "dorm": dorm,
                "score": score,
                "matched_reasons": list(
                    dict.fromkeys(reasons)
                ),
                "matching_rooms": matching_rooms,
                "lowest_price": lowest_price,
                "eligibility": eligibility,
            })

    ranked.sort(
        key=lambda item: item["score"],
        reverse=True,
    )

    return ranked[:3]


def build_reply(
    ranked_dorms: List[Dict[str, Any]],
    preferences: Dict[str, Any],
) -> str:
    if not ranked_dorms:
        return (
            "I couldn't find an exact dorm match based on your message.\n\n"
            "Try adding more details like:\n"
            "- Are you a student or employee?\n"
            "- Which city or area do you prefer?\n"
            "- What is your budget?\n"
            "- Do you want a single, shared, studio, or apartment room?\n\n"
            "Example: I am a student looking for a single room in Beirut "
            "under 300 dollars with Wi-Fi."
        )

    reply = (
        "Based on your message, I found these suitable dorm options:\n\n"
    )

    for index, item in enumerate(ranked_dorms, start=1):
        dorm = item["dorm"]

        dorm_id = (
            dorm.get("dorm_id")
            or dorm.get("id")
        )

        dorm_name = (
            dorm.get("dorm_name")
            or dorm.get("name")
            or "Dorm Name"
        )

        city = dorm.get("city") or "-"

        area = (
            dorm.get("area")
            or dorm.get("location")
            or ""
        )

        rating = dorm.get("rating")

        eligibility = readable_eligibility(
            item["eligibility"]
        )

        reply += f"{index}. {dorm_name}\n"

        if area:
            reply += f"Location: {city}, {area}\n"

        else:
            reply += f"Location: {city}\n"

        if item["lowest_price"]:
            reply += (
                f"Starting price: "
                f"${item['lowest_price']} / month\n"
            )

        reply += f"Eligibility: {eligibility}\n"

        if rating:
            reply += f"Rating: {rating}/5\n"

        if item["matched_reasons"]:
            reply += (
                "Why it fits: "
                + ", ".join(item["matched_reasons"])
                + ".\n"
            )

        if item["matching_rooms"]:
            reply += "Matching rooms:\n"

            for room in item["matching_rooms"][:2]:
                room_type = (
                    room.get("room_type")
                    or room.get("type")
                    or "-"
                )

                room_price = (
                    room.get("room_price")
                    or room.get("price")
                    or "-"
                )

                room_status = (
                    room.get("availability_status")
                    or room.get("status")
                    or "-"
                )

                reply += (
                    f"- {room_type}, price: ${room_price}, "
                    f"status: {room_status}\n"
                )

        reply += (
            f"View details: "
            f"/housing-details?id={dorm_id}\n\n"
        )

    reply += (
        "You can open the dorm details page to view images, "
        "facilities, rooms, and continue with booking."
    )

    return reply


@app.get("/")
def health_check():
    return {
        "message": "Baitly AI service is running",
        "status": "ok",
        "service": "Hybrid RAG and rule-based recommendation",
    }


@app.post("/chat")
def chat(request: ChatRequest):
    if is_greeting_only(request.message):
        return {
            "reply": GREETING_REPLY,
            "preferences": {},
            "recommendations_count": 0,
            "used_rag": False,
        }

    if not is_baitly_scope_message(request.message):
        return {
            "reply": OUT_OF_SCOPE_REPLY,
            "preferences": {},
            "recommendations_count": 0,
            "used_rag": False,
        }

    dorms = (
        request.dorms
        if request.dorms
        else load_dorms_from_laravel()
    )

    if not dorms:
        return {
            "reply": (
                "I received your message, but I could not load dorm data. "
                "Please make sure dorms exist in the database."
            ),
            "preferences": {},
            "recommendations_count": 0,
            "used_rag": False,
        }

    preferences = extract_preferences(
        request.message,
        request.user_type,
    )

    ranked_dorms = rank_dorms(
        dorms,
        preferences,
    )

    fallback_reply = build_reply(
        ranked_dorms,
        preferences,
    )

    rag_result = generate_rag_response(
        query=request.message,
        dorms=dorms,
        preferences=preferences,
        ranked_dorms=ranked_dorms,
        top_k=5,
    )

    rag_answer = rag_result.get("answer")

    if rag_result.get("used_rag") and rag_answer:
        reply = rag_answer

    else:
        reply = fallback_reply

    return {
        "reply": reply,
        "preferences": preferences,
        "recommendations_count": len(ranked_dorms),
        "verified_matches_count": rag_result.get(
         "verified_matches_count",
        len(ranked_dorms),
        ),
        "used_rag": bool(rag_result.get("used_rag")),
        "response_mode": (
        "hybrid_rag"
        if rag_result.get("used_rag")
        else "rule_based_fallback"
    ),
    "indexed_chunks": rag_result.get(
        "indexed_chunks",
        0,
    ),
    "retrieved_chunks_count": rag_result.get(
        "retrieved_chunks_count",
        0,
    ),
}