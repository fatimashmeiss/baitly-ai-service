import os
from typing import Optional

from dotenv import load_dotenv
from openai import OpenAI


load_dotenv()


DEEPSEEK_API_BASE_URL = os.getenv(
    "DEEPSEEK_API_BASE_URL",
    "https://api.deepseek.com",
).rstrip("/")

DEEPSEEK_MODEL = os.getenv(
    "DEEPSEEK_MODEL",
    "deepseek-v4-flash",
)


def get_deepseek_client(
    api_key: Optional[str] = None,
) -> Optional[OpenAI]:
    """
    Create and return the OpenAI-compatible DeepSeek client.

    None is returned when no API key is configured so that
    the chatbot can continue using its rule-based fallback.
    """
    resolved_api_key = (
        api_key
        or os.getenv("DEEPSEEK_API_KEY")
        or ""
    ).strip()

    if not resolved_api_key:
        return None

    return OpenAI(
        api_key=resolved_api_key,
        base_url=DEEPSEEK_API_BASE_URL,
        timeout=60.0,
        max_retries=1,
    )


def generate_answer(
    prompt: str,
    api_key: Optional[str] = None,
) -> Optional[str]:
    """
    Generate a grounded Baitly answer through DeepSeek.

    None is returned when generation is unavailable, allowing
    main.py to use the existing recommendation fallback.
    """
    cleaned_prompt = str(prompt or "").strip()

    if not cleaned_prompt:
        return None

    client = get_deepseek_client(api_key)

    if client is None:
        print(
            "DeepSeek API key is missing. "
            "Using the rule-based chatbot fallback."
        )
        return None

    try:
        response = client.chat.completions.create(
            model=DEEPSEEK_MODEL,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are Baitly Bot, the intelligent housing "
                        "assistant for the Baitly platform. Answer only "
                        "using the retrieved Baitly information supplied "
                        "in the user's prompt. Never invent dorm data."
                    ),
                },
                {
                    "role": "user",
                    "content": cleaned_prompt,
                },
            ],
            temperature=0.2,
            max_tokens=600,
        )

        if not response.choices:
            return None

        answer = response.choices[0].message.content

        if not answer:
            return None

        return answer.strip()

    except Exception as error:
        print(f"DeepSeek request failed: {error}")
        return None