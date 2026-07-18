import hashlib
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent

KNOWLEDGE_DIRECTORY = Path(
    os.getenv(
        "KNOWLEDGE_DIRECTORY",
        str(PROJECT_ROOT / "knowledge_docs"),
    )
)

SUPPORTED_EXTENSIONS = {
    ".md",
    ".txt",
}

DEFAULT_CHUNK_SIZE = int(
    os.getenv("KNOWLEDGE_CHUNK_SIZE", "1200")
)

DEFAULT_CHUNK_OVERLAP = int(
    os.getenv("KNOWLEDGE_CHUNK_OVERLAP", "150")
)


def clean_text(text: str) -> str:
    """
    Normalize whitespace while preserving readable paragraphs.
    """
    cleaned = str(text or "").replace("\r\n", "\n")
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]+", " ", cleaned)

    return cleaned.strip()


def split_markdown_sections(
    content: str,
) -> List[Tuple[str, str]]:
    """
    Split a Markdown document using its headings.

    Each returned item contains:
    - section title
    - section content
    """
    content = clean_text(content)

    if not content:
        return []

    sections: List[Tuple[str, str]] = []

    current_heading = "General Information"
    current_lines: List[str] = []

    for line in content.splitlines():
        heading_match = re.match(
            r"^\s*#{1,6}\s+(.+?)\s*$",
            line,
        )

        if heading_match:
            section_text = clean_text(
                "\n".join(current_lines)
            )

            if section_text:
                sections.append((
                    current_heading,
                    section_text,
                ))

            current_heading = heading_match.group(1).strip()
            current_lines = []

        else:
            current_lines.append(line)

    final_section_text = clean_text(
        "\n".join(current_lines)
    )

    if final_section_text:
        sections.append((
            current_heading,
            final_section_text,
        ))

    return sections


def split_large_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> List[str]:
    """
    Divide long sections into smaller overlapping chunks.

    The function attempts to split near paragraph or sentence
    boundaries rather than cutting words randomly.
    """
    cleaned_text = clean_text(text)

    if not cleaned_text:
        return []

    if len(cleaned_text) <= chunk_size:
        return [cleaned_text]

    chunks: List[str] = []
    start = 0
    text_length = len(cleaned_text)

    while start < text_length:
        end = min(
            start + chunk_size,
            text_length,
        )

        if end < text_length:
            possible_breaks = [
                cleaned_text.rfind("\n\n", start, end),
                cleaned_text.rfind(". ", start, end),
                cleaned_text.rfind("\n", start, end),
                cleaned_text.rfind(" ", start, end),
            ]

            best_break = max(possible_breaks)

            minimum_break_position = (
                start + int(chunk_size * 0.6)
            )

            if best_break >= minimum_break_position:
                end = best_break + 1

        chunk = cleaned_text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= text_length:
            break

        next_start = max(
            end - overlap,
            start + 1,
        )

        start = next_start

    return chunks


def create_chunk_id(
    filename: str,
    section: str,
    index: int,
    text: str,
) -> str:
    """
    Create a stable ID for a static knowledge chunk.
    """
    raw_value = (
        f"{filename}|{section}|{index}|{text}"
    )

    digest = hashlib.sha256(
        raw_value.encode("utf-8")
    ).hexdigest()[:16]

    safe_filename = re.sub(
        r"[^a-zA-Z0-9_-]+",
        "_",
        Path(filename).stem,
    ).strip("_")

    return (
        f"knowledge_{safe_filename}_{index}_{digest}"
    )


def load_knowledge_file(
    file_path: Path,
) -> List[Dict[str, Any]]:
    """
    Load one Markdown or text file and convert it into RAG chunks.
    """
    try:
        content = file_path.read_text(
            encoding="utf-8"
        )

    except UnicodeDecodeError:
        content = file_path.read_text(
            encoding="utf-8-sig"
        )

    sections = split_markdown_sections(content)
    chunks: List[Dict[str, Any]] = []

    chunk_counter = 1

    for section_title, section_content in sections:
        section_chunks = split_large_text(
            section_content
        )

        for section_chunk in section_chunks:
            chunk_text = (
                f"Document: {file_path.stem}\n"
                f"Section: {section_title}\n\n"
                f"{section_chunk}"
            )

            chunks.append({
                "id": create_chunk_id(
                    filename=file_path.name,
                    section=section_title,
                    index=chunk_counter,
                    text=chunk_text,
                ),
                "text": chunk_text,
                "metadata": {
                    "source_type": "website_knowledge",
                    "source": file_path.name,
                    "section": section_title,
                    "document_name": file_path.stem,
                },
            })

            chunk_counter += 1

    return chunks


def load_static_knowledge_chunks() -> List[Dict[str, Any]]:
    """
    Load all supported files from the knowledge_docs folder.
    """
    if not KNOWLEDGE_DIRECTORY.exists():
        print(
            "Knowledge directory does not exist: "
            f"{KNOWLEDGE_DIRECTORY}"
        )
        return []

    all_chunks: List[Dict[str, Any]] = []

    files = sorted(
        file_path
        for file_path in KNOWLEDGE_DIRECTORY.iterdir()
        if (
            file_path.is_file()
            and file_path.suffix.lower()
            in SUPPORTED_EXTENSIONS
        )
    )

    for file_path in files:
        try:
            file_chunks = load_knowledge_file(
                file_path
            )

            all_chunks.extend(file_chunks)

        except Exception as error:
            print(
                f"Failed to load knowledge file "
                f"{file_path.name}: {error}"
            )

    return all_chunks