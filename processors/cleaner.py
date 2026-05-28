"""
Text cleaning processor.

Uses trafilatura for HTML-to-text extraction, removes PII patterns (URLs,
emails, phone numbers), normalizes unicode, and strips excess whitespace.
Operates on unified schema records and returns cleaned versions.
"""

import logging
import re
import unicodedata
from typing import Optional

logger = logging.getLogger(__name__)

# Regex patterns for PII and noise removal
_URL_RE = re.compile(
    r"https?://[^\s<>\"{}|\\^`\[\]]*",
    re.IGNORECASE,
)
_EMAIL_RE = re.compile(
    r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}",
    re.IGNORECASE,
)
_PHONE_RE = re.compile(
    r"(?<!\d)(?:\+?1[-.\s]?)?(?:\(?\d{3}\)?[-.\s]?)?\d{3}[-.\s]?\d{4}(?!\d)",
)
_EXCESS_WHITESPACE_RE = re.compile(r"[ \t]{2,}")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def extract_text_from_html(html: str) -> Optional[str]:
    """
    Extract clean text from HTML using trafilatura.

    Falls back to a simple regex-based strip if trafilatura fails.

    Args:
        html: Raw HTML string.

    Returns:
        Extracted plain text, or None if extraction fails.
    """
    try:
        import trafilatura

        result = trafilatura.extract(
            html,
            include_comments=False,
            include_tables=True,
            no_fallback=False,
            favor_precision=True,
        )
        return result
    except Exception as exc:
        logger.debug("trafilatura extraction failed: %s", exc)
        # Fallback: strip HTML tags with regex
        text = re.sub(r"<[^>]+>", " ", html)
        text = re.sub(r"&[a-zA-Z]+;", " ", text)
        return text.strip() or None


def normalize_unicode(text: str) -> str:
    """
    Normalize unicode characters to NFC form and replace problematic characters.

    Args:
        text: Input text with potentially mixed unicode.

    Returns:
        Unicode-normalized text.
    """
    # Normalize to NFC (canonical decomposition, then canonical composition)
    text = unicodedata.normalize("NFC", text)

    # Replace common lookalike characters
    replacements = {
        "\u2018": "'",   # Left single quotation mark
        "\u2019": "'",   # Right single quotation mark
        "\u201c": '"',   # Left double quotation mark
        "\u201d": '"',   # Right double quotation mark
        "\u2013": "-",   # En dash
        "\u2014": "--",  # Em dash
        "\u2026": "...", # Ellipsis
        "\u00a0": " ",   # Non-breaking space
        "\u200b": "",    # Zero-width space
        "\u200c": "",    # Zero-width non-joiner
        "\u200d": "",    # Zero-width joiner
        "\ufeff": "",    # BOM
    }
    for char, replacement in replacements.items():
        text = text.replace(char, replacement)

    return text


def remove_pii(text: str) -> str:
    """
    Remove personally identifiable information from text.

    Strips URLs, email addresses, and phone numbers.

    Args:
        text: Input text potentially containing PII.

    Returns:
        Text with PII patterns removed.
    """
    text = _URL_RE.sub(" ", text)
    text = _EMAIL_RE.sub(" ", text)
    text = _PHONE_RE.sub(" ", text)
    return text


def remove_control_characters(text: str) -> str:
    """
    Remove non-printable control characters from text.

    Preserves standard whitespace characters (tab, newline, carriage return).

    Args:
        text: Input text.

    Returns:
        Text with control characters removed.
    """
    return _CONTROL_CHARS_RE.sub("", text)


def normalize_whitespace(text: str) -> str:
    """
    Normalize whitespace by collapsing multiple spaces and excess newlines.

    Args:
        text: Input text.

    Returns:
        Text with normalized whitespace.
    """
    # Normalize line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse multiple spaces/tabs on a single line
    text = _EXCESS_WHITESPACE_RE.sub(" ", text)
    # Collapse 3+ consecutive newlines to 2
    text = _EXCESS_NEWLINES_RE.sub("\n\n", text)
    # Strip leading/trailing whitespace per line
    lines = [line.rstrip() for line in text.split("\n")]
    return "\n".join(lines).strip()


def clean_text(text: str, is_html: bool = False, remove_urls: bool = True) -> Optional[str]:
    """
    Full cleaning pipeline for a text string.

    Applies HTML extraction (if needed), unicode normalization, PII removal,
    control character removal, and whitespace normalization.

    Args:
        text: Input text or HTML string.
        is_html: Whether the input is HTML that needs extraction.
        remove_urls: Whether to remove URLs from the text.

    Returns:
        Cleaned text string, or None if the result is empty.
    """
    if not text:
        return None

    if is_html:
        extracted = extract_text_from_html(text)
        if not extracted:
            return None
        text = extracted

    text = normalize_unicode(text)
    text = remove_control_characters(text)

    if remove_urls:
        text = remove_pii(text)

    text = normalize_whitespace(text)

    return text if text else None


def clean_record(record: dict, is_html: bool = False) -> Optional[dict]:
    """
    Clean the text field of a unified schema record in place.

    Args:
        record: Unified schema record dict.
        is_html: Whether the record's text field contains HTML.

    Returns:
        Cleaned record dict, or None if the text is empty after cleaning.
    """
    original_text = record.get("text", "")
    if not original_text:
        return None

    # Code records: skip URL removal and HTML extraction
    record_type = record.get("type", "text")
    is_code = record_type == "code"

    cleaned = clean_text(
        original_text,
        is_html=is_html and not is_code,
        remove_urls=not is_code,
    )

    if not cleaned:
        return None

    record = dict(record)
    record["text"] = cleaned

    # Update token count estimate
    if "metadata" in record:
        record["metadata"] = dict(record["metadata"])
        record["metadata"]["token_count"] = max(1, len(cleaned.split()) * 4 // 3)

    return record


def process_batch(
    records: list[dict],
    is_html: bool = False,
) -> tuple[list[dict], int]:
    """
    Clean a batch of records, returning cleaned records and rejection count.

    Args:
        records: List of unified schema record dicts.
        is_html: Whether record text fields contain HTML.

    Returns:
        Tuple of (cleaned_records, rejected_count).
    """
    cleaned = []
    rejected = 0

    for record in records:
        result = clean_record(record, is_html=is_html)
        if result is not None:
            cleaned.append(result)
        else:
            rejected += 1

    return cleaned, rejected
