"""
Quality filter processor.

Applies length, punctuation ratio, numeric content ratio, and spam pattern
filters to records. Chunks documents that exceed the maximum token limit.
Operates on unified schema records and yields only those passing all checks.
"""

import logging
import re
from typing import Generator, Iterator, Optional

logger = logging.getLogger(__name__)

# Spam pattern indicators
_SPAM_PATTERNS = [
    re.compile(r"(?:click here|buy now|free offer|limited time|act now)", re.IGNORECASE),
    re.compile(r"(?:viagra|cialis|casino|poker|lottery|prize|winner)", re.IGNORECASE),
    re.compile(r"(?:\$\d+|\d+\s*(?:USD|EUR|GBP)).*(?:free|discount|off)", re.IGNORECASE),
    re.compile(r"(?:unsubscribe|opt.?out|remove me from)", re.IGNORECASE),
    re.compile(r"(?:http[s]?://\S+){5,}"),  # 5+ URLs in a row
]

# Patterns that indicate low-quality machine-generated or scraped content
_LOW_QUALITY_PATTERNS = [
    re.compile(r"(?:lorem ipsum)", re.IGNORECASE),
    re.compile(r"(?:test test test|foo bar baz)", re.IGNORECASE),
    re.compile(r"(.)\1{20,}"),  # Same character repeated 20+ times
]


def estimate_token_count(text: str) -> int:
    """
    Estimate token count using whitespace-based approximation.

    Uses ~0.75 words per token ratio for prose, ~4 chars per token for code.

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    words = len(text.split())
    return max(1, int(words / 0.75))


def compute_punctuation_ratio(text: str) -> float:
    """
    Compute the ratio of punctuation characters to total characters.

    Args:
        text: Input text.

    Returns:
        Float between 0.0 and 1.0 representing punctuation density.
    """
    if not text:
        return 0.0
    punct_chars = sum(1 for c in text if c in '.,;:!?"\'-()[]{}')
    return punct_chars / len(text)


def compute_numeric_ratio(text: str) -> float:
    """
    Compute the ratio of numeric characters to total characters.

    Args:
        text: Input text.

    Returns:
        Float between 0.0 and 1.0 representing numeric character density.
    """
    if not text:
        return 0.0
    numeric_chars = sum(1 for c in text if c.isdigit())
    return numeric_chars / len(text)


def has_spam_patterns(text: str) -> bool:
    """
    Check whether text contains known spam indicator patterns.

    Args:
        text: Input text.

    Returns:
        True if any spam pattern is detected.
    """
    sample = text[:2000]  # Check only the first 2000 chars for efficiency
    for pattern in _SPAM_PATTERNS:
        if pattern.search(sample):
            return True
    return False


def has_low_quality_patterns(text: str) -> bool:
    """
    Check whether text contains low-quality content patterns.

    Args:
        text: Input text.

    Returns:
        True if any low-quality pattern is detected.
    """
    for pattern in _LOW_QUALITY_PATTERNS:
        if pattern.search(text):
            return True
    return False


def chunk_text(text: str, max_tokens: int, overlap_tokens: int = 50) -> list[str]:
    """
    Split a long text into overlapping chunks of at most max_tokens.

    Uses word-level splitting to avoid cutting mid-word. Adds a small
    overlap between chunks to preserve context at boundaries.

    Args:
        text: Input text to chunk.
        max_tokens: Maximum tokens per chunk.
        overlap_tokens: Number of tokens to overlap between consecutive chunks.

    Returns:
        List of text chunks.
    """
    words = text.split()
    if not words:
        return []

    # Approximate words per token (0.75 words/token → ~1.33 tokens/word)
    words_per_chunk = int(max_tokens * 0.75)
    overlap_words = int(overlap_tokens * 0.75)

    if len(words) <= words_per_chunk:
        return [text]

    chunks = []
    start = 0
    while start < len(words):
        end = min(start + words_per_chunk, len(words))
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        if end >= len(words):
            break
        start = end - overlap_words

    return chunks


def passes_quality_filter(
    record: dict,
    min_text_tokens: int = 100,
    min_code_tokens: int = 50,
    max_tokens: int = 32768,
    max_punct_ratio: float = 0.30,
    max_numeric_ratio: float = 0.50,
) -> tuple[bool, str]:
    """
    Check whether a record passes all quality filters.

    Args:
        record: Unified schema record dict.
        min_text_tokens: Minimum token count for text/instruction records.
        min_code_tokens: Minimum token count for code records.
        max_tokens: Maximum token count (records exceeding this should be chunked).
        max_punct_ratio: Maximum allowed punctuation ratio.
        max_numeric_ratio: Maximum allowed numeric character ratio.

    Returns:
        Tuple of (passes, rejection_reason). rejection_reason is empty string if passes.
    """
    text = record.get("text", "")
    record_type = record.get("type", "text")

    if not text:
        return (False, "empty_text")

    token_count = estimate_token_count(text)
    min_tokens = min_code_tokens if record_type == "code" else min_text_tokens

    if token_count < min_tokens:
        return (False, f"too_short:{token_count}")

    if token_count > max_tokens:
        return (False, f"too_long:{token_count}")

    # Skip ratio checks for code — code legitimately has high punctuation/numeric content
    if record_type != "code":
        punct_ratio = compute_punctuation_ratio(text)
        if punct_ratio > max_punct_ratio:
            return (False, f"high_punct:{punct_ratio:.3f}")

        numeric_ratio = compute_numeric_ratio(text)
        if numeric_ratio > max_numeric_ratio:
            return (False, f"high_numeric:{numeric_ratio:.3f}")

        if has_spam_patterns(text):
            return (False, "spam_pattern")

        if has_low_quality_patterns(text):
            return (False, "low_quality_pattern")

    return (True, "")


def filter_and_chunk_record(
    record: dict,
    min_text_tokens: int = 100,
    min_code_tokens: int = 50,
    max_tokens: int = 32768,
    max_punct_ratio: float = 0.30,
    max_numeric_ratio: float = 0.50,
) -> list[dict]:
    """
    Apply quality filters and chunk oversized records.

    Records that are too long are split into chunks, each of which is
    independently validated. Records that fail quality checks are dropped.

    Args:
        record: Unified schema record dict.
        min_text_tokens: Minimum token count for text records.
        min_code_tokens: Minimum token count for code records.
        max_tokens: Maximum token count before chunking.
        max_punct_ratio: Maximum allowed punctuation ratio.
        max_numeric_ratio: Maximum allowed numeric character ratio.

    Returns:
        List of valid record dicts (may be empty if record fails filters,
        or contain multiple dicts if the record was chunked).
    """
    import uuid

    text = record.get("text", "")
    record_type = record.get("type", "text")

    if not text:
        return []

    token_count = estimate_token_count(text)

    # If the record is too long, chunk it first
    if token_count > max_tokens:
        chunks = chunk_text(text, max_tokens)
        results = []
        for chunk in chunks:
            chunk_record = dict(record)
            chunk_record["id"] = str(uuid.uuid4())
            chunk_record["text"] = chunk
            if "metadata" in chunk_record:
                chunk_record["metadata"] = dict(chunk_record["metadata"])
                chunk_record["metadata"]["token_count"] = estimate_token_count(chunk)
                chunk_record["metadata"]["chunked"] = True

            passes, _ = passes_quality_filter(
                chunk_record,
                min_text_tokens=min_text_tokens,
                min_code_tokens=min_code_tokens,
                max_tokens=max_tokens,
                max_punct_ratio=max_punct_ratio,
                max_numeric_ratio=max_numeric_ratio,
            )
            if passes:
                results.append(chunk_record)
        return results

    # Single record quality check
    passes, reason = passes_quality_filter(
        record,
        min_text_tokens=min_text_tokens,
        min_code_tokens=min_code_tokens,
        max_tokens=max_tokens,
        max_punct_ratio=max_punct_ratio,
        max_numeric_ratio=max_numeric_ratio,
    )

    if passes:
        return [record]

    logger.debug("Record %s rejected: %s", record.get("id", "?"), reason)
    return []


def filter_stream(
    records: Iterator[dict],
    min_text_tokens: int = 100,
    min_code_tokens: int = 50,
    max_tokens: int = 32768,
    max_punct_ratio: float = 0.30,
    max_numeric_ratio: float = 0.50,
    log_interval: int = 10_000,
) -> Generator[dict, None, None]:
    """
    Apply quality filters to a stream of records.

    Chunks oversized records and drops records that fail quality checks.
    Logs rejection statistics at regular intervals.

    Args:
        records: Input stream of unified schema record dicts.
        min_text_tokens: Minimum token count for text records.
        min_code_tokens: Minimum token count for code records.
        max_tokens: Maximum token count before chunking.
        max_punct_ratio: Maximum allowed punctuation ratio.
        max_numeric_ratio: Maximum allowed numeric character ratio.
        log_interval: How often to log progress (in records processed).

    Yields:
        Records that pass all quality filters.
    """
    from collections import defaultdict

    total_in = 0
    total_out = 0
    rejection_reasons: dict[str, int] = defaultdict(int)

    for record in records:
        total_in += 1
        results = filter_and_chunk_record(
            record,
            min_text_tokens=min_text_tokens,
            min_code_tokens=min_code_tokens,
            max_tokens=max_tokens,
            max_punct_ratio=max_punct_ratio,
            max_numeric_ratio=max_numeric_ratio,
        )

        if not results:
            # Determine rejection reason for stats
            text = record.get("text", "")
            token_count = estimate_token_count(text)
            record_type = record.get("type", "text")
            min_tok = min_code_tokens if record_type == "code" else min_text_tokens
            if token_count < min_tok:
                rejection_reasons["too_short"] += 1
            elif compute_punctuation_ratio(text) > max_punct_ratio:
                rejection_reasons["high_punct"] += 1
            elif compute_numeric_ratio(text) > max_numeric_ratio:
                rejection_reasons["high_numeric"] += 1
            elif has_spam_patterns(text):
                rejection_reasons["spam"] += 1
            else:
                rejection_reasons["other"] += 1
        else:
            for result in results:
                total_out += 1
                yield result

        if total_in % log_interval == 0:
            rejection_rate = (total_in - total_out) / total_in * 100 if total_in > 0 else 0
            logger.info(
                "Quality filter: %d in, %d out (%.1f%% rejection rate)",
                total_in,
                total_out,
                rejection_rate,
            )

    rejection_rate = (total_in - total_out) / total_in * 100 if total_in > 0 else 0
    logger.info(
        "Quality filter complete: %d in, %d out (%.1f%% rejection rate). Reasons: %s",
        total_in,
        total_out,
        rejection_rate,
        dict(rejection_reasons),
    )
