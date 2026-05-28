"""
Unified JSONL schema definition and validation.

Defines the canonical record schema for the LLM training dataset pipeline
and provides validation utilities to ensure all records conform before
being written to Parquet shards.
"""

import logging
import uuid
from datetime import datetime, timezone
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Valid values for the 'source' field
VALID_SOURCES = frozenset({
    "wikipedia",
    "common_crawl",
    "gutenberg",
    "the_stack",
    "github_code",
    "stackexchange",
    "synthetic",
})

# Valid values for the 'type' field
VALID_TYPES = frozenset({
    "text",
    "code",
    "instruction",
    "synthetic",
})

# Required top-level fields
REQUIRED_FIELDS = frozenset({
    "id",
    "source",
    "type",
    "language",
    "text",
    "metadata",
})

# Required metadata sub-fields
REQUIRED_METADATA_FIELDS = frozenset({
    "license",
    "scraped_at",
    "quality_score",
    "token_count",
})


def make_empty_record() -> dict:
    """
    Create an empty record conforming to the unified schema.

    Returns:
        Dict with all required fields set to their default/empty values.
    """
    return {
        "id": str(uuid.uuid4()),
        "source": "",
        "type": "text",
        "language": "en",
        "text": "",
        "metadata": {
            "url": None,
            "license": "",
            "scraped_at": datetime.now(timezone.utc).isoformat(),
            "quality_score": 0.0,
            "token_count": 0,
        },
    }


def validate_record(record: dict) -> tuple[bool, list[str]]:
    """
    Validate a record against the unified schema.

    Checks for required fields, valid enum values, and correct data types.

    Args:
        record: Record dict to validate.

    Returns:
        Tuple of (is_valid, list_of_error_messages).
        is_valid is True only if the error list is empty.
    """
    errors: list[str] = []

    if not isinstance(record, dict):
        return (False, ["record is not a dict"])

    # Check required top-level fields
    for field in REQUIRED_FIELDS:
        if field not in record:
            errors.append(f"missing required field: {field}")

    if errors:
        return (False, errors)

    # Validate field types and values
    if not isinstance(record["id"], str) or not record["id"]:
        errors.append("id must be a non-empty string")

    if record["source"] not in VALID_SOURCES:
        errors.append(f"invalid source '{record['source']}'. Must be one of: {sorted(VALID_SOURCES)}")

    if record["type"] not in VALID_TYPES:
        errors.append(f"invalid type '{record['type']}'. Must be one of: {sorted(VALID_TYPES)}")

    if not isinstance(record["language"], str) or not record["language"]:
        errors.append("language must be a non-empty string")

    if not isinstance(record["text"], str):
        errors.append("text must be a string")
    elif not record["text"].strip():
        errors.append("text must not be empty or whitespace-only")

    # Validate metadata
    metadata = record.get("metadata", {})
    if not isinstance(metadata, dict):
        errors.append("metadata must be a dict")
    else:
        for field in REQUIRED_METADATA_FIELDS:
            if field not in metadata:
                errors.append(f"missing required metadata field: {field}")

        if "quality_score" in metadata:
            qs = metadata["quality_score"]
            if not isinstance(qs, (int, float)) or not (0.0 <= float(qs) <= 1.0):
                errors.append(f"quality_score must be a float between 0 and 1, got: {qs}")

        if "token_count" in metadata:
            tc = metadata["token_count"]
            if not isinstance(tc, int) or tc < 0:
                errors.append(f"token_count must be a non-negative integer, got: {tc}")

        if "scraped_at" in metadata:
            try:
                datetime.fromisoformat(metadata["scraped_at"].replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                errors.append(f"scraped_at must be a valid ISO 8601 datetime string")

    return (len(errors) == 0, errors)


def normalize_record(record: dict) -> dict:
    """
    Normalize a record to ensure all fields conform to the schema.

    Fills in missing optional fields with defaults, coerces types where
    possible, and ensures metadata completeness.

    Args:
        record: Input record dict (may be partially formed).

    Returns:
        Normalized record dict.
    """
    now = datetime.now(timezone.utc).isoformat()

    # Ensure top-level fields exist
    normalized = {
        "id": str(record.get("id", uuid.uuid4())),
        "source": str(record.get("source", "unknown")),
        "type": str(record.get("type", "text")),
        "language": str(record.get("language", "en")),
        "text": str(record.get("text", "")),
        "metadata": {},
    }

    # Normalize source and type to valid values
    if normalized["source"] not in VALID_SOURCES:
        logger.debug("Normalizing unknown source '%s' to 'wikipedia'", normalized["source"])
        normalized["source"] = "wikipedia"

    if normalized["type"] not in VALID_TYPES:
        normalized["type"] = "text"

    # Normalize metadata
    raw_meta = record.get("metadata", {}) or {}
    text = normalized["text"]
    token_count = raw_meta.get("token_count", max(1, len(text.split()) * 4 // 3))

    normalized["metadata"] = {
        "url": raw_meta.get("url"),
        "license": str(raw_meta.get("license", "Unknown")),
        "scraped_at": str(raw_meta.get("scraped_at", now)),
        "quality_score": float(raw_meta.get("quality_score", 0.5)),
        "token_count": int(token_count),
    }

    # Carry over any extra metadata fields
    for key, value in raw_meta.items():
        if key not in normalized["metadata"]:
            normalized["metadata"][key] = value

    return normalized


def validate_and_normalize(record: dict, strict: bool = False) -> Optional[dict]:
    """
    Validate and normalize a record.

    In strict mode, returns None for any validation failure.
    In non-strict mode, attempts to normalize the record before validation.

    Args:
        record: Input record dict.
        strict: If True, reject records that fail initial validation without
                attempting normalization.

    Returns:
        Normalized record dict, or None if validation fails.
    """
    if strict:
        is_valid, errors = validate_record(record)
        if not is_valid:
            logger.debug("Record validation failed: %s", errors)
            return None
        return record

    # Non-strict: normalize first, then validate
    normalized = normalize_record(record)
    is_valid, errors = validate_record(normalized)

    if not is_valid:
        logger.debug("Record invalid after normalization: %s", errors)
        return None

    return normalized


def get_schema_as_pyarrow():
    """
    Return the PyArrow schema for the unified record format.

    Used when writing Parquet files to ensure consistent column types.

    Returns:
        pyarrow.Schema object.
    """
    import pyarrow as pa

    metadata_type = pa.struct([
        pa.field("url", pa.string()),
        pa.field("license", pa.string()),
        pa.field("scraped_at", pa.string()),
        pa.field("quality_score", pa.float32()),
        pa.field("token_count", pa.int32()),
        # Optional extended fields stored as JSON string
        pa.field("extra", pa.string()),
    ])

    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("source", pa.string()),
        pa.field("type", pa.string()),
        pa.field("language", pa.string()),
        pa.field("text", pa.large_utf8()),
        pa.field("url", pa.string()),
        pa.field("license", pa.string()),
        pa.field("scraped_at", pa.string()),
        pa.field("quality_score", pa.float32()),
        pa.field("token_count", pa.int32()),
    ])
