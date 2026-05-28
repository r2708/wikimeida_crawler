"""
Language identification filter.

Uses the fasttext lid.176.bin model to identify the language of each record.
Keeps only English records with confidence above the configured threshold.
Logs rejection rates per source for monitoring.
"""

import logging
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Generator, Optional

logger = logging.getLogger(__name__)

# URL to download the fasttext language ID model
FASTTEXT_MODEL_URL = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"


def download_fasttext_model(model_path: str) -> bool:
    """
    Download the fasttext language identification model if not present.

    Args:
        model_path: Local path where the model should be saved.

    Returns:
        True if the model is available (downloaded or already present).
    """
    import requests

    dest = Path(model_path)
    if dest.exists():
        logger.info("fasttext model already present at %s", dest)
        return True

    dest.parent.mkdir(parents=True, exist_ok=True)
    logger.info("Downloading fasttext model from %s", FASTTEXT_MODEL_URL)

    try:
        resp = requests.get(FASTTEXT_MODEL_URL, stream=True, timeout=300)
        resp.raise_for_status()
        with open(dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=65536):
                if chunk:
                    f.write(chunk)
        logger.info("fasttext model downloaded to %s (%.1f MB)", dest, dest.stat().st_size / 1e6)
        return True
    except Exception as exc:
        logger.error("Failed to download fasttext model: %s", exc)
        return False


def load_model(model_path: str):
    """
    Load the fasttext language identification model.

    Attempts to download the model if it is not present at the given path.

    Args:
        model_path: Path to the lid.176.bin model file.

    Returns:
        Loaded fasttext model object, or None if loading fails.
    """
    try:
        import fasttext

        path = Path(model_path)
        if not path.exists():
            logger.warning("fasttext model not found at %s. Attempting download.", model_path)
            if not download_fasttext_model(model_path):
                logger.error("Could not obtain fasttext model. Language filter will pass all records.")
                return None

        # Suppress fasttext's own warning output
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = fasttext.load_model(str(path))

        logger.info("Loaded fasttext model from %s", path)
        return model
    except ImportError:
        logger.error("fasttext not installed. Run: pip install fasttext-wheel")
        return None
    except Exception as exc:
        logger.error("Failed to load fasttext model: %s", exc)
        return None


def detect_language(model, text: str) -> tuple[str, float]:
    """
    Detect the language of a text sample using fasttext.

    Uses the first 500 characters for efficiency.

    Args:
        model: Loaded fasttext model.
        text: Text to classify.

    Returns:
        Tuple of (language_code, confidence_score).
        Returns ('en', 1.0) if model is None (passthrough mode).
    """
    if model is None:
        return ("en", 1.0)

    try:
        # fasttext requires single-line input
        sample = text[:500].replace("\n", " ").strip()
        if not sample:
            return ("unknown", 0.0)

        labels, probs = model.predict(sample, k=1)
        lang = labels[0].replace("__label__", "")
        conf = float(probs[0])
        return (lang, conf)
    except Exception as exc:
        logger.debug("Language detection error: %s", exc)
        return ("unknown", 0.0)


def is_english(model, text: str, threshold: float = 0.8) -> tuple[bool, str, float]:
    """
    Determine whether a text is English with sufficient confidence.

    Args:
        model: Loaded fasttext model.
        text: Text to evaluate.
        threshold: Minimum confidence score to accept as English.

    Returns:
        Tuple of (is_english, detected_language, confidence).
    """
    lang, conf = detect_language(model, text)
    return (lang == "en" and conf >= threshold, lang, conf)


class LanguageFilterStats:
    """
    Tracks language filter statistics per source for reporting.
    """

    def __init__(self):
        """Initialize counters for tracking filter statistics."""
        self.total_by_source: dict[str, int] = defaultdict(int)
        self.accepted_by_source: dict[str, int] = defaultdict(int)
        self.rejected_by_source: dict[str, int] = defaultdict(int)
        self.lang_distribution: dict[str, int] = defaultdict(int)

    def record(self, source: str, accepted: bool, lang: str) -> None:
        """
        Record a filter decision for a single record.

        Args:
            source: Source name from the record metadata.
            accepted: Whether the record was accepted.
            lang: Detected language code.
        """
        self.total_by_source[source] += 1
        if accepted:
            self.accepted_by_source[source] += 1
        else:
            self.rejected_by_source[source] += 1
            self.lang_distribution[lang] += 1

    def log_summary(self) -> None:
        """Log a summary of filter statistics per source."""
        logger.info("=== Language Filter Summary ===")
        for source in sorted(self.total_by_source):
            total = self.total_by_source[source]
            accepted = self.accepted_by_source[source]
            rejected = self.rejected_by_source[source]
            rate = rejected / total * 100 if total > 0 else 0
            logger.info(
                "  %s: %d total, %d accepted, %d rejected (%.1f%% rejection rate)",
                source,
                total,
                accepted,
                rejected,
                rate,
            )

        if self.lang_distribution:
            top_langs = sorted(
                self.lang_distribution.items(), key=lambda x: x[1], reverse=True
            )[:10]
            logger.info("  Top rejected languages: %s", top_langs)


def filter_records(
    records: Generator[dict, None, None],
    model_path: str = "./models/lid.176.bin",
    threshold: float = 0.8,
    log_interval: int = 10000,
) -> Generator[dict, None, None]:
    """
    Filter a stream of records to English-only using fasttext.

    Yields only records where the text is detected as English with
    confidence above the threshold. Logs rejection rates per source.

    Args:
        records: Input stream of unified schema record dicts.
        model_path: Path to the fasttext lid.176.bin model.
        threshold: Minimum confidence score to accept as English.
        log_interval: How often to log progress (in records processed).

    Yields:
        Records classified as English with sufficient confidence.
    """
    model = load_model(model_path)
    stats = LanguageFilterStats()
    processed = 0

    for record in records:
        text = record.get("text", "")
        source = record.get("source", "unknown")

        # Code records from known English sources skip language detection
        record_type = record.get("type", "text")
        if record_type == "code":
            stats.record(source, True, "en")
            processed += 1
            yield record
            continue

        accepted, lang, conf = is_english(model, text, threshold)
        stats.record(source, accepted, lang)
        processed += 1

        if accepted:
            yield record

        if processed % log_interval == 0:
            logger.info("Language filter: processed %d records", processed)

    stats.log_summary()
    logger.info("Language filter complete. Processed %d records.", processed)
