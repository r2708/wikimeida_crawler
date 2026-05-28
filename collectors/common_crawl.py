"""
Common Crawl WET file downloader and streamer.

Downloads WET (Web Extracted Text) files from the latest Common Crawl snapshot
via the public S3 bucket (no AWS credentials required). Filters to English-only
content using fasttext before yielding records.
"""

import gzip
import io
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Optional

import requests
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

CC_S3_BASE = "https://data.commoncrawl.org"
CC_PATHS_URL = "https://data.commoncrawl.org/crawl-data/{crawl_id}/wet.paths.gz"


def load_config(config_path: str = "config.yaml") -> dict:
    """Load pipeline configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _expand_env_vars(config: dict) -> dict:
    """Expand environment variable references in config values."""
    import json
    import os

    config_str = json.dumps(config)
    for key, value in os.environ.items():
        config_str = config_str.replace(f"${{{key}}}", value)
    return json.loads(config_str)


def retry_request(
    url: str,
    max_retries: int = 3,
    backoff_base: float = 2.0,
    backoff_max: float = 60.0,
    timeout: int = 120,
    stream: bool = False,
) -> requests.Response:
    """
    Perform an HTTP GET with exponential backoff retry.

    Args:
        url: Target URL.
        max_retries: Maximum number of retry attempts.
        backoff_base: Base multiplier for exponential backoff.
        backoff_max: Maximum wait time between retries in seconds.
        timeout: Request timeout in seconds.
        stream: Whether to stream the response.

    Returns:
        requests.Response on success.

    Raises:
        requests.RequestException: If all retries are exhausted.
    """
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=timeout, stream=stream)
            resp.raise_for_status()
            return resp
        except (requests.RequestException, requests.HTTPError) as exc:
            wait = min(backoff_base ** attempt, backoff_max)
            logger.warning(
                "Request failed (attempt %d/%d): %s. Retrying in %.1fs",
                attempt + 1,
                max_retries,
                exc,
                wait,
            )
            if attempt < max_retries - 1:
                time.sleep(wait)
            else:
                raise


def load_fasttext_model(model_path: str):
    """
    Load the fasttext language identification model.

    Args:
        model_path: Path to the lid.176.bin model file.

    Returns:
        Loaded fasttext model, or None if unavailable.
    """
    try:
        import fasttext

        model = fasttext.load_model(model_path)
        logger.info("Loaded fasttext model from %s", model_path)
        return model
    except Exception as exc:
        logger.warning("Could not load fasttext model: %s. Language filter disabled.", exc)
        return None


def detect_language(model, text: str, threshold: float = 0.8) -> tuple[str, float]:
    """
    Detect the language of a text snippet using fasttext.

    Args:
        model: Loaded fasttext model.
        text: Text to classify.
        threshold: Minimum confidence to accept the prediction.

    Returns:
        Tuple of (language_code, confidence). Returns ('unknown', 0.0) on failure.
    """
    if model is None:
        return ("en", 1.0)
    try:
        # fasttext expects single-line input
        sample = text[:500].replace("\n", " ")
        labels, probs = model.predict(sample, k=1)
        lang = labels[0].replace("__label__", "")
        conf = float(probs[0])
        return (lang, conf)
    except Exception:
        return ("unknown", 0.0)


def fetch_wet_paths(crawl_id: str, max_files: int) -> list[str]:
    """
    Fetch the list of WET file paths for a given Common Crawl snapshot.

    Args:
        crawl_id: Common Crawl snapshot identifier (e.g. 'CC-MAIN-2024-10').
        max_files: Maximum number of WET file paths to return.

    Returns:
        List of relative WET file paths.
    """
    url = CC_PATHS_URL.format(crawl_id=crawl_id)
    logger.info("Fetching WET paths from %s", url)

    resp = retry_request(url, stream=True)
    raw = b""
    for chunk in resp.iter_content(chunk_size=65536):
        raw += chunk

    paths = gzip.decompress(raw).decode("utf-8").strip().splitlines()
    logger.info("Found %d WET paths, using first %d", len(paths), max_files)
    return paths[:max_files]


def parse_wet_stream(stream: io.IOBase) -> Generator[dict, None, None]:
    """
    Parse a WET file stream and yield individual document records.

    WET files use WARC format. Each record has headers followed by the
    extracted text content.

    Args:
        stream: File-like object containing the (decompressed) WET content.

    Yields:
        Dicts with keys: url, content_length, text.
    """
    current_url = None
    current_length = 0
    in_content = False
    content_lines: list[str] = []
    header_done = False
    is_conversion = False

    for raw_line in stream:
        try:
            line = raw_line.decode("utf-8", errors="replace")
        except AttributeError:
            line = raw_line

        stripped = line.rstrip("\r\n")

        if stripped == "WARC/1.0":
            # New WARC record — flush previous if any
            if is_conversion and current_url and content_lines:
                text = "".join(content_lines).strip()
                if text:
                    yield {
                        "url": current_url,
                        "content_length": current_length,
                        "text": text,
                    }
            current_url = None
            current_length = 0
            in_content = False
            content_lines = []
            header_done = False
            is_conversion = False
            continue

        if not header_done:
            if stripped.startswith("WARC-Type:"):
                is_conversion = "conversion" in stripped.lower()
            elif stripped.startswith("WARC-Target-URI:"):
                current_url = stripped.split(":", 1)[1].strip()
            elif stripped.startswith("Content-Length:"):
                try:
                    current_length = int(stripped.split(":", 1)[1].strip())
                except ValueError:
                    current_length = 0
            elif stripped == "":
                header_done = True
                in_content = True
        elif in_content:
            content_lines.append(line)

    # Flush last record
    if is_conversion and current_url and content_lines:
        text = "".join(content_lines).strip()
        if text:
            yield {"url": current_url, "content_length": current_length, "text": text}


def estimate_token_count(text: str) -> int:
    """
    Estimate token count using whitespace-based approximation.

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    return max(1, int(len(text.split()) / 0.75))


def build_record(url: str, text: str, scraped_at: str) -> dict:
    """
    Build a unified schema record for a Common Crawl document.

    Args:
        url: Source URL of the document.
        text: Extracted plain text.
        scraped_at: ISO 8601 collection timestamp.

    Returns:
        Dictionary conforming to the unified pipeline schema.
    """
    token_count = estimate_token_count(text)
    punct_count = sum(1 for c in text if c in ".,;:!?\"'()-")
    punct_ratio = punct_count / max(len(text), 1)
    quality_score = min(1.0, max(0.0, 1.0 - punct_ratio * 2))

    return {
        "id": str(uuid.uuid4()),
        "source": "common_crawl",
        "type": "text",
        "language": "en",
        "text": text,
        "metadata": {
            "url": url,
            "license": "Common Crawl Terms of Use",
            "scraped_at": scraped_at,
            "quality_score": round(quality_score, 4),
            "token_count": token_count,
        },
    }


def stream_wet_file(
    wet_path: str,
    fasttext_model,
    lang_threshold: float,
    scraped_at: str,
    chunk_size: int = 65536,
) -> Generator[dict, None, None]:
    """
    Stream a single WET file from Common Crawl S3, filtering to English.

    Downloads the gzip-compressed WET file in streaming mode, decompresses
    on the fly, and yields English-only document records.

    Args:
        wet_path: Relative path to the WET file on Common Crawl S3.
        fasttext_model: Loaded fasttext model for language detection.
        lang_threshold: Minimum confidence for English classification.
        scraped_at: ISO 8601 collection timestamp.
        chunk_size: Download chunk size in bytes.

    Yields:
        Unified schema record dictionaries for English documents.
    """
    url = f"{CC_S3_BASE}/{wet_path}"
    logger.debug("Streaming WET file: %s", url)

    try:
        resp = retry_request(url, stream=True, timeout=300)
    except Exception as exc:
        logger.error("Failed to fetch WET file %s: %s", wet_path, exc)
        return

    # Stream and decompress gzip on the fly
    buf = io.BytesIO()
    for chunk in resp.iter_content(chunk_size=chunk_size):
        if chunk:
            buf.write(chunk)

    buf.seek(0)
    try:
        with gzip.GzipFile(fileobj=buf) as gz:
            for doc in parse_wet_stream(gz):
                text = doc["text"]
                if not text or len(text) < 200:
                    continue

                lang, conf = detect_language(fasttext_model, text, lang_threshold)
                if lang != "en" or conf < lang_threshold:
                    continue

                yield build_record(doc["url"], text, scraped_at)
    except Exception as exc:
        logger.error("Error parsing WET file %s: %s", wet_path, exc)


def _cc_checkpoint_path(config: dict) -> Path:
    """Return path to the Common Crawl WET-file checkpoint."""
    return Path(config["checkpoint_dir"]) / "common_crawl_stream.json"


def _load_cc_checkpoint(config: dict) -> dict:
    """Load Common Crawl checkpoint. Returns {} if missing."""
    import json
    cp = _cc_checkpoint_path(config)
    if not cp.exists():
        return {}
    try:
        with open(cp, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_cc_checkpoint(config: dict, next_index: int, total_yielded: int) -> None:
    """Save the index of the next WET file to process."""
    import json
    cp = _cc_checkpoint_path(config)
    cp.parent.mkdir(parents=True, exist_ok=True)
    with open(cp, "w") as f:
        json.dump({"next_wet_index": next_index, "total_yielded": total_yielded}, f)


def clear_cc_checkpoint(config: dict) -> None:
    """Remove Common Crawl checkpoint after successful completion."""
    cp = _cc_checkpoint_path(config)
    if cp.exists():
        cp.unlink()
        logger.info("Common Crawl checkpoint cleared.")


def has_cc_checkpoint(config: dict) -> bool:
    """Return True if a resumable Common Crawl checkpoint exists."""
    data = _load_cc_checkpoint(config)
    return bool(data) and data.get("next_wet_index", 0) > 0


def collect(
    config: Optional[dict] = None,
    config_path: str = "config.yaml",
) -> Generator[dict, None, None]:
    """
    Main entry point for the Common Crawl collector.

    Fetches WET file paths for the configured crawl snapshot, then streams
    English documents from each file. Supports resume via a per-file
    checkpoint — on restart it skips already-completed WET files.

    Args:
        config: Pre-loaded config dict. If None, loads from config_path.
        config_path: Path to config.yaml.

    Yields:
        Unified schema record dictionaries.
    """
    if config is None:
        config = _expand_env_vars(load_config(config_path))

    src_cfg = config["sources"]["common_crawl"]
    if not src_cfg.get("enabled", True):
        logger.info("Common Crawl collector is disabled in config.")
        return

    crawl_id = src_cfg.get("crawl_id", "CC-MAIN-2024-10")
    max_wet_files = src_cfg.get("max_wet_files", 1000)
    lang_threshold = config.get("fasttext_confidence_threshold", 0.8)
    fasttext_model_path = config.get("fasttext_model_path", "./models/lid.176.bin")

    fasttext_model = load_fasttext_model(fasttext_model_path)
    scraped_at = datetime.now(timezone.utc).isoformat()

    wet_paths = fetch_wet_paths(crawl_id, max_wet_files)

    # Resume support — skip already-completed WET files
    cp_data = _load_cc_checkpoint(config)
    start_index = cp_data.get("next_wet_index", 0)
    total_yielded = cp_data.get("total_yielded", 0)

    if start_index > 0:
        logger.info(
            "Resuming Common Crawl from WET file %d/%d (%d records already collected)",
            start_index + 1, len(wet_paths), total_yielded,
        )
    else:
        logger.info("Starting Common Crawl collection from WET file 1/%d", len(wet_paths))

    for i, wet_path in enumerate(wet_paths):
        # Skip files already processed before the crash
        if i < start_index:
            continue

        logger.info("Processing WET file %d/%d: %s", i + 1, len(wet_paths), wet_path)
        file_count = 0
        for record in stream_wet_file(
            wet_path, fasttext_model, lang_threshold, scraped_at
        ):
            yield record
            total_yielded += 1
            file_count += 1

        logger.info(
            "WET file %d complete: %d records (total: %d)",
            i + 1,
            file_count,
            total_yielded,
        )

        # Save checkpoint after every completed WET file
        _save_cc_checkpoint(config, i + 1, total_yielded)

    clear_cc_checkpoint(config)
    logger.info("Common Crawl collection complete. Total records: %d", total_yielded)


if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    cfg = _expand_env_vars(load_config(cfg_path))

    out_dir = Path(cfg["processed_dir"]) / "common_crawl"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "common_crawl.jsonl"

    logger.info("Writing Common Crawl records to %s", out_file)
    count = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for rec in collect(config=cfg):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1
            if count % 10000 == 0:
                logger.info("Written %d records", count)

    logger.info("Common Crawl collection complete. Total records: %d", count)
