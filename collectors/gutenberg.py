"""
Project Gutenberg book downloader and parser.

Downloads English plain-text books from Project Gutenberg mirrors,
strips the standard Gutenberg header/footer boilerplate, and yields
clean book records in the unified pipeline schema.
"""

import csv
import io
import logging
import re
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Optional

import requests
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Gutenberg catalog CSV URL
CATALOG_URL = "https://www.gutenberg.org/cache/epub/feeds/pg_catalog.csv"

# Mirror base for plain-text files
MIRROR_BASE = "https://www.gutenberg.org/cache/epub"

# Regex patterns for stripping Gutenberg boilerplate
_HEADER_RE = re.compile(
    r"\*{3}\s*START OF (THE|THIS) PROJECT GUTENBERG EBOOK.*?\*{3}",
    re.IGNORECASE | re.DOTALL,
)
_FOOTER_RE = re.compile(
    r"\*{3}\s*END OF (THE|THIS) PROJECT GUTENBERG EBOOK.*",
    re.IGNORECASE | re.DOTALL,
)
_PRODUCED_RE = re.compile(
    r"Produced by.*?\n\n",
    re.IGNORECASE | re.DOTALL,
)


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


def fetch_catalog(catalog_url: str) -> list[dict]:
    """
    Download and parse the Project Gutenberg catalog CSV.

    Filters to English plain-text books only.

    Args:
        catalog_url: URL of the pg_catalog.csv file.

    Returns:
        List of catalog entry dicts with keys: Text#, Title, Authors, Language, Subjects.
    """
    logger.info("Fetching Gutenberg catalog from %s", catalog_url)
    resp = retry_request(catalog_url, timeout=120)
    content = resp.content.decode("utf-8", errors="replace")

    reader = csv.DictReader(io.StringIO(content))
    books = []
    for row in reader:
        lang = row.get("Language", "").strip().lower()
        subjects = row.get("Subjects", "").lower()
        # Keep English books, skip audio/image collections
        if lang == "en" and "audio" not in subjects and "image" not in subjects:
            books.append(row)

    logger.info("Catalog loaded: %d English books found", len(books))
    return books


def strip_gutenberg_boilerplate(text: str) -> str:
    """
    Remove Project Gutenberg header and footer boilerplate from book text.

    Args:
        text: Raw book text including Gutenberg header/footer.

    Returns:
        Clean book text with boilerplate removed.
    """
    # Remove header (everything up to and including the START marker)
    header_match = _HEADER_RE.search(text)
    if header_match:
        text = text[header_match.end():]

    # Remove footer (everything from END marker onwards)
    footer_match = _FOOTER_RE.search(text)
    if footer_match:
        text = text[: footer_match.start()]

    # Remove "Produced by" credits that sometimes appear after the header
    text = _PRODUCED_RE.sub("", text, count=1)

    # Normalize whitespace
    text = re.sub(r"\r\n", "\n", text)
    text = re.sub(r"\r", "\n", text)
    text = re.sub(r"\n{4,}", "\n\n\n", text)
    return text.strip()


def download_book_text(book_id: str, mirror_base: str) -> Optional[str]:
    """
    Download the plain-text version of a Gutenberg book.

    Tries multiple filename conventions used by the Gutenberg cache.

    Args:
        book_id: Gutenberg book ID (e.g. '1342' for Pride and Prejudice).
        mirror_base: Base URL of the Gutenberg mirror.

    Returns:
        Raw book text, or None if download fails.
    """
    # Try common filename patterns — most likely first to reduce 404s
    candidates = [
        f"{mirror_base}/{book_id}/pg{book_id}.txt",
        f"{mirror_base}/{book_id}/pg{book_id}-0.txt",
        f"{mirror_base}/{book_id}/pg{book_id}-8.txt",
        f"{mirror_base}/{book_id}/{book_id}-0.txt",
        f"{mirror_base}/{book_id}/{book_id}.txt",
    ]

    for url in candidates:
        try:
            resp = retry_request(url, timeout=60, max_retries=1)
            if resp.status_code == 200:
                encoding = resp.encoding or "utf-8"
                try:
                    return resp.content.decode(encoding, errors="replace")
                except (LookupError, UnicodeDecodeError):
                    return resp.content.decode("utf-8", errors="replace")
        except Exception:
            continue

    logger.debug("Could not download book %s from any candidate URL", book_id)
    return None


def estimate_token_count(text: str) -> int:
    """
    Estimate token count using whitespace-based approximation.

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    return max(1, int(len(text.split()) / 0.75))


def build_record(
    book_id: str,
    title: str,
    author: str,
    text: str,
    scraped_at: str,
) -> dict:
    """
    Build a unified schema record for a Gutenberg book.

    Args:
        book_id: Gutenberg book ID.
        title: Book title.
        author: Book author(s).
        text: Clean book text.
        scraped_at: ISO 8601 collection timestamp.

    Returns:
        Dictionary conforming to the unified pipeline schema.
    """
    token_count = estimate_token_count(text)
    url = f"https://www.gutenberg.org/ebooks/{book_id}"

    punct_count = sum(1 for c in text if c in ".,;:!?\"'()-")
    punct_ratio = punct_count / max(len(text), 1)
    quality_score = min(1.0, max(0.0, 1.0 - punct_ratio * 2))

    return {
        "id": str(uuid.uuid4()),
        "source": "gutenberg",
        "type": "text",
        "language": "en",
        "text": text,
        "metadata": {
            "url": url,
            "title": title,
            "author": author,
            "book_id": book_id,
            "license": "Public Domain",
            "scraped_at": scraped_at,
            "quality_score": round(quality_score, 4),
            "token_count": token_count,
        },
    }


def _gutenberg_checkpoint_path(config: dict) -> Path:
    """Return path to the Gutenberg book-index checkpoint."""
    return Path(config["checkpoint_dir"]) / "gutenberg_stream.json"


def _load_gutenberg_checkpoint(config: dict) -> dict:
    """Load Gutenberg checkpoint. Returns {} if missing."""
    import json
    cp = _gutenberg_checkpoint_path(config)
    if not cp.exists():
        return {}
    try:
        with open(cp, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def _save_gutenberg_checkpoint(config: dict, next_index: int, total_yielded: int, total_bytes: int) -> None:
    """Save the index of the next book to process."""
    import json
    cp = _gutenberg_checkpoint_path(config)
    cp.parent.mkdir(parents=True, exist_ok=True)
    with open(cp, "w") as f:
        json.dump({
            "next_book_index": next_index,
            "total_yielded": total_yielded,
            "total_bytes": total_bytes,
        }, f)


def clear_gutenberg_checkpoint(config: dict) -> None:
    """Remove Gutenberg checkpoint after successful completion."""
    cp = _gutenberg_checkpoint_path(config)
    if cp.exists():
        cp.unlink()
        logger.info("Gutenberg checkpoint cleared.")


def has_gutenberg_checkpoint(config: dict) -> bool:
    """Return True if a resumable Gutenberg checkpoint exists."""
    data = _load_gutenberg_checkpoint(config)
    return bool(data) and data.get("next_book_index", 0) > 0


def collect(
    config: Optional[dict] = None,
    config_path: str = "config.yaml",
) -> Generator[dict, None, None]:
    """
    Main entry point for the Gutenberg collector.

    Fetches the catalog, downloads each English book, strips boilerplate,
    and yields clean records. Supports resume via a per-book checkpoint.

    Args:
        config: Pre-loaded config dict. If None, loads from config_path.
        config_path: Path to config.yaml.

    Yields:
        Unified schema record dictionaries.
    """
    if config is None:
        config = _expand_env_vars(load_config(config_path))

    src_cfg = config["sources"]["gutenberg"]
    if not src_cfg.get("enabled", True):
        logger.info("Gutenberg collector is disabled in config.")
        return

    catalog_url = src_cfg.get("catalog_url", CATALOG_URL)
    mirror_base = src_cfg.get("mirror_url", MIRROR_BASE)
    target_gb = src_cfg.get("target_gb", 8)
    target_bytes = target_gb * 1024 ** 3

    scraped_at = datetime.now(timezone.utc).isoformat()

    books = fetch_catalog(catalog_url)

    # Sort by book ID descending — newer/popular books have higher IDs
    # and are more likely to be available on the mirror
    try:
        books.sort(key=lambda b: int(b.get("Text#", "0") or "0"), reverse=True)
    except Exception:
        pass

    # Resume support
    cp_data = _load_gutenberg_checkpoint(config)
    start_index = cp_data.get("next_book_index", 0)
    total_bytes = cp_data.get("total_bytes", 0)
    total_yielded = cp_data.get("total_yielded", 0)

    if start_index > 0:
        logger.info(
            "Resuming Gutenberg from book index %d (%d books done, %.2f GB collected)",
            start_index, total_yielded, total_bytes / 1e9,
        )
    else:
        logger.info("Starting Gutenberg collection from beginning.")

    total_failed = 0
    CHECKPOINT_EVERY = 100  # save checkpoint every 100 books attempted
    WORKERS = 8             # parallel download threads
    BATCH_SIZE = 40         # books per batch

    def _fetch_book(args):
        """Download and process a single book. Returns (i, record_or_None)."""
        i, book = args
        book_id = book.get("Text#", "").strip()
        title   = book.get("Title", "Unknown").strip()
        author  = book.get("Authors", "Unknown").strip()
        if not book_id:
            return i, None
        time.sleep(0.1)  # polite delay per thread (8 threads = ~80 req/s max)
        raw_text = download_book_text(book_id, mirror_base)
        if raw_text is None:
            return i, None
        clean_text = strip_gutenberg_boilerplate(raw_text)
        if len(clean_text) < 1000:
            return i, None
        return i, build_record(book_id, title, author, clean_text, scraped_at)

    # Collect remaining books into batches and process in parallel
    remaining = [(i, b) for i, b in enumerate(books) if i >= start_index]

    for batch_start in range(0, len(remaining), BATCH_SIZE):
        if total_bytes >= target_bytes:
            logger.info("Reached target of %.1f GB. Stopping.", target_bytes / 1e9)
            break

        batch = remaining[batch_start: batch_start + BATCH_SIZE]

        with ThreadPoolExecutor(max_workers=WORKERS) as executor:
            futures = {executor.submit(_fetch_book, item): item for item in batch}
            for future in as_completed(futures):
                try:
                    idx, record = future.result()
                except Exception as exc:
                    logger.debug("Book fetch error: %s", exc)
                    total_failed += 1
                    continue

                if record is None:
                    total_failed += 1
                    continue

                total_bytes += len(record["text"].encode("utf-8"))
                total_yielded += 1
                yield record

        # Checkpoint after each batch
        last_idx = batch[-1][0] + 1
        _save_gutenberg_checkpoint(config, last_idx, total_yielded, total_bytes)

        if total_yielded % 500 == 0 and total_yielded > 0:
            logger.info(
                "Gutenberg progress: %d books yielded, %.2f GB collected, %d failed",
                total_yielded, total_bytes / 1e9, total_failed,
            )

    clear_gutenberg_checkpoint(config)
    logger.info(
        "Gutenberg collection complete: %d books, %.2f GB, %d failed",
        total_yielded,
        total_bytes / 1e9,
        total_failed,
    )


if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    cfg = _expand_env_vars(load_config(cfg_path))

    out_dir = Path(cfg["processed_dir"]) / "gutenberg"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "gutenberg.jsonl"

    logger.info("Writing Gutenberg records to %s", out_file)
    count = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for rec in collect(config=cfg):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1

    logger.info("Gutenberg collection complete. Total records: %d", count)
