"""
Wikipedia XML dump downloader and parser.

Downloads the latest English Wikipedia dump from dumps.wikimedia.org,
parses articles using mwparserfromhell, and yields clean article records
in the unified pipeline schema.
"""

import bz2
import logging
import re
import time
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Optional

import mwparserfromhell
import requests
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Mediawiki XML namespace
MW_NS = "http://www.mediawiki.org/xml/export-0.11/"


def load_config(config_path: str = "config.yaml") -> dict:
    """Load pipeline configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _expand_env_vars(config: dict) -> dict:
    """Expand environment variable references in config values."""
    import os
    import json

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
    extra_headers: Optional[dict] = None,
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
        extra_headers: Optional additional HTTP headers (e.g. Range for resume).

    Returns:
        requests.Response object on success.

    Raises:
        requests.HTTPError: If all retries are exhausted.
    """
    headers = extra_headers or {}
    for attempt in range(max_retries):
        try:
            resp = requests.get(url, timeout=timeout, stream=stream, headers=headers)
            resp.raise_for_status()
            return resp
        except (requests.RequestException, requests.HTTPError) as exc:
            wait = min(backoff_base ** attempt, backoff_max)
            logger.warning(
                "Request to %s failed (attempt %d/%d): %s. Retrying in %.1fs",
                url,
                attempt + 1,
                max_retries,
                exc,
                wait,
            )
            if attempt < max_retries - 1:
                time.sleep(wait)
            else:
                raise


def download_dump(dump_url: str, raw_dir: Path, chunk_size: int = 65536) -> Path:
    """
    Download the Wikipedia BZ2 dump file to disk with resume support.

    If a partial file already exists, resumes from where it left off using
    HTTP Range requests. Logs progress every 500 MB.

    Args:
        dump_url: URL of the Wikipedia XML BZ2 dump.
        raw_dir: Directory to save the downloaded file.
        chunk_size: Download chunk size in bytes.

    Returns:
        Path to the downloaded file.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    filename = dump_url.split("/")[-1]
    dest = raw_dir / filename
    tmp = raw_dir / (filename + ".part")

    # Check if already fully downloaded
    if dest.exists():
        logger.info("Dump already downloaded: %s", dest)
        return dest

    # Resume from partial file if it exists
    resume_pos = tmp.stat().st_size if tmp.exists() else 0

    headers = {}
    if resume_pos > 0:
        headers["Range"] = f"bytes={resume_pos}-"
        logger.info(
            "Resuming Wikipedia dump download from %.2f GB (offset %d)",
            resume_pos / 1e9, resume_pos,
        )
    else:
        logger.info("Downloading Wikipedia dump from %s", dump_url)

    resp = retry_request(dump_url, stream=True, extra_headers=headers)

    # Server may return 200 (no resume) or 206 (partial content / resume OK)
    if resp.status_code == 200 and resume_pos > 0:
        logger.warning("Server does not support resume — restarting from 0")
        resume_pos = 0

    total_str = resp.headers.get("content-length", "0")
    content_length = int(total_str) if total_str.isdigit() else 0
    total = resume_pos + content_length

    downloaded = resume_pos
    last_log = resume_pos

    mode = "ab" if resume_pos > 0 else "wb"
    with open(tmp, mode) as f:
        for chunk in resp.iter_content(chunk_size=chunk_size):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if total and downloaded - last_log > 500 * 1024 * 1024:
                    pct = downloaded / total * 100
                    logger.info(
                        "Downloaded %.1f%% (%.2f GB / %.2f GB)",
                        pct, downloaded / 1e9, total / 1e9,
                    )
                    last_log = downloaded

    # Rename .part -> final filename on completion
    tmp.rename(dest)
    logger.info("Download complete: %s (%.2f GB)", dest, dest.stat().st_size / 1e9)
    return dest


def is_redirect(page_text: str) -> bool:
    """
    Check if a Wikipedia page is a redirect.

    Args:
        page_text: Raw wikitext of the page.

    Returns:
        True if the page is a redirect.
    """
    return page_text.strip().lower().startswith("#redirect")


def parse_wikitext(raw_text: str) -> str:
    """
    Convert raw wikitext to plain text using mwparserfromhell.

    Args:
        raw_text: Raw MediaWiki markup text.

    Returns:
        Clean plain text with markup stripped.
    """
    try:
        wikicode = mwparserfromhell.parse(raw_text)
        text = wikicode.strip_code(
            normalize=True,
            collapse=True,
            keep_template_params=False,
        )
        # Remove leftover template artifacts and excessive whitespace
        text = re.sub(r"\{\{[^}]*\}\}", "", text)
        text = re.sub(r"\[\[File:[^\]]*\]\]", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\[\[Image:[^\]]*\]\]", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
    except Exception as exc:
        logger.debug("mwparserfromhell parse error: %s", exc)
        # Fallback: strip obvious markup with regex
        text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", raw_text)
        text = re.sub(r"\{\{[^}]*\}\}", "", text)
        text = re.sub(r"'{2,}", "", text)
        text = re.sub(r"==+[^=]+=+", "", text)
        return text.strip()


def estimate_token_count(text: str) -> int:
    """
    Estimate token count using whitespace-based approximation (~0.75 words/token).

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    words = len(text.split())
    return max(1, int(words / 0.75))


def build_record(
    title: str,
    text: str,
    url: str,
    scraped_at: str,
) -> dict:
    """
    Build a unified schema record for a Wikipedia article.

    Args:
        title: Article title.
        text: Clean article text.
        url: Wikipedia article URL.
        scraped_at: ISO 8601 timestamp of collection.

    Returns:
        Dictionary conforming to the unified pipeline schema.
    """
    token_count = estimate_token_count(text)
    word_count = len(text.split())
    punct_count = sum(1 for c in text if c in ".,;:!?\"'()-")
    punct_ratio = punct_count / max(len(text), 1)
    quality_score = min(1.0, max(0.0, 1.0 - punct_ratio * 2))

    return {
        "id": str(uuid.uuid4()),
        "source": "wikipedia",
        "type": "text",
        "language": "en",
        "text": text,
        "metadata": {
            "url": url,
            "title": title,
            "license": "CC-BY-SA-4.0",
            "scraped_at": scraped_at,
            "quality_score": round(quality_score, 4),
            "token_count": token_count,
            "word_count": word_count,
        },
    }


def _checkpoint_path(dump_path: Path) -> Path:
    """Return the path to the Wikipedia streaming checkpoint file."""
    return dump_path.parent / "wikipedia_stream_checkpoint.json"


def get_dump_path(config: dict) -> Path:
    """Return the local path to the Wikipedia BZ2 dump (may not exist yet)."""
    raw_dir = Path(config["raw_dir"]) / "wikipedia"
    filename = config["sources"]["wikipedia"]["dump_url"].split("/")[-1]
    return raw_dir / filename


def _read_checkpoint(dump_path: Path) -> dict:
    """Load stream checkpoint data, or an empty dict if missing/invalid."""
    cp = _checkpoint_path(dump_path)
    if not cp.exists():
        return {}
    try:
        import json

        with open(cp, "r") as f:
            return json.load(f)
    except Exception:
        return {}


def has_stream_checkpoint(config: dict) -> bool:
    """Return True if a mid-stream Wikipedia XML checkpoint exists on disk."""
    data = _read_checkpoint(get_dump_path(config))
    return bool(data) and not data.get("stream_complete", False)


def is_stream_complete(config: dict) -> bool:
    """Return True if the XML dump was fully parsed but pipeline may not have finished."""
    return _read_checkpoint(get_dump_path(config)).get("stream_complete", False)


def clear_stream_checkpoint(config: dict) -> None:
    """Remove the Wikipedia stream checkpoint after pipeline collection succeeds."""
    _clear_checkpoint(get_dump_path(config))


def _load_checkpoint(dump_path: Path) -> dict:
    """
    Load the Wikipedia streaming checkpoint if it exists.

    Returns:
        Dict with keys: resume_after_title (str), yielded (int), and optionally
        stream_complete (bool). Returns empty dict if no checkpoint exists.
    """
    data = _read_checkpoint(dump_path)
    if not data:
        return {}
    if data.get("stream_complete"):
        logger.info(
            "Wikipedia XML stream already complete (%d articles). Skipping re-parse.",
            data.get("yielded", 0),
        )
        return data
    logger.info(
        "Resuming Wikipedia from checkpoint: %d articles already done, last title: '%s'",
        data.get("yielded", 0),
        data.get("resume_after_title", ""),
    )
    return data


def _save_checkpoint(
    dump_path: Path,
    title: str,
    yielded: int,
    stream_complete: bool = False,
) -> None:
    """
    Save the current Wikipedia streaming position to a checkpoint file.

    Args:
        dump_path: Path to the BZ2 dump file.
        title: Title of the last successfully yielded article.
        yielded: Total number of articles yielded so far.
        stream_complete: True when the full dump has been parsed (pipeline
            should still call clear_stream_checkpoint after writing JSONL).
    """
    import json

    cp = _checkpoint_path(dump_path)
    with open(cp, "w") as f:
        json.dump(
            {
                "resume_after_title": title,
                "yielded": yielded,
                "stream_complete": stream_complete,
            },
            f,
        )


def _clear_checkpoint(dump_path: Path) -> None:
    """Remove the Wikipedia streaming checkpoint after successful completion."""
    cp = _checkpoint_path(dump_path)
    if cp.exists():
        cp.unlink()
        logger.info("Wikipedia checkpoint cleared (collection complete).")


def stream_articles(
    dump_path: Path,
    min_chars: int = 500,
    checkpoint_every: int = 10_000,
    clear_checkpoint_on_finish: bool = True,
) -> Generator[dict, None, None]:
    """
    Stream Wikipedia articles from a BZ2-compressed XML dump.

    Supports mid-stream resume via a checkpoint file. If a checkpoint exists,
    articles up to and including the last saved title are skipped, and streaming
    resumes from the next article.

    Args:
        dump_path: Path to the downloaded BZ2 dump file.
        min_chars: Minimum character count for an article to be included.
        checkpoint_every: Save a checkpoint every N yielded articles.
        clear_checkpoint_on_finish: Remove stream checkpoint when the dump is
            fully parsed. Set False when the pipeline still writes JSONL so a
            crash before mark_complete can resume without re-scanning the dump.

    Yields:
        Unified schema record dictionaries for each valid article.
    """
    scraped_at = datetime.now(timezone.utc).isoformat()
    ns_prefix = f"{{{MW_NS}}}"

    # Load checkpoint
    cp_data = _load_checkpoint(dump_path)
    if cp_data.get("stream_complete"):
        return

    resume_after = cp_data.get("resume_after_title", "")
    yielded_offset = cp_data.get("yielded", 0)

    # If resuming, skip articles until we pass the checkpoint title
    skipping = bool(resume_after)

    total = 0
    skipped_redirect = 0
    skipped_short = 0
    yielded = yielded_offset  # Continue count from checkpoint
    last_yielded_title = resume_after

    logger.info("Streaming articles from %s", dump_path)
    if skipping:
        logger.info("Fast-forwarding to resume point: '%s'", resume_after)

    with bz2.open(dump_path, "rb") as f:
        context = ET.iterparse(f, events=("end",))

        for event, elem in context:
            if elem.tag != f"{ns_prefix}page":
                continue

            total += 1

            # Extract namespace — skip non-article namespaces (0 = main articles)
            ns_elem = elem.find(f"{ns_prefix}ns")
            if ns_elem is None or ns_elem.text != "0":
                elem.clear()
                continue

            title_elem = elem.find(f"{ns_prefix}title")
            title = title_elem.text if title_elem is not None else ""

            # Fast-forward: skip until we pass the checkpoint title
            if skipping:
                if title == resume_after:
                    skipping = False
                    logger.info("Resume point found at title '%s'. Continuing from here.", title)
                elem.clear()
                continue

            revision = elem.find(f"{ns_prefix}revision")
            if revision is None:
                elem.clear()
                continue

            text_elem = revision.find(f"{ns_prefix}text")
            if text_elem is None or not text_elem.text:
                elem.clear()
                continue

            raw_text = text_elem.text

            if is_redirect(raw_text):
                skipped_redirect += 1
                elem.clear()
                continue

            clean_text = parse_wikitext(raw_text)

            if len(clean_text) < min_chars:
                skipped_short += 1
                elem.clear()
                continue

            url = f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
            record = build_record(title, clean_text, url, scraped_at)
            yielded += 1
            last_yielded_title = title

            # Save checkpoint every N articles
            if yielded % checkpoint_every == 0:
                _save_checkpoint(dump_path, title, yielded)
                logger.info(
                    "Progress: %d articles yielded | %d redirects | %d short | %d total scanned",
                    yielded,
                    skipped_redirect,
                    skipped_short,
                    total,
                )

            yield record
            elem.clear()

    if clear_checkpoint_on_finish:
        _clear_checkpoint(dump_path)
    else:
        _save_checkpoint(
            dump_path,
            last_yielded_title,
            yielded,
            stream_complete=True,
        )

    logger.info(
        "Wikipedia streaming complete: %d yielded, %d redirects skipped, %d short skipped, %d total",
        yielded,
        skipped_redirect,
        skipped_short,
        total,
    )


def collect(
    config: Optional[dict] = None,
    config_path: str = "config.yaml",
    output_path: Optional[Path] = None,
    clear_checkpoint_on_finish: bool = True,
) -> Generator[dict, None, None]:
    """
    Main entry point for the Wikipedia collector.

    Downloads the dump if needed, then streams article records.

    Args:
        config: Pre-loaded config dict. If None, loads from config_path.
        config_path: Path to config.yaml.
        output_path: Optional path to write JSONL output directly.
        clear_checkpoint_on_finish: Whether to delete the stream checkpoint
            after the XML dump is fully parsed (see stream_articles).

    Yields:
        Unified schema record dictionaries.
    """
    import json

    if config is None:
        config = _expand_env_vars(load_config(config_path))

    src_cfg = config["sources"]["wikipedia"]
    if not src_cfg.get("enabled", True):
        logger.info("Wikipedia collector is disabled in config.")
        return

    raw_dir = Path(config["raw_dir"]) / "wikipedia"
    dump_url = src_cfg["dump_url"]
    min_chars = src_cfg.get("min_article_chars", 500)

    dump_path = download_dump(dump_url, raw_dir)

    writer = None
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        jsonl_mode = "a" if has_stream_checkpoint(config) else "w"
        if jsonl_mode == "a":
            logger.info("Appending to existing JSONL (stream checkpoint present): %s", output_path)
        writer = open(output_path, jsonl_mode, encoding="utf-8")

    try:
        for record in stream_articles(
            dump_path,
            min_chars=min_chars,
            clear_checkpoint_on_finish=clear_checkpoint_on_finish,
        ):
            if writer:
                writer.write(json.dumps(record, ensure_ascii=False) + "\n")
            yield record
    finally:
        if writer:
            writer.close()


if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    cfg = _expand_env_vars(load_config(cfg_path))

    out_dir = Path(cfg["processed_dir"]) / "wikipedia"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "wikipedia.jsonl"

    resume = has_stream_checkpoint(cfg)
    if resume:
        with open(out_file, "r", encoding="utf-8") as existing:
            count = sum(1 for line in existing if line.strip())
        logger.info("Resuming Wikipedia collection — appending to %s (%d records)", out_file, count)
    else:
        count = 0

    logger.info("Writing Wikipedia records to %s", out_file)
    file_mode = "a" if resume else "w"
    with open(out_file, file_mode, encoding="utf-8") as f:
        for rec in collect(config=cfg, clear_checkpoint_on_finish=True):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1

    clear_stream_checkpoint(cfg)
    logger.info("Wikipedia collection complete. Total records: %d", count)
