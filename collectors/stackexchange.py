"""
StackExchange archive.org dump parser.

Downloads Posts.xml dumps from archive.org for Stack Overflow and the top 20
StackExchange communities. Parses Questions + accepted Answers as instruction
pairs in the unified pipeline schema.
"""

import logging
import re
import time
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Optional

import requests
import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

ARCHIVE_BASE = "https://archive.org/download/stackexchange"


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
    timeout: int = 300,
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


def strip_html(html_text: str) -> str:
    """
    Strip HTML tags from StackExchange post content.

    Preserves code blocks by converting <code> and <pre> tags to plain text
    with appropriate formatting.

    Args:
        html_text: Raw HTML content from StackExchange post.

    Returns:
        Plain text with HTML removed.
    """
    if not html_text:
        return ""

    # Preserve code blocks
    text = re.sub(r"<pre[^>]*><code[^>]*>(.*?)</code></pre>", r"\n```\n\1\n```\n", html_text, flags=re.DOTALL)
    text = re.sub(r"<code[^>]*>(.*?)</code>", r"`\1`", text, flags=re.DOTALL)

    # Convert common block elements to newlines
    text = re.sub(r"<br\s*/?>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<p[^>]*>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"</p>", "\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<li[^>]*>", "\n- ", text, flags=re.IGNORECASE)
    text = re.sub(r"<h[1-6][^>]*>(.*?)</h[1-6]>", r"\n## \1\n", text, flags=re.IGNORECASE | re.DOTALL)

    # Strip remaining tags
    text = re.sub(r"<[^>]+>", "", text)

    # Decode common HTML entities
    text = text.replace("&amp;", "&")
    text = text.replace("&lt;", "<")
    text = text.replace("&gt;", ">")
    text = text.replace("&quot;", '"')
    text = text.replace("&#39;", "'")
    text = text.replace("&nbsp;", " ")

    # Normalize whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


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
    question: str,
    answer: str,
    question_id: str,
    answer_id: str,
    community: str,
    tags: str,
    score: int,
    scraped_at: str,
) -> dict:
    """
    Build a unified schema record for a StackExchange Q&A pair.

    Args:
        question: Question body text.
        answer: Accepted answer body text.
        question_id: StackExchange question post ID.
        answer_id: StackExchange answer post ID.
        community: Community name (e.g. 'stackoverflow').
        tags: Pipe-separated tag string.
        score: Answer score.
        scraped_at: ISO 8601 collection timestamp.

    Returns:
        Dictionary conforming to the unified pipeline schema.
    """
    combined_text = f"Question: {question}\n\nAnswer: {answer}"
    token_count = estimate_token_count(combined_text)

    base_url = (
        "https://stackoverflow.com"
        if community == "stackoverflow"
        else f"https://{community}.stackexchange.com"
    )
    url = f"{base_url}/questions/{question_id}"

    quality_score = min(1.0, max(0.0, 0.5 + min(score, 100) / 200))

    return {
        "id": str(uuid.uuid4()),
        "source": "stackexchange",
        "type": "instruction",
        "language": "en",
        "text": combined_text,
        "metadata": {
            "url": url,
            "community": community,
            "question_id": question_id,
            "answer_id": answer_id,
            "tags": tags,
            "answer_score": score,
            "license": "CC-BY-SA-4.0",
            "scraped_at": scraped_at,
            "quality_score": round(quality_score, 4),
            "token_count": token_count,
            "instruction": question,
            "response": answer,
        },
    }


def download_posts_xml(community: str, archive_base: str, raw_dir: Path) -> Optional[Path]:
    """
    Download the Posts.xml.7z dump for a StackExchange community.

    Falls back to .bz2 if .7z is unavailable. Extracts the XML file.

    Args:
        community: Community name (e.g. 'stackoverflow', 'unix').
        archive_base: Base URL for archive.org StackExchange dumps.
        raw_dir: Directory to save downloaded files.

    Returns:
        Path to the extracted Posts.xml file, or None on failure.
    """
    import subprocess

    raw_dir.mkdir(parents=True, exist_ok=True)

    # Determine archive filename
    if community == "stackoverflow":
        archive_name = "stackoverflow.com-Posts.7z"
    else:
        archive_name = f"{community}.stackexchange.com.7z"

    url = f"{archive_base}/{archive_name}"
    dest_archive = raw_dir / archive_name
    dest_xml = raw_dir / "Posts.xml"

    if dest_xml.exists():
        logger.info("Posts.xml already exists for %s", community)
        return dest_xml

    logger.info("Downloading %s from %s", archive_name, url)
    try:
        resp = retry_request(url, stream=True, timeout=600)
    except Exception as exc:
        logger.error("Failed to download %s: %s", archive_name, exc)
        return None

    with open(dest_archive, "wb") as f:
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)

    logger.info("Downloaded %s (%.2f GB)", dest_archive, dest_archive.stat().st_size / 1e9)

    # Extract using 7z
    try:
        result = subprocess.run(
            ["7z", "e", str(dest_archive), "-o" + str(raw_dir), "Posts.xml", "-y"],
            capture_output=True,
            text=True,
            timeout=600,
        )
        if result.returncode != 0:
            logger.error("7z extraction failed: %s", result.stderr)
            return None
    except FileNotFoundError:
        logger.error("7z not found. Install p7zip-full to extract StackExchange dumps.")
        return None
    except subprocess.TimeoutExpired:
        logger.error("7z extraction timed out for %s", community)
        return None

    if dest_xml.exists():
        logger.info("Extracted Posts.xml for %s", community)
        return dest_xml

    logger.error("Posts.xml not found after extraction for %s", community)
    return None


def parse_posts_xml(
    posts_xml: Path,
    community: str,
    scraped_at: str,
    min_answer_score: int = 1,
) -> Generator[dict, None, None]:
    """
    Parse a StackExchange Posts.xml file and yield Q&A instruction pairs.

    Builds an in-memory index of questions, then matches each accepted answer
    to its parent question.

    Args:
        posts_xml: Path to the Posts.xml file.
        community: Community name for metadata.
        scraped_at: ISO 8601 collection timestamp.
        min_answer_score: Minimum answer score to include.

    Yields:
        Unified schema record dictionaries for Q&A pairs.
    """
    logger.info("Parsing Posts.xml for %s", community)

    # First pass: collect questions indexed by ID
    questions: dict[str, dict] = {}
    answers: list[dict] = []

    context = ET.iterparse(str(posts_xml), events=("end",))

    for event, elem in context:
        if elem.tag != "row":
            elem.clear()
            continue

        post_type = elem.get("PostTypeId")
        post_id = elem.get("Id", "")
        body = elem.get("Body", "")
        score_str = elem.get("Score", "0")

        try:
            score = int(score_str)
        except ValueError:
            score = 0

        if post_type == "1":  # Question
            accepted_answer_id = elem.get("AcceptedAnswerId", "")
            title = elem.get("Title", "")
            tags = elem.get("Tags", "").replace("<", "").replace(">", "|").strip("|")
            clean_body = strip_html(body)
            if title:
                question_text = f"{title}\n\n{clean_body}".strip()
            else:
                question_text = clean_body

            questions[post_id] = {
                "text": question_text,
                "accepted_answer_id": accepted_answer_id,
                "tags": tags,
            }

        elif post_type == "2":  # Answer
            parent_id = elem.get("ParentId", "")
            clean_body = strip_html(body)
            answers.append({
                "id": post_id,
                "parent_id": parent_id,
                "text": clean_body,
                "score": score,
            })

        elem.clear()

    logger.info(
        "Parsed %d questions and %d answers for %s",
        len(questions),
        len(answers),
        community,
    )

    # Build answer index by ID for fast lookup
    answer_by_id: dict[str, dict] = {a["id"]: a for a in answers}

    yielded = 0
    for q_id, q_data in questions.items():
        accepted_id = q_data["accepted_answer_id"]
        if not accepted_id:
            continue

        answer = answer_by_id.get(accepted_id)
        if answer is None:
            continue

        if answer["score"] < min_answer_score:
            continue

        question_text = q_data["text"]
        answer_text = answer["text"]

        if len(question_text) < 50 or len(answer_text) < 50:
            continue

        record = build_record(
            question=question_text,
            answer=answer_text,
            question_id=q_id,
            answer_id=accepted_id,
            community=community,
            tags=q_data["tags"],
            score=answer["score"],
            scraped_at=scraped_at,
        )
        yielded += 1
        yield record

    logger.info("Yielded %d Q&A pairs for %s", yielded, community)


def collect(
    config: Optional[dict] = None,
    config_path: str = "config.yaml",
) -> Generator[dict, None, None]:
    """
    Main entry point for the StackExchange collector.

    Downloads and parses Posts.xml for each configured community.

    Args:
        config: Pre-loaded config dict. If None, loads from config_path.
        config_path: Path to config.yaml.

    Yields:
        Unified schema record dictionaries.
    """
    if config is None:
        config = _expand_env_vars(load_config(config_path))

    src_cfg = config["sources"]["stackexchange"]
    if not src_cfg.get("enabled", True):
        logger.info("StackExchange collector is disabled in config.")
        return

    archive_base = src_cfg.get("archive_base", ARCHIVE_BASE)
    communities = src_cfg.get("communities", ["stackoverflow"])
    raw_base = Path(config["raw_dir"]) / "stackexchange"
    scraped_at = datetime.now(timezone.utc).isoformat()

    total_yielded = 0

    for community in communities:
        community_dir = raw_base / community
        posts_xml = download_posts_xml(community, archive_base, community_dir)

        if posts_xml is None:
            logger.warning("Skipping community %s — could not download Posts.xml", community)
            continue

        for record in parse_posts_xml(posts_xml, community, scraped_at):
            total_yielded += 1
            yield record

        logger.info("Community %s complete. Running total: %d", community, total_yielded)

    logger.info("StackExchange collection complete. Total records: %d", total_yielded)


if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    cfg = _expand_env_vars(load_config(cfg_path))

    out_dir = Path(cfg["processed_dir"]) / "stackexchange"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "stackexchange.jsonl"

    logger.info("Writing StackExchange records to %s", out_file)
    count = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for rec in collect(config=cfg):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1

    logger.info("StackExchange collection complete. Total records: %d", count)
