"""
HuggingFace bigcode/the-stack-v2 streaming collector.

Streams code samples from The Stack v2 dataset via the HuggingFace datasets
streaming API. Covers the top 20 programming languages by volume.
"""

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Optional

import yaml

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Top 20 languages to collect from The Stack v2
DEFAULT_LANGUAGES = [
    "python",
    "javascript",
    "typescript",
    "java",
    "c",
    "cpp",
    "go",
    "rust",
    "ruby",
    "php",
    "swift",
    "kotlin",
    "scala",
    "shell",
    "sql",
    "html",
    "css",
    "markdown",
    "r",
    "julia",
]

# Map config language names to The Stack dataset split names
LANGUAGE_SPLIT_MAP = {
    "cpp": "c++",
    "shell": "shell",
}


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


def estimate_token_count(text: str) -> int:
    """
    Estimate token count for code using character-based approximation.

    Code tends to have shorter tokens than prose (~4 chars/token).

    Args:
        text: Input code text.

    Returns:
        Estimated token count.
    """
    return max(1, len(text) // 4)


def build_record(
    content: str,
    language: str,
    repo_name: str,
    file_path: str,
    license_str: str,
    scraped_at: str,
) -> dict:
    """
    Build a unified schema record for a code file from The Stack.

    Args:
        content: Source code content.
        language: Programming language name.
        repo_name: GitHub repository name.
        file_path: File path within the repository.
        license_str: SPDX license identifier.
        scraped_at: ISO 8601 collection timestamp.

    Returns:
        Dictionary conforming to the unified pipeline schema.
    """
    token_count = estimate_token_count(content)
    url = f"https://github.com/{repo_name}/blob/HEAD/{file_path}" if repo_name else None

    return {
        "id": str(uuid.uuid4()),
        "source": "the_stack",
        "type": "code",
        "language": "en",
        "text": content,
        "metadata": {
            "url": url,
            "programming_language": language,
            "repo_name": repo_name,
            "file_path": file_path,
            "license": license_str or "Unknown",
            "scraped_at": scraped_at,
            "quality_score": 0.9,  # Code from The Stack is pre-filtered
            "token_count": token_count,
        },
    }


def stream_language(
    repo: str,
    language: str,
    min_tokens: int,
    max_tokens: int,
    scraped_at: str,
    target_bytes: int,
) -> Generator[dict, None, None]:
    """
    Stream code files for a single programming language from The Stack v2.

    Args:
        repo: HuggingFace dataset repository (e.g. 'bigcode/the-stack-v2').
        language: Programming language to stream.
        min_tokens: Minimum token count to include a file.
        max_tokens: Maximum token count (files are chunked if larger).
        scraped_at: ISO 8601 collection timestamp.
        target_bytes: Stop streaming after collecting this many bytes.

    Yields:
        Unified schema record dictionaries.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library not installed. Run: pip install datasets")
        return

    # Map language name to dataset split
    split_name = LANGUAGE_SPLIT_MAP.get(language, language)

    logger.info("Streaming The Stack v2: language=%s", language)

    try:
        ds = load_dataset(
            repo,
            split_name,
            split="train",
            streaming=True,
            trust_remote_code=True,
        )
    except Exception as exc:
        logger.error("Failed to load The Stack v2 for language %s: %s", language, exc)
        return

    collected_bytes = 0
    yielded = 0

    for sample in ds:
        if collected_bytes >= target_bytes:
            break

        content = sample.get("content", "") or sample.get("text", "")
        if not content:
            continue

        token_count = estimate_token_count(content)

        if token_count < min_tokens:
            continue

        # Chunk files that exceed max_tokens
        if token_count > max_tokens:
            # Split into ~max_tokens chunks by character count
            chunk_chars = max_tokens * 4
            for start in range(0, len(content), chunk_chars):
                chunk = content[start: start + chunk_chars]
                if estimate_token_count(chunk) < min_tokens:
                    continue
                record = build_record(
                    content=chunk,
                    language=language,
                    repo_name=sample.get("max_stars_repo_name", ""),
                    file_path=sample.get("max_stars_repo_path", ""),
                    license_str=sample.get("max_stars_repo_licenses", ""),
                    scraped_at=scraped_at,
                )
                collected_bytes += len(chunk.encode("utf-8"))
                yielded += 1
                yield record
        else:
            record = build_record(
                content=content,
                language=language,
                repo_name=sample.get("max_stars_repo_name", ""),
                file_path=sample.get("max_stars_repo_path", ""),
                license_str=sample.get("max_stars_repo_licenses", ""),
                scraped_at=scraped_at,
            )
            collected_bytes += len(content.encode("utf-8"))
            yielded += 1
            yield record

        if yielded % 5000 == 0:
            logger.info(
                "The Stack [%s]: %d files, %.2f GB",
                language,
                yielded,
                collected_bytes / 1e9,
            )

    logger.info(
        "The Stack [%s] complete: %d files, %.2f GB",
        language,
        yielded,
        collected_bytes / 1e9,
    )


def collect(
    config: Optional[dict] = None,
    config_path: str = "config.yaml",
) -> Generator[dict, None, None]:
    """
    Main entry point for The Stack v2 collector.

    Streams code files across all configured programming languages.

    Args:
        config: Pre-loaded config dict. If None, loads from config_path.
        config_path: Path to config.yaml.

    Yields:
        Unified schema record dictionaries.
    """
    if config is None:
        config = _expand_env_vars(load_config(config_path))

    src_cfg = config["sources"]["the_stack"]
    if not src_cfg.get("enabled", True):
        logger.info("The Stack collector is disabled in config.")
        return

    repo = src_cfg.get("repo", "bigcode/the-stack-v2")
    languages = src_cfg.get("languages", DEFAULT_LANGUAGES)
    target_gb = src_cfg.get("target_gb", 60)
    target_bytes_total = int(target_gb * 1024 ** 3)

    proc_cfg = config.get("processing", {})
    min_tokens = proc_cfg.get("min_code_tokens", 50)
    max_tokens = proc_cfg.get("max_tokens", 32768)

    scraped_at = datetime.now(timezone.utc).isoformat()

    # Distribute target bytes evenly across languages
    bytes_per_lang = target_bytes_total // len(languages)

    total_yielded = 0
    total_bytes = 0

    for language in languages:
        if total_bytes >= target_bytes_total:
            logger.info("Reached total target of %.1f GB.", target_gb)
            break

        for record in stream_language(
            repo=repo,
            language=language,
            min_tokens=min_tokens,
            max_tokens=max_tokens,
            scraped_at=scraped_at,
            target_bytes=bytes_per_lang,
        ):
            total_bytes += len(record["text"].encode("utf-8"))
            total_yielded += 1
            yield record

    logger.info(
        "The Stack collection complete: %d records, %.2f GB",
        total_yielded,
        total_bytes / 1e9,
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

    out_dir = Path(cfg["processed_dir"]) / "the_stack"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "the_stack.jsonl"

    logger.info("Writing The Stack records to %s", out_file)
    count = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for rec in collect(config=cfg):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1

    logger.info("The Stack collection complete. Total records: %d", count)
