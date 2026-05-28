"""
Upload processed JSONL datasets to HuggingFace Hub.

Uploads in shards to handle large files (36 GB Wikipedia, 23 GB Common Crawl).
Run after: huggingface-cli login

Usage:
    python3 scripts/upload_to_hf.py
    python3 scripts/upload_to_hf.py --dataset wikipedia
    python3 scripts/upload_to_hf.py --dataset common_crawl
    python3 scripts/upload_to_hf.py --dataset gutenberg
"""

import argparse
import json
import logging
import math
import os
import sys
from pathlib import Path

logging.basicConfig(
    level=logging.WARNING,
    format="%(message)s",
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

# ── Config ────────────────────────────────────────────────────────────────────
HF_USERNAME = "raj2708"

DATASETS = {
    "wikipedia": {
        "repo_id":    f"{HF_USERNAME}/wikipedia-en",
        "jsonl_path": "data/processed/wikipedia/wikipedia.jsonl",
        "description": "wikipedia",
        "tags": ["wikipedia", "english", "text", "cc-by-sa-4.0"],
    },
    "common_crawl": {
        "repo_id":    f"{HF_USERNAME}/common-crawl-en",
        "jsonl_path": "data/processed/common_crawl/common_crawl.jsonl",
        "description": "common_crawl",
        "tags": ["common-crawl", "english", "web-text"],
    },
    "gutenberg": {
        "repo_id":    f"{HF_USERNAME}/gutenberg-books-en",
        "jsonl_path": "data/processed/gutenberg/gutenberg.jsonl",
        "description": "gutenberg",
        "tags": ["gutenberg", "english", "books", "public-domain"],
    },
}

SHARD_SIZE_MB = 500   # Upload in 500 MB shards
# ──────────────────────────────────────────────────────────────────────────────


def get_hf_api():
    try:
        from huggingface_hub import HfApi
        return HfApi()
    except ImportError:
        logger.error("huggingface_hub not installed. Run: pip3 install huggingface_hub")
        sys.exit(1)


def create_repo(api, repo_id: str):
    """Create dataset repo on HF if it doesn't exist."""
    try:
        api.create_repo(
            repo_id=repo_id,
            repo_type="dataset",
            private=False,
            exist_ok=True,
        )
        logger.info("Repo ready: https://huggingface.co/datasets/%s", repo_id)
    except Exception as e:
        logger.error("Failed to create repo %s: %s", repo_id, e)
        sys.exit(1)


def create_dataset_card(name: str) -> str:
    """Generate a detailed README.md / dataset card per dataset."""

    cards = {

        "wikipedia": """\
---
license: cc-by-sa-4.0
language:
  - en
tags:
  - wikipedia
  - text
  - english
  - pretraining
size_categories:
  - 1M<n<10M
---

# Wikipedia English — Preprocessed

A clean, preprocessed version of the **English Wikipedia** dump (enwiki-latest), ready for LLM pretraining.

## Stats

| Field | Value |
|-------|-------|
| Articles | ~5.7 million |
| Total size | 38.2 GB |
| Language | English |
| License | CC-BY-SA 4.0 |

## Format

Each row is a JSON object:

```json
{
  "id": "uuid-v4",
  "source": "wikipedia",
  "type": "text",
  "language": "en",
  "text": "Full article plain text...",
  "metadata": {
    "url": "https://en.wikipedia.org/wiki/Article_Title",
    "title": "Article Title",
    "license": "CC-BY-SA-4.0",
    "scraped_at": "2026-05-19T00:00:00+00:00",
    "quality_score": 0.95,
    "token_count": 512,
    "word_count": 384
  }
}
```

## Usage

```python
from datasets import load_dataset

# Streaming (recommended for large dataset)
ds = load_dataset("raj2708/wikipedia-en", split="train", streaming=True)
for row in ds:
    print(row["metadata"]["title"])
    print(row["text"][:500])
    break

# Load full dataset
ds = load_dataset("raj2708/wikipedia-en", split="train")
print(f"Total articles: {len(ds)}")
```

## Citation

If you use this dataset, please cite the original Wikipedia source:
> Wikipedia contributors. English Wikipedia. Wikimedia Foundation. https://en.wikipedia.org
""",

        "common_crawl": """\
---
license: other
language:
  - en
tags:
  - common-crawl
  - web-text
  - english
  - pretraining
size_categories:
  - 1M<n<10M
---

# Common Crawl English — Preprocessed

Clean English web text extracted from **Common Crawl CC-MAIN-2024-10**, filtered and deduplicated for LLM pretraining.

## Stats

| Field | Value |
|-------|-------|
| Documents | ~3.3 million |
| Total size | ~23 GB |
| Language | English |
| License | Common Crawl Terms of Use |
| Crawl snapshot | CC-MAIN-2024-10 |
| WET files processed | 1,000 / 90,000 |

## Processing Steps

1. **Streamed** WET (Web Extracted Text) files from Common Crawl S3
2. **Language filtered** using fasttext — English only (confidence ≥ 0.8)
3. **Length filtered** — documents < 200 characters removed
4. **Cleaned** — HTML artifacts removed, whitespace normalized
5. **Quality scored** based on punctuation ratio

## Format

```json
{
  "id": "uuid-v4",
  "source": "common_crawl",
  "type": "text",
  "language": "en",
  "text": "Extracted web page text...",
  "metadata": {
    "url": "https://example.com/page",
    "license": "Common Crawl Terms of Use",
    "scraped_at": "2026-05-20T00:00:00+00:00",
    "quality_score": 0.88,
    "token_count": 320
  }
}
```

## Usage

```python
from datasets import load_dataset

ds = load_dataset("raj2708/common-crawl-en", split="train", streaming=True)
for row in ds:
    print(row["text"][:200])
    break
```
""",

        "gutenberg": """\
---
license: pddl
language:
  - en
tags:
  - gutenberg
  - books
  - english
  - public-domain
  - pretraining
size_categories:
  - 10K<n<100K
---

# Project Gutenberg English Books — Preprocessed

A clean collection of **English public domain books** from Project Gutenberg, preprocessed for LLM pretraining.

## Stats

| Field | Value |
|-------|-------|
| Books | ~11,594 |
| Total size | ~3.5 GB |
| Language | English |
| License | Public Domain |

## Format

```json
{
  "id": "uuid-v4",
  "source": "gutenberg",
  "type": "text",
  "language": "en",
  "text": "Full book text...",
  "metadata": {
    "url": "https://www.gutenberg.org/ebooks/1342",
    "title": "Pride and Prejudice",
    "author": "Austen, Jane",
    "book_id": "1342",
    "license": "Public Domain",
    "scraped_at": "2026-05-21T00:00:00+00:00",
    "quality_score": 0.92,
    "token_count": 124580
  }
}
```

## Usage

```python
from datasets import load_dataset

ds = load_dataset("raj2708/gutenberg-books-en", split="train")
for row in ds:
    print(row["metadata"]["title"], "by", row["metadata"]["author"])
    break
```

## Notable Books Included

Classic literature including works by Jane Austen, Charles Dickens, Mark Twain, Shakespeare, and thousands more public domain authors.
""",
    }

    return cards[name]


def upload_dataset(api, name: str, cfg: dict, base_dir: Path):
    """Upload a single dataset in shards."""
    repo_id    = cfg["repo_id"]
    jsonl_path = base_dir / cfg["jsonl_path"]

    if not jsonl_path.exists():
        logger.warning("Skipping %s — file not found: %s", name, jsonl_path)
        return

    file_size_gb = jsonl_path.stat().st_size / 1e9

    # Step 1 — Create repo
    create_repo(api, repo_id)

    # Step 2 — Upload dataset card
    card = create_dataset_card(name)
    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
    )

    # Step 3 — Upload JSONL in shards
    shard_bytes  = SHARD_SIZE_MB * 1024 * 1024
    file_size    = jsonl_path.stat().st_size
    total_shards = max(1, math.ceil(file_size / shard_bytes))

    shard_idx   = 0
    shard_lines = []
    shard_size  = 0

    def _flush_shard(lines, idx, total):
        shard_name = f"data/train-{idx:05d}-of-{total:05d}.jsonl"
        content    = "".join(lines).encode("utf-8")
        api.upload_file(
            path_or_fileobj=content,
            path_in_repo=shard_name,
            repo_id=repo_id,
            repo_type="dataset",
        )

    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            shard_lines.append(line)
            shard_size += len(line.encode("utf-8"))

            if shard_size >= shard_bytes:
                _flush_shard(shard_lines, shard_idx, total_shards)
                shard_idx  += 1
                shard_lines = []
                shard_size  = 0

    # Flush remaining lines
    if shard_lines:
        _flush_shard(shard_lines, shard_idx, total_shards)

    logger.info("✅ Done: https://huggingface.co/datasets/%s", repo_id)

def main():
    parser = argparse.ArgumentParser(description="Upload datasets to HuggingFace Hub")
    parser.add_argument(
        "--dataset",
        choices=list(DATASETS.keys()) + ["all"],
        default="all",
        help="Which dataset to upload (default: all)",
    )
    args = parser.parse_args()

    # Base directory = dataset_pipeline folder
    base_dir = Path(__file__).parent.parent

    api = get_hf_api()

    # Verify login
    try:
        user = api.whoami()
        logger.info("Logged in as: %s", user["name"])
    except Exception:
        logger.error("Not logged in! Run: huggingface-cli login")
        sys.exit(1)

    to_upload = DATASETS if args.dataset == "all" else {args.dataset: DATASETS[args.dataset]}

    for name, cfg in to_upload.items():
        upload_dataset(api, name, cfg, base_dir)

    logger.info("")
    logger.info("All uploads complete!")
    logger.info("View your datasets at: https://huggingface.co/%s", HF_USERNAME)


if __name__ == "__main__":
    main()
