"""
Upload a single language Wikipedia dataset to HuggingFace.

Usage:
    python3 scripts/upload_lang.py --lang ar
    python3 scripts/upload_lang.py --lang de
"""

import argparse
import math
from pathlib import Path
from huggingface_hub import HfApi

HF_USERNAME = "raj2708"

LANG_INFO = {
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "it": "Italian",
    "ru": "Russian",
    "pt": "Portuguese",
    "ar": "Arabic",
    "zh": "Chinese",
    "ja": "Japanese",
    "hi": "Hindi",
}

BASE_DIR = Path(__file__).parent.parent


def upload(lang: str):
    name     = LANG_INFO.get(lang, lang.upper())
    repo_id  = f"{HF_USERNAME}/wikipedia-{lang}"
    src_file = BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / lang / f"wikipedia_{lang}.jsonl"

    if not src_file.exists():
        print(f"❌ File not found: {src_file}")
        return

    size_gb = src_file.stat().st_size / 1e9
    api = HfApi()

    # Verify login
    try:
        user = api.whoami()
        print(f"Logged in as: {user['name']}")
    except Exception:
        print("❌ Not logged in! Run: python3 -c \"from huggingface_hub import login; login()\"")
        return

    # Create repo
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)

    # Upload dataset card
    card = f"""\
---
license: cc-by-sa-4.0
language:
  - {lang}
tags:
  - wikipedia
  - {lang}
  - pretraining
size_categories:
  - 1M<n<10M
---

# Wikipedia {name} — Preprocessed

A clean, preprocessed version of the **{name} Wikipedia** dump, ready for LLM pretraining.

## Stats

| Field | Value |
|-------|-------|
| Language | {name} ({lang}) |
| Total size | {size_gb:.1f} GB |
| License | CC-BY-SA 4.0 |
| Source | {lang}.wikipedia.org |
| Dump date | May 2026 |

## Processing Steps

1. **Downloaded** full {name} Wikipedia XML BZ2 dump
2. **Parsed** articles using `mwparserfromhell` — wikitext → plain text
3. **Filtered** redirects and short articles
4. **Cleaned** — removed templates, file/image links, excessive whitespace
5. **Quality scored** based on punctuation ratio

## Format

```json
{{
  "id": "uuid-v4",
  "source": "wikipedia_{lang}",
  "type": "text",
  "language": "{lang}",
  "text": "Article text...",
  "metadata": {{
    "url": "https://{lang}.wikipedia.org/wiki/Title",
    "title": "Article Title",
    "license": "CC-BY-SA-4.0",
    "scraped_at": "2026-05-29T00:00:00+00:00",
    "quality_score": 0.95,
    "token_count": 512,
    "word_count": 384
  }}
}}
```

## Usage

```python
from datasets import load_dataset

ds = load_dataset("{HF_USERNAME}/wikipedia-{lang}", split="train", streaming=True)
for row in ds:
    print(row["metadata"]["title"])
    print(row["text"][:300])
    break
```
"""

    api.upload_file(
        path_or_fileobj=card.encode("utf-8"),
        path_in_repo="README.md",
        repo_id=repo_id,
        repo_type="dataset",
    )

    # Upload in 500 MB shards
    shard_bytes  = 500 * 1024 * 1024
    total_shards = max(1, math.ceil(src_file.stat().st_size / shard_bytes))
    shard_idx, shard_lines, shard_size = 0, [], 0

    def flush(lines, idx):
        shard_name = f"data/train-{idx:05d}-of-{total_shards:05d}.jsonl"
        api.upload_file(
            path_or_fileobj="".join(lines).encode("utf-8"),
            path_in_repo=shard_name,
            repo_id=repo_id,
            repo_type="dataset",
        )

    with open(src_file, "r", encoding="utf-8") as f:
        for line in f:
            shard_lines.append(line)
            shard_size += len(line.encode("utf-8"))
            if shard_size >= shard_bytes:
                flush(shard_lines, shard_idx)
                shard_idx += 1
                shard_lines, shard_size = [], 0

    if shard_lines:
        flush(shard_lines, shard_idx)

    print(f"✅ Done: https://huggingface.co/datasets/{repo_id}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", required=True, choices=list(LANG_INFO.keys()))
    args = parser.parse_args()
    upload(args.lang)
