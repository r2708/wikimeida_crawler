"""
Multilingual Wikipedia Collector

Downloads and processes Wikipedia dumps for multiple languages.
Each language gets its own JSONL file and HuggingFace dataset.

Usage:
    python3 scripts/collect_multilingual_wikipedia.py
    python3 scripts/collect_multilingual_wikipedia.py --lang de
    python3 scripts/collect_multilingual_wikipedia.py --upload
"""

import argparse
import bz2
import json
import logging
import re
import sys
import time
import uuid
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

import mwparserfromhell
import requests

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR     = Path(__file__).parent.parent
RAW_DIR      = BASE_DIR / "data" / "raw" / "wikipedia_multilingual"
PROCESSED_DIR= BASE_DIR / "data" / "processed" / "wikipedia_multilingual"
CHECKPOINT_DIR = BASE_DIR / "data" / "checkpoints"
HF_USERNAME  = "raj2708"

LANGUAGES = {
    "de": {"name": "German",     "min_chars": 500},
    "fr": {"name": "French",     "min_chars": 500},
    "es": {"name": "Spanish",    "min_chars": 500},
    "it": {"name": "Italian",    "min_chars": 500},
    "ru": {"name": "Russian",    "min_chars": 500},
    "pt": {"name": "Portuguese", "min_chars": 500},
    "ar": {"name": "Arabic",     "min_chars": 500},
    "zh": {"name": "Chinese",    "min_chars": 500},
    "ja": {"name": "Japanese",   "min_chars": 500},
    "hi": {"name": "Hindi",      "min_chars": 300},
}

MW_NS = "http://www.mediawiki.org/xml/export-0.11/"
CHECKPOINT_EVERY = 10_000
# ──────────────────────────────────────────────────────────────────────────────


def dump_url(lang: str) -> str:
    return f"https://dumps.wikimedia.org/{lang}wiki/latest/{lang}wiki-latest-pages-articles.xml.bz2"


def checkpoint_path(lang: str) -> Path:
    return CHECKPOINT_DIR / f"wiki_{lang}_stream.json"


def load_checkpoint(lang: str) -> dict:
    cp = checkpoint_path(lang)
    if not cp.exists():
        return {}
    try:
        with open(cp) as f:
            return json.load(f)
    except Exception:
        return {}


def save_checkpoint(lang: str, title: str, yielded: int, complete: bool = False):
    cp = checkpoint_path(lang)
    cp.parent.mkdir(parents=True, exist_ok=True)
    with open(cp, "w") as f:
        json.dump({"resume_after_title": title, "yielded": yielded, "complete": complete}, f)


def download_dump(lang: str) -> Path:
    """Download Wikipedia BZ2 dump with resume support."""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    url  = dump_url(lang)
    dest = RAW_DIR / f"{lang}wiki-latest-pages-articles.xml.bz2"
    tmp  = RAW_DIR / f"{lang}wiki-latest-pages-articles.xml.bz2.part"

    if dest.exists():
        logger.info("[%s] Dump already downloaded: %s", lang, dest)
        return dest

    resume_pos = tmp.stat().st_size if tmp.exists() else 0
    headers = {}
    if resume_pos > 0:
        headers["Range"] = f"bytes={resume_pos}-"
        logger.info("[%s] Resuming download from %.2f GB", lang, resume_pos / 1e9)
    else:
        logger.info("[%s] Downloading dump from %s", lang, url)

    resp = requests.get(url, stream=True, timeout=120, headers=headers)
    resp.raise_for_status()

    downloaded = resume_pos
    last_log   = resume_pos
    mode = "ab" if resume_pos > 0 else "wb"

    with open(tmp, mode) as f:
        for chunk in resp.iter_content(chunk_size=65536):
            if chunk:
                f.write(chunk)
                downloaded += len(chunk)
                if downloaded - last_log > 500 * 1024 * 1024:
                    logger.info("[%s] Downloaded %.2f GB", lang, downloaded / 1e9)
                    last_log = downloaded

    tmp.rename(dest)
    logger.info("[%s] Download complete: %.2f GB", lang, dest.stat().st_size / 1e9)
    return dest


def is_redirect(text: str) -> bool:
    return text.strip().lower().startswith("#redirect") or \
           text.strip().lower().startswith("#weiterleitung") or \
           text.strip().lower().startswith("#redirection") or \
           text.strip().lower().startswith("#перенаправление")


def parse_wikitext(raw: str) -> str:
    try:
        wikicode = mwparserfromhell.parse(raw)
        text = wikicode.strip_code(normalize=True, collapse=True, keep_template_params=False)
        text = re.sub(r"\{\{[^}]*\}\}", "", text)
        text = re.sub(r"\[\[File:[^\]]*\]\]", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\[\[Image:[^\]]*\]\]", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\n{3,}", "\n\n", text)
        return text.strip()
    except Exception:
        text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]*)\]\]", r"\1", raw)
        text = re.sub(r"\{\{[^}]*\}\}", "", text)
        text = re.sub(r"'{2,}", "", text)
        return text.strip()


def stream_articles(lang: str, dump_path: Path, min_chars: int):
    """Stream articles from BZ2 dump with checkpoint resume."""
    ns_prefix  = f"{{{MW_NS}}}"
    scraped_at = datetime.now(timezone.utc).isoformat()

    cp = load_checkpoint(lang)
    if cp.get("complete"):
        logger.info("[%s] Already complete (%d articles). Skipping.", lang, cp.get("yielded", 0))
        return

    resume_after = cp.get("resume_after_title", "")
    yielded_offset = cp.get("yielded", 0)
    skipping = bool(resume_after)
    yielded  = yielded_offset
    last_title = resume_after

    if skipping:
        logger.info("[%s] Resuming from: '%s' (%d done)", lang, resume_after, yielded_offset)
    else:
        logger.info("[%s] Starting fresh", lang)

    total = 0
    with bz2.open(dump_path, "rb") as f:
        context = ET.iterparse(f, events=("end",))
        for event, elem in context:
            if elem.tag != f"{ns_prefix}page":
                continue
            total += 1

            ns_elem = elem.find(f"{ns_prefix}ns")
            if ns_elem is None or ns_elem.text != "0":
                elem.clear()
                continue

            title_elem = elem.find(f"{ns_prefix}title")
            title = title_elem.text if title_elem is not None else ""

            if skipping:
                if title == resume_after:
                    skipping = False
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
                elem.clear()
                continue

            clean = parse_wikitext(raw_text)
            if len(clean) < min_chars:
                elem.clear()
                continue

            wiki_base = f"https://{lang}.wikipedia.org/wiki"
            url = f"{wiki_base}/{title.replace(' ', '_')}"

            word_count  = len(clean.split())
            token_count = max(1, int(word_count / 0.75))
            punct_count = sum(1 for c in clean if c in ".,;:!?\"'()-")
            punct_ratio = punct_count / max(len(clean), 1)
            quality     = round(min(1.0, max(0.0, 1.0 - punct_ratio * 2)), 4)

            record = {
                "id":       str(uuid.uuid4()),
                "source":   f"wikipedia_{lang}",
                "type":     "text",
                "language": lang,
                "text":     clean,
                "metadata": {
                    "url":           url,
                    "title":         title,
                    "license":       "CC-BY-SA-4.0",
                    "scraped_at":    scraped_at,
                    "quality_score": quality,
                    "token_count":   token_count,
                    "word_count":    word_count,
                },
            }

            yielded   += 1
            last_title = title

            if yielded % CHECKPOINT_EVERY == 0:
                save_checkpoint(lang, title, yielded)
                logger.info("[%s] Progress: %d articles | %d total scanned", lang, yielded, total)

            yield record
            elem.clear()

    save_checkpoint(lang, last_title, yielded, complete=True)
    logger.info("[%s] Complete: %d articles yielded, %d total scanned", lang, yielded, total)


def collect_language(lang: str):
    """Download + process one language."""
    cfg = LANGUAGES[lang]
    logger.info("=" * 50)
    logger.info("Language: %s (%s)", lang, cfg["name"])

    # Check if already done
    cp = load_checkpoint(lang)
    if cp.get("complete"):
        logger.info("[%s] Already complete. Skipping.", lang)
        return

    out_dir  = PROCESSED_DIR / lang
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"wikipedia_{lang}.jsonl"

    # Resume: append if checkpoint exists
    file_mode = "a" if (out_file.exists() and cp) else "w"
    if file_mode == "a":
        existing = sum(1 for _ in open(out_file))
        logger.info("[%s] Resuming — %d records already written", lang, existing)

    dump_path = download_dump(lang)

    start = time.time()
    count = 0
    with open(out_file, file_mode, encoding="utf-8") as f:
        for record in stream_articles(lang, dump_path, cfg["min_chars"]):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1

    elapsed = (time.time() - start) / 60
    size_gb = out_file.stat().st_size / 1e9
    logger.info("[%s] Done: %d records, %.2f GB, %.1f min", lang, count, size_gb, elapsed)


def upload_language(lang: str):
    """Upload one language dataset to HuggingFace."""
    import math
    from huggingface_hub import HfApi

    cfg      = LANGUAGES[lang]
    api      = HfApi()
    repo_id  = f"{HF_USERNAME}/wikipedia-{lang}"
    out_file = PROCESSED_DIR / lang / f"wikipedia_{lang}.jsonl"

    if not out_file.exists():
        logger.warning("[%s] No file to upload: %s", lang, out_file)
        return

    size_gb = out_file.stat().st_size / 1e9
    logger.info("[%s] Uploading to %s (%.2f GB)", lang, repo_id, size_gb)

    # Create repo
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=False, exist_ok=True)

    # Upload card
    card = f"""\
---
license: cc-by-sa-4.0
language:
  - {lang}
tags:
  - wikipedia
  - {lang}
  - pretraining
---

# Wikipedia {cfg['name']} — Preprocessed

Preprocessed {cfg['name']} Wikipedia dump for LLM pretraining.

| Field | Value |
|-------|-------|
| Language | {cfg['name']} ({lang}) |
| License | CC-BY-SA 4.0 |
| Source | {lang}.wikipedia.org |

## Usage

```python
from datasets import load_dataset
ds = load_dataset("{HF_USERNAME}/wikipedia-{lang}", split="train", streaming=True)
```
"""
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md",
                    repo_id=repo_id, repo_type="dataset")

    # Upload shards
    shard_bytes  = 500 * 1024 * 1024
    total_shards = max(1, math.ceil(out_file.stat().st_size / shard_bytes))
    shard_idx, shard_lines, shard_size = 0, [], 0

    def flush(lines, idx):
        name = f"data/train-{idx:05d}-of-{total_shards:05d}.jsonl"
        api.upload_file(path_or_fileobj="".join(lines).encode(),
                        path_in_repo=name, repo_id=repo_id, repo_type="dataset")

    with open(out_file, encoding="utf-8") as f:
        for line in f:
            shard_lines.append(line)
            shard_size += len(line.encode())
            if shard_size >= shard_bytes:
                flush(shard_lines, shard_idx)
                shard_idx += 1
                shard_lines, shard_size = [], 0

    if shard_lines:
        flush(shard_lines, shard_idx)

    logger.info("[%s] ✅ Done: https://huggingface.co/datasets/%s", lang, repo_id)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lang", choices=list(LANGUAGES.keys()) + ["all"], default="all")
    parser.add_argument("--upload", action="store_true", help="Upload to HuggingFace after collecting")
    args = parser.parse_args()

    langs = list(LANGUAGES.keys()) if args.lang == "all" else [args.lang]

    for lang in langs:
        collect_language(lang)
        if args.upload:
            upload_language(lang)

    logger.info("All done!")


if __name__ == "__main__":
    main()
