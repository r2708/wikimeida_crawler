"""
Wikipedia Merge Script

Merges English Wikipedia + all multilingual Wikipedia JSONL files
into one combined wikipedia_merged.jsonl file.

- Processes one file at a time (memory efficient)
- Deletes each source file after merging
- Shows progress
- Skips already-merged files (resume support)

Usage:
    python3 scripts/merge_wikipedia.py
"""

import json
import logging
import os
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).parent.parent
OUTPUT_FILE = BASE_DIR / "data" / "processed" / "wikipedia_merged" / "wikipedia_merged.jsonl"

# All source files in merge order
SOURCES = [
    # English (already processed)
    BASE_DIR / "data" / "processed" / "wikipedia" / "wikipedia.jsonl",

    # Multilingual
    BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "de" / "wikipedia_de.jsonl",
    BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "fr" / "wikipedia_fr.jsonl",
    BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "es" / "wikipedia_es.jsonl",
    BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "it" / "wikipedia_it.jsonl",
    BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "ru" / "wikipedia_ru.jsonl",
    BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "pt" / "wikipedia_pt.jsonl",
    BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "ar" / "wikipedia_ar.jsonl",
    BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "zh" / "wikipedia_zh.jsonl",
    BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "ja" / "wikipedia_ja.jsonl",
    BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "hi" / "wikipedia_hi.jsonl",
]

CHECKPOINT_FILE = BASE_DIR / "data" / "checkpoints" / "merge_wikipedia.json"
LOG_EVERY       = 100_000  # log progress every N records
# ──────────────────────────────────────────────────────────────────────────────


def load_checkpoint() -> set:
    """Load set of already-merged source file paths."""
    if not CHECKPOINT_FILE.exists():
        return set()
    try:
        with open(CHECKPOINT_FILE) as f:
            return set(json.load(f).get("merged", []))
    except Exception:
        return set()


def save_checkpoint(merged: set):
    """Save set of merged source file paths."""
    CHECKPOINT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with open(CHECKPOINT_FILE, "w") as f:
        json.dump({"merged": list(merged)}, f, indent=2)


def merge():
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    already_merged = load_checkpoint()
    total_records  = 0

    # Count existing records if output already has data
    if OUTPUT_FILE.exists() and OUTPUT_FILE.stat().st_size > 0:
        logger.info("Output file exists — counting existing records...")
        with open(OUTPUT_FILE) as f:
            total_records = sum(1 for line in f if line.strip())
        logger.info("Already merged: %d records", total_records)

    for src in SOURCES:
        src_str = str(src)

        # Skip if already merged
        if src_str in already_merged:
            logger.info("SKIP (already merged): %s", src.name)
            continue

        # Skip if file doesn't exist yet (multilingual not collected yet)
        if not src.exists():
            logger.info("SKIP (not found): %s", src.name)
            continue

        src_size_gb = src.stat().st_size / 1e9
        logger.info("Merging: %s (%.2f GB)", src.name, src_size_gb)

        file_records = 0
        with open(src, "r", encoding="utf-8") as infile, \
             open(OUTPUT_FILE, "a", encoding="utf-8") as outfile:

            for line in infile:
                line = line.strip()
                if not line:
                    continue
                outfile.write(line + "\n")
                file_records  += 1
                total_records += 1

                if total_records % LOG_EVERY == 0:
                    out_size_gb = OUTPUT_FILE.stat().st_size / 1e9
                    logger.info(
                        "Progress: %d total records | %.2f GB merged so far",
                        total_records, out_size_gb,
                    )

        logger.info(
            "✅ Merged %s — %d records added (total: %d)",
            src.name, file_records, total_records,
        )

        # Mark as merged
        already_merged.add(src_str)
        save_checkpoint(already_merged)

        # Delete source file to free disk space
        src.unlink()
        logger.info("🗑️  Deleted: %s", src.name)

        # Remove empty parent dir if multilingual
        try:
            src.parent.rmdir()
            logger.info("🗑️  Removed empty dir: %s", src.parent.name)
        except OSError:
            pass  # dir not empty, skip

    # Final stats
    out_size_gb = OUTPUT_FILE.stat().st_size / 1e9
    logger.info("")
    logger.info("=" * 50)
    logger.info("✅ Merge complete!")
    logger.info("   Total records : %d", total_records)
    logger.info("   Output size   : %.2f GB", out_size_gb)
    logger.info("   Output file   : %s", OUTPUT_FILE)
    logger.info("=" * 50)


if __name__ == "__main__":
    merge()
