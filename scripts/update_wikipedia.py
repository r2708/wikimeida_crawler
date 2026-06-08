"""
Wikipedia Dump Update Script

Checks if a newer Wikipedia dump is available for any language.
If yes:
  - Downloads the new dump
  - Compares articles with existing JSONL
  - Adds NEW and UPDATED articles to the JSONL
  - NEVER deletes existing articles (even if removed from Wikipedia)

Supports: en + all multilingual languages

Usage:
    python3 scripts/update_wikipedia.py              # check + update all
    python3 scripts/update_wikipedia.py --lang en    # only English
    python3 scripts/update_wikipedia.py --check-only # just check, don't update
"""

import argparse
import bz2
import hashlib
import json
import logging
import re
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
BASE_DIR       = Path(__file__).parent.parent
CHECKPOINT_DIR = BASE_DIR / "data" / "checkpoints"
RAW_DIR        = BASE_DIR / "data" / "raw"
MW_NS          = "http://www.mediawiki.org/xml/export-0.11/"

LANGUAGES = {
    "en": {
        "name":      "English",
        "min_chars": 500,
        "jsonl":     BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "en" / "wikipedia_en.jsonl",
        "raw_dir":   RAW_DIR / "wikipedia_multilingual",
        "dump_url":  "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2",
        "dump_date_url": "https://dumps.wikimedia.org/enwiki/latest/enwiki-latest-pages-articles.xml.bz2-rss.xml",
    },
    "de": {
        "name": "German", "min_chars": 500,
        "jsonl": BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "de" / "wikipedia_de.jsonl",
        "raw_dir": RAW_DIR / "wikipedia_multilingual",
        "dump_url": "https://dumps.wikimedia.org/dewiki/latest/dewiki-latest-pages-articles.xml.bz2",
        "dump_date_url": "https://dumps.wikimedia.org/dewiki/latest/dewiki-latest-pages-articles.xml.bz2-rss.xml",
    },
    "fr": {
        "name": "French", "min_chars": 500,
        "jsonl": BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "fr" / "wikipedia_fr.jsonl",
        "raw_dir": RAW_DIR / "wikipedia_multilingual",
        "dump_url": "https://dumps.wikimedia.org/frwiki/latest/frwiki-latest-pages-articles.xml.bz2",
        "dump_date_url": "https://dumps.wikimedia.org/frwiki/latest/frwiki-latest-pages-articles.xml.bz2-rss.xml",
    },
    "es": {
        "name": "Spanish", "min_chars": 500,
        "jsonl": BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "es" / "wikipedia_es.jsonl",
        "raw_dir": RAW_DIR / "wikipedia_multilingual",
        "dump_url": "https://dumps.wikimedia.org/eswiki/latest/eswiki-latest-pages-articles.xml.bz2",
        "dump_date_url": "https://dumps.wikimedia.org/eswiki/latest/eswiki-latest-pages-articles.xml.bz2-rss.xml",
    },
    "it": {
        "name": "Italian", "min_chars": 500,
        "jsonl": BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "it" / "wikipedia_it.jsonl",
        "raw_dir": RAW_DIR / "wikipedia_multilingual",
        "dump_url": "https://dumps.wikimedia.org/itwiki/latest/itwiki-latest-pages-articles.xml.bz2",
        "dump_date_url": "https://dumps.wikimedia.org/itwiki/latest/itwiki-latest-pages-articles.xml.bz2-rss.xml",
    },
    "ru": {
        "name": "Russian", "min_chars": 500,
        "jsonl": BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "ru" / "wikipedia_ru.jsonl",
        "raw_dir": RAW_DIR / "wikipedia_multilingual",
        "dump_url": "https://dumps.wikimedia.org/ruwiki/latest/ruwiki-latest-pages-articles.xml.bz2",
        "dump_date_url": "https://dumps.wikimedia.org/ruwiki/latest/ruwiki-latest-pages-articles.xml.bz2-rss.xml",
    },
    "pt": {
        "name": "Portuguese", "min_chars": 500,
        "jsonl": BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "pt" / "wikipedia_pt.jsonl",
        "raw_dir": RAW_DIR / "wikipedia_multilingual",
        "dump_url": "https://dumps.wikimedia.org/ptwiki/latest/ptwiki-latest-pages-articles.xml.bz2",
        "dump_date_url": "https://dumps.wikimedia.org/ptwiki/latest/ptwiki-latest-pages-articles.xml.bz2-rss.xml",
    },
    "ar": {
        "name": "Arabic", "min_chars": 500,
        "jsonl": BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "ar" / "wikipedia_ar.jsonl",
        "raw_dir": RAW_DIR / "wikipedia_multilingual",
        "dump_url": "https://dumps.wikimedia.org/arwiki/latest/arwiki-latest-pages-articles.xml.bz2",
        "dump_date_url": "https://dumps.wikimedia.org/arwiki/latest/arwiki-latest-pages-articles.xml.bz2-rss.xml",
    },
    "zh": {
        "name": "Chinese", "min_chars": 500,
        "jsonl": BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "zh" / "wikipedia_zh.jsonl",
        "raw_dir": RAW_DIR / "wikipedia_multilingual",
        "dump_url": "https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2",
        "dump_date_url": "https://dumps.wikimedia.org/zhwiki/latest/zhwiki-latest-pages-articles.xml.bz2-rss.xml",
    },
    "ja": {
        "name": "Japanese", "min_chars": 500,
        "jsonl": BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "ja" / "wikipedia_ja.jsonl",
        "raw_dir": RAW_DIR / "wikipedia_multilingual",
        "dump_url": "https://dumps.wikimedia.org/jawiki/latest/jawiki-latest-pages-articles.xml.bz2",
        "dump_date_url": "https://dumps.wikimedia.org/jawiki/latest/jawiki-latest-pages-articles.xml.bz2-rss.xml",
    },
    "hi": {
        "name": "Hindi", "min_chars": 300,
        "jsonl": BASE_DIR / "data" / "processed" / "wikipedia_multilingual" / "hi" / "wikipedia_hi.jsonl",
        "raw_dir": RAW_DIR / "wikipedia_multilingual",
        "dump_url": "https://dumps.wikimedia.org/hiwiki/latest/hiwiki-latest-pages-articles.xml.bz2",
        "dump_date_url": "https://dumps.wikimedia.org/hiwiki/latest/hiwiki-latest-pages-articles.xml.bz2-rss.xml",
    },
}
# ──────────────────────────────────────────────────────────────────────────────


def state_file(lang: str) -> Path:
    """Path to per-language update state JSON."""
    return CHECKPOINT_DIR / f"wiki_{lang}_update_state.json"


def load_state(lang: str) -> dict:
    sf = state_file(lang)
    if not sf.exists():
        return {}
    try:
        with open(sf) as f:
            return json.load(f)
    except Exception:
        return {}


def save_state(lang: str, state: dict):
    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    with open(state_file(lang), "w") as f:
        json.dump(state, f, indent=2)


# ── Dump date check ────────────────────────────────────────────────────────────

def get_latest_dump_date(lang: str, cfg: dict) -> str | None:
    """Fetch the latest dump publish date from the RSS feed."""
    try:
        resp = requests.get(cfg["dump_date_url"], timeout=30)
        resp.raise_for_status()
        import re as _re
        match = _re.search(r"<pubDate>(.*?)</pubDate>", resp.text)
        if match:
            return match.group(1).strip()
    except Exception as e:
        logger.warning("[%s] Could not fetch dump date: %s", lang, e)
    return None


def has_new_dump(lang: str, cfg: dict) -> tuple[bool, str | None]:
    """Return (is_new, dump_date_str)."""
    state = load_state(lang)
    last_processed = state.get("last_dump_date", "")
    latest = get_latest_dump_date(lang, cfg)

    if latest is None:
        logger.warning("[%s] Could not determine latest dump date.", lang)
        return False, None

    if latest == last_processed:
        logger.info("[%s] Already up to date (dump: %s)", lang, latest)
        return False, latest

    logger.info("[%s] New dump available: %s (last processed: %s)",
                lang, latest, last_processed or "never")
    return True, latest


# ── Download ───────────────────────────────────────────────────────────────────

def download_dump(lang: str, cfg: dict) -> Path:
    """Download the BZ2 dump with resume + retry support."""
    raw_dir = Path(cfg["raw_dir"])
    raw_dir.mkdir(parents=True, exist_ok=True)

    filename = cfg["dump_url"].split("/")[-1]
    dest = raw_dir / filename
    tmp  = raw_dir / (filename + ".part")

    if dest.exists():
        logger.info("[%s] Dump already on disk: %s", lang, dest)
        return dest

    max_retries = 10
    for attempt in range(1, max_retries + 1):
        resume_pos = tmp.stat().st_size if tmp.exists() else 0
        headers = {}
        if resume_pos > 0:
            headers["Range"] = f"bytes={resume_pos}-"
            logger.info("[%s] Resuming download from %.2f GB (attempt %d/%d)",
                        lang, resume_pos / 1e9, attempt, max_retries)
        else:
            logger.info("[%s] Downloading dump... (attempt %d/%d)",
                        lang, attempt, max_retries)

        try:
            resp = requests.get(
                cfg["dump_url"], stream=True,
                timeout=(30, 300),   # (connect timeout, read timeout)
                headers=headers,
            )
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

            # Success — rename to final
            tmp.rename(dest)
            logger.info("[%s] Download complete: %.2f GB", lang, dest.stat().st_size / 1e9)
            return dest

        except Exception as e:
            logger.warning("[%s] Download interrupted (attempt %d/%d): %s",
                           lang, attempt, max_retries, e)
            if attempt < max_retries:
                wait = min(30 * attempt, 300)
                logger.info("[%s] Retrying in %d seconds...", lang, wait)
                import time
                time.sleep(wait)
            else:
                raise RuntimeError(f"[{lang}] Download failed after {max_retries} attempts") from e


# ── Existing title index ───────────────────────────────────────────────────────

def build_title_hash_index(jsonl_path: Path) -> dict[str, str]:
    """
    Load existing JSONL and return {title -> text_hash} mapping.
    Used to detect new and updated articles.
    """
    if not jsonl_path.exists():
        return {}

    logger.info("Building title index from existing JSONL...")
    index = {}
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                title = rec.get("metadata", {}).get("title") or rec.get("text", "")[:80]
                text  = rec.get("text", "")
                # Store MD5 hash of text to detect updates
                index[title] = hashlib.md5(text.encode("utf-8")).hexdigest()
            except Exception:
                continue

    logger.info("Index built: %d existing articles", len(index))
    return index


# ── Wikitext parsing ───────────────────────────────────────────────────────────

def is_redirect(text: str) -> bool:
    lower = text.strip().lower()
    return any(lower.startswith(p) for p in [
        "#redirect", "#weiterleitung", "#redirection",
        "#перенаправление", "#転送", "#تحويل",
    ])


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


def build_record(lang: str, title: str, text: str) -> dict:
    words       = text.split()
    token_count = max(1, int(len(words) / 0.75))
    punct_count = sum(1 for c in text if c in ".,;:!?\"'()-")
    punct_ratio = punct_count / max(len(text), 1)
    quality     = round(min(1.0, max(0.0, 1.0 - punct_ratio * 2)), 4)
    wiki_base   = f"https://{lang}.wikipedia.org/wiki"

    return {
        "id":       str(uuid.uuid4()),
        "source":   f"wikipedia_{lang}" if lang != "en" else "wikipedia",
        "type":     "text",
        "language": lang,
        "text":     text,
        "metadata": {
            "url":           f"{wiki_base}/{title.replace(' ', '_')}",
            "title":         title,
            "license":       "CC-BY-SA-4.0",
            "scraped_at":    datetime.now(timezone.utc).isoformat(),
            "quality_score": quality,
            "token_count":   token_count,
            "word_count":    len(words),
        },
    }


# ── Core update logic ──────────────────────────────────────────────────────────

def update_language(lang: str, cfg: dict, check_only: bool = False):
    """Check for new dump and update JSONL if available."""

    logger.info("=" * 55)
    logger.info("Checking: %s (%s)", lang, cfg["name"])

    # Step 1 — check if new dump exists
    is_new, dump_date = has_new_dump(lang, cfg)
    if not is_new:
        return

    if check_only:
        logger.info("[%s] --check-only: skipping download.", lang)
        return

    # Step 2 — skip if JSONL doesn't exist yet (never processed)
    jsonl_path = Path(cfg["jsonl"])
    if not jsonl_path.exists():
        logger.info("[%s] JSONL not found — run the main collector first.", lang)
        return

    # Step 3 — download new dump
    dump_path = download_dump(lang, cfg)

    # Step 4 — build existing title → hash index
    existing_index = build_title_hash_index(jsonl_path)

    # Step 5 — stream new dump, find new/updated articles
    ns_prefix = f"{{{MW_NS}}}"
    min_chars = cfg["min_chars"]
    added     = 0
    updated   = 0
    skipped   = 0
    scanned   = 0

    logger.info("[%s] Scanning new dump for changes...", lang)

    # Load scan checkpoint if exists (resume after shutdown)
    scan_cp_file = CHECKPOINT_DIR / f"wiki_{lang}_scan_checkpoint.json"
    scan_cp = {}
    if scan_cp_file.exists():
        try:
            with open(scan_cp_file) as f:
                scan_cp = json.load(f)
            logger.info(
                "[%s] Resuming scan from checkpoint: %d scanned, %d new, %d updated",
                lang, scan_cp.get("scanned", 0), scan_cp.get("added", 0), scan_cp.get("updated", 0),
            )
        except Exception:
            scan_cp = {}

    resume_after_title = scan_cp.get("resume_after_title", "")
    added   = scan_cp.get("added", 0)
    updated = scan_cp.get("updated", 0)
    skipped = scan_cp.get("skipped", 0)
    scanned = scan_cp.get("scanned", 0)

    # Load already found records from checkpoint
    new_records:     dict[str, dict] = {}
    updated_records: dict[str, dict] = {}

    # Load partial results if checkpoint exists
    new_cp_file     = CHECKPOINT_DIR / f"wiki_{lang}_new_records.jsonl"
    updated_cp_file = CHECKPOINT_DIR / f"wiki_{lang}_updated_records.jsonl"

    if new_cp_file.exists():
        with open(new_cp_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    new_records[rec["metadata"]["title"]] = rec

    if updated_cp_file.exists():
        with open(updated_cp_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    updated_records[rec["metadata"]["title"]] = rec

    skipping_scan = bool(resume_after_title)
    if skipping_scan:
        logger.info("[%s] Fast-forwarding to resume title: '%s'", lang, resume_after_title)

    SCAN_CHECKPOINT_EVERY = 50_000

    with bz2.open(dump_path, "rb") as bz_f:
        context = ET.iterparse(bz_f, events=("end",))

        for event, elem in context:
            if elem.tag != f"{ns_prefix}page":
                continue

            ns_elem = elem.find(f"{ns_prefix}ns")
            if ns_elem is None or ns_elem.text != "0":
                elem.clear()
                continue

            title_elem = elem.find(f"{ns_prefix}title")
            title = title_elem.text if title_elem is not None else ""

            # Fast-forward to resume point
            if skipping_scan:
                if title == resume_after_title:
                    skipping_scan = False
                    logger.info("[%s] Resume point found: '%s'", lang, title)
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

            scanned += 1
            new_hash = hashlib.md5(clean.encode("utf-8")).hexdigest()

            if title not in existing_index:
                new_records[title] = build_record(lang, title, clean)
                added += 1
            elif existing_index[title] != new_hash:
                updated_records[title] = build_record(lang, title, clean)
                updated += 1
            else:
                skipped += 1

            # Save checkpoint every N articles
            if scanned % SCAN_CHECKPOINT_EVERY == 0:
                # Save scan position
                with open(scan_cp_file, "w") as f:
                    json.dump({
                        "resume_after_title": title,
                        "scanned": scanned,
                        "added":   added,
                        "updated": updated,
                        "skipped": skipped,
                    }, f)
                # Save partial new/updated records
                with open(new_cp_file, "w") as f:
                    for rec in new_records.values():
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                with open(updated_cp_file, "w") as f:
                    for rec in updated_records.values():
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                logger.info(
                    "[%s] Checkpoint saved at %d scanned | new: %d | updated: %d | unchanged: %d",
                    lang, scanned, added, updated, skipped,
                )

            elem.clear()

    logger.info(
        "[%s] Scan complete — %d new | %d updated | %d unchanged",
        lang, added, updated, skipped,
    )

    # Cleanup scan checkpoints
    for f in [scan_cp_file, new_cp_file, updated_cp_file]:
        if f.exists():
            f.unlink()

    # Step 6 — Rewrite JSONL: replace updated records in-place, append new ones
    if updated_records or new_records:
        logger.info("[%s] Rewriting JSONL...", lang)

        tmp_path = jsonl_path.with_suffix(".jsonl.tmp")

        with open(jsonl_path, "r", encoding="utf-8") as in_f, \
             open(tmp_path, "w", encoding="utf-8") as out_f:

            for line in in_f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                    title = rec.get("metadata", {}).get("title", "")
                    if title in updated_records:
                        # Replace with updated version
                        out_f.write(json.dumps(updated_records[title], ensure_ascii=False) + "\n")
                    else:
                        # Keep as is
                        out_f.write(line + "\n")
                except Exception:
                    out_f.write(line + "\n")

            # Append brand new articles at the end
            for record in new_records.values():
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

        # Replace original with rewritten file
        tmp_path.replace(jsonl_path)
        logger.info("[%s] JSONL rewrite complete.", lang)
    else:
        logger.info("[%s] No changes — JSONL untouched.", lang)

    # Step 7 — save state
    save_state(lang, {
        "last_dump_date": dump_date,
        "last_updated_at": datetime.now(timezone.utc).isoformat(),
        "stats": {
            "added":   added,
            "updated": updated,
            "skipped": skipped,
            "scanned": scanned,
        }
    })

    # Step 8 — delete dump to free disk space
    dump_path.unlink()
    logger.info("[%s] Dump deleted to free space.", lang)

    logger.info(
        "[%s] Update complete — %d new | %d updated | %d unchanged",
        lang, added, updated, skipped,
    )


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Update Wikipedia JSONL from latest dumps")
    parser.add_argument(
        "--lang",
        choices=list(LANGUAGES.keys()) + ["all"],
        default="all",
        help="Language to update (default: all)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only check if new dumps are available, don't download",
    )
    args = parser.parse_args()

    langs = list(LANGUAGES.keys()) if args.lang == "all" else [args.lang]

    for lang in langs:
        try:
            update_language(lang, LANGUAGES[lang], check_only=args.check_only)
        except Exception as e:
            logger.error("[%s] Error: %s", lang, e, exc_info=True)

    logger.info("All done!")


if __name__ == "__main__":
    main()
