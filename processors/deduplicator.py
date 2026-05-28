"""
MinHash LSH deduplication processor.

Uses datasketch MinHash LSH to identify and remove near-duplicate documents.
Processes records in streaming batches to avoid loading the full dataset
into memory. Configurable Jaccard similarity threshold and permutation count.
"""

import logging
import re
from typing import Generator, Iterator, Optional

logger = logging.getLogger(__name__)


def tokenize_for_minhash(text: str, ngram_size: int = 5) -> list[str]:
    """
    Tokenize text into character n-grams for MinHash computation.

    Character n-grams are more robust than word tokens for near-duplicate
    detection across documents with minor edits.

    Args:
        text: Input text to tokenize.
        ngram_size: Size of character n-grams.

    Returns:
        List of character n-gram strings.
    """
    # Normalize: lowercase, collapse whitespace
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()

    if len(text) < ngram_size:
        return [text] if text else []

    return [text[i: i + ngram_size] for i in range(len(text) - ngram_size + 1)]


def compute_minhash(text: str, num_perm: int = 128):
    """
    Compute a MinHash signature for a text document.

    Args:
        text: Input text.
        num_perm: Number of hash permutations (higher = more accurate).

    Returns:
        datasketch.MinHash object.
    """
    from datasketch import MinHash

    m = MinHash(num_perm=num_perm)
    tokens = tokenize_for_minhash(text)
    for token in tokens:
        m.update(token.encode("utf-8"))
    return m


class StreamingDeduplicator:
    """
    Streaming MinHash LSH deduplicator that processes records in batches.

    Maintains an LSH index across batches to detect duplicates globally,
    not just within a single batch.
    """

    def __init__(
        self,
        num_perm: int = 128,
        threshold: float = 0.85,
        batch_size: int = 100_000,
    ):
        """
        Initialize the deduplicator with LSH parameters.

        Args:
            num_perm: Number of MinHash permutations.
            threshold: Jaccard similarity threshold for duplicate detection.
            batch_size: Number of records to process per batch.
        """
        from datasketch import MinHashLSH

        self.num_perm = num_perm
        self.threshold = threshold
        self.batch_size = batch_size
        self.lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
        self.seen_ids: set[str] = set()
        self.total_processed = 0
        self.total_duplicates = 0

    def is_duplicate(self, record_id: str, minhash) -> bool:
        """
        Check if a record is a near-duplicate of any previously seen record.

        If not a duplicate, inserts the record into the LSH index.

        Args:
            record_id: Unique identifier for the record.
            minhash: Precomputed MinHash signature.

        Returns:
            True if the record is a near-duplicate.
        """
        if record_id in self.seen_ids:
            return True

        try:
            candidates = self.lsh.query(minhash)
            if candidates:
                return True

            # Not a duplicate — insert into index
            self.lsh.insert(record_id, minhash)
            self.seen_ids.add(record_id)
            return False
        except Exception as exc:
            logger.debug("LSH error for record %s: %s", record_id, exc)
            # On error, keep the record (fail open)
            return False

    def process_record(self, record: dict) -> bool:
        """
        Process a single record and determine if it should be kept.

        Args:
            record: Unified schema record dict.

        Returns:
            True if the record should be kept (not a duplicate).
        """
        text = record.get("text", "")
        record_id = record.get("id", "")

        if not text or not record_id:
            return True  # Keep records with missing fields

        minhash = compute_minhash(text, self.num_perm)
        is_dup = self.is_duplicate(record_id, minhash)

        self.total_processed += 1
        if is_dup:
            self.total_duplicates += 1

        return not is_dup

    def log_stats(self) -> None:
        """Log current deduplication statistics."""
        if self.total_processed > 0:
            dup_rate = self.total_duplicates / self.total_processed * 100
            logger.info(
                "Dedup stats: %d processed, %d duplicates removed (%.1f%% rate)",
                self.total_processed,
                self.total_duplicates,
                dup_rate,
            )


def deduplicate_stream(
    records: Iterator[dict],
    num_perm: int = 128,
    threshold: float = 0.85,
    batch_size: int = 100_000,
    log_interval: int = 10_000,
) -> Generator[dict, None, None]:
    """
    Deduplicate a stream of records using MinHash LSH.

    Processes records one at a time while maintaining a global LSH index.
    Logs progress and deduplication statistics at regular intervals.

    Args:
        records: Input stream of unified schema record dicts.
        num_perm: Number of MinHash permutations (128 recommended).
        threshold: Jaccard similarity threshold (0.85 = 85% similar = duplicate).
        batch_size: Batch size for progress logging.
        log_interval: How often to log progress (in records processed).

    Yields:
        Non-duplicate records.
    """
    deduplicator = StreamingDeduplicator(
        num_perm=num_perm,
        threshold=threshold,
        batch_size=batch_size,
    )

    for record in records:
        keep = deduplicator.process_record(record)

        if keep:
            yield record

        if deduplicator.total_processed % log_interval == 0 and deduplicator.total_processed > 0:
            deduplicator.log_stats()

    deduplicator.log_stats()
    logger.info(
        "Deduplication complete. Kept %d / %d records.",
        deduplicator.total_processed - deduplicator.total_duplicates,
        deduplicator.total_processed,
    )


def deduplicate_file(
    input_path: str,
    output_path: str,
    num_perm: int = 128,
    threshold: float = 0.85,
    batch_size: int = 100_000,
) -> dict:
    """
    Deduplicate a JSONL file and write results to a new file.

    Args:
        input_path: Path to input JSONL file.
        output_path: Path to write deduplicated JSONL output.
        num_perm: Number of MinHash permutations.
        threshold: Jaccard similarity threshold.
        batch_size: Batch size for progress logging.

    Returns:
        Dict with statistics: total_input, total_output, duplicate_count, dup_rate.
    """
    import json
    from pathlib import Path

    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def record_stream():
        with open(input_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        yield json.loads(line)
                    except json.JSONDecodeError as exc:
                        logger.warning("Skipping malformed JSON line: %s", exc)

    total_input = 0
    total_output = 0

    with open(output_path, "w", encoding="utf-8") as out_f:
        for record in deduplicate_stream(
            record_stream(),
            num_perm=num_perm,
            threshold=threshold,
            batch_size=batch_size,
        ):
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            total_output += 1
            total_input += 1  # Approximate — actual input count tracked separately

    # Get actual input count
    with open(input_path, "r") as f:
        total_input = sum(1 for line in f if line.strip())

    duplicate_count = total_input - total_output
    dup_rate = duplicate_count / total_input * 100 if total_input > 0 else 0

    stats = {
        "total_input": total_input,
        "total_output": total_output,
        "duplicate_count": duplicate_count,
        "dup_rate": round(dup_rate, 2),
    }

    logger.info(
        "File deduplication complete: %d in, %d out, %d dupes (%.1f%%)",
        total_input,
        total_output,
        duplicate_count,
        dup_rate,
    )

    return stats
