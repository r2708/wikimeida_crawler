"""
Main pipeline orchestrator.

Runs all phases of the LLM training dataset pipeline in order:
  1. Collect      — download and stream raw data from all sources
  2. Clean        — HTML extraction, unicode normalization, PII removal
  3. Filter       — language detection (English only)
  4. Deduplicate  — MinHash LSH near-duplicate removal
  5. Quality filter — length, punctuation, spam checks
  6. Instructions — stream open-licensed instruction datasets from HuggingFace
  7. Format       — convert JSONL shards to Parquet

Supports resumable execution via checkpoints. Tracks progress with tqdm
and prints a final stats report on completion.
"""

import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import yaml
from tqdm import tqdm


# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------

def setup_logging(log_dir: Path) -> None:
    """
    Configure logging to both console and a timestamped log file.

    Args:
        log_dir: Directory to write log files.
    """
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"pipeline_{timestamp}.log"

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    logging.basicConfig(
        level=logging.INFO,
        format=fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Config helpers
# ---------------------------------------------------------------------------

def load_config(config_path: str = "config.yaml") -> dict:
    """
    Load and expand the pipeline configuration from YAML.

    Args:
        config_path: Path to config.yaml.

    Returns:
        Expanded configuration dict.
    """
    with open(config_path, "r") as f:
        raw = yaml.safe_load(f)
    return _expand_env_vars(raw)


def _expand_env_vars(config: dict) -> dict:
    """
    Expand ${VAR} references in config values using environment variables.

    Args:
        config: Raw config dict.

    Returns:
        Config dict with environment variables substituted.
    """
    config_str = json.dumps(config)
    for key, value in os.environ.items():
        config_str = config_str.replace(f"${{{key}}}", value)
    return json.loads(config_str)


# ---------------------------------------------------------------------------
# Checkpoint management
# ---------------------------------------------------------------------------

class CheckpointManager:
    """
    Manages pipeline phase checkpoints for resumable execution.

    Checkpoints are stored as a single JSON state file in the checkpoint
    directory. A completed phase is recorded so it can be skipped on re-runs.
    """

    def __init__(self, checkpoint_dir: Path):
        """
        Initialize the checkpoint manager.

        Args:
            checkpoint_dir: Directory to store checkpoint files.
        """
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self._state_file = self.checkpoint_dir / "pipeline_state.json"
        self._state = self._load()

    def _load(self) -> dict:
        """Load existing checkpoint state from disk."""
        if self._state_file.exists():
            try:
                with open(self._state_file, "r") as f:
                    return json.load(f)
            except (json.JSONDecodeError, OSError):
                return {}
        return {}

    def _save(self) -> None:
        """Persist checkpoint state to disk."""
        with open(self._state_file, "w") as f:
            json.dump(self._state, f, indent=2)

    def is_complete(self, phase: str, key: str = "") -> bool:
        """
        Check whether a pipeline phase (and optional sub-key) is complete.

        Args:
            phase: Phase name (e.g. 'collect_wikipedia').
            key: Optional sub-key for finer-grained checkpointing.

        Returns:
            True if the phase/key has been marked complete.
        """
        full_key = f"{phase}:{key}" if key else phase
        return self._state.get(full_key, {}).get("complete", False)

    def mark_complete(self, phase: str, key: str = "", metadata: Optional[dict] = None) -> None:
        """
        Mark a pipeline phase as complete.

        Args:
            phase: Phase name.
            key: Optional sub-key.
            metadata: Optional metadata to store with the checkpoint.
        """
        full_key = f"{phase}:{key}" if key else phase
        self._state[full_key] = {
            "complete": True,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
        }
        self._save()
        logger.info("Checkpoint saved: %s", full_key)

    def get_metadata(self, phase: str, key: str = "") -> dict:
        """
        Retrieve metadata stored with a checkpoint.

        Args:
            phase: Phase name.
            key: Optional sub-key.

        Returns:
            Metadata dict, or empty dict if not found.
        """
        full_key = f"{phase}:{key}" if key else phase
        return self._state.get(full_key, {}).get("metadata", {})

    def save_progress(self, phase: str, key: str = "", metadata: Optional[dict] = None) -> None:
        """
        Save partial progress for a phase without marking it complete.

        Used for mid-stream checkpointing so a restart can resume safely.
        """
        full_key = f"{phase}:{key}" if key else phase
        self._state[full_key] = {
            "complete": False,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
        }
        self._save()

    def has_incomplete(self, phase: str, key: str = "") -> bool:
        """Return True if a phase has saved progress but is not yet complete."""
        full_key = f"{phase}:{key}" if key else phase
        entry = self._state.get(full_key)
        return bool(entry) and not entry.get("complete", False)


# ---------------------------------------------------------------------------
# Phase implementations
# ---------------------------------------------------------------------------

COLLECT_CHECKPOINT_EVERY = 5_000


def _count_jsonl_lines(path: Path) -> int:
    """Count non-empty lines in a JSONL file."""
    if not path.exists():
        return 0
    with open(path, "r", encoding="utf-8") as fh:
        return sum(1 for line in fh if line.strip())


def _should_resume_collect(
    source_name: str,
    out_file: Path,
    checkpoints: CheckpointManager,
    phase_key: str,
    config: dict,
) -> bool:
    """
    Decide whether to append to an existing JSONL file instead of truncating.

    Wikipedia and Common Crawl support mid-stream resume via their own
    checkpoint files. Other sources restart from the beginning.
    """
    if not out_file.exists() or out_file.stat().st_size == 0:
        return False

    if source_name == "wikipedia":
        from collectors import wikipedia

        if wikipedia.has_stream_checkpoint(config) or wikipedia.is_stream_complete(config):
            return True

    if source_name == "common_crawl":
        from collectors import common_crawl

        if common_crawl.has_cc_checkpoint(config):
            return True

    if source_name == "gutenberg":
        from collectors import gutenberg

        if gutenberg.has_gutenberg_checkpoint(config):
            return True

    return False


def phase_collect(
    config: dict,
    checkpoints: CheckpointManager,
    processed_dir: Path,
) -> dict:
    """
    Phase 1: Collect raw data from all enabled sources.

    Runs each collector, applies cleaning and language filtering inline,
    and writes processed JSONL files to the processed directory.

    Args:
        config: Pipeline configuration dict.
        checkpoints: CheckpointManager for resumable execution.
        processed_dir: Directory to write processed JSONL files.

    Returns:
        Dict mapping source name to record count.
    """
    from collectors import wikipedia, common_crawl, gutenberg, the_stack, stackexchange, github_code
    from processors import cleaner, language_filter

    sources_cfg = config.get("sources", {})
    fasttext_model_path = config.get("fasttext_model_path", "./models/lid.176.bin")
    lang_threshold = config.get("fasttext_confidence_threshold", 0.8)

    # Load fasttext model once for all sources
    ft_model = language_filter.load_model(fasttext_model_path)

    source_collectors = {
        "wikipedia":    (wikipedia.collect,    sources_cfg.get("wikipedia",    {}).get("enabled", True)),
        "common_crawl": (common_crawl.collect,  sources_cfg.get("common_crawl", {}).get("enabled", True)),
        "gutenberg":    (gutenberg.collect,     sources_cfg.get("gutenberg",    {}).get("enabled", True)),
        "the_stack":    (the_stack.collect,     sources_cfg.get("the_stack",    {}).get("enabled", True)),
        "stackexchange":(stackexchange.collect, sources_cfg.get("stackexchange",{}).get("enabled", True)),
        "github_code":  (github_code.collect,   sources_cfg.get("github_code",  {}).get("enabled", True)),
    }

    stats = {}

    for source_name, (collector_fn, enabled) in source_collectors.items():
        if not enabled:
            logger.info("Source '%s' is disabled. Skipping.", source_name)
            continue

        phase_key = f"collect_{source_name}"
        if checkpoints.is_complete(phase_key):
            meta = checkpoints.get_metadata(phase_key)
            logger.info(
                "Skipping '%s' (already collected: %d records)",
                source_name,
                meta.get("record_count", 0),
            )
            stats[source_name] = meta.get("record_count", 0)
            continue

        out_dir = processed_dir / source_name
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / f"{source_name}.jsonl"

        resume = _should_resume_collect(source_name, out_file, checkpoints, phase_key, config)
        if resume:
            record_count = _count_jsonl_lines(out_file)
            logger.info(
                "Resuming '%s' — appending to %s (%d records already written)",
                source_name,
                out_file,
                record_count,
            )
        else:
            if out_file.exists() and checkpoints.has_incomplete(phase_key):
                logger.warning(
                    "Discarding partial output for '%s' (collector cannot resume mid-stream)",
                    source_name,
                )
            record_count = 0

        checkpoint_every = config.get("processing", {}).get(
            "collect_checkpoint_every", COLLECT_CHECKPOINT_EVERY
        )

        logger.info("=== Collecting: %s ===", source_name)
        start_time = time.time()
        file_mode = "a" if resume else "w"

        if source_name == "wikipedia":
            record_stream = collector_fn(config=config, clear_checkpoint_on_finish=False)
        else:
            record_stream = collector_fn(config=config)

        with open(out_file, file_mode, encoding="utf-8") as f:
            progress = tqdm(
                record_stream,
                desc=f"Collecting {source_name}",
                unit="rec",
                initial=record_count,
            )
            for raw_record in progress:
                cleaned = cleaner.clean_record(raw_record)
                if cleaned is None:
                    continue

                # Language filter — skip for code (already English by source)
                if cleaned.get("type") != "code":
                    accepted, _lang, _conf = language_filter.is_english(
                        ft_model, cleaned.get("text", ""), lang_threshold
                    )
                    if not accepted:
                        continue

                f.write(json.dumps(cleaned, ensure_ascii=False) + "\n")
                record_count += 1

                if record_count % checkpoint_every == 0:
                    checkpoints.save_progress(
                        phase_key,
                        metadata={"record_count": record_count},
                    )
                    f.flush()

        elapsed = time.time() - start_time
        logger.info("Collected %s: %d records in %.1f minutes", source_name, record_count, elapsed / 60)

        # For Common Crawl: only mark complete if all desired WET files are done.
        # If max_wet_files was raised between runs, the phase stays incomplete so
        # the next run appends more data instead of skipping.
        if source_name == "common_crawl":
            from collectors import common_crawl as _cc
            cc_cp = _cc._load_cc_checkpoint(config)
            wet_done = cc_cp.get("next_wet_index", 0)
            max_wet = config.get("sources", {}).get("common_crawl", {}).get("max_wet_files", 1000)
            if wet_done >= max_wet:
                checkpoints.mark_complete(phase_key, metadata={"record_count": record_count})
                logger.info("Common Crawl fully complete (%d/%d WET files).", wet_done, max_wet)
            else:
                checkpoints.save_progress(phase_key, metadata={"record_count": record_count})
                logger.info(
                    "Common Crawl batch done (%d/%d WET files). Increase max_wet_files and re-run to collect more.",
                    wet_done, max_wet,
                )
        else:
            checkpoints.mark_complete(phase_key, metadata={"record_count": record_count})

        if source_name == "wikipedia":
            from collectors import wikipedia

            wikipedia.clear_stream_checkpoint(config)

        stats[source_name] = record_count

    return stats


def phase_instruction_datasets(
    config: dict,
    checkpoints: CheckpointManager,
    processed_dir: Path,
) -> dict:
    """
    Phase 2: Stream open-licensed instruction datasets from HuggingFace Hub.

    No API key required. Pulls from OpenOrca, OpenHermes, Dolly, WizardLM,
    UltraChat, FLAN, Alpaca-cleaned, and ShareGPT.

    Args:
        config: Pipeline configuration dict.
        checkpoints: CheckpointManager for resumable execution.
        processed_dir: Directory to write instruction JSONL output.

    Returns:
        Dict with instruction dataset collection statistics.
    """
    from synthetic.generate_qa import collect as collect_instructions

    src_cfg = config.get("sources", {}).get("instruction_datasets", {})
    if not src_cfg.get("enabled", True):
        logger.info("Instruction datasets phase is disabled. Skipping.")
        return {}

    phase_key = "instruction_datasets"
    if checkpoints.is_complete(phase_key):
        meta = checkpoints.get_metadata(phase_key)
        logger.info(
            "Skipping instruction datasets (already done: %d records)",
            meta.get("record_count", 0),
        )
        return meta

    logger.info("=== Collecting instruction datasets ===")
    start_time = time.time()

    out_dir = processed_dir / "instruction_datasets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "instruction_datasets.jsonl"

    record_count = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for record in tqdm(collect_instructions(config=config), desc="Instruction datasets", unit="rec"):
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            record_count += 1

    elapsed = time.time() - start_time
    stats = {
        "record_count": record_count,
        "elapsed_minutes": round(elapsed / 60, 1),
    }

    logger.info("Instruction datasets complete: %d records in %.1f minutes", record_count, elapsed / 60)
    checkpoints.mark_complete(phase_key, metadata=stats)
    return stats


def phase_deduplicate(
    config: dict,
    checkpoints: CheckpointManager,
    processed_dir: Path,
) -> dict:
    """
    Phase 3: Deduplicate processed JSONL files using MinHash LSH.

    Reads each source's JSONL file, removes near-duplicates, and writes
    deduplicated output to a new file with '_deduped' suffix.

    Args:
        config: Pipeline configuration dict.
        checkpoints: CheckpointManager for resumable execution.
        processed_dir: Directory containing processed JSONL files.

    Returns:
        Dict mapping source name to deduplication statistics.
    """
    from processors.deduplicator import deduplicate_stream

    proc_cfg = config.get("processing", {})
    num_perm = proc_cfg.get("dedup_permutations", 128)
    threshold = proc_cfg.get("dedup_threshold", 0.85)
    batch_size = proc_cfg.get("dedup_batch_size", 100_000)

    stats = {}

    for source_dir in sorted(processed_dir.iterdir()):
        if not source_dir.is_dir():
            continue

        source_name = source_dir.name
        input_file = source_dir / f"{source_name}.jsonl"
        output_file = source_dir / f"{source_name}_deduped.jsonl"

        if not input_file.exists():
            continue

        phase_key = f"dedup_{source_name}"
        if checkpoints.is_complete(phase_key):
            meta = checkpoints.get_metadata(phase_key)
            logger.info(
                "Skipping dedup for '%s' (already done: %d records kept)",
                source_name, meta.get("output_count", 0),
            )
            stats[source_name] = meta
            continue

        logger.info("=== Deduplicating: %s ===", source_name)
        start_time = time.time()

        def _record_stream(path: Path):
            """Stream JSON records from a JSONL file."""
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError:
                            pass

        output_count = 0
        with open(output_file, "w", encoding="utf-8") as out_f:
            for record in tqdm(
                deduplicate_stream(_record_stream(input_file), num_perm=num_perm,
                                   threshold=threshold, batch_size=batch_size),
                desc=f"Deduplicating {source_name}", unit="rec",
            ):
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                output_count += 1

        with open(input_file, "r") as fh:
            input_count = sum(1 for line in fh if line.strip())

        dup_rate = (input_count - output_count) / input_count * 100 if input_count > 0 else 0
        elapsed = time.time() - start_time
        source_stats = {
            "input_count": input_count,
            "output_count": output_count,
            "dup_rate": round(dup_rate, 2),
            "elapsed_minutes": round(elapsed / 60, 1),
        }
        logger.info(
            "Deduped %s: %d -> %d records (%.1f%% removed) in %.1f min",
            source_name, input_count, output_count, dup_rate, elapsed / 60,
        )
        checkpoints.mark_complete(phase_key, metadata=source_stats)
        stats[source_name] = source_stats

    return stats


def phase_quality_filter(
    config: dict,
    checkpoints: CheckpointManager,
    processed_dir: Path,
) -> dict:
    """
    Phase 4: Apply quality filters to deduplicated JSONL files.

    Filters by token length, punctuation ratio, numeric ratio, and spam
    patterns. Chunks oversized documents.

    Args:
        config: Pipeline configuration dict.
        checkpoints: CheckpointManager for resumable execution.
        processed_dir: Directory containing deduplicated JSONL files.

    Returns:
        Dict mapping source name to quality filter statistics.
    """
    from processors.quality_filter import filter_stream

    proc_cfg = config.get("processing", {})
    min_text_tokens = proc_cfg.get("min_text_tokens", 100)
    min_code_tokens = proc_cfg.get("min_code_tokens", 50)
    max_tokens = proc_cfg.get("max_tokens", 32768)
    max_punct = proc_cfg.get("max_punctuation_ratio", 0.30)
    max_numeric = proc_cfg.get("max_numeric_ratio", 0.50)

    stats = {}

    for source_dir in sorted(processed_dir.iterdir()):
        if not source_dir.is_dir():
            continue

        source_name = source_dir.name
        # Prefer deduped file, fall back to raw
        input_file = source_dir / f"{source_name}_deduped.jsonl"
        if not input_file.exists():
            input_file = source_dir / f"{source_name}.jsonl"
        if not input_file.exists():
            continue

        output_file = source_dir / f"{source_name}_filtered.jsonl"

        phase_key = f"quality_{source_name}"
        if checkpoints.is_complete(phase_key):
            meta = checkpoints.get_metadata(phase_key)
            logger.info(
                "Skipping quality filter for '%s' (already done: %d records)",
                source_name, meta.get("output_count", 0),
            )
            stats[source_name] = meta
            continue

        logger.info("=== Quality filtering: %s ===", source_name)
        start_time = time.time()

        def _record_stream(path: Path):
            """Stream JSON records from a JSONL file."""
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if line:
                        try:
                            yield json.loads(line)
                        except json.JSONDecodeError:
                            pass

        output_count = 0
        with open(output_file, "w", encoding="utf-8") as out_f:
            for record in tqdm(
                filter_stream(
                    _record_stream(input_file),
                    min_text_tokens=min_text_tokens,
                    min_code_tokens=min_code_tokens,
                    max_tokens=max_tokens,
                    max_punct_ratio=max_punct,
                    max_numeric_ratio=max_numeric,
                ),
                desc=f"Quality filtering {source_name}", unit="rec",
            ):
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                output_count += 1

        with open(input_file, "r") as fh:
            input_count = sum(1 for line in fh if line.strip())

        rejection_rate = (input_count - output_count) / input_count * 100 if input_count > 0 else 0
        elapsed = time.time() - start_time
        source_stats = {
            "input_count": input_count,
            "output_count": output_count,
            "rejection_rate": round(rejection_rate, 2),
            "elapsed_minutes": round(elapsed / 60, 1),
        }
        logger.info(
            "Quality filtered %s: %d -> %d records (%.1f%% rejected) in %.1f min",
            source_name, input_count, output_count, rejection_rate, elapsed / 60,
        )
        checkpoints.mark_complete(phase_key, metadata=source_stats)
        stats[source_name] = source_stats

    return stats


def phase_format(
    config: dict,
    checkpoints: CheckpointManager,
    processed_dir: Path,
    parquet_dir: Path,
) -> dict:
    """
    Phase 5: Convert filtered JSONL files to Parquet shards.

    Args:
        config: Pipeline configuration dict.
        checkpoints: CheckpointManager for resumable execution.
        processed_dir: Directory containing filtered JSONL files.
        parquet_dir: Directory to write Parquet shard files.

    Returns:
        Dict mapping source name to Parquet conversion statistics.
    """
    from formatters.to_parquet import jsonl_to_parquet

    shard_size_mb = config.get("shard_size_mb", 500)
    stats = {}

    for source_dir in sorted(processed_dir.iterdir()):
        if not source_dir.is_dir():
            continue

        source_name = source_dir.name

        # Prefer filtered > deduped > raw
        input_file = None
        for suffix in ["_filtered.jsonl", "_deduped.jsonl", ".jsonl"]:
            candidate = source_dir / f"{source_name}{suffix}"
            if candidate.exists():
                input_file = candidate
                break

        if input_file is None:
            continue

        phase_key = f"format_{source_name}"
        if checkpoints.is_complete(phase_key):
            meta = checkpoints.get_metadata(phase_key)
            logger.info(
                "Skipping Parquet conversion for '%s' (already done: %d shards)",
                source_name, meta.get("total_shards", 0),
            )
            stats[source_name] = meta
            continue

        source_parquet_dir = parquet_dir / source_name
        source_parquet_dir.mkdir(parents=True, exist_ok=True)

        logger.info("=== Converting to Parquet: %s ===", source_name)
        start_time = time.time()

        source_stats = jsonl_to_parquet(
            input_paths=[input_file],
            output_dir=source_parquet_dir,
            prefix=source_name,
            shard_size_mb=shard_size_mb,
        )

        elapsed = time.time() - start_time
        source_stats["elapsed_minutes"] = round(elapsed / 60, 1)
        logger.info(
            "Parquet conversion for %s: %d records, %d shards in %.1f min",
            source_name,
            source_stats.get("total_records", 0),
            source_stats.get("total_shards", 0),
            elapsed / 60,
        )
        checkpoints.mark_complete(phase_key, metadata=source_stats)
        stats[source_name] = source_stats

    return stats


# ---------------------------------------------------------------------------
# Stats report
# ---------------------------------------------------------------------------

def print_final_report(
    collect_stats: dict,
    instruction_stats: dict,
    dedup_stats: dict,
    quality_stats: dict,
    format_stats: dict,
    parquet_dir: Path,
    start_time: float,
) -> None:
    """
    Print a comprehensive final statistics report to the logger.

    Args:
        collect_stats: Collection phase statistics per source.
        instruction_stats: Instruction dataset collection statistics.
        dedup_stats: Deduplication phase statistics per source.
        quality_stats: Quality filter phase statistics per source.
        format_stats: Parquet formatting statistics per source.
        parquet_dir: Directory containing Parquet shards.
        start_time: Pipeline start time (time.time()).
    """
    elapsed_hours = (time.time() - start_time) / 3600

    logger.info("")
    logger.info("=" * 60)
    logger.info("  PIPELINE COMPLETE — FINAL REPORT")
    logger.info("=" * 60)
    logger.info("  Total elapsed time: %.1f hours", elapsed_hours)
    logger.info("")

    logger.info("  COLLECTION PHASE:")
    total_collected = 0
    for source, count in collect_stats.items():
        n = count if isinstance(count, int) else count.get("record_count", 0)
        logger.info("    %-25s %10d records", source, n)
        total_collected += n
    if instruction_stats:
        n = instruction_stats.get("record_count", 0)
        logger.info("    %-25s %10d records", "instruction_datasets", n)
        total_collected += n
    logger.info("    %-25s %10d records", "TOTAL", total_collected)

    logger.info("")
    logger.info("  DEDUPLICATION PHASE:")
    for source, s in dedup_stats.items():
        if isinstance(s, dict):
            logger.info(
                "    %-25s %d -> %d records (%.1f%% removed)",
                source, s.get("input_count", 0), s.get("output_count", 0), s.get("dup_rate", 0),
            )

    logger.info("")
    logger.info("  QUALITY FILTER PHASE:")
    for source, s in quality_stats.items():
        if isinstance(s, dict):
            logger.info(
                "    %-25s %d -> %d records (%.1f%% rejected)",
                source, s.get("input_count", 0), s.get("output_count", 0), s.get("rejection_rate", 0),
            )

    logger.info("")
    logger.info("  PARQUET OUTPUT:")
    total_records = 0
    total_shards = 0
    total_size_gb = 0.0

    for source, s in format_stats.items():
        if isinstance(s, dict):
            records = s.get("total_records", 0)
            shards = s.get("total_shards", 0)
            total_records += records
            total_shards += shards

            source_parquet_dir = parquet_dir / source
            size_gb = 0.0
            if source_parquet_dir.exists():
                size_gb = sum(
                    f.stat().st_size for f in source_parquet_dir.glob("*.parquet")
                ) / 1e9
                total_size_gb += size_gb

            logger.info(
                "    %-25s %8d records, %4d shards, %.1f GB",
                source, records, shards, size_gb,
            )

    logger.info(
        "    %-25s %8d records, %4d shards, %.1f GB",
        "TOTAL", total_records, total_shards, total_size_gb,
    )
    logger.info("")
    logger.info("  Output directory: %s", parquet_dir)
    logger.info("=" * 60)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def run(config_path: str = "config.yaml") -> None:
    """
    Run the complete LLM training dataset pipeline.

    Executes all phases in order with checkpoint-based resumability.
    Prints a final statistics report on completion.

    Args:
        config_path: Path to the pipeline configuration YAML file.
    """
    config = load_config(config_path)

    processed_dir = Path(config["processed_dir"])
    parquet_dir = Path(config["parquet_dir"])
    checkpoint_dir = Path(config["checkpoint_dir"])
    log_dir = Path(config.get("log_dir", "./data/logs"))

    for d in [processed_dir, parquet_dir, checkpoint_dir, log_dir]:
        d.mkdir(parents=True, exist_ok=True)

    setup_logging(log_dir)
    logger.info("Starting LLM training dataset pipeline")
    logger.info("Config: %s", config_path)
    logger.info("Target: %.0f GB", config.get("target_total_gb", 250))

    checkpoints = CheckpointManager(checkpoint_dir)
    pipeline_start = time.time()

    # Phase 1: Collect raw sources + clean + language filter
    logger.info("")
    logger.info(">>> PHASE 1: COLLECT <<<")
    collect_stats = phase_collect(config, checkpoints, processed_dir)

    # Phase 2: Instruction datasets (no API key needed)
    logger.info("")
    logger.info(">>> PHASE 2: INSTRUCTION DATASETS <<<")
    instruction_stats = phase_instruction_datasets(config, checkpoints, processed_dir)

    # Phase 3: Deduplicate all sources
    logger.info("")
    logger.info(">>> PHASE 3: DEDUPLICATE <<<")
    dedup_stats = phase_deduplicate(config, checkpoints, processed_dir)

    # Phase 4: Quality filter
    logger.info("")
    logger.info(">>> PHASE 4: QUALITY FILTER <<<")
    quality_stats = phase_quality_filter(config, checkpoints, processed_dir)

    # Phase 5: Format to Parquet
    logger.info("")
    logger.info(">>> PHASE 5: FORMAT TO PARQUET <<<")
    format_stats = phase_format(config, checkpoints, processed_dir, parquet_dir)

    # Final report
    print_final_report(
        collect_stats=collect_stats,
        instruction_stats=instruction_stats,
        dedup_stats=dedup_stats,
        quality_stats=quality_stats,
        format_stats=format_stats,
        parquet_dir=parquet_dir,
        start_time=pipeline_start,
    )


if __name__ == "__main__":
    config_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    run(config_path)
