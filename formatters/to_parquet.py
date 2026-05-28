"""
JSONL to Parquet shard converter.

Reads JSONL files from the processed directory and writes them as
500MB Parquet shards using PyArrow. Handles schema normalization,
compression, and shard rotation automatically.
"""

import json
import logging
from pathlib import Path
from typing import Iterator, Optional

import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from formatters.schema import validate_and_normalize

logger = logging.getLogger(__name__)

# Parquet write options
COMPRESSION = "zstd"
COMPRESSION_LEVEL = 3
ROW_GROUP_SIZE = 10_000


def load_config(config_path: str = "config.yaml") -> dict:
    """Load pipeline configuration from YAML file."""
    with open(config_path, "r") as f:
        return yaml.safe_load(f)


def _expand_env_vars(config: dict) -> dict:
    """Expand environment variable references in config values."""
    import os

    config_str = json.dumps(config)
    for key, value in os.environ.items():
        config_str = config_str.replace(f"${{{key}}}", value)
    return json.loads(config_str)


def record_to_flat_dict(record: dict) -> dict:
    """
    Flatten a unified schema record for Parquet storage.

    Promotes key metadata fields to top-level columns for efficient
    querying. Stores remaining metadata as a JSON string in 'extra'.

    Args:
        record: Normalized unified schema record dict.

    Returns:
        Flat dict suitable for a Parquet row.
    """
    metadata = record.get("metadata", {}) or {}

    # Known metadata fields promoted to top-level columns
    known_meta_keys = {"url", "license", "scraped_at", "quality_score", "token_count"}
    extra_meta = {k: v for k, v in metadata.items() if k not in known_meta_keys}

    return {
        "id": record.get("id", ""),
        "source": record.get("source", ""),
        "type": record.get("type", "text"),
        "language": record.get("language", "en"),
        "text": record.get("text", ""),
        "url": metadata.get("url") or "",
        "license": metadata.get("license") or "",
        "scraped_at": metadata.get("scraped_at") or "",
        "quality_score": float(metadata.get("quality_score", 0.0)),
        "token_count": int(metadata.get("token_count", 0)),
        "extra_metadata": json.dumps(extra_meta, ensure_ascii=False) if extra_meta else "",
    }


def get_parquet_schema() -> pa.Schema:
    """
    Return the PyArrow schema for Parquet output files.

    Returns:
        pyarrow.Schema with all output columns and their types.
    """
    return pa.schema([
        pa.field("id", pa.string()),
        pa.field("source", pa.string()),
        pa.field("type", pa.string()),
        pa.field("language", pa.string()),
        pa.field("text", pa.large_utf8()),
        pa.field("url", pa.string()),
        pa.field("license", pa.string()),
        pa.field("scraped_at", pa.string()),
        pa.field("quality_score", pa.float32()),
        pa.field("token_count", pa.int32()),
        pa.field("extra_metadata", pa.string()),
    ])


class ParquetShardWriter:
    """
    Writes records to Parquet shards, rotating files at a target size.

    Accumulates records in memory until the shard size threshold is reached,
    then flushes to disk and starts a new shard.
    """

    def __init__(
        self,
        output_dir: Path,
        prefix: str = "shard",
        shard_size_mb: int = 500,
        schema: Optional[pa.Schema] = None,
    ):
        """
        Initialize the shard writer.

        Args:
            output_dir: Directory to write Parquet shard files.
            prefix: Filename prefix for shard files.
            shard_size_mb: Target shard size in megabytes.
            schema: PyArrow schema for the output files.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.prefix = prefix
        self.shard_size_bytes = shard_size_mb * 1024 * 1024
        self.schema = schema or get_parquet_schema()

        self._shard_index = 0
        self._buffer: list[dict] = []
        self._buffer_bytes = 0
        self._total_records = 0
        self._total_shards = 0

        # Resume from existing shards
        existing = sorted(self.output_dir.glob(f"{prefix}_*.parquet"))
        if existing:
            last = existing[-1]
            # Extract shard index from filename
            try:
                idx = int(last.stem.split("_")[-1])
                self._shard_index = idx + 1
                logger.info(
                    "Resuming from shard %d (found %d existing shards)",
                    self._shard_index,
                    len(existing),
                )
            except ValueError:
                pass

    def _shard_path(self) -> Path:
        """Return the path for the current shard file."""
        return self.output_dir / f"{self.prefix}_{self._shard_index:05d}.parquet"

    def _flush(self) -> None:
        """Write the current buffer to a Parquet shard file."""
        if not self._buffer:
            return

        shard_path = self._shard_path()
        logger.info(
            "Writing shard %d: %d records, %.1f MB -> %s",
            self._shard_index,
            len(self._buffer),
            self._buffer_bytes / 1e6,
            shard_path,
        )

        # Build PyArrow table from buffer
        columns: dict[str, list] = {field.name: [] for field in self.schema}
        for row in self._buffer:
            for field in self.schema:
                val = row.get(field.name, None)
                # Type coercion
                if field.type == pa.float32():
                    val = float(val) if val is not None else 0.0
                elif field.type == pa.int32():
                    val = int(val) if val is not None else 0
                elif field.type in (pa.string(), pa.large_utf8()):
                    val = str(val) if val is not None else ""
                columns[field.name].append(val)

        arrays = []
        for field in self.schema:
            try:
                arr = pa.array(columns[field.name], type=field.type)
            except (pa.ArrowInvalid, pa.ArrowTypeError) as exc:
                logger.warning("Type error in column %s: %s. Using null array.", field.name, exc)
                arr = pa.nulls(len(self._buffer), type=field.type)
            arrays.append(arr)

        table = pa.table(
            {field.name: arr for field, arr in zip(self.schema, arrays)},
            schema=self.schema,
        )

        pq.write_table(
            table,
            shard_path,
            compression=COMPRESSION,
            compression_level=COMPRESSION_LEVEL,
            row_group_size=ROW_GROUP_SIZE,
        )

        self._total_records += len(self._buffer)
        self._total_shards += 1
        self._shard_index += 1
        self._buffer = []
        self._buffer_bytes = 0

        logger.info(
            "Shard written: %s (%.1f MB on disk)",
            shard_path,
            shard_path.stat().st_size / 1e6,
        )

    def write(self, record: dict) -> None:
        """
        Add a record to the write buffer, flushing if the shard size is reached.

        Args:
            record: Flat dict conforming to the Parquet schema.
        """
        self._buffer.append(record)
        # Estimate buffer size from text length
        self._buffer_bytes += len(record.get("text", "").encode("utf-8")) + 200

        if self._buffer_bytes >= self.shard_size_bytes:
            self._flush()

    def close(self) -> dict:
        """
        Flush any remaining records and close the writer.

        Returns:
            Dict with final statistics: total_records, total_shards.
        """
        self._flush()
        stats = {
            "total_records": self._total_records,
            "total_shards": self._total_shards,
        }
        logger.info(
            "ParquetShardWriter closed: %d records in %d shards",
            self._total_records,
            self._total_shards,
        )
        return stats


def jsonl_to_parquet(
    input_paths: list[Path],
    output_dir: Path,
    prefix: str = "shard",
    shard_size_mb: int = 500,
    strict_validation: bool = False,
) -> dict:
    """
    Convert one or more JSONL files to Parquet shards.

    Reads records from JSONL files, validates and normalizes them,
    then writes to Parquet shards of the target size.

    Args:
        input_paths: List of JSONL file paths to convert.
        output_dir: Directory to write Parquet shard files.
        prefix: Filename prefix for shard files.
        shard_size_mb: Target shard size in megabytes.
        strict_validation: If True, reject records that fail schema validation.

    Returns:
        Dict with statistics: total_input, total_output, total_shards, rejected.
    """
    writer = ParquetShardWriter(
        output_dir=output_dir,
        prefix=prefix,
        shard_size_mb=shard_size_mb,
    )

    total_input = 0
    total_rejected = 0

    for input_path in input_paths:
        logger.info("Converting %s to Parquet", input_path)
        with open(input_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue

                total_input += 1

                try:
                    record = json.loads(line)
                except json.JSONDecodeError as exc:
                    logger.warning("Skipping malformed JSON at line %d: %s", line_num, exc)
                    total_rejected += 1
                    continue

                normalized = validate_and_normalize(record, strict=strict_validation)
                if normalized is None:
                    total_rejected += 1
                    continue

                flat = record_to_flat_dict(normalized)
                writer.write(flat)

                if total_input % 50_000 == 0:
                    logger.info(
                        "Parquet conversion: %d records processed, %d rejected",
                        total_input,
                        total_rejected,
                    )

    final_stats = writer.close()
    final_stats["total_input"] = total_input
    final_stats["rejected"] = total_rejected

    logger.info(
        "Parquet conversion complete: %d in, %d out, %d rejected, %d shards",
        total_input,
        final_stats["total_records"],
        total_rejected,
        final_stats["total_shards"],
    )

    return final_stats


def convert_all_sources(
    processed_dir: Path,
    parquet_dir: Path,
    shard_size_mb: int = 500,
) -> dict:
    """
    Convert all processed JSONL files to Parquet shards.

    Discovers all .jsonl files under processed_dir and converts them,
    writing shards to parquet_dir with source-based prefixes.

    Args:
        processed_dir: Root directory containing processed JSONL files.
        parquet_dir: Root directory to write Parquet shards.
        shard_size_mb: Target shard size in megabytes.

    Returns:
        Dict mapping source name to conversion statistics.
    """
    processed_dir = Path(processed_dir)
    parquet_dir = Path(parquet_dir)
    parquet_dir.mkdir(parents=True, exist_ok=True)

    all_stats = {}

    # Find all JSONL files grouped by source directory
    for source_dir in sorted(processed_dir.iterdir()):
        if not source_dir.is_dir():
            continue

        jsonl_files = sorted(source_dir.glob("*.jsonl"))
        if not jsonl_files:
            continue

        source_name = source_dir.name
        source_parquet_dir = parquet_dir / source_name
        source_parquet_dir.mkdir(parents=True, exist_ok=True)

        logger.info(
            "Converting %d JSONL files for source '%s'",
            len(jsonl_files),
            source_name,
        )

        stats = jsonl_to_parquet(
            input_paths=jsonl_files,
            output_dir=source_parquet_dir,
            prefix=source_name,
            shard_size_mb=shard_size_mb,
        )
        all_stats[source_name] = stats

    return all_stats


if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    cfg = _expand_env_vars(load_config(cfg_path))

    processed_dir = Path(cfg["processed_dir"])
    parquet_dir = Path(cfg["parquet_dir"])
    shard_size_mb = cfg.get("shard_size_mb", 500)

    logger.info("Converting all processed JSONL files to Parquet shards")
    all_stats = convert_all_sources(processed_dir, parquet_dir, shard_size_mb)

    logger.info("=== Parquet Conversion Summary ===")
    total_records = 0
    total_shards = 0
    for source, stats in all_stats.items():
        logger.info(
            "  %s: %d records, %d shards, %d rejected",
            source,
            stats.get("total_records", 0),
            stats.get("total_shards", 0),
            stats.get("rejected", 0),
        )
        total_records += stats.get("total_records", 0)
        total_shards += stats.get("total_shards", 0)

    logger.info("Total: %d records in %d shards", total_records, total_shards)
