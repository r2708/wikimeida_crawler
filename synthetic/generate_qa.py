"""
HuggingFace instruction dataset collector.

Streams high-quality, open-licensed instruction/Q&A datasets directly from
HuggingFace Hub — no API key required. Replaces the Claude synthetic
generation phase with curated human and model-generated instruction data.

Datasets collected:
  - Open-Orca/OpenOrca          (~4M GPT-4 traces, Apache-2.0)
  - teknium/OpenHermes-2.5      (~1M GPT-4 instructions, Apache-2.0)
  - databricks/databricks-dolly-15k  (15k human-written, CC-BY-SA-3.0)
  - WizardLM/WizardLM_evol_instruct_V2_196k  (196k evolved instructions)
  - HuggingFaceH4/ultrachat_200k  (200k multi-turn chat, MIT)
"""

import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator, Optional

import yaml

logger = logging.getLogger(__name__)

# Dataset registry: each entry defines how to load and map a HuggingFace dataset
INSTRUCTION_DATASETS = [
    {
        "name": "open_orca",
        "repo": "Open-Orca/OpenOrca",
        "split": "train",
        "config": None,
        "instruction_field": "question",
        "response_field": "response",
        "system_field": "system_prompt",
        "license": "Apache-2.0",
        "target_gb": 8.0,
    },
    {
        "name": "openhermes",
        "repo": "teknium/OpenHermes-2.5",
        "split": "train",
        "config": None,
        "instruction_field": None,   # uses conversations format
        "response_field": None,
        "system_field": None,
        "license": "Apache-2.0",
        "target_gb": 6.0,
        "conversations_field": "conversations",
    },
    {
        "name": "dolly",
        "repo": "databricks/databricks-dolly-15k",
        "split": "train",
        "config": None,
        "instruction_field": "instruction",
        "response_field": "response",
        "system_field": None,
        "license": "CC-BY-SA-3.0",
        "target_gb": 0.5,
    },
    {
        "name": "wizardlm",
        "repo": "WizardLM/WizardLM_evol_instruct_V2_196k",
        "split": "train",
        "config": None,
        "instruction_field": None,   # uses conversations format
        "response_field": None,
        "system_field": None,
        "license": "Unknown",
        "target_gb": 2.0,
        "conversations_field": "conversations",
    },
    {
        "name": "ultrachat",
        "repo": "HuggingFaceH4/ultrachat_200k",
        "split": "train_sft",
        "config": None,
        "instruction_field": None,   # uses messages format
        "response_field": None,
        "system_field": None,
        "license": "MIT",
        "target_gb": 4.0,
        "messages_field": "messages",
    },
    {
        "name": "flan",
        "repo": "Muennighoff/flan",
        "split": "train",
        "config": None,
        "instruction_field": "inputs",
        "response_field": "targets",
        "system_field": None,
        "license": "Apache-2.0",
        "target_gb": 5.0,
    },
    {
        "name": "alpaca_cleaned",
        "repo": "yahma/alpaca-cleaned",
        "split": "train",
        "config": None,
        "instruction_field": "instruction",
        "response_field": "output",
        "system_field": None,
        "license": "CC-BY-NC-4.0",
        "target_gb": 0.5,
    },
    {
        "name": "sharegpt",
        "repo": "anon8231489123/ShareGPT_Vicuna_unfiltered",
        "split": "train",
        "config": None,
        "instruction_field": None,
        "response_field": None,
        "system_field": None,
        "license": "Unknown",
        "target_gb": 4.0,
        "conversations_field": "conversations",
    },
]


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
    Estimate token count using whitespace-based approximation.

    Args:
        text: Input text.

    Returns:
        Estimated token count.
    """
    return max(1, int(len(text.split()) / 0.75))


def build_record(
    instruction: str,
    response: str,
    source_name: str,
    license_str: str,
    scraped_at: str,
    system_prompt: str = "",
) -> dict:
    """
    Build a unified schema record for an instruction/response pair.

    Args:
        instruction: The question or instruction text.
        response: The answer or response text.
        source_name: Dataset name identifier.
        license_str: License of the source dataset.
        scraped_at: ISO 8601 collection timestamp.
        system_prompt: Optional system prompt associated with the pair.

    Returns:
        Dictionary conforming to the unified pipeline schema.
    """
    if system_prompt:
        combined_text = f"System: {system_prompt}\n\nQuestion: {instruction}\n\nAnswer: {response}"
    else:
        combined_text = f"Question: {instruction}\n\nAnswer: {response}"

    token_count = estimate_token_count(combined_text)

    return {
        "id": str(uuid.uuid4()),
        "source": "instruction_datasets",
        "type": "instruction",
        "language": "en",
        "text": combined_text,
        "metadata": {
            "url": None,
            "dataset": source_name,
            "license": license_str,
            "scraped_at": scraped_at,
            "quality_score": 0.9,
            "token_count": token_count,
            "instruction": instruction,
            "response": response,
            "system_prompt": system_prompt,
        },
    }


def extract_conversations(sample: dict, conv_field: str) -> list[tuple[str, str]]:
    """
    Extract instruction/response pairs from a conversations-format sample.

    Handles ShareGPT-style conversations where alternating human/assistant
    turns form Q&A pairs.

    Args:
        sample: Dataset sample dict.
        conv_field: Name of the field containing the conversations list.

    Returns:
        List of (instruction, response) string tuples.
    """
    conversations = sample.get(conv_field, [])
    if not conversations or not isinstance(conversations, list):
        return []

    pairs = []
    i = 0
    while i < len(conversations) - 1:
        turn = conversations[i]
        next_turn = conversations[i + 1]

        # Handle both dict format and string format
        if isinstance(turn, dict) and isinstance(next_turn, dict):
            role = turn.get("from", turn.get("role", "")).lower()
            next_role = next_turn.get("from", next_turn.get("role", "")).lower()
            value = turn.get("value", turn.get("content", ""))
            next_value = next_turn.get("value", next_turn.get("content", ""))

            if role in ("human", "user") and next_role in ("gpt", "assistant"):
                if value and next_value:
                    pairs.append((str(value).strip(), str(next_value).strip()))
                i += 2
                continue
        i += 1

    return pairs


def extract_messages(sample: dict, messages_field: str) -> list[tuple[str, str]]:
    """
    Extract instruction/response pairs from an OpenAI messages-format sample.

    Args:
        sample: Dataset sample dict.
        messages_field: Name of the field containing the messages list.

    Returns:
        List of (instruction, response) string tuples.
    """
    messages = sample.get(messages_field, [])
    if not messages or not isinstance(messages, list):
        return []

    pairs = []
    i = 0
    while i < len(messages) - 1:
        msg = messages[i]
        next_msg = messages[i + 1]

        if not isinstance(msg, dict) or not isinstance(next_msg, dict):
            i += 1
            continue

        role = msg.get("role", "").lower()
        next_role = next_msg.get("role", "").lower()
        content = msg.get("content", "")
        next_content = next_msg.get("content", "")

        if role == "user" and next_role == "assistant":
            if content and next_content:
                pairs.append((str(content).strip(), str(next_content).strip()))
            i += 2
            continue
        i += 1

    return pairs


def stream_dataset(
    dataset_cfg: dict,
    scraped_at: str,
    target_bytes: int,
    min_instruction_len: int = 10,
    min_response_len: int = 20,
) -> Generator[dict, None, None]:
    """
    Stream records from a single HuggingFace instruction dataset.

    Args:
        dataset_cfg: Dataset configuration dict from INSTRUCTION_DATASETS.
        scraped_at: ISO 8601 collection timestamp.
        target_bytes: Stop after collecting this many bytes.
        min_instruction_len: Minimum character length for instructions.
        min_response_len: Minimum character length for responses.

    Yields:
        Unified schema record dictionaries.
    """
    try:
        from datasets import load_dataset
    except ImportError:
        logger.error("datasets library not installed. Run: pip install datasets")
        return

    name = dataset_cfg["name"]
    repo = dataset_cfg["repo"]
    split = dataset_cfg.get("split", "train")
    config_name = dataset_cfg.get("config")
    license_str = dataset_cfg.get("license", "Unknown")

    logger.info("Streaming instruction dataset: %s (%s)", name, repo)

    try:
        load_kwargs = dict(split=split, streaming=True, trust_remote_code=True)
        if config_name:
            load_kwargs["name"] = config_name
        ds = load_dataset(repo, **load_kwargs)
    except Exception as exc:
        logger.error("Failed to load dataset %s: %s", name, exc)
        return

    collected_bytes = 0
    yielded = 0
    skipped = 0

    instruction_field = dataset_cfg.get("instruction_field")
    response_field = dataset_cfg.get("response_field")
    system_field = dataset_cfg.get("system_field")
    conversations_field = dataset_cfg.get("conversations_field")
    messages_field = dataset_cfg.get("messages_field")

    for sample in ds:
        if collected_bytes >= target_bytes:
            break

        pairs: list[tuple[str, str]] = []

        if conversations_field:
            pairs = extract_conversations(sample, conversations_field)
        elif messages_field:
            pairs = extract_messages(sample, messages_field)
        elif instruction_field and response_field:
            instruction = str(sample.get(instruction_field, "") or "").strip()
            response = str(sample.get(response_field, "") or "").strip()
            if instruction and response:
                pairs = [(instruction, response)]

        system_prompt = ""
        if system_field:
            system_prompt = str(sample.get(system_field, "") or "").strip()

        for instruction, response in pairs:
            if len(instruction) < min_instruction_len or len(response) < min_response_len:
                skipped += 1
                continue

            record = build_record(
                instruction=instruction,
                response=response,
                source_name=name,
                license_str=license_str,
                scraped_at=scraped_at,
                system_prompt=system_prompt,
            )

            record_bytes = len(record["text"].encode("utf-8"))
            collected_bytes += record_bytes
            yielded += 1
            yield record

        if yielded % 10_000 == 0 and yielded > 0:
            logger.info(
                "[%s] %d records, %.2f GB collected",
                name,
                yielded,
                collected_bytes / 1e9,
            )

    logger.info(
        "[%s] complete: %d records yielded, %d skipped, %.2f GB",
        name,
        yielded,
        skipped,
        collected_bytes / 1e9,
    )


def collect(
    config: Optional[dict] = None,
    config_path: str = "config.yaml",
) -> Generator[dict, None, None]:
    """
    Main entry point for the HuggingFace instruction dataset collector.

    Streams instruction/response pairs from multiple open-licensed datasets.
    No API key required — all data is fetched directly from HuggingFace Hub.

    Args:
        config: Pre-loaded config dict. If None, loads from config_path.
        config_path: Path to config.yaml.

    Yields:
        Unified schema record dictionaries of type 'instruction'.
    """
    if config is None:
        config = _expand_env_vars(load_config(config_path))

    src_cfg = config.get("sources", {}).get("instruction_datasets", {})
    if not src_cfg.get("enabled", True):
        logger.info("Instruction datasets collector is disabled in config.")
        return

    target_gb = src_cfg.get("target_gb", 30)
    target_bytes_total = int(target_gb * 1024 ** 3)
    scraped_at = datetime.now(timezone.utc).isoformat()

    # Filter to only enabled datasets
    enabled_datasets = src_cfg.get("datasets", [d["name"] for d in INSTRUCTION_DATASETS])
    datasets_to_run = [d for d in INSTRUCTION_DATASETS if d["name"] in enabled_datasets]

    total_bytes = 0
    total_yielded = 0

    for dataset_cfg in datasets_to_run:
        if total_bytes >= target_bytes_total:
            logger.info("Reached instruction dataset target of %.1f GB.", target_gb)
            break

        # Each dataset gets its configured share, capped at remaining budget
        dataset_target = min(
            int(dataset_cfg.get("target_gb", 2.0) * 1024 ** 3),
            target_bytes_total - total_bytes,
        )

        for record in stream_dataset(
            dataset_cfg=dataset_cfg,
            scraped_at=scraped_at,
            target_bytes=dataset_target,
        ):
            total_bytes += len(record["text"].encode("utf-8"))
            total_yielded += 1
            yield record

    logger.info(
        "Instruction dataset collection complete: %d records, %.2f GB",
        total_yielded,
        total_bytes / 1e9,
    )


# Keep backward-compatible alias used by older pipeline references
generate = collect


if __name__ == "__main__":
    import json
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )

    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    cfg = _expand_env_vars(load_config(cfg_path))

    out_dir = Path(cfg["processed_dir"]) / "instruction_datasets"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / "instruction_datasets.jsonl"

    logger.info("Writing instruction dataset records to %s", out_file)
    count = 0
    with open(out_file, "w", encoding="utf-8") as f:
        for rec in collect(config=cfg):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            count += 1

    logger.info("Instruction dataset collection complete. Total records: %d", count)
