"""Download databricks/databricks-dolly-15k and save a raw snapshot plus metadata."""

from __future__ import annotations

import hashlib
import json
import sys
from datetime import datetime, timezone

from datasets import load_dataset
from huggingface_hub import HfApi

from src.config_utils import PROJECT_ROOT, load_yaml_config, resolve_project_path

EXPECTED_COLUMNS = ("instruction", "context", "response", "category")
RAW_FILENAME = "databricks-dolly-15k.jsonl"


def resolve_dataset_revision(dataset_name: str, revision: str) -> str | None:
    """Return the resolved commit SHA for a dataset revision, or None if unavailable."""
    try:
        return HfApi().dataset_info(dataset_name, revision=revision).sha
    except Exception as exc:
        print(f"Warning: could not resolve commit SHA for {revision!r}: {exc}")
        return None


def sha256_file(path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    cfg = load_yaml_config("configs/data.yaml")
    dataset_name = cfg["dataset_name"]
    requested_revision = cfg.get("dataset_revision", "main")

    raw_dir = resolve_project_path(cfg["paths"]["raw_dir"])
    manifest_path = resolve_project_path(cfg["paths"]["manifest_path"])
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)

    resolved_revision = resolve_dataset_revision(dataset_name, requested_revision)
    load_revision = resolved_revision or requested_revision
    dataset = load_dataset(dataset_name, revision=load_revision, split="train")

    columns = list(dataset.column_names)
    missing_columns = [col for col in EXPECTED_COLUMNS if col not in columns]
    if missing_columns:
        raise ValueError(f"Dataset is missing expected columns: {missing_columns}")

    raw_path = raw_dir / RAW_FILENAME
    with raw_path.open("w", encoding="utf-8", newline="\n") as f:
        for row in dataset:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    manifest = {
        "dataset_name": dataset_name,
        "requested_revision": requested_revision,
        "resolved_revision": resolved_revision,
        "load_revision": load_revision,
        "num_examples": len(dataset),
        "columns": columns,
        "expected_columns": list(EXPECTED_COLUMNS),
        "raw_file": raw_path.relative_to(PROJECT_ROOT).as_posix(),
        "raw_sha256": sha256_file(raw_path),
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "license": "CC BY-SA 3.0",
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    print(f"Dataset: {dataset_name}")
    print(f"Revision: {load_revision}" + (f" (resolved from {requested_revision!r})" if resolved_revision else ""))
    print(f"Number of examples: {len(dataset):,}")
    print(f"Available columns: {', '.join(columns)}")
    print(f"Raw dataset saved to: {raw_path}")
    print(f"Manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
