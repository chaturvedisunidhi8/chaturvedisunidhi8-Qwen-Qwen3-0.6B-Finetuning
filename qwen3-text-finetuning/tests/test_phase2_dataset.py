"""Phase 2 checks: raw dataset snapshot, download manifest and exploration notebook."""

import json
from pathlib import Path

import nbformat

from src.config_utils import PROJECT_ROOT, load_yaml_config, resolve_project_path


def test_download_manifest_matches_raw_snapshot():
    cfg = load_yaml_config("configs/data.yaml")
    manifest = json.loads(
        resolve_project_path(cfg["paths"]["manifest_path"]).read_text(encoding="utf-8")
    )

    assert manifest["dataset_name"] == "databricks/databricks-dolly-15k"
    assert manifest["requested_revision"] == cfg["dataset_revision"]
    assert manifest["resolved_revision"]
    assert len(manifest["resolved_revision"]) == 40
    assert manifest["num_examples"] == 15011
    assert set(manifest["columns"]) == {"instruction", "context", "response", "category"}

    raw_path = PROJECT_ROOT / manifest["raw_file"]
    assert raw_path.is_file()
    with raw_path.open("r", encoding="utf-8") as f:
        rows = [json.loads(line) for line in f]
    assert len(rows) == manifest["num_examples"]
    assert set(rows[0]) == set(manifest["columns"])


def test_exploration_notebook_covers_required_checks():
    nb_path = Path(PROJECT_ROOT / "notebooks" / "dataset_exploration.ipynb")
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)
    source = "\n".join(cell.source for cell in nb.cells)
    for term in (
        "Total number of records",
        "Number of columns",
        "missing",
        "empty_instructions",
        "empty_responses",
        "has_context",
        "category_counts",
        "barh",
        "Step 3.4",
        "Step 3.5",
        "Step 3.6",
        "token_lengths",
        "conversation_lengths",
        "near_duplicate",
    ):
        assert term.lower() in source.lower(), f"Notebook is missing check for {term}"


def test_dataset_stats_exist_and_cover_token_lengths_and_duplicates():
    cfg = load_yaml_config("configs/data.yaml")
    stats = json.loads(resolve_project_path(cfg["paths"]["stats_path"]).read_text(encoding="utf-8"))

    assert stats["num_examples"] == 15011
    assert stats["tokenizer_name"] == cfg["tokenizer_name"]
    for field in ("instruction", "context", "response", "prompt", "conversation"):
        entry = stats["token_lengths"][field]
        assert entry["count"] == 15011
        assert 0 <= entry["median"] <= entry["p95"] <= entry["p99"] <= entry["max"]
    assert stats["token_lengths"]["conversation"]["over_threshold"]["1024"] == 209

    dup = stats["duplicates"]
    assert dup["exact"]["duplicate_full_records"] == 15
    assert dup["exact"]["duplicate_instructions"] == 232
    assert dup["near_duplicates"]["instruction_response_pairs"] == 33
    assert dup["near_duplicates"]["redundant_rows_in_clusters"] == 32


def test_dataset_report_covers_required_sections():
    report = (PROJECT_ROOT / "qwen3-text-finetuning" / "reports" / "dataset_report.md").read_text(encoding="utf-8")
    for heading in (
        "1. Dataset overview",
        "2. Dataset source and revision",
        "3. Total examples",
        "4. Column descriptions",
        "5. Category distribution",
        "6. Missing values",
        "7. Empty records",
        "8. Token length statistics",
        "9. Duplicate analysis",
        "10. Data quality observations",
        "11. Dataset limitations",
        "12. Proposed cleaning rules",
    ):
        assert heading in report, f"Report is missing section: {heading}"
