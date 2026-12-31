"""Step 4.1 — Clean the Dolly dataset and write an interim cleaned dataset.

Every filtering and normalization rule (applied in this exact sequential order so each
removed row is counted once under the first rule it violates):

Filtering rules (rows removed):
1. R01_invalid_json_or_non_object
   - Line is not valid JSON or its top-level JSON value is not an object (dict).
2. R02_missing_or_non_string_field
   - `instruction` or `response` is missing or is not a string (e.g. null, int, list).
   - `context` is present, non-null and not a string. (Missing or null `context` is valid
     and normalized to "" = absent context.)
   - `category` is present, non-null and not a string. (Missing or null `category` becomes
     "" and is handled by R07.)
3. R03_empty_instruction (config: cleaning.drop_empty_instruction)
   - `instruction` is empty after whitespace normalization (covers "" and whitespace-only).
4. R04_empty_response (config: cleaning.drop_empty_response)
   - `response` is empty after whitespace normalization.
5. R05_instruction_below_min_chars (config: cleaning.min_instruction_chars, default 3)
   - len(normalized instruction) < min_instruction_chars.
6. R06_response_below_min_chars (config: cleaning.min_response_chars, default 1)
   - len(normalized response) < min_response_chars.
   - Short but non-empty answers such as "5", "No" or "22" (length >= 1) are KEPT.
7. R07_empty_category (config: cleaning.drop_empty_category, default false)
   - If category is blank after normalization: dropped when drop_empty_category=true;
     otherwise relabeled to "unknown" (no row dropped).
8. R08_exact_normalized_duplicate (config: cleaning.remove_exact_duplicates)
   - Duplicate key = normalized(instruction) + normalized(context) + normalized(response),
     where normalization for KEY MATCHING ONLY lowercases, replaces non-alphanumeric
     characters with spaces and collapses whitespace.
   - Keeps the first occurrence in original file order; later duplicate rows are dropped.
   - Key normalization NEVER modifies the stored instruction, context or response text.

Whitespace normalization rules (applied to strings before R03-R07; non-destructive):
- N1 normalize_line_endings: convert Windows `\\r\\n` and lone `\\r` line endings to `\\n`.
- N2 normalize_nbsp: convert non-breaking spaces (U+00A0) to regular ASCII spaces.
- N3 strip_trailing_line_spaces: remove trailing spaces/tabs at the end of each line only
  (leading indentation on lines is preserved so code blocks and nested lists stay intact).
- N4 max_consecutive_newlines (default 2): collapse runs of 3+ consecutive newlines to 2
  (at most one blank line between blocks). Applied only when collapse_inner_whitespace=false.
- N5 strip_outer_whitespace: strip leading/trailing whitespace of each field.
- N6 collapse_inner_whitespace (default false in configs/data.yaml): when explicitly enabled,
  replaces all internal whitespace runs with a single space instead of N3/N4.

Non-rewriting guarantee:
- Responses (and instructions/contexts) are NEVER rewritten for grammar, style, factuality,
  capitalization, punctuation, wording or formatting. No text generation or paraphrasing is
  used. Meaning, code indentation, list structure and inner line breaks are preserved.
- Near-duplicate deduplication, max_seq_length filtering, subset sampling and splitting are
  intentionally NOT done here; they run in `qwen3-text-finetuning/src/data/prepare_splits.py` before splitting.

Outputs (interim, Git-ignored):
- data/interim/cleaned_dataset.jsonl
- data/interim/cleaning_report.json

Usage (from repository root):
    .venv\\Scripts\\python.exe -m src.data.clean_dataset
    .venv\\Scripts\\python.exe src\\data\\clean_dataset.py
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Iterator

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config_utils import load_yaml_config, resolve_project_path
from src.data.analyze_dataset import normalize_text
from src.data.download_dataset import sha256_file

RAW_FILENAME = "databricks-dolly-15k.jsonl"


def normalize_whitespace(
    text: str, cleaning_cfg: dict[str, Any]
) -> tuple[str, dict[str, bool]]:
    """Normalize unnecessary whitespace only; never alter wording, punctuation or indentation."""
    flags = {
        "line_endings_normalized": False,
        "nbsp_normalized": False,
        "trailing_line_spaces_removed": False,
        "excess_newlines_collapsed": False,
        "outer_whitespace_stripped": False,
        "inner_whitespace_collapsed": False,
    }
    out = text

    if cleaning_cfg.get("normalize_line_endings", True):
        replaced = out.replace("\r\n", "\n").replace("\r", "\n")
        flags["line_endings_normalized"] = replaced != out
        out = replaced

    if cleaning_cfg.get("normalize_nbsp", True):
        replaced = out.replace("\u00a0", " ")
        flags["nbsp_normalized"] = replaced != out
        out = replaced

    if cleaning_cfg.get("collapse_inner_whitespace", False):
        replaced = re.sub(r"\s+", " ", out).strip()
        flags["inner_whitespace_collapsed"] = replaced != out
        return replaced, flags

    if cleaning_cfg.get("strip_trailing_line_spaces", True):
        lines = out.split("\n")
        stripped_lines = [line.rstrip(" \t") for line in lines]
        replaced = "\n".join(stripped_lines)
        flags["trailing_line_spaces_removed"] = replaced != out
        out = replaced

    max_nl = int(cleaning_cfg.get("max_consecutive_newlines", 2))
    if max_nl >= 1:
        pattern = r"\n{" + str(max_nl + 1) + r",}"
        replaced = re.sub(pattern, "\n" * max_nl, out)
        flags["excess_newlines_collapsed"] = replaced != out
        out = replaced

    if cleaning_cfg.get("strip_outer_whitespace", True):
        replaced = out.strip()
        flags["outer_whitespace_stripped"] = replaced != out
        out = replaced

    return out, flags


def iter_raw_jsonl(path: Path) -> Iterator[tuple[int, Any, bool]]:
    """Yield (zero-based line index, parsed object or None, is_valid_json)."""
    with path.open("r", encoding="utf-8-sig") as f:
        for idx, line in enumerate(f):
            try:
                yield idx, json.loads(line), True
            except json.JSONDecodeError:
                yield idx, None, False


def dedup_key(record: dict[str, str]) -> str:
    """Normalized (instruction, context, response) key used ONLY for duplicate detection."""
    return (
        normalize_text(record["instruction"])
        + "\x00"
        + normalize_text(record["context"])
        + "\x00"
        + normalize_text(record["response"])
    )


def rule_definitions(cleaning_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Human- and machine-readable definitions of every cleaning rule in execution order."""
    min_inst = int(cleaning_cfg.get("min_instruction_chars", 3))
    min_resp = int(cleaning_cfg.get("min_response_chars", 1))
    drop_empty_inst = bool(cleaning_cfg.get("drop_empty_instruction", True))
    drop_empty_resp = bool(cleaning_cfg.get("drop_empty_response", True))
    drop_empty_cat = bool(cleaning_cfg.get("drop_empty_category", False))
    remove_dups = bool(cleaning_cfg.get("remove_exact_duplicates", True))
    return [
        {
            "rule_id": "R01_invalid_json_or_non_object",
            "stage": "row_validation",
            "enabled": True,
            "description": "Remove lines that are not valid JSON objects (dicts), including malformed JSON lines and non-object JSON values.",
            "parameters": {},
        },
        {
            "rule_id": "R02_missing_or_non_string_field",
            "stage": "row_validation",
            "enabled": True,
            "description": "Remove rows missing string `instruction` or `response`, or with non-string non-null `context`/`category`. Null/missing `context` is allowed and treated as absent.",
            "parameters": {"required_string_fields": ["instruction", "response"]},
        },
        {
            "rule_id": "R03_empty_instruction",
            "stage": "post_normalization_filter",
            "enabled": drop_empty_inst,
            "description": "Remove rows whose instruction is empty or whitespace-only after whitespace normalization.",
            "parameters": {"drop_empty_instruction": drop_empty_inst},
        },
        {
            "rule_id": "R04_empty_response",
            "stage": "post_normalization_filter",
            "enabled": drop_empty_resp,
            "description": "Remove rows whose response is empty or whitespace-only after whitespace normalization.",
            "parameters": {"drop_empty_response": drop_empty_resp},
        },
        {
            "rule_id": "R05_instruction_below_min_chars",
            "stage": "post_normalization_filter",
            "enabled": min_inst > 0,
            "description": f"Remove rows with normalized instruction length < {min_inst} characters.",
            "parameters": {"min_instruction_chars": min_inst},
        },
        {
            "rule_id": "R06_response_below_min_chars",
            "stage": "post_normalization_filter",
            "enabled": min_resp > 0,
            "description": f"Remove rows with normalized response length < {min_resp} characters (short valid answers like '5' or 'No' are kept when >= {min_resp}).",
            "parameters": {"min_response_chars": min_resp},
        },
        {
            "rule_id": "R07_empty_category",
            "stage": "category_policy",
            "enabled": drop_empty_cat,
            "description": (
                "Drop rows with empty category."
                if drop_empty_cat
                else "Relabel blank category to 'unknown' (drop_empty_category=false, so no rows are dropped for this rule)."
            ),
            "parameters": {
                "drop_empty_category": drop_empty_cat,
                "empty_category_label_when_kept": "unknown",
            },
        },
        {
            "rule_id": "R08_exact_normalized_duplicate",
            "stage": "exact_deduplication",
            "enabled": remove_dups,
            "description": "Remove duplicate rows sharing the same normalized (instruction, context, response) key, keeping the first row in original file order. Key normalization never alters stored text.",
            "parameters": {
                "remove_exact_duplicates": remove_dups,
                "key": "normalize_text(instruction) + NUL + normalize_text(context) + NUL + normalize_text(response)",
                "normalization_for_key_only": "lowercase, non-alphanumeric -> space, collapse whitespace",
            },
        },
    ]


def _apply_sequential_filter(items: list[Any], rule_stat: dict[str, Any], should_drop) -> list[Any]:
    rule_stat["input_rows"] = len(items)
    if not rule_stat["enabled"]:
        rule_stat["dropped"] = 0
        rule_stat["remaining_rows"] = len(items)
        return items
    kept = [item for item in items if not should_drop(item)]
    rule_stat["dropped"] = len(items) - len(kept)
    rule_stat["remaining_rows"] = len(kept)
    return kept


def clean_records(
    raw_items: list[tuple[int, Any, bool]], cleaning_cfg: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply sequential cleaning rules and return cleaned records plus a detailed report."""
    rule_defs = rule_definitions(cleaning_cfg)
    rule_stats = {d["rule_id"]: dict(d) for d in rule_defs}
    for stat in rule_stats.values():
        stat.update({"input_rows": 0, "dropped": 0, "remaining_rows": 0})

    remaining_raw = _apply_sequential_filter(
        raw_items,
        rule_stats["R01_invalid_json_or_non_object"],
        lambda item: (not item[2]) or (not isinstance(item[1], dict)),
    )

    def invalid_fields(item: tuple[int, Any, bool]) -> bool:
        parsed = item[1]
        inst, resp = parsed.get("instruction"), parsed.get("response")
        ctx, cat = parsed.get("context"), parsed.get("category")
        return (
            not isinstance(inst, str)
            or not isinstance(resp, str)
            or (ctx is not None and not isinstance(ctx, str))
            or (cat is not None and not isinstance(cat, str))
        )

    remaining_raw = _apply_sequential_filter(
        remaining_raw, rule_stats["R02_missing_or_non_string_field"], invalid_fields
    )

    norm_counters = {key: 0 for key in [
        "line_endings_normalized",
        "nbsp_normalized",
        "trailing_line_spaces_removed",
        "excess_newlines_collapsed",
        "outer_whitespace_stripped",
        "inner_whitespace_collapsed",
    ]}
    rows_modified_by_normalization = 0
    normalized_items: list[tuple[int, dict[str, str]]] = []
    for idx, parsed, _ in remaining_raw:
        inst, f_i = normalize_whitespace(parsed["instruction"], cleaning_cfg)
        ctx, f_c = normalize_whitespace(parsed.get("context") or "", cleaning_cfg)
        resp, f_r = normalize_whitespace(parsed["response"], cleaning_cfg)
        cat, f_cat = normalize_whitespace(parsed.get("category") or "", cleaning_cfg)

        row_modified = False
        for flags in (f_i, f_c, f_r, f_cat):
            for key, changed in flags.items():
                if changed:
                    norm_counters[key] += 1
                    row_modified = True
        if row_modified:
            rows_modified_by_normalization += 1

        normalized_items.append((idx, {
            "id": f"dolly-{idx:05d}",
            "instruction": inst,
            "context": ctx,
            "response": resp,
            "category": cat,
        }))

    min_inst = int(cleaning_cfg.get("min_instruction_chars", 3))
    min_resp = int(cleaning_cfg.get("min_response_chars", 1))
    post_filters = [
        ("R03_empty_instruction", lambda rec: not rec["instruction"]),
        ("R04_empty_response", lambda rec: not rec["response"]),
        ("R05_instruction_below_min_chars", lambda rec: len(rec["instruction"]) < min_inst),
        ("R06_response_below_min_chars", lambda rec: len(rec["response"]) < min_resp),
        ("R07_empty_category", lambda rec: not rec["category"]),
    ]
    for rule_id, pred in post_filters:
        normalized_items = _apply_sequential_filter(
            normalized_items, rule_stats[rule_id], lambda item, p=pred: p(item[1])
        )

    for _, rec in normalized_items:
        if not rec["category"]:
            rec["category"] = "unknown"

    dedup_stat = rule_stats["R08_exact_normalized_duplicate"]
    exact_keys_before_dedup = [
        rec["instruction"] + "\x00" + rec["context"] + "\x00" + rec["response"]
        for _, rec in normalized_items
    ]
    exact_string_duplicate_extras = len(exact_keys_before_dedup) - len(set(exact_keys_before_dedup))

    remove_dups = bool(dedup_stat["enabled"])
    dedup_seen: set[str] = set()
    dedup_candidates: list[tuple[int, dict[str, str] | None]] = []
    for item in normalized_items:
        nkey = dedup_key(item[1])
        if remove_dups and nkey in dedup_seen:
            dedup_candidates.append((item[0], None))
            continue
        dedup_seen.add(nkey)
        dedup_candidates.append(item)

    final_items = _apply_sequential_filter(
        dedup_candidates, dedup_stat, lambda item: item[1] is None
    )
    final_records = [rec for _, rec in final_items]

    rules_list = [rule_stats[d["rule_id"]] for d in rule_defs]
    report = {
        "input_rows": len(raw_items),
        "output_rows": len(final_records),
        "total_rows_dropped": len(raw_items) - len(final_records),
        "sequential_rule_order_guarantee": "Each dropped row is counted once under the first rule it fails; sum(rule.dropped) == total_rows_dropped.",
        "rules": rules_list,
        "normalization": {
            "description": "Whitespace hygiene only (line endings, NBSP, trailing spaces on lines, excessive blank lines, outer strip). Inner code indentation, single line breaks, wording, casing and punctuation are preserved.",
            "collapse_inner_whitespace_enabled": bool(cleaning_cfg.get("collapse_inner_whitespace", False)),
            "rows_reaching_normalization": len(remaining_raw),
            "rows_modified_by_any_whitespace_rule": rows_modified_by_normalization,
            "non_exclusive_change_counts": norm_counters,
            "non_rewriting_guarantee": "No response or instruction is ever rewritten for grammar, style, factuality, casing or punctuation.",
        },
        "exact_string_duplicate_extras_before_dedup": exact_string_duplicate_extras,
    }
    return final_records, report


def clean_dataset(cfg: dict[str, Any] | None = None) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load the verified raw snapshot, clean it and write interim JSONL + cleaning report."""
    if cfg is None:
        cfg = load_yaml_config("configs/data.yaml")

    paths = cfg["paths"]
    manifest_path = resolve_project_path(paths["manifest_path"])
    raw_file_rel: str | None = None
    raw_sha_expected: str | None = None
    if manifest_path.is_file():
        prior_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        raw_file_rel = prior_manifest.get("raw_file")
        raw_sha_expected = prior_manifest.get("raw_sha256")

    raw_path = resolve_project_path(raw_file_rel) if raw_file_rel else resolve_project_path(paths["raw_dir"]) / RAW_FILENAME
    if not raw_path.is_file():
        raise FileNotFoundError(f"Raw dataset snapshot not found: {raw_path}. Run src.data.download_dataset first.")

    raw_sha_actual = sha256_file(raw_path)
    if raw_sha_expected and raw_sha_actual != raw_sha_expected:
        raise ValueError(f"Raw file SHA-256 mismatch: expected {raw_sha_expected}, got {raw_sha_actual}")

    raw_items = list(iter_raw_jsonl(raw_path))
    cleaned, report = clean_records(raw_items, cfg["cleaning"])
    report["raw_file"] = raw_path.relative_to(_ROOT).as_posix()
    report["raw_sha256"] = raw_sha_actual
    report["raw_sha256_verified"] = True

    cleaned_path = resolve_project_path(paths["cleaned_file"])
    cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    with cleaned_path.open("w", encoding="utf-8", newline="\n") as f:
        for record in cleaned:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    report["cleaned_file"] = cleaned_path.relative_to(_ROOT).as_posix()
    report["cleaned_sha256"] = sha256_file(cleaned_path)

    report_path = resolve_project_path(paths["cleaning_report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return cleaned, report


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cleaned, report = clean_dataset()
    print("=== Step 4.1: Clean dataset ===")
    print(f"Input rows : {report['input_rows']:,}")
    for rule in report["rules"]:
        print(f"  {rule['rule_id']:34s} dropped={rule['dropped']:5d}  remaining={rule['remaining_rows']:,}")
    norm = report["normalization"]
    print(
        f"Whitespace normalization modified {norm['rows_modified_by_any_whitespace_rule']:,} "
        f"of {norm['rows_reaching_normalization']:,} validated rows (content never rewritten)."
    )
    print(f"Total dropped: {report['total_rows_dropped']:,}; cleaned rows: {len(cleaned):,}")
    print(f"Cleaned dataset: {report['cleaned_file']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
