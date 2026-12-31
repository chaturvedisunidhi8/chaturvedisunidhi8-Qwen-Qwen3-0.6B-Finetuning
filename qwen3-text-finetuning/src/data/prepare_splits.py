"""Steps 4.4 (pipeline length handling), 4.6, 4.7 and 4.8 — leakage-safe splits and manifest.

Pipeline order (all randomness seeded with cfg["seed"], default 42):
1. Load interim cleaned dataset produced by `qwen3-text-finetuning/src/data/clean_dataset.py` (Step 4.1).
   Exact normalized (instruction, context, response) duplicates were already removed there.
2. Near-duplicate removal BEFORE splitting (Phase 2 rule 4 / Step 4.7):
   - Connected components (union-find) over pairs of rows whose normalized
     `instruction + " " + response` word-4-gram shingle Jaccard >= 0.8
     (same method as `qwen3-text-finetuning/src/data/analyze_dataset.py`), unioned with rows sharing the
     exact normalized `(instruction, response)` pair.
   - Keep ONE representative per component (earliest original row). Never deduplicate on
     `instruction` alone, so distinct answers to the same question are preserved.
3. Over-length filtering at max_seq_length (1024):
   - Encode each full conversation with the official `tokenizer.apply_chat_template`.
   - Drop conversations whose full token sequence exceeds `max_seq_length` BEFORE subset
     sampling and splitting so assistant responses are NEVER truncated mid-answer in training.
4. Stratified curated subset selection (`max_curated_examples`, default 5,000):
   - Stratify by `category` across all 8 categories with proportional largest-remainder
     quotas summing to exactly min(max_curated_examples, pool size).
   - Seeded shuffle inside each category; selected rows restored to original order.
5. Group-aware 90/5/5 split (train / validation / test) with fixed seed:
   - Build split groups over connected components of:
     (a) identical normalized instruction strings,
     (b) instruction-only near-duplicate pairs with word-4-gram Jaccard >= 0.8.
   - Groups are NEVER split across train/validation/test. Integer targets (4,500 / 250 / 250
     for 5,000) are matched exactly by deterministic greedy group allocation.
   - Row order inside each split file is shuffled with the seed.
6. Pre-save data leakage checks (Step 4.7) — all must pass BEFORE any split file is written:
   - No exact or normalized (instruction, response) duplicate pairs across any pair of splits.
   - No exact or normalized (instruction, context, response) duplicates across splits.
   - No shared exact or normalized instruction strings across splits.
   - No cross-split near-duplicate `(instruction, response)` or instruction-only pairs at
     the configured Jaccard thresholds.
   - Test split separate and locked (`test_split_locked: true`); training and validation
     file paths in `configs/training.yaml` point to train/validation files, never test.
7. Save `train.jsonl`, `validation.jsonl`, `test.jsonl` and update `data/processed/data_manifest.json`
   (preserving Phase 2 download keys such as `num_examples=15011`, `raw_file`, `resolved_revision`).

Each processed JSONL row contains original cleaned fields, `user_message`, `messages`, and
verified `input_ids`, `attention_mask`, `labels` (+ token counts), ready for Trainer + SFTDataCollator.

Usage (from repository root):
    .venv\\Scripts\\python.exe -m src.data.prepare_splits
    .venv\\Scripts\\python.exe src\\data\\prepare_splits.py
"""

from __future__ import annotations

import hashlib
import json
import math
import platform
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import datasets as datasets_pkg
import numpy as np
import tokenizers as tokenizers_pkg
import transformers
from transformers import AutoTokenizer

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config_utils import load_yaml_config, resolve_project_path
from src.data.analyze_dataset import normalize_text
from src.data.clean_dataset import clean_dataset, dedup_key
from src.data.download_dataset import sha256_file
from src.data.formatting import (
    LABEL_IGNORE_INDEX,
    build_messages,
    build_user_message,
    encode_chat,
    encode_sft_example,
    resolve_tokenizer_revision,
)

SPLIT_NAMES = ("train", "validation", "test")


class UnionFind:
    """Disjoint-set data structure with deterministic smaller-root attachment."""

    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def _shingles(text: str, n: int) -> set[str]:
    words = text.split()
    if not words:
        return set()
    if len(words) < n:
        return {" ".join(words)}
    return {" ".join(words[i : i + n]) for i in range(len(words) - n + 1)}


def find_near_duplicate_pairs(
    texts: list[str],
    threshold: float = 0.8,
    shingle_size: int = 4,
    max_shingle_df: int = 100,
    min_shingle_overlap: int = 2,
) -> list[tuple[int, int]]:
    """Return index pairs with word-shingle Jaccard >= threshold (inverted-index method)."""
    shingle_sets = [_shingles(normalize_text(t), shingle_size) for t in texts]
    inverted: dict[str, list[int]] = defaultdict(list)
    for idx, shingles in enumerate(shingle_sets):
        for shingle in shingles:
            inverted[shingle].append(idx)

    overlap_counts: dict[int, Counter] = defaultdict(Counter)
    for ids in inverted.values():
        if len(ids) > max_shingle_df:
            continue
        for a in range(len(ids)):
            for b in range(a + 1, len(ids)):
                overlap_counts[ids[a]][ids[b]] += 1
                overlap_counts[ids[b]][ids[a]] += 1

    pairs: set[tuple[int, int]] = set()
    for i, candidates in overlap_counts.items():
        for j, overlap in candidates.items():
            if i >= j or overlap < min_shingle_overlap:
                continue
            union = len(shingle_sets[i] | shingle_sets[j])
            if union and (overlap / union) >= threshold:
                pairs.add((i, j))
    return sorted(pairs)


def instruction_group_key(text: str) -> str:
    """Normalized instruction key with fallback for punctuation-only strings."""
    norm = normalize_text(text)
    return norm if norm else text.strip().lower()


def normalized_pair_key(rec: dict[str, Any]) -> str:
    return normalize_text(rec["instruction"]) + "\x00" + normalize_text(rec["response"])


def load_cleaned_records(cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Load interim cleaned dataset, running Step 4.1 automatically if missing."""
    cleaned_path = resolve_project_path(cfg["paths"]["cleaned_file"])
    report_path = resolve_project_path(cfg["paths"]["cleaning_report_path"])
    if not cleaned_path.is_file() or not report_path.is_file():
        return clean_dataset(cfg)

    report = json.loads(report_path.read_text(encoding="utf-8"))
    with cleaned_path.open("r", encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if len(records) != report["output_rows"]:
        raise ValueError("Interim cleaned dataset row count does not match cleaning report.")
    if sha256_file(cleaned_path) != report["cleaned_sha256"]:
        raise ValueError("Interim cleaned dataset SHA-256 mismatch; re-run src.data.clean_dataset.")
    return records, report


def deduplicate_near_duplicates(
    records: list[dict[str, Any]], nd_cfg: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Keep one representative per near-duplicate / normalized-pair connected component."""
    threshold = float(nd_cfg.get("jaccard_threshold", 0.8))
    shingle_size = int(nd_cfg.get("shingle_size", 4))
    max_df = int(nd_cfg.get("max_shingle_df", 100))
    min_overlap = int(nd_cfg.get("min_shingle_overlap", 2))
    enabled = bool(nd_cfg.get("enabled", True))

    stats: dict[str, Any] = {
        "rule_id": "S01_near_duplicate_dedup",
        "stage": "pre_split_deduplication",
        "enabled": enabled,
        "description": (
            "Remove near-duplicate rows before splitting by keeping one representative per connected component "
            "of (a) word-4-gram shingle Jaccard >= threshold on normalized (instruction + response) and "
            "(b) identical normalized (instruction, response) pairs. Never deduplicates on instruction alone."
        ),
        "parameters": {
            "jaccard_threshold": threshold,
            "shingle_size": shingle_size,
            "max_shingle_df": max_df,
            "min_shingle_overlap": min_overlap,
            "dedup_normalized_instruction_response_pairs": bool(
                nd_cfg.get("dedup_normalized_instruction_response_pairs", True)
            ),
        },
        "input_rows": len(records),
    }
    if not enabled or len(records) < 2:
        stats.update({"dropped": 0, "remaining_rows": len(records), "near_duplicate_pairs_found": 0, "clusters_removed": 0})
        return list(records), stats

    ir_texts = [r["instruction"] + " " + r["response"] for r in records]
    near_pairs = find_near_duplicate_pairs(ir_texts, threshold, shingle_size, max_df, min_overlap)

    uf = UnionFind(len(records))
    for a, b in near_pairs:
        uf.union(a, b)

    pair_edges = 0
    if nd_cfg.get("dedup_normalized_instruction_response_pairs", True):
        by_pair: dict[str, list[int]] = defaultdict(list)
        for i, rec in enumerate(records):
            by_pair[normalized_pair_key(rec)].append(i)
        for members in by_pair.values():
            for other in members[1:]:
                uf.union(members[0], other)
                pair_edges += 1

    components: dict[int, list[int]] = defaultdict(list)
    for i in range(len(records)):
        components[uf.find(i)].append(i)

    keep_indices: set[int] = set()
    removed_components = 0
    for members in components.values():
        ordered = sorted(members)
        keep_indices.add(ordered[0])
        if len(ordered) > 1:
            removed_components += 1

    kept = [rec for i, rec in enumerate(records) if i in keep_indices]
    stats.update({
        "dropped": len(records) - len(kept),
        "remaining_rows": len(kept),
        "near_duplicate_pairs_found": len(near_pairs),
        "identical_normalized_pair_links": pair_edges,
        "clusters_reduced_to_single_representative": removed_components,
    })
    return kept, stats


def filter_overlength_records(
    records: list[dict[str, Any]],
    tokenizer: Any,
    max_seq_length: int,
    enable_thinking: bool,
    context_label: str,
    context_separator: str,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Drop conversations whose full chat-templated token length exceeds max_seq_length."""
    kept: list[dict[str, Any]] = []
    kept_lengths: list[int] = []
    dropped_lengths: list[int] = []

    for rec in records:
        user_message = build_user_message(rec["instruction"], rec["context"], context_label, context_separator)
        full_enc = encode_chat(tokenizer, user_message, rec["response"], enable_thinking)
        full_len = len(full_enc["input_ids"])
        if full_len <= max_seq_length:
            kept.append(rec)
            kept_lengths.append(full_len)
        else:
            dropped_lengths.append(full_len)

    arr = np.asarray(kept_lengths, dtype=np.int64) if kept_lengths else np.asarray([0], dtype=np.int64)
    stats = {
        "rule_id": "S02_overlength_conversation_filter",
        "stage": "pre_split_length_filter",
        "enabled": True,
        "policy": "drop_overlength_before_split",
        "description": (
            "Drop full conversations (prompt + assistant response + template boundary tokens) whose token length "
            "exceeds max_seq_length BEFORE subset sampling and splitting. This guarantees assistant responses are "
            "never truncated mid-answer in the saved training data."
        ),
        "parameters": {
            "max_seq_length": max_seq_length,
            "tokenizer_name": getattr(tokenizer, "name_or_path", None),
            "enable_thinking": enable_thinking,
        },
        "input_rows": len(records),
        "dropped": len(records) - len(kept),
        "remaining_rows": len(kept),
        "kept_sequence_tokens": {
            "min": int(arr.min()),
            "mean": round(float(arr.mean()), 2),
            "median": round(float(np.median(arr)), 2),
            "p95": round(float(np.percentile(arr, 95)), 2),
            "max": int(arr.max()),
        },
        "dropped_sequence_tokens": {
            "min": int(min(dropped_lengths)) if dropped_lengths else None,
            "max": int(max(dropped_lengths)) if dropped_lengths else None,
        },
    }
    return kept, stats


def stratified_subset(
    records: list[dict[str, Any]], max_examples: int, seed: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Select up to max_examples stratified proportionally by category with seeded RNG."""
    n_total = len(records)
    target = min(max_examples, n_total)
    by_cat: dict[str, list[int]] = defaultdict(list)
    for i, rec in enumerate(records):
        by_cat[str(rec["category"])].append(i)
    cats = sorted(by_cat)

    quotas: dict[str, int] = {}
    if target < n_total and n_total > 0:
        exact = {c: target * len(by_cat[c]) / n_total for c in cats}
        quotas = {c: int(math.floor(exact[c])) for c in cats}
        remainder = target - sum(quotas.values())
        ordered_rem = sorted(cats, key=lambda c: (-(exact[c] - quotas[c]), c))
        for c in ordered_rem[:remainder]:
            quotas[c] += 1
    else:
        quotas = {c: len(by_cat[c]) for c in cats}

    rng = random.Random(seed)
    selected_indices: list[int] = []
    for c in cats:
        idxs = list(by_cat[c])
        rng.shuffle(idxs)
        selected_indices.extend(idxs[: quotas[c]])
    selected_indices.sort()
    selected = [records[i] for i in selected_indices]

    info = {
        "method": "stratified by category (proportional largest-remainder quotas, seeded shuffle within each category)",
        "seed": seed,
        "target_examples": max_examples,
        "requested_target_capped_to_pool": target,
        "actual_examples": len(selected),
        "pool_before_sampling": n_total,
        "per_category": {
            c: {
                "pool_examples": len(by_cat[c]),
                "quota": quotas[c],
                "selected_examples": quotas[c],
                "pool_share": round(len(by_cat[c]) / n_total, 6) if n_total else 0.0,
                "subset_share": round(quotas[c] / target, 6) if target else 0.0,
            }
            for c in cats
        },
    }
    return selected, info


def build_split_groups(
    records: list[dict[str, Any]], grouping_cfg: dict[str, Any], nd_cfg: dict[str, Any]
) -> tuple[list[list[int]], dict[str, Any]]:
    """Union related records into leakage groups that must stay in the same split."""
    n = len(records)
    uf = UnionFind(n)
    edges_norm_inst = 0

    if grouping_cfg.get("by_normalized_instruction", True):
        by_norm: dict[str, list[int]] = defaultdict(list)
        for i, rec in enumerate(records):
            by_norm[instruction_group_key(rec["instruction"])].append(i)
        for members in by_norm.values():
            for other in members[1:]:
                uf.union(members[0], other)
                edges_norm_inst += 1

    inst_near_pairs: list[tuple[int, int]] = []
    if grouping_cfg.get("by_near_duplicate_instruction", True):
        threshold = float(grouping_cfg.get("near_duplicate_instruction_jaccard", 0.8))
        inst_near_pairs = find_near_duplicate_pairs(
            [r["instruction"] for r in records],
            threshold=threshold,
            shingle_size=int(nd_cfg.get("shingle_size", 4)),
            max_shingle_df=int(nd_cfg.get("max_shingle_df", 100)),
            min_shingle_overlap=int(nd_cfg.get("min_shingle_overlap", 2)),
        )
        for a, b in inst_near_pairs:
            uf.union(a, b)

    components: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        components[uf.find(i)].append(i)
    groups = [sorted(members) for members in components.values()]
    groups.sort(key=lambda g: g[0])
    sizes = Counter(len(g) for g in groups)

    stats = {
        "method": "union-find groups so related prompts never cross train/validation/test boundaries",
        "by_normalized_instruction": bool(grouping_cfg.get("by_normalized_instruction", True)),
        "by_near_duplicate_instruction": bool(grouping_cfg.get("by_near_duplicate_instruction", True)),
        "near_duplicate_instruction_jaccard": float(grouping_cfg.get("near_duplicate_instruction_jaccard", 0.8)),
        "identical_normalized_instruction_edges": edges_norm_inst,
        "instruction_near_duplicate_edges": len(inst_near_pairs),
        "num_groups": len(groups),
        "multi_member_groups": sum(1 for g in groups if len(g) > 1),
        "max_group_size": max((len(g) for g in groups), default=0),
        "group_size_distribution": {str(k): v for k, v in sorted(sizes.items())},
    }
    return groups, stats


def compute_target_counts(n_total: int, ratios: dict[str, float]) -> dict[str, int]:
    """Largest-remainder integer split targets summing to n_total."""
    raw = {name: n_total * float(ratios[name]) for name in SPLIT_NAMES}
    targets = {name: int(math.floor(raw[name])) for name in SPLIT_NAMES}
    remainder = n_total - sum(targets.values())
    order = sorted(SPLIT_NAMES, key=lambda name: (-(raw[name] - targets[name]), SPLIT_NAMES.index(name)))
    for name in order[:remainder]:
        targets[name] += 1
    return targets


def allocate_groups_to_splits(
    groups: list[list[int]], ratios: dict[str, float], seed: int, n_total: int
) -> tuple[dict[str, list[int]], dict[str, int]]:
    """Deterministically assign whole groups to exact target counts, then shuffle row order."""
    targets = compute_target_counts(n_total, ratios)
    rng = random.Random(seed)
    group_order = list(range(len(groups)))
    rng.shuffle(group_order)
    group_order.sort(key=lambda gi: -len(groups[gi]))

    groups_by_split: dict[str, list[int]] = {name: [] for name in SPLIT_NAMES}
    sizes_by_split = {name: 0 for name in SPLIT_NAMES}
    priority = ("test", "validation", "train")
    for gi in group_order:
        size = len(groups[gi])
        fits = [name for name in priority if sizes_by_split[name] + size <= targets[name]]
        candidates = fits if fits else list(priority)
        chosen = max(
            candidates,
            key=lambda name: (targets[name] - sizes_by_split[name]) / max(1, targets[name]),
        )
        groups_by_split[chosen].append(gi)
        sizes_by_split[chosen] += size

    for _ in range(len(groups) + 1):
        deficits = {name: targets[name] - sizes_by_split[name] for name in SPLIT_NAMES}
        if all(v == 0 for v in deficits.values()):
            break
        moved = False
        for dst in sorted(SPLIT_NAMES, key=lambda name: -deficits[name]):
            if deficits[dst] <= 0:
                continue
            for src in sorted(SPLIT_NAMES, key=lambda name: deficits[name]):
                if deficits[src] >= 0:
                    continue
                fitting = [
                    gi for gi in groups_by_split[src]
                    if len(groups[gi]) <= deficits[dst] and len(groups[gi]) <= -deficits[src]
                ]
                if fitting:
                    gi = min(fitting, key=lambda idx: (len(groups[idx]), idx))
                    groups_by_split[src].remove(gi)
                    groups_by_split[dst].append(gi)
                    sizes_by_split[src] -= len(groups[gi])
                    sizes_by_split[dst] += len(groups[gi])
                    moved = True
                    break
            if moved:
                break
        if not moved:
            break

    final_counts = {name: sizes_by_split[name] for name in SPLIT_NAMES}
    if final_counts != targets:
        raise RuntimeError(f"Group split could not meet exact target counts: {final_counts} != {targets}")

    assignment: dict[str, list[int]] = {}
    for name in SPLIT_NAMES:
        rows = [row_idx for gi in groups_by_split[name] for row_idx in groups[gi]]
        rng.shuffle(rows)
        assignment[name] = rows
    return assignment, targets


def check_data_leakage(
    splits_records: dict[str, list[dict[str, Any]]],
    cfg: dict[str, Any],
    train_cfg: dict[str, Any],
) -> dict[str, Any]:
    """Run all Step 4.7 leakage and test-separation checks; returns structured report."""
    nd_cfg = cfg.get("near_duplicate_dedup", {})
    nd_threshold = float(nd_cfg.get("jaccard_threshold", 0.8))
    grouping_cfg = cfg.get("split_grouping", {})
    inst_threshold = float(grouping_cfg.get("near_duplicate_instruction_jaccard", 0.8))

    def key_set(records: list[dict[str, Any]], kind: str) -> set[str]:
        out = set()
        for r in records:
            if kind == "id":
                out.add(r["id"])
            elif kind == "exact_pair":
                out.add(r["instruction"] + "\x00" + r["response"])
            elif kind == "normalized_pair":
                out.add(normalized_pair_key(r))
            elif kind == "exact_triple":
                out.add(r["instruction"] + "\x00" + r["context"] + "\x00" + r["response"])
            elif kind == "normalized_triple":
                out.add(dedup_key(r))
            elif kind == "exact_instruction":
                out.add(r["instruction"])
            elif kind == "normalized_instruction":
                out.add(instruction_group_key(r["instruction"]))
            else:
                raise ValueError(kind)
        return out

    kinds = (
        "id",
        "exact_pair",
        "normalized_pair",
        "exact_triple",
        "normalized_triple",
        "exact_instruction",
        "normalized_instruction",
    )
    sets = {split: {kind: key_set(recs, kind) for kind in kinds} for split, recs in splits_records.items()}

    within_split_dup_counts: dict[str, dict[str, int]] = {}
    for split, recs in splits_records.items():
        within_split_dup_counts[split] = {
            kind: len(recs) - len(sets[split][kind]) for kind in kinds
        }

    cross_split_overlaps: dict[str, dict[str, int]] = {}
    split_pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    for a, b in split_pairs:
        pair_label = f"{a}__vs__{b}"
        cross_split_overlaps[pair_label] = {
            kind: len(sets[a][kind] & sets[b][kind]) for kind in kinds
        }

    combined: list[dict[str, Any]] = []
    for split in SPLIT_NAMES:
        combined.extend(splits_records[split])

    ir_texts = [r["instruction"] + " " + r["response"] for r in combined]
    ir_near_pairs = find_near_duplicate_pairs(
        ir_texts,
        threshold=nd_threshold,
        shingle_size=int(nd_cfg.get("shingle_size", 4)),
        max_shingle_df=int(nd_cfg.get("max_shingle_df", 100)),
        min_shingle_overlap=int(nd_cfg.get("min_shingle_overlap", 2)),
    )
    cross_split_ir_near = sum(
        1 for i, j in ir_near_pairs if combined[i]["split"] != combined[j]["split"]
    )

    inst_texts = [r["instruction"] for r in combined]
    inst_near_pairs = find_near_duplicate_pairs(
        inst_texts,
        threshold=inst_threshold,
        shingle_size=int(nd_cfg.get("shingle_size", 4)),
        max_shingle_df=int(nd_cfg.get("max_shingle_df", 100)),
        min_shingle_overlap=int(nd_cfg.get("min_shingle_overlap", 2)),
    )
    cross_split_inst_near = sum(
        1 for i, j in inst_near_pairs if combined[i]["split"] != combined[j]["split"]
    )

    t_paths = train_cfg["paths"]
    split_field_consistent = all(
        all(r["split"] == split for r in recs) for split, recs in splits_records.items()
    )
    test_locked_flag = bool(cfg.get("test_split_locked", False))
    train_path_ne_test = resolve_project_path(t_paths["train_file"]) != resolve_project_path(t_paths["test_file"])
    val_path_ne_test = resolve_project_path(t_paths["validation_file"]) != resolve_project_path(t_paths["test_file"])
    cfg_train_matches_data_cfg = resolve_project_path(t_paths["train_file"]) == resolve_project_path(cfg["paths"]["train_file"])
    cfg_val_matches_data_cfg = resolve_project_path(t_paths["validation_file"]) == resolve_project_path(cfg["paths"]["validation_file"])

    checks = {
        "split_field_matches_container": split_field_consistent,
        "no_within_split_duplicate_ids": all(within_split_dup_counts[s]["id"] == 0 for s in SPLIT_NAMES),
        "no_within_split_exact_pair_duplicates": all(within_split_dup_counts[s]["exact_pair"] == 0 for s in SPLIT_NAMES),
        "no_within_split_normalized_pair_duplicates": all(within_split_dup_counts[s]["normalized_pair"] == 0 for s in SPLIT_NAMES),
        "no_cross_split_duplicate_ids": all(v["id"] == 0 for v in cross_split_overlaps.values()),
        "no_cross_split_exact_duplicate_pairs": all(v["exact_pair"] == 0 for v in cross_split_overlaps.values()),
        "no_cross_split_normalized_duplicate_pairs": all(v["normalized_pair"] == 0 for v in cross_split_overlaps.values()),
        "no_cross_split_exact_triple_duplicates": all(v["exact_triple"] == 0 for v in cross_split_overlaps.values()),
        "no_cross_split_normalized_triple_duplicates": all(v["normalized_triple"] == 0 for v in cross_split_overlaps.values()),
        "no_cross_split_exact_instructions": all(v["exact_instruction"] == 0 for v in cross_split_overlaps.values()),
        "no_cross_split_normalized_instructions": all(v["normalized_instruction"] == 0 for v in cross_split_overlaps.values()),
        "no_cross_split_near_duplicate_instruction_response": cross_split_ir_near == 0,
        "no_cross_split_near_duplicate_instructions": cross_split_inst_near == 0,
        "test_split_locked_flag_true": test_locked_flag,
        "train_file_path_is_not_test_file_path": train_path_ne_test and cfg_train_matches_data_cfg,
        "validation_file_path_is_not_test_file_path": val_path_ne_test and cfg_val_matches_data_cfg,
        "model_selection_metric_is_validation_eval_loss": (
            train_cfg["training"].get("metric_for_best_model") == "eval_loss"
        ),
    }
    all_passed = all(checks.values())
    report = {
        "all_checks_passed": all_passed,
        "checked_before_saving_splits": True,
        "checks": checks,
        "within_split_duplicate_counts": within_split_dup_counts,
        "cross_split_overlaps": cross_split_overlaps,
        "cross_split_near_duplicate_instruction_response_pairs": cross_split_ir_near,
        "cross_split_near_duplicate_instruction_pairs": cross_split_inst_near,
        "near_duplicate_detection_method": (
            f"word-{int(nd_cfg.get('shingle_size', 4))}-gram shingle Jaccard >= {nd_threshold} on normalized "
            f"(instruction + response) and >= {inst_threshold} on instruction-only (same shingle method as Phase 2 audit)"
        ),
        "test_split_policy": {
            "locked": test_locked_flag,
            "train_usage": "LoRA supervised fine-tuning optimization (loss/backprop) ONLY.",
            "validation_usage": "Validation loss for checkpoint selection (load_best_model_at_end on eval_loss), hyperparameter tuning and prompt/length decisions.",
            "test_usage": "Final held-out evaluation ONLY (Phase 4 baseline comparison reference and Phase 7 one-time final comparison). Never used for training, gradient updates, model selection, prompt design, max_seq_length choice or hyperparameter tuning.",
            "enforcement_in_repo": "configs/training.yaml training.paths.train_file and validation_file point to train.jsonl and validation.jsonl; test.jsonl is consumed only by evaluation scripts via evaluation.max_test_examples.",
        },
    }
    return report


def build_processed_row(
    rec: dict[str, Any],
    split_name: str,
    encoded: dict[str, Any],
    context_label: str,
    context_separator: str,
) -> dict[str, Any]:
    """Assemble one JSONL-serializable processed training/evaluation record."""
    user_message = build_user_message(rec["instruction"], rec["context"], context_label, context_separator)
    return {
        "id": rec["id"],
        "split": split_name,
        "category": rec["category"],
        "instruction": rec["instruction"],
        "context": rec["context"],
        "response": rec["response"],
        "user_message": user_message,
        "messages": build_messages(user_message, rec["response"]),
        "input_ids": encoded["input_ids"],
        "attention_mask": encoded["attention_mask"],
        "labels": encoded["labels"],
        "prompt_token_count": encoded["prompt_token_count"],
        "supervised_token_count": encoded["supervised_token_count"],
        "sequence_token_count": encoded["sequence_token_count"],
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def prepare_splits(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    """Execute Steps 4.6-4.8 and return the updated data manifest."""
    if cfg is None:
        cfg = load_yaml_config("configs/data.yaml")
    train_cfg = load_yaml_config("configs/training.yaml")
    paths = cfg["paths"]
    seed = int(cfg["seed"])
    fmt_cfg = cfg["formatting"]
    enable_thinking = bool(fmt_cfg["enable_thinking"])
    context_label = str(fmt_cfg["context_label"])
    context_separator = str(fmt_cfg["context_separator"])
    max_seq_length = int(cfg["max_seq_length"])

    cleaned_records, cleaning_report = load_cleaned_records(cfg)
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer_name"])
    chat_template_str = tokenizer.chat_template or ""
    if not chat_template_str:
        raise RuntimeError(f"Tokenizer {cfg['tokenizer_name']} has no chat template.")

    # Step 4.7 pre-processing dedup before splitting (Phase 2 rule 4)
    dedup_records, near_dup_rule = deduplicate_near_duplicates(
        cleaned_records, cfg.get("near_duplicate_dedup", {})
    )

    # Over-length filter using official chat template (never truncate assistant answers)
    in_budget_records, length_rule = filter_overlength_records(
        dedup_records,
        tokenizer,
        max_seq_length,
        enable_thinking,
        context_label,
        context_separator,
    )

    # Curated stratified subset (target 5,000)
    selected_records, subset_info = stratified_subset(
        in_budget_records, int(cfg["max_curated_examples"]), seed
    )

    # Leakage-safe group split 90/5/5 with fixed seed
    groups, group_info = build_split_groups(
        selected_records, cfg.get("split_grouping", {}), cfg.get("near_duplicate_dedup", {})
    )
    ratios = {name: float(cfg["split_ratios"][name]) for name in SPLIT_NAMES}
    assignment, targets = allocate_groups_to_splits(groups, ratios, seed, len(selected_records))

    encoded_by_local_idx: dict[int, dict[str, Any]] = {}
    for idx, rec in enumerate(selected_records):
        user_message = build_user_message(rec["instruction"], rec["context"], context_label, context_separator)
        encoded = encode_sft_example(
            tokenizer,
            user_message,
            rec["response"],
            enable_thinking=enable_thinking,
            max_seq_length=max_seq_length,
            on_overlength="raise",
        )
        assert encoded is not None
        encoded_by_local_idx[idx] = encoded

    splits_rows: dict[str, list[dict[str, Any]]] = {name: [] for name in SPLIT_NAMES}
    for split_name in SPLIT_NAMES:
        for local_idx in assignment[split_name]:
            splits_rows[split_name].append(
                build_processed_row(
                    selected_records[local_idx],
                    split_name,
                    encoded_by_local_idx[local_idx],
                    context_label,
                    context_separator,
                )
            )

    # Step 4.7: run leakage checks BEFORE saving any split files
    leakage_report = check_data_leakage(splits_rows, cfg, train_cfg)
    if not leakage_report["all_checks_passed"]:
        failed = [k for k, v in leakage_report["checks"].items() if not v]
        raise RuntimeError(f"Data leakage checks FAILED before saving splits: {failed}")

    # Step 4.8: save processed splits
    split_files_info: dict[str, Any] = {}
    for split_name in SPLIT_NAMES:
        rel_path = str(paths[f"{split_name}_file"])
        abs_path = resolve_project_path(rel_path)
        write_jsonl(abs_path, splits_rows[split_name])
        split_files_info[split_name] = {
            "file": abs_path.relative_to(_ROOT).as_posix(),
            "num_examples": len(splits_rows[split_name]),
            "target_ratio": ratios[split_name],
            "actual_ratio": round(len(splits_rows[split_name]) / max(1, len(selected_records)), 6),
            "sha256": sha256_file(abs_path),
            "locked": bool(split_name == "test" and cfg.get("test_split_locked", False)),
        }

    now = datetime.now(timezone.utc)
    manifest_path = resolve_project_path(paths["manifest_path"])
    base_manifest: dict[str, Any] = {}
    if manifest_path.is_file():
        base_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if base_manifest.get("dataset_name") != cfg["dataset_name"]:
            raise ValueError("Existing manifest dataset_name does not match config; refusing to overwrite.")

    additional_rules = [
        near_dup_rule,
        length_rule,
        {
            "rule_id": "S03_stratified_curated_subset",
            "stage": "subset_selection",
            "enabled": True,
            "description": "Select up to max_curated_examples stratified by category (proportional largest-remainder quotas) using the fixed seed. This is subset selection, not a quality deletion.",
            "parameters": {
                "max_curated_examples": int(cfg["max_curated_examples"]),
                "seed": seed,
            },
            "input_rows": len(in_budget_records),
            "dropped": len(in_budget_records) - len(selected_records),
            "remaining_rows": len(selected_records),
        },
    ]
    all_filtering_rules = list(cleaning_report["rules"]) + additional_rules

    chat_template_decisions = {
        "template_source": "tokenizer.apply_chat_template from AutoTokenizer.from_pretrained('Qwen/Qwen3-0.6B') — official model chat template",
        "manual_special_token_construction": False,
        "tokenizer_name": cfg["tokenizer_name"],
        "enable_thinking": enable_thinking,
        "enable_thinking_rationale": "Matches training.yaml generation.enable_thinking=false and technical_decision.md; with enable_thinking=False the official template emits an empty <think>\\n\\n</think> block inside the generation prompt.",
        "chat_template_sha256": sha256_text(chat_template_str),
        "chat_template_contains_generation_tags": bool(
            re.search(r"\{%-?\s*generation", chat_template_str)
        ),
        "assistant_tokens_mask_supported_by_template": bool(
            re.search(r"\{%-?\s*generation", chat_template_str)
        ),
        "user_message_format": {
            "context_label": context_label,
            "context_separator": context_separator,
            "with_context_pattern": "{instruction}" + context_separator + context_label + "\\n{context}",
            "without_context_rule": "If context is empty or whitespace-only after cleaning, user message = instruction only.",
            "example_with_context": {
                "instruction": "Explain machine learning.",
                "context": "Explain it to a beginner.",
                "user_message": build_user_message(
                    "Explain machine learning.", "Explain it to a beginner.", context_label, context_separator
                ),
            },
        },
        "assistant_message_rule": "Assistant message content is the original response (only conservative whitespace hygiene from Step 4.1 applied; never rewritten or paraphrased).",
        "prompt_rendering_call": "tokenizer.apply_chat_template([user], tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True)",
        "full_rendering_call": "tokenizer.apply_chat_template([user, assistant], tokenize=True, add_generation_prompt=False, enable_thinking=False, return_dict=True)",
        "loss_masking": {
            "assistant_only_loss": bool(fmt_cfg["assistant_only_loss"]),
            "ignore_index": LABEL_IGNORE_INDEX,
            "method": "Verify prompt input_ids are an exact prefix of full input_ids, then labels[:prompt_len] = -100 and labels[prompt_len:] = input_ids[prompt_len:].",
            "supervised_tokens_description": "Assistant response tokens plus template closing tokens (eos_token '<|im_end|>' and the turn-ending newline); user prompt, user boundary tokens and empty think block are masked with -100.",
            "padding_label_value": LABEL_IGNORE_INDEX,
            "collator": "src.data.formatting.SFTDataCollator (subclass of DataCollatorForSeq2Seq selecting only input_ids, attention_mask, labels)",
            "trainer_remove_unused_columns_required": False,
            "trainer_processing_class_argument": "tokenizer (processing_class=tokenizer, not tokenizer=, for transformers 5.27.1)",
        },
    }

    tokenization_settings = {
        "tokenizer_name": cfg["tokenizer_name"],
        "tokenizer_class": type(tokenizer).__name__,
        "tokenizer_revision": resolve_tokenizer_revision(cfg["tokenizer_name"]),
        "vocab_size": tokenizer.vocab_size,
        "vocab_size_with_added_tokens": len(tokenizer),
        "model_max_length": getattr(tokenizer, "model_max_length", None),
        "bos_token": tokenizer.bos_token,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token": tokenizer.eos_token,
        "eos_token_id": tokenizer.eos_token_id,
        "pad_token": tokenizer.pad_token,
        "pad_token_id": tokenizer.pad_token_id,
        "special_tokens_are_distinct": tokenizer.eos_token_id != tokenizer.pad_token_id,
        "max_seq_length": max_seq_length,
        "overlength_policy_in_saved_splits": "drop_overlength_before_split (0 saved sequences exceed max_seq_length; 0 responses truncated)",
        "truncation_applied_to_saved_data": False,
        "padding_strategy": "dynamic per-batch padding via SFTDataCollator (DataCollatorForSeq2Seq, label_pad_token_id=-100)",
        "add_special_tokens_explicitly_added_manually": False,
        "sequence_length_stats_by_split": {},
    }
    for split_name in SPLIT_NAMES:
        lengths = [r["sequence_token_count"] for r in splits_rows[split_name]]
        prompt_lens = [r["prompt_token_count"] for r in splits_rows[split_name]]
        supervised_lens = [r["supervised_token_count"] for r in splits_rows[split_name]]
        tokenization_settings["sequence_length_stats_by_split"][split_name] = {
            "min": int(min(lengths)),
            "mean": round(float(np.mean(lengths)), 2),
            "median": round(float(np.median(lengths)), 2),
            "max": int(max(lengths)),
            "mean_prompt_tokens": round(float(np.mean(prompt_lens)), 2),
            "mean_supervised_tokens": round(float(np.mean(supervised_lens)), 2),
        }

    base_manifest.update({
        "manifest_schema_version": 2,
        "attribution": {
            "dataset_credit": "Databricks",
            "context_source_credit": "Wikipedia",
            "license": "CC BY-SA 3.0",
            "share_alike_notice": "Adapted subsets redistributed to others must carry CC BY-SA 3.0 obligations and credit Databricks and Wikipedia.",
        },
        "seed": seed,
        "random_seed": seed,
        "processed_at_utc": now.isoformat(),
        "processing_date": now.date().isoformat(),
        "processing_date_utc": now.isoformat(),
        "interim_cleaned_file": cleaning_report["cleaned_file"],
        "interim_cleaned_sha256": cleaning_report["cleaned_sha256"],
        "interim_cleaned_rows": cleaning_report["output_rows"],
        "filtering_rules": all_filtering_rules,
        "cleaning_rules_documentation": {
            "documentation_locations": [
                "qwen3-text-finetuning/src/data/clean_dataset.py module docstring and rule_definitions()",
                "configs/data.yaml cleaning section",
                "qwen3-text-finetuning/reports/data_preparation_report.md",
            ],
            "sequential_rule_order_guarantee": cleaning_report["sequential_rule_order_guarantee"],
            "normalization": cleaning_report["normalization"],
            "non_rewriting_guarantee": "Responses are never rewritten to look better; only documented whitespace normalization is applied.",
        },
        "pipeline_stage_counts": {
            "raw_input": cleaning_report["input_rows"],
            "after_step_4_1_cleaning": cleaning_report["output_rows"],
            "after_near_duplicate_dedup": near_dup_rule["remaining_rows"],
            "after_overlength_filter": length_rule["remaining_rows"],
            "curated_subset": len(selected_records),
            "train": len(splits_rows["train"]),
            "validation": len(splits_rows["validation"]),
            "test": len(splits_rows["test"]),
        },
        "subset_selection": subset_info,
        "split_ratios": ratios,
        "split_targets_exact": targets,
        "split_grouping": group_info,
        "split_counts": {name: len(splits_rows[name]) for name in SPLIT_NAMES},
        "splits": split_files_info,
        "split_counts_total": sum(len(v) for v in splits_rows.values()),
        "test_split_locked": bool(cfg["test_split_locked"]),
        "chat_template_decisions": chat_template_decisions,
        "tokenization_settings": tokenization_settings,
        "leakage_checks": leakage_report,
        "package_versions": {
            "python": platform.python_version(),
            "transformers": transformers.__version__,
            "tokenizers": tokenizers_pkg.__version__,
            "datasets": datasets_pkg.__version__,
        },
    })
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(base_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return base_manifest


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    manifest = prepare_splits()
    counts = manifest["pipeline_stage_counts"]
    print("=== Steps 4.6-4.8: Prepare splits, verify leakage, save processed data ===")
    print(f"Raw input                : {counts['raw_input']:,}")
    print(f"After Step 4.1 cleaning  : {counts['after_step_4_1_cleaning']:,}")
    print(f"After near-dup dedup     : {counts['after_near_duplicate_dedup']:,}")
    print(f"After >max_seq filter    : {counts['after_overlength_filter']:,} (max_seq_length={manifest['tokenization_settings']['max_seq_length']})")
    print(f"Curated subset           : {counts['curated_subset']:,} (seed={manifest['seed']})")
    print(f"Train / Val / Test       : {counts['train']:,} / {counts['validation']:,} / {counts['test']:,}")
    print(f"Leakage checks passed    : {manifest['leakage_checks']['all_checks_passed']} ({len(manifest['leakage_checks']['checks'])} checks)")
    print(f"Test split locked        : {manifest['test_split_locked']}")
    for split_name in SPLIT_NAMES:
        info = manifest["splits"][split_name]
        print(f"Saved {split_name:10s}: {info['num_examples']:5d} rows -> {info['file']}")
    print(f"Manifest: data/processed/data_manifest.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
