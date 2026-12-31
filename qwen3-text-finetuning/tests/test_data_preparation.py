"""Tests for data cleaning, chat formatting, masking, splits, leakage checks and saved artifacts."""

from __future__ import annotations

import copy
import inspect
import json
from pathlib import Path

import pytest
from transformers import AutoTokenizer

from src.config_utils import PROJECT_ROOT, load_yaml_config, resolve_project_path
from src.data.analyze_dataset import near_duplicate_pairs as reference_near_duplicate_pairs
from src.data.clean_dataset import (
    clean_records,
    iter_raw_jsonl,
    normalize_whitespace,
    rule_definitions,
)
from src.data.formatting import (
    LABEL_IGNORE_INDEX,
    build_messages,
    build_user_message,
    encode_chat,
    encode_sft_example,
    make_data_collator,
    render_chat_text,
)
from src.data.prepare_splits import (
    UnionFind,
    allocate_groups_to_splits,
    build_split_groups,
    check_data_leakage,
    compute_target_counts,
    deduplicate_near_duplicates,
    find_near_duplicate_pairs,
    stratified_subset,
)


@pytest.fixture(scope="module")
def data_cfg() -> dict:
    return load_yaml_config("configs/data.yaml")


@pytest.fixture(scope="module")
def train_cfg() -> dict:
    return load_yaml_config("configs/training.yaml")


@pytest.fixture(scope="module")
def tokenizer(data_cfg):
    return AutoTokenizer.from_pretrained(data_cfg["tokenizer_name"], local_files_only=True)


@pytest.fixture(scope="module")
def manifest(data_cfg) -> dict:
    path = resolve_project_path(data_cfg["paths"]["manifest_path"])
    return json.loads(path.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def saved_splits(data_cfg) -> dict[str, list[dict]]:
    splits = {}
    for name in ("train", "validation", "test"):
        path = resolve_project_path(data_cfg["paths"][f"{name}_file"])
        with path.open("r", encoding="utf-8") as f:
            splits[name] = [json.loads(line) for line in f if line.strip()]
    return splits


def _raw_rows(records: list) -> list[tuple[int, object, bool]]:
    return [(i, rec, True) for i, rec in enumerate(records)]


def _base_record(instruction: str = "Explain photosynthesis.", response: str = "It converts light into energy.") -> dict:
    return {
        "instruction": instruction,
        "context": "",
        "response": response,
        "category": "open_qa",
    }


# ---------------------------------------------------------------------------
# Step 4.1 — Cleaning rules
# ---------------------------------------------------------------------------


def test_rule_definitions_documented_and_ordered(data_cfg):
    rules = rule_definitions(data_cfg["cleaning"])
    assert [r["rule_id"].split("_")[0] for r in rules] == [f"R0{i}" for i in range(1, 9)]
    for rule in rules:
        assert rule["description"].strip()
        assert isinstance(rule["parameters"], dict)


def test_iter_raw_jsonl_and_r01_drop_malformed_and_non_dict(tmp_path, data_cfg):
    raw_path = tmp_path / "sample.jsonl"
    lines = [
        json.dumps(_base_record()),
        "{not valid json",
        "[1, 2, 3]",
        '"just a string"',
        "42",
        "",
        json.dumps(_base_record("What is 2+2?", "4")),
    ]
    raw_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    raw_items = list(iter_raw_jsonl(raw_path))

    assert raw_items[0][2] is True
    assert raw_items[1][2] is False

    cleaned, report = clean_records(raw_items, data_cfg["cleaning"])
    stats = {r["rule_id"]: r for r in report["rules"]}
    assert stats["R01_invalid_json_or_non_object"]["input_rows"] == 7
    assert stats["R01_invalid_json_or_non_object"]["dropped"] == 5
    assert len(cleaned) == 2
    assert report["total_rows_dropped"] == 5
    assert sum(r["dropped"] for r in report["rules"]) == report["total_rows_dropped"]


def test_r02_field_validation_allows_null_context_and_handles_unknown_category(data_cfg):
    valid_null_ctx = _base_record("Capital of France?", "Paris")
    valid_null_ctx["context"] = None
    valid_null_cat = _base_record("Capital of Japan?", "Tokyo")
    valid_null_cat["category"] = ""

    bad_records = [
        {"context": "ctx", "response": "resp"},
        {"instruction": None, "response": "resp"},
        {"instruction": 123, "response": "resp"},
        {"instruction": "What is gravity?", "response": None},
        {"instruction": "What is gravity?", "response": "force", "context": 999},
        {"instruction": "What is gravity?", "response": "force", "category": ["science"]},
    ]
    raw_items = _raw_rows(bad_records + [valid_null_ctx, valid_null_cat])

    cleaned, report = clean_records(raw_items, data_cfg["cleaning"])
    stats = {r["rule_id"]: r for r in report["rules"]}
    assert stats["R02_missing_or_non_string_field"]["dropped"] == 6
    assert len(cleaned) == 2
    assert cleaned[0]["context"] == ""
    assert cleaned[0]["category"] == "open_qa"
    assert cleaned[0]["id"] == "dolly-00006"
    assert cleaned[1]["category"] == "unknown"
    assert cleaned[1]["id"] == "dolly-00007"
    assert sum(r["dropped"] for r in report["rules"]) == report["total_rows_dropped"] == 6


def test_r03_to_r06_sequential_counts_and_short_valid_answers_kept(data_cfg):
    rows = [
        _base_record("   \n\t ", "Valid response"),              # R03 (also has other fields ok)
        _base_record("   ", "   "),                                # R03 (also fails R04; counted once)
        _base_record("Name the color of the sky.", " \n\t "),      # R04
        _base_record("hi", "5"),                                   # R05 (len 2 < 3); "5" itself is valid
        _base_record("What is the result?", "5"),                  # kept short answer
        _base_record("Is water wet?", "No"),                       # kept short answer
        _base_record("Define buoyancy.", "Force upward."),         # kept
    ]
    cleaned, report = clean_records(_raw_rows(rows), data_cfg["cleaning"])
    stats = {r["rule_id"]: r for r in report["rules"]}
    assert stats["R03_empty_instruction"]["dropped"] == 2
    assert stats["R04_empty_response"]["dropped"] == 1
    assert stats["R05_instruction_below_min_chars"]["dropped"] == 1
    assert stats["R06_response_below_min_chars"]["dropped"] == 0
    assert [r["response"] for r in cleaned] == ["5", "No", "Force upward."]
    assert sum(r["dropped"] for r in report["rules"]) == report["total_rows_dropped"] == 4

    min_two = copy.deepcopy(data_cfg["cleaning"])
    min_two["min_response_chars"] = 2
    cleaned2, report2 = clean_records(_raw_rows(rows[4:5]), min_two)
    stats2 = {r["rule_id"]: r for r in report2["rules"]}
    assert cleaned2 == []
    assert stats2["R06_response_below_min_chars"]["dropped"] == 1


def test_whitespace_normalization_preserves_code_indentation_and_inner_newlines(data_cfg):
    text = (
        "  \r\nWrite a function:\u00a0  \r\n"
        "```python\r\n"
        "def f(x):   \t\r\n"
        "    return x + 1  \r\n"
        "```\r\n"
        "\r\n\r\n\r\n"
        "Keep  double  spaces inside lines.  \r\n"
    )
    normalized, flags = normalize_whitespace(text, data_cfg["cleaning"])
    assert "def f(x):" in normalized
    assert "\n    return x + 1\n" in normalized
    assert "```python\ndef f(x):\n    return x + 1\n```\n\nKeep  double  spaces inside lines." in normalized
    assert "\r" not in normalized and "\u00a0" not in normalized
    assert normalized.startswith("Write a function:") and normalized.endswith("Keep  double  spaces inside lines.")
    assert flags["line_endings_normalized"] is True
    assert flags["nbsp_normalized"] is True
    assert flags["trailing_line_spaces_removed"] is True
    assert flags["excess_newlines_collapsed"] is True
    assert flags["inner_whitespace_collapsed"] is False

    collapse_cfg = copy.deepcopy(data_cfg["cleaning"])
    collapse_cfg["collapse_inner_whitespace"] = True
    collapsed, cflags = normalize_whitespace("a   b\n\n    c", collapse_cfg)
    assert collapsed == "a b c"
    assert cflags["inner_whitespace_collapsed"] is True


def test_cleaning_never_rewrites_response_style_or_punctuation(data_cfg):
    original_response = (
        "- First bullet (unchanged!)\n"
        "- Second bullet: 42%\n\n"
        "```bash\necho 'Hello, WORLD!'\n```\n"
        "Final note: DO NOT REMOVE THIS."
    )
    rec = _base_record("Give me steps and code.", original_response)
    rec["context"] = "Some context with   multiple spaces inside a line."
    cleaned, _ = clean_records(_raw_rows([rec]), data_cfg["cleaning"])
    assert len(cleaned) == 1
    assert cleaned[0]["response"] == original_response
    assert cleaned[0]["context"] == rec["context"]
    assert cleaned[0]["instruction"] == rec["instruction"]


def test_r08_normalized_dedup_keeps_first_context_distinguishes_and_flag_disables(data_cfg):
    first = {
        "instruction": "What is AI?",
        "context": "Context A",
        "response": "Artificial intelligence.",
        "category": "open_qa",
    }
    case_variant_same_key = {
        "instruction": "what   is ai",
        "context": "context a",
        "response": "artificial intelligence",
        "category": "open_qa",
    }
    different_context = {
        "instruction": "What is AI?",
        "context": "A different context passage",
        "response": "Artificial intelligence.",
        "category": "open_qa",
    }
    same_pair_diff_context = {
        "instruction": "What is AI?",
        "context": "Context A",
        "response": "Artificial intelligence.",
        "category": "general_qa",
    }
    rows = [first, case_variant_same_key, different_context, same_pair_diff_context]
    cleaned, report = clean_records(_raw_rows(rows), data_cfg["cleaning"])
    stats = {r["rule_id"]: r for r in report["rules"]}
    assert stats["R08_exact_normalized_duplicate"]["dropped"] == 2
    assert [r["id"] for r in cleaned] == ["dolly-00000", "dolly-00002"]

    no_dedup_cfg = copy.deepcopy(data_cfg["cleaning"])
    no_dedup_cfg["remove_exact_duplicates"] = False
    kept_all, report2 = clean_records(_raw_rows(rows), no_dedup_cfg)
    assert len(kept_all) == 4
    stats2 = {r["rule_id"]: r for r in report2["rules"]}
    assert stats2["R08_exact_normalized_duplicate"]["dropped"] == 0


# ---------------------------------------------------------------------------
# Step 4.2 — Instruction + context user message
# ---------------------------------------------------------------------------


def test_build_user_message_matches_spec(data_cfg):
    label = data_cfg["formatting"]["context_label"]
    sep = data_cfg["formatting"]["context_separator"]
    msg = build_user_message("Explain machine learning.", "Explain it to a beginner.", label, sep)
    assert msg == "Explain machine learning.\n\nAdditional context:\nExplain it to a beginner."
    assert build_user_message("Explain gravity.", "", label, sep) == "Explain gravity."
    assert build_user_message("Explain gravity.", "   \n  ", label, sep) == "Explain gravity."
    assert build_user_message("Explain gravity.", None, label, sep) == "Explain gravity."
    assert build_user_message("Explain gravity.", "line 1\nline 2", label, sep) == (
        "Explain gravity.\n\nAdditional context:\nline 1\nline 2"
    )


def test_build_messages_and_no_manual_special_tokens_in_formatting_functions():
    user_msg = "Summarize this."
    resp = "Original answer."
    messages = build_messages(user_msg, resp)
    assert messages == [
        {"role": "user", "content": user_msg},
        {"role": "assistant", "content": resp},
    ]
    assert build_messages(user_msg) == [{"role": "user", "content": user_msg}]

    from src.data import formatting

    for fn in (
        formatting.build_user_message,
        formatting.build_messages,
        formatting.render_chat_text,
        formatting.encode_chat,
        formatting.encode_sft_example,
    ):
        src = inspect.getsource(fn)
        assert "<|im_start|>" not in src
        assert "<|im_end|>" not in src


# ---------------------------------------------------------------------------
# Steps 4.3, 4.4, 4.5 — Chat template, tokenization and assistant-only masking
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "instruction,context,response",
    [
        ("Explain machine learning.", "Explain it to a beginner.", "Machine learning is a field of AI."),
        ("What is 2 + 2?", "", "4"),
        ("List two primary colors.", None, "1. Red\n2. Blue"),
    ],
)
def test_encode_sft_example_masks_prompt_and_supervises_response(tokenizer, data_cfg, instruction, context, response):
    label = data_cfg["formatting"]["context_label"]
    sep = data_cfg["formatting"]["context_separator"]
    user_message = build_user_message(instruction, context, label, sep)

    out = encode_sft_example(
        tokenizer,
        user_message,
        response,
        enable_thinking=data_cfg["formatting"]["enable_thinking"],
        max_seq_length=data_cfg["max_seq_length"],
        on_overlength="raise",
    )
    assert out is not None
    ids, attn, labels = out["input_ids"], out["attention_mask"], out["labels"]
    assert len(ids) == len(attn) == len(labels) == out["sequence_token_count"]

    prompt_ids = encode_chat(tokenizer, user_message, None, enable_thinking=False)["input_ids"]
    p = len(prompt_ids)
    assert out["prompt_token_count"] == p
    assert ids[:p] == prompt_ids
    assert labels[:p] == [LABEL_IGNORE_INDEX] * p
    assert labels[p:] == ids[p:]
    assert attn == [1] * len(ids)
    assert out["supervised_token_count"] == len(ids) - p > 0

    supervised_ids = [lab for lab in labels if lab != LABEL_IGNORE_INDEX]
    assert supervised_ids[-2] == tokenizer.eos_token_id
    assert tokenizer.decode(supervised_ids, skip_special_tokens=False) == response + tokenizer.eos_token + "\n"

    prompt_text = render_chat_text(tokenizer, user_message, None, enable_thinking=False)
    full_text = render_chat_text(tokenizer, user_message, response, enable_thinking=False)
    assert full_text.startswith(prompt_text)
    assert full_text[len(prompt_text):].startswith(response)


def test_encode_sft_example_rejects_empty_response(tokenizer):
    with pytest.raises(ValueError):
        encode_sft_example(tokenizer, "Hello", "")


def test_encode_sft_example_overlength_policies(tokenizer):
    user_message = "Summarize the following passage."
    response = "This is a moderately long sentence about science and history. " * 40
    full = encode_sft_example(tokenizer, user_message, response, enable_thinking=False)
    prompt_len = encode_chat(tokenizer, user_message, None, enable_thinking=False)["input_ids"]
    p = len(prompt_len)
    assert full is not None
    response_len = full["supervised_token_count"]
    keep_prompt_target = max(1, p // 2)
    budget = response_len + keep_prompt_target
    assert response_len < budget < full["sequence_token_count"]

    with pytest.raises(ValueError):
        encode_sft_example(tokenizer, user_message, response, enable_thinking=False, max_seq_length=budget)

    with pytest.raises(ValueError):
        encode_sft_example(
            tokenizer, user_message, response, enable_thinking=False,
            max_seq_length=budget, on_overlength="raise",
        )

    assert encode_sft_example(
        tokenizer, user_message, response, enable_thinking=False,
        max_seq_length=budget, on_overlength="return_none",
    ) is None

    with pytest.raises(ValueError):
        encode_sft_example(
            tokenizer, user_message, response, enable_thinking=False,
            max_seq_length=budget, on_overlength="not_a_policy",
        )

    trunc = encode_sft_example(
        tokenizer, user_message, response, enable_thinking=False,
        max_seq_length=budget, on_overlength="truncate_prompt_left",
    )
    assert trunc is not None
    assert len(trunc["input_ids"]) == len(trunc["labels"]) == len(trunc["attention_mask"]) == budget
    assert trunc["prompt_token_count"] == keep_prompt_target
    expected_supervised = full["labels"][full["prompt_token_count"]:]
    assert trunc["labels"] == [-100] * keep_prompt_target + expected_supervised
    assert trunc["input_ids"] == full["input_ids"][-budget:]

    tiny_budget = response_len - 1
    with pytest.raises(ValueError, match="Supervised response alone"):
        encode_sft_example(
            tokenizer, user_message, response, enable_thinking=False,
            max_seq_length=tiny_budget, on_overlength="truncate_prompt_left",
        )


def test_sft_data_collator_pads_masks_and_ignores_metadata(tokenizer, data_cfg):
    lengths_target = [30, 55, 42]
    features = []
    originals = []
    for i, n in enumerate(lengths_target):
        text = " ".join(["tok"] * (n + i * 7))
        enc = encode_sft_example(tokenizer, "Short question?", text, enable_thinking=False)
        assert enc is not None
        originals.append(enc)
        features.append({
            "id": f"sample-{i}",
            "split": "train",
            "category": "open_qa",
            "instruction": "Short question?",
            "context": "",
            "response": text,
            "user_message": "Short question?",
            "messages": [{"role": "user", "content": "Short question?"}],
            **enc,
        })

    batch = make_data_collator(tokenizer)(features)
    assert set(batch.keys()) == {"input_ids", "attention_mask", "labels"}
    assert batch["input_ids"].shape == batch["labels"].shape == batch["attention_mask"].shape
    max_w = batch["input_ids"].shape[1]
    assert max_w == max(orig["sequence_token_count"] for orig in originals)

    for row_idx, orig in enumerate(originals):
        seq_len = orig["sequence_token_count"]
        assert batch["input_ids"][row_idx, :seq_len].tolist() == orig["input_ids"]
        assert batch["labels"][row_idx, :seq_len].tolist() == orig["labels"]
        assert batch["attention_mask"][row_idx, :seq_len].tolist() == [1] * seq_len
        if max_w > seq_len:
            assert batch["input_ids"][row_idx, seq_len:].tolist() == [tokenizer.pad_token_id] * (max_w - seq_len)
            assert batch["attention_mask"][row_idx, seq_len:].tolist() == [0] * (max_w - seq_len)
            assert batch["labels"][row_idx, seq_len:].tolist() == [LABEL_IGNORE_INDEX] * (max_w - seq_len)

    assert tokenizer.pad_token_id != tokenizer.eos_token_id

    padded16 = make_data_collator(tokenizer, pad_to_multiple_of=16)(features)
    assert padded16["input_ids"].shape[1] % 16 == 0
    assert (padded16["labels"][padded16["attention_mask"] == 0] == LABEL_IGNORE_INDEX).all()


def test_sft_data_collator_rejects_zero_supervision_and_missing_keys(tokenizer):
    collator = make_data_collator(tokenizer)
    with pytest.raises(ValueError, match="zero supervised"):
        collator([
            {"input_ids": [10, 20, 30], "attention_mask": [1, 1, 1], "labels": [-100, -100, -100]},
            {"input_ids": [11, 21], "attention_mask": [1, 1], "labels": [-100, -100]},
        ])
    with pytest.raises(ValueError):
        collator([{"input_ids": [10, 20, 30], "attention_mask": [1, 1, 1]}])


# ---------------------------------------------------------------------------
# Steps 4.6, 4.7 — Dedup, stratified subset, group splits and leakage checks
# ---------------------------------------------------------------------------


def test_union_find_and_near_duplicate_parity_with_phase2():
    uf = UnionFind(6)
    uf.union(3, 1)
    uf.union(4, 1)
    uf.union(5, 2)
    assert uf.find(3) == uf.find(4) == uf.find(1) == 1
    assert uf.find(5) == uf.find(2) == 2
    assert uf.find(0) == 0

    texts = [
        "How do I bake a loaf of sourdough bread at home using a Dutch oven today",
        "How do I bake a loaf of sourdough bread at home using a Dutch oven today!",
        "How do I bake a loaf of sourdough bread at home using a ceramic dish today",
        "Explain quantum entanglement in simple words for a high school student",
        "List the capital cities of three South American countries",
        "List the capital cities of three South American countries",
        "short phrase",
        "short phrases",
    ]
    ours = find_near_duplicate_pairs(texts, threshold=0.8)
    ref = reference_near_duplicate_pairs(texts, threshold=0.8)
    assert ours == ref
    assert (0, 1) in ours


def test_deduplicate_near_duplicates_keeps_distinct_answers(data_cfg):
    rows = [
        {**_base_record("What is the capital of France?", "Paris."), "id": "dolly-00000"},
        {**_base_record("What is the capital of France?", "Paris."), "id": "dolly-00001"},
        {**_base_record("What is the capital of France?", "Paris, the largest city in France."), "id": "dolly-00002"},
        {**_base_record("What is the capital of France?", "Lyon is the capital of the Auvergne-Rhone-Alpes region and a major cultural hub."), "id": "dolly-00003"},
    ]
    kept, stats = deduplicate_near_duplicates(rows, data_cfg["near_duplicate_dedup"])
    assert len(kept) == 3
    assert kept[0]["id"] == "dolly-00000"
    assert stats["remaining_rows"] == len(kept)
    assert stats["input_rows"] == len(rows)
    assert stats["dropped"] == len(rows) - len(kept)


def test_stratified_subset_quotas_and_seed_reproducibility():
    records = (
        [{"id": f"a{i}", "category": "alpha"} for i in range(60)]
        + [{"id": f"b{i}", "category": "beta"} for i in range(30)]
        + [{"id": f"c{i}", "category": "gamma"} for i in range(10)]
    )
    subset1, info1 = stratified_subset(records, 50, seed=42)
    subset2, _ = stratified_subset(records, 50, seed=42)
    subset3, _ = stratified_subset(records, 50, seed=43)

    assert len(subset1) == 50
    assert subset1 == subset2
    assert [r["id"] for r in subset1] != [r["id"] for r in subset3]
    counts = {c: sum(1 for r in subset1 if r["category"] == c) for c in ("alpha", "beta", "gamma")}
    assert counts == {"alpha": 30, "beta": 15, "gamma": 5}
    assert info1["actual_examples"] == 50

    all_rows, info_all = stratified_subset(records, 500, seed=42)
    assert len(all_rows) == 100 and info_all["actual_examples"] == 100


def test_compute_target_counts_and_allocate_groups_exact_and_deterministic():
    ratios = {"train": 0.9, "validation": 0.05, "test": 0.05}
    assert compute_target_counts(5000, ratios) == {"train": 4500, "validation": 250, "test": 250}
    odd = compute_target_counts(101, ratios)
    assert sum(odd.values()) == 101

    groups = [[i] for i in range(480)] + [[480 + 5 * g + k for k in range(5)] for g in range(4)]
    assignment1, targets1 = allocate_groups_to_splits(groups, ratios, seed=42, n_total=500)
    assignment2, _ = allocate_groups_to_splits(groups, ratios, seed=42, n_total=500)
    assert targets1 == {"train": 450, "validation": 25, "test": 25}
    assert assignment1 == assignment2

    all_assigned = [idx for rows in assignment1.values() for idx in rows]
    assert sorted(all_assigned) == list(range(500))
    assert {k: len(v) for k, v in assignment1.items()} == targets1

    row_to_split = {idx: s for s, rows in assignment1.items() for idx in rows}
    for group in groups:
        assert {row_to_split[i] for i in group} == {next(s for s, rows in assignment1.items() if group[0] in rows)}


def test_build_split_groups_never_separates_shared_instructions():
    recs = [
        {"instruction": "What is the capital of France?", "response": "Paris"},
        {"instruction": "what is the capital of france", "response": "City of Paris"},
        {"instruction": "Completely different topic about volcanoes", "response": "Magma"},
    ]
    grouping_cfg = {"by_normalized_instruction": True, "by_near_duplicate_instruction": True, "near_duplicate_instruction_jaccard": 0.8}
    nd_cfg = {"shingle_size": 4, "max_shingle_df": 100, "min_shingle_overlap": 2}
    groups, _ = build_split_groups(recs, grouping_cfg, nd_cfg)
    group_of = {idx: gi for gi, g in enumerate(groups) for idx in g}
    assert group_of[0] == group_of[1]
    assert group_of[2] != group_of[0]


def _tiny_clean_splits() -> dict[str, list[dict]]:
    def row(i: int, split: str) -> dict:
        return {
            "id": f"{split}-{i:04d}",
            "split": split,
            "instruction": f"Instruction topic {split} number {i} about astronomy and stars",
            "context": f"Context {split} {i}",
            "response": f"Answer number {i} from {split} discusses planets comets and galaxies",
            "category": "open_qa",
        }

    return {
        "train": [row(i, "train") for i in range(8)],
        "validation": [row(i, "validation") for i in range(4)],
        "test": [row(i, "test") for i in range(4)],
    }


def test_check_data_leakage_passes_clean_and_flags_injected_leakage(data_cfg, train_cfg):
    clean_splits = _tiny_clean_splits()
    report = check_data_leakage(clean_splits, data_cfg, train_cfg)
    assert report["all_checks_passed"] is True, [k for k, v in report["checks"].items() if not v]

    leaked = copy.deepcopy(clean_splits)
    leaked["test"].append({**leaked["train"][0], "split": "test", "id": "test-leaked-id"})
    bad_report = check_data_leakage(leaked, data_cfg, train_cfg)
    assert bad_report["all_checks_passed"] is False
    assert bad_report["checks"]["no_cross_split_exact_instructions"] is False
    assert bad_report["checks"]["no_cross_split_exact_duplicate_pairs"] is False
    assert bad_report["cross_split_overlaps"]["train__vs__test"]["exact_pair"] == 1

    norm_leaked = copy.deepcopy(clean_splits)
    src_inst = clean_splits["train"][0]["instruction"]
    norm_leaked["validation"][0]["instruction"] = src_inst.upper() + "!"
    near_report = check_data_leakage(norm_leaked, data_cfg, train_cfg)
    assert near_report["all_checks_passed"] is False
    assert near_report["checks"]["no_cross_split_exact_instructions"] is True
    assert near_report["checks"]["no_cross_split_normalized_instructions"] is False


# ---------------------------------------------------------------------------
# Step 4.8 & saved artifacts — files, labels, leakage, manifest and report
# ---------------------------------------------------------------------------


def test_saved_split_files_exist_and_have_expected_counts_and_hashes(manifest, data_cfg, saved_splits):
    expected = manifest["split_counts"]
    assert expected == {"train": 4500, "validation": 250, "test": 250}
    assert sum(expected.values()) == data_cfg["max_curated_examples"] == 5000
    assert manifest["split_ratios"] == pytest.approx({"train": 0.9, "validation": 0.05, "test": 0.05})

    import hashlib

    for name, rows in saved_splits.items():
        info = manifest["splits"][name]
        path = resolve_project_path(data_cfg["paths"][f"{name}_file"])
        assert path.is_file() and info["file"] == data_cfg["paths"][f"{name}_file"]
        assert len(rows) == expected[name] == info["num_examples"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert digest == info["sha256"], f"SHA mismatch for {name}"

    assert manifest["splits"]["test"]["locked"] is True
    assert manifest["test_split_locked"] is True
    categories = set()
    for rows in saved_splits.values():
        categories.update(r["category"] for r in rows)
    assert len(categories) == 8


def test_all_saved_rows_have_valid_format_and_assistant_only_labels(saved_splits, data_cfg):
    label = data_cfg["formatting"]["context_label"]
    sep = data_cfg["formatting"]["context_separator"]
    max_seq = data_cfg["max_seq_length"]

    for split_name, rows in saved_splits.items():
        ids_in_split = set()
        for r in rows:
            assert r["split"] == split_name
            assert r["id"] not in ids_in_split
            ids_in_split.add(r["id"])

            ctx = r["context"].strip()
            expected_user = f"{r['instruction'].strip()}{sep}{label}\n{ctx}" if ctx else r["instruction"].strip()
            assert r["user_message"] == expected_user
            assert r["messages"] == [
                {"role": "user", "content": r["user_message"]},
                {"role": "assistant", "content": r["response"]},
            ]
            assert r["response"]

            ids, attn, labs = r["input_ids"], r["attention_mask"], r["labels"]
            assert len(ids) == len(attn) == len(labs) == r["sequence_token_count"]
            assert len(ids) <= max_seq
            assert attn == [1] * len(ids)

            p = r["prompt_token_count"]
            assert labs[:p] == [LABEL_IGNORE_INDEX] * p
            assert labs[p:] == ids[p:]
            sup = r["supervised_token_count"]
            assert sup == len(ids) - p and sup > 0


def test_saved_splits_have_no_cross_split_exact_normalized_or_id_overlap(saved_splits):
    all_ids = [r["id"] for rows in saved_splits.values() for r in rows]
    assert len(all_ids) == len(set(all_ids)) == 5000

    sets = {
        name: {
            "pair": {r["instruction"] + "\x00" + r["response"] for r in rows},
            "inst": {r["instruction"].strip().lower() for r in rows},
        }
        for name, rows in saved_splits.items()
    }
    pairs = (("train", "validation"), ("train", "test"), ("validation", "test"))
    for a, b in pairs:
        assert not (sets[a]["pair"] & sets[b]["pair"])
        assert not (sets[a]["inst"] & sets[b]["inst"])


def test_saved_labels_decode_to_verbatim_responses_on_sample(saved_splits, tokenizer):
    sample = (
        saved_splits["train"][:12]
        + saved_splits["validation"][:4]
        + saved_splits["test"][:4]
    )
    for r in sample:
        sup_ids = [lab for lab in r["labels"] if lab != LABEL_IGNORE_INDEX]
        assert tokenizer.decode(sup_ids, skip_special_tokens=False) == r["response"] + tokenizer.eos_token + "\n"
        prompt_ids = r["input_ids"][: r["prompt_token_count"]]
        assert prompt_ids[0] == tokenizer.convert_tokens_to_ids("<|im_start|>")
        assert prompt_ids == encode_chat(tokenizer, r["user_message"], None, enable_thinking=False)["input_ids"]


def test_manifest_records_required_step_4_8_fields_and_preserves_phase2_fields(manifest, data_cfg, train_cfg):
    assert manifest["dataset_name"] == "databricks/databricks-dolly-15k"
    assert manifest["num_examples"] == 15011
    assert len(manifest["resolved_revision"]) == 40
    assert manifest["requested_revision"] == data_cfg["dataset_revision"]
    assert set(manifest["columns"]) == {"instruction", "context", "response", "category"}
    assert manifest["raw_file"].endswith("databricks-dolly-15k.jsonl")
    assert len(manifest["raw_sha256"]) == 64

    assert manifest["seed"] == data_cfg["seed"] == 42
    assert manifest["processing_date"] and manifest["processed_at_utc"]

    assert isinstance(manifest["filtering_rules"], list) and len(manifest["filtering_rules"]) >= 11
    for rule in manifest["filtering_rules"]:
        for key in ("rule_id", "description", "parameters", "input_rows", "dropped", "remaining_rows"):
            assert key in rule

    ct = manifest["chat_template_decisions"]
    assert ct["tokenizer_name"] == "Qwen/Qwen3-0.6B"
    assert ct["enable_thinking"] is False
    assert ct["manual_special_token_construction"] is False
    assert ct["chat_template_contains_generation_tags"] is False
    assert ct["user_message_format"]["context_label"] == data_cfg["formatting"]["context_label"]
    assert ct["loss_masking"]["assistant_only_loss"] is True
    assert ct["loss_masking"]["ignore_index"] == -100
    assert ct["loss_masking"]["trainer_remove_unused_columns_required"] is False

    ts = manifest["tokenization_settings"]
    assert ts["max_seq_length"] == data_cfg["max_seq_length"]
    assert ts["eos_token_id"] != ts["pad_token_id"]
    assert ts["truncation_applied_to_saved_data"] is False

    assert manifest["leakage_checks"]["all_checks_passed"] is True
    assert all(manifest["leakage_checks"]["checks"].values())

    assert manifest["verification"]["all_passed"] is True
    assert manifest["verification"]["all_saved_rows_audited"] == 5000
    assert 5 <= manifest["verification"]["num_representative_examples_checked"] <= 20
    assert manifest["verification"]["trainer_pipeline_verified_with_lora"] is True

    assert manifest["attribution"]["dataset_credit"] == "Databricks"
    assert manifest["attribution"]["context_source_credit"] == "Wikipedia"
    assert manifest["attribution"]["license"] == "CC BY-SA 3.0"

    t_paths = train_cfg["paths"]
    test_abs = resolve_project_path(t_paths["test_file"]).resolve()
    assert resolve_project_path(t_paths["train_file"]).resolve() != test_abs
    assert resolve_project_path(t_paths["validation_file"]).resolve() != test_abs
    assert train_cfg["training"]["remove_unused_columns"] is False
    assert train_cfg["training"]["metric_for_best_model"] == "eval_loss"
    assert train_cfg["training"]["load_best_model_at_end"] is True


def test_interim_reports_and_markdown_report_exist_and_agree(data_cfg):
    clean_report = json.loads(resolve_project_path(data_cfg["paths"]["cleaning_report_path"]).read_text(encoding="utf-8"))
    assert clean_report["input_rows"] == 15011
    assert clean_report["output_rows"] == clean_report["rules"][-1]["remaining_rows"]
    assert sum(r["dropped"] for r in clean_report["rules"]) == clean_report["total_rows_dropped"]

    ver_report = json.loads(resolve_project_path(data_cfg["paths"]["verification_report_path"]).read_text(encoding="utf-8"))
    assert ver_report["all_passed"] is True
    assert ver_report["trainer_pipeline_verification"]["all_passed"] is True
    assert ver_report["long_sequence_handling"]["all_passed"] is True

    md_path = resolve_project_path(data_cfg["paths"]["preparation_report_path"])
    text = md_path.read_text(encoding="utf-8")
    for section in (
        "Step 4.1",
        "Step 4.2",
        "Step 4.3",
        "Step 4.4",
        "Step 4.5",
        "Step 4.6",
        "Step 4.7",
        "Step 4.8",
        "Databricks",
        "Wikipedia",
        "Additional context:",
    ):
        assert section in text, f"Report missing required section/term: {section}"


def test_training_placeholder_remains_unexecuted():
    result_path = PROJECT_ROOT / "qwen3-text-finetuning" / "src" / "training" / "train.py"
    assert "scheduled for Phase" in result_path.read_text(encoding="utf-8")
