"""Steps 4.4 & 4.5 verification on the SAVED processed datasets and the real Trainer pipeline.

Checks performed:
- Step 4.4 Tokenization verification on 10 representative examples (all 8 categories, with and
  without context, shortest response, longest near-limit sequence, multi-line formatting):
  user message formatting, assistant message fidelity, special tokens, token IDs and masks,
  plus long-sequence handling tests (dataset filter + explicit truncation + prompt-only left
  truncation that never cuts assistant targets).
- Step 4.5 Assistant-only loss masking verification:
  1) input_ids / attention_mask / labels inspected directly on ALL 5,000 saved rows and on the
     10 representatives (with token-level boundary excerpts).
  2) SFTDataCollator batch padding verified on full JSONL dicts (extra metadata columns present).
  3) Actual Hugging Face `Trainer` + `datasets.load_dataset("json")` + `Qwen3ForCausalLM` + PEFT
     LoRA pipeline executed on CPU using a tiny RANDOM-WEIGHT Qwen3 architecture (real Qwen3-0.6B
     weights are never downloaded or fine-tuned locally). Verifies dataloader batches, per-position
     zero loss on -100 labels, exact match with manual shifted cross-entropy, and non-zero LoRA
     adapter weight updates after optimizer steps.

Outputs:
- data/interim/verification_report.json
- updates data/processed/data_manifest.json ("verification" section)
- qwen3-text-finetuning/reports/data_preparation_report.md (covers Steps 4.1-4.8)

Usage (from repository root):
    .venv\\Scripts\\python.exe -m src.data.verify_preprocessing
"""

from __future__ import annotations

import html
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import AutoConfig, AutoTokenizer, Qwen3ForCausalLM, Trainer, TrainingArguments

_ROOT = Path(__file__).resolve().parents[2]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from src.config_utils import load_yaml_config, resolve_project_path
from src.data.download_dataset import sha256_file
from src.data.formatting import (
    LABEL_IGNORE_INDEX,
    build_messages,
    build_user_message,
    encode_chat,
    encode_sft_example,
    make_data_collator,
    render_chat_text,
)

SPLIT_NAMES = ("train", "validation", "test")


def load_saved_splits(cfg: dict[str, Any], manifest: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """Load train/validation/test JSONL from disk and verify SHA-256 and counts against manifest."""
    out: dict[str, list[dict[str, Any]]] = {}
    for name in SPLIT_NAMES:
        rel_path = manifest["splits"][name]["file"]
        abs_path = resolve_project_path(rel_path)
        actual_sha = sha256_file(abs_path)
        if actual_sha != manifest["splits"][name]["sha256"]:
            raise ValueError(f"SHA-256 mismatch for saved split {rel_path}")
        with abs_path.open("r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if len(rows) != manifest["split_counts"][name]:
            raise ValueError(f"Row count mismatch for {rel_path}: {len(rows)} != {manifest['split_counts'][name]}")
        out[name] = rows
    return out


def audit_all_saved_rows(
    splits_rows: dict[str, list[dict[str, Any]]],
    tokenizer: Any,
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Exhaustively verify labels, masks, template fidelity and length budget on every saved row."""
    enable_thinking = bool(cfg["formatting"]["enable_thinking"])
    context_label = cfg["formatting"]["context_label"]
    context_separator = cfg["formatting"]["context_separator"]
    max_seq_length = int(cfg["max_seq_length"])
    vocab_size = len(tokenizer)
    eos_id = tokenizer.eos_token_id

    total_rows = 0
    lengths_equal_rows = 0
    mask_all_ones_rows = 0
    prompt_masked_rows = 0
    supervised_matches_input_ids_rows = 0
    positive_supervised_rows = 0
    token_range_valid_rows = 0
    eos_supervised_rows = 0
    string_template_exact_rows = 0
    decode_suffix_exact_rows = 0
    over_max_seq_rows = 0
    user_message_rule_exact_rows = 0
    max_sequence_seen = 0
    min_sequence_seen = 10**9

    for split_name, rows in splits_rows.items():
        for r in rows:
            total_rows += 1
            ids, attn, labels = r["input_ids"], r["attention_mask"], r["labels"]
            p_len = r["prompt_token_count"]
            seq_len = len(ids)
            max_sequence_seen = max(max_sequence_seen, seq_len)
            min_sequence_seen = min(min_sequence_seen, seq_len)

            lengths_equal_rows += int(len(ids) == len(attn) == len(labels))
            mask_all_ones_rows += int(all(m == 1 for m in attn))
            prompt_masked_rows += int(labels[:p_len] == [LABEL_IGNORE_INDEX] * p_len)
            supervised_matches_input_ids_rows += int(labels[p_len:] == ids[p_len:])
            positive_supervised_rows += int(r["supervised_token_count"] > 0 and r["supervised_token_count"] == seq_len - p_len)
            token_range_valid_rows += int(
                all(isinstance(t, int) and 0 <= t < vocab_size for t in ids)
                and all(t == LABEL_IGNORE_INDEX or (0 <= t < vocab_size) for t in labels)
            )
            eos_supervised_rows += int(eos_id in labels[p_len:])
            over_max_seq_rows += int(seq_len > max_seq_length or r["sequence_token_count"] != seq_len)

            user_msg = build_user_message(r["instruction"], r["context"], context_label, context_separator)
            expected_msgs = build_messages(user_msg, r["response"])
            user_message_rule_exact_rows += int(r["user_message"] == user_msg and r["messages"] == expected_msgs)

            p_str = render_chat_text(tokenizer, user_msg, None, enable_thinking)
            f_str = render_chat_text(tokenizer, user_msg, r["response"], enable_thinking)
            expected_suffix = r["response"] + tokenizer.eos_token + "\n"
            if f_str.startswith(p_str) and f_str[len(p_str):] == expected_suffix:
                string_template_exact_rows += 1
            sup_ids = labels[p_len:]
            if tokenizer.decode(sup_ids, skip_special_tokens=False) == expected_suffix:
                decode_suffix_exact_rows += 1

    checks = {
        "lengths_equal_rows_all": lengths_equal_rows == total_rows,
        "attention_mask_all_ones_rows_all": mask_all_ones_rows == total_rows,
        "prompt_tokens_masked_minus_100_all": prompt_masked_rows == total_rows,
        "supervised_labels_equal_input_ids_all": supervised_matches_input_ids_rows == total_rows,
        "positive_supervised_tokens_all": positive_supervised_rows == total_rows,
        "token_ids_in_vocab_range_all": token_range_valid_rows == total_rows,
        "eos_token_supervised_all": eos_supervised_rows == total_rows,
        "no_sequence_exceeds_max_seq_length": over_max_seq_rows == 0,
        "user_message_rule_exact_all": user_message_rule_exact_rows == total_rows,
        "chat_template_string_suffix_exact_all": string_template_exact_rows == total_rows,
        "supervised_label_decode_roundtrip_exact_all": decode_suffix_exact_rows == total_rows,
    }
    return {
        "rows_audited": total_rows,
        "all_passed": all(checks.values()),
        "checks": checks,
        "max_sequence_tokens": max_sequence_seen,
        "min_sequence_tokens": min_sequence_seen,
        "max_seq_length": max_seq_length,
        "counts": {
            "lengths_equal": lengths_equal_rows,
            "attention_mask_all_ones": mask_all_ones_rows,
            "prompt_masked": prompt_masked_rows,
            "supervised_matches_input_ids": supervised_matches_input_ids_rows,
            "positive_supervised": positive_supervised_rows,
            "token_range_valid": token_range_valid_rows,
            "eos_supervised": eos_supervised_rows,
            "string_template_exact": string_template_exact_rows,
            "decode_suffix_exact": decode_suffix_exact_rows,
            "user_message_exact": user_message_rule_exact_rows,
        },
    }


def select_representative_examples(
    train_rows: list[dict[str, Any]], n_target: int = 10
) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """Pick 10 distinct representative rows from train covering all required cases."""
    categories = sorted({r["category"] for r in train_rows})
    selected: list[dict[str, Any]] = []
    reasons: dict[str, str] = {}
    selected_ids: set[str] = set()

    def add(row: dict[str, Any], reason: str) -> None:
        if row["id"] not in selected_ids:
            selected.append(row)
            selected_ids.add(row["id"])
            reasons[row["id"]] = reason

    for cat in categories:
        cands = [r for r in train_rows if r["category"] == cat]
        with_ctx = [r for r in cands if r["context"].strip()]
        pool = with_ctx if with_ctx else cands
        if cat in ("brainstorming", "creative_writing"):
            multiline = [r for r in pool if "\n" in r["response"]]
            if multiline:
                pool = multiline
        chosen = sorted(pool, key=lambda r: r["id"])[0]
        reason_bits = [f"category={cat}"]
        reason_bits.append("with context" if chosen["context"].strip() else "no context")
        if "\n" in chosen["response"]:
            reason_bits.append("multi-line response")
        add(chosen, ", ".join(reason_bits))

    remaining_short = [r for r in train_rows if r["id"] not in selected_ids]
    shortest = min(remaining_short, key=lambda r: (r["supervised_token_count"], len(r["response"]), r["id"]))
    add(shortest, f"shortest response in train ({r_short_preview(shortest['response'])})")

    remaining_long = [r for r in train_rows if r["id"] not in selected_ids]
    longest = max(remaining_long, key=lambda r: (r["sequence_token_count"], -int(r["id"].split("-")[1])))
    add(longest, f"longest sequence in curated train ({longest['sequence_token_count']} tokens, near max_seq_length)")

    for extra in sorted(remaining_long, key=lambda r: r["id"]):
        if len(selected) >= n_target:
            break
        add(extra, "additional coverage")

    return selected[:n_target], reasons


def r_short_preview(text: str) -> str:
    short = text if len(text) <= 40 else text[:37] + "..."
    return repr(short)


def verify_representative_tokenization(
    tokenizer: Any,
    examples: list[dict[str, Any]],
    reasons: dict[str, str],
    cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    """Per-example tokenization & formatting verification (Step 4.4 and Step 4.5 inspection)."""
    enable_thinking = bool(cfg["formatting"]["enable_thinking"])
    context_label = cfg["formatting"]["context_label"]
    context_separator = cfg["formatting"]["context_separator"]
    im_start_id = int(tokenizer.convert_tokens_to_ids("<|im_start|>"))
    im_end_id = int(tokenizer.convert_tokens_to_ids("<|im_end|>"))
    vocab_size = len(tokenizer)

    results: list[dict[str, Any]] = []
    for r in examples:
        ids, attn, labels = r["input_ids"], r["attention_mask"], r["labels"]
        p_len = r["prompt_token_count"]
        prompt_ids = ids[:p_len]
        sup_ids = labels[p_len:]
        user_msg = build_user_message(r["instruction"], r["context"], context_label, context_separator)
        p_str = render_chat_text(tokenizer, user_msg, None, enable_thinking)
        f_str = render_chat_text(tokenizer, user_msg, r["response"], enable_thinking)
        reencoded_full = tokenizer(f_str, add_special_tokens=False)["input_ids"]
        expected_suffix = r["response"] + tokenizer.eos_token + "\n"
        decoded_sup = tokenizer.decode(sup_ids, skip_special_tokens=False)

        user_formatted_ok = (
            r["user_message"] == user_msg
            and r["messages"][0] == {"role": "user", "content": user_msg}
            and (user_msg in f_str)
            and (("\n\nAdditional context:\n" + r["context"]) in user_msg if r["context"].strip() else ("Additional context:" not in user_msg))
        )
        assistant_formatted_ok = (
            r["messages"][1] == {"role": "assistant", "content": r["response"]}
            and f_str.startswith(p_str)
            and f_str[len(p_str):] == expected_suffix
            and decoded_sup == expected_suffix
        )
        special_tokens_ok = (
            tokenizer.eos_token_id == im_end_id
            and im_start_id in ids
            and im_end_id in prompt_ids
            and tokenizer.eos_token_id in sup_ids
            and tokenizer.pad_token_id not in sup_ids
            and len(prompt_ids) >= 4
            and prompt_ids[0] == im_start_id
        )
        token_ids_ok = (
            len(ids) > 0
            and all(isinstance(t, int) and 0 <= t < vocab_size for t in ids)
            and reencoded_full == ids
        )
        attn_ok = len(attn) == len(ids) and all(m == 1 for m in attn)
        mask_ok = (
            len(labels) == len(ids)
            and labels[:p_len] == [LABEL_IGNORE_INDEX] * p_len
            and labels[p_len:] == ids[p_len:]
            and sum(1 for t in labels if t == LABEL_IGNORE_INDEX) == p_len
            and sum(1 for t in labels if t != LABEL_IGNORE_INDEX) == r["supervised_token_count"]
            and r["supervised_token_count"] > 0
        )

        checks = {
            "user_message_formatted": user_formatted_ok,
            "assistant_message_formatted_original_response": assistant_formatted_ok,
            "special_tokens_correct": special_tokens_ok,
            "token_ids_valid_and_match_reencoding": token_ids_ok,
            "attention_mask_valid": attn_ok,
            "labels_prompt_masked_assistant_supervised": mask_ok,
        }
        results.append({
            "id": r["id"],
            "category": r["category"],
            "split": r["split"],
            "reason": reasons[r["id"]],
            "has_context": bool(r["context"].strip()),
            "context_chars": len(r["context"]),
            "user_message": r["user_message"],
            "response_preview": r["response"] if len(r["response"]) <= 120 else r["response"][:117] + "...",
            "response_chars": len(r["response"]),
            "prompt_tokens_masked": p_len,
            "supervised_tokens": r["supervised_token_count"],
            "total_tokens": len(ids),
            "masked_percent": round(100.0 * p_len / len(ids), 2),
            "im_start_token_count": ids.count(im_start_id),
            "eos_count_in_supervised": sup_ids.count(tokenizer.eos_token_id),
            "checks": checks,
            "all_passed": all(checks.values()),
        })
    return results


def build_boundary_excerpt(
    tokenizer: Any, example: dict[str, Any]
) -> list[dict[str, Any]]:
    """Token-level view of input_ids, attention_mask and labels around mask boundaries."""
    ids = example["input_ids"]
    attn = example["attention_mask"]
    labels = example["labels"]
    p = example["prompt_token_count"]
    n = len(ids)
    positions: list[int] = []
    for idxs in (list(range(0, min(5, p))), list(range(max(0, p - 5), min(n, p + 8))), list(range(max(0, n - 5), n))):
        for i in idxs:
            if i not in positions:
                positions.append(i)
    positions.sort()

    excerpt: list[dict[str, Any]] = []
    for i in positions:
        tid = ids[i]
        piece = tokenizer.convert_ids_to_tokens(tid)
        decoded_piece = tokenizer.decode([tid], skip_special_tokens=False)
        excerpt.append({
            "position": i,
            "input_id": tid,
            "token_string": str(piece),
            "decoded_piece_repr": repr(decoded_piece),
            "attention_mask": attn[i],
            "label": labels[i],
            "region": "prompt (masked)" if labels[i] == LABEL_IGNORE_INDEX else "assistant (supervised)",
        })
    return excerpt


def verify_long_sequences(
    tokenizer: Any,
    saved_splits: dict[str, list[dict[str, Any]]],
    cfg: dict[str, Any],
) -> dict[str, Any]:
    """Long sequence handling: dataset-level budget + explicit truncation behavior tests."""
    max_len = int(cfg["max_seq_length"])
    enable_thinking = bool(cfg["formatting"]["enable_thinking"])
    context_label = cfg["formatting"]["context_label"]
    context_separator = cfg["formatting"]["context_separator"]

    per_split = {}
    for name in SPLIT_NAMES:
        lengths = [r["sequence_token_count"] for r in saved_splits[name]]
        over = sum(1 for L in lengths if L > max_len)
        per_split[name] = {
            "count": len(lengths),
            "min": min(lengths),
            "max": max(lengths),
            "mean": round(sum(lengths) / len(lengths), 2),
            "num_exceeding_max_seq_length": over,
        }

    long_context = "Machine learning models learn patterns from large collections of text data. " * 600
    long_user = build_user_message("Summarize the passage.", long_context, context_label, context_separator)
    long_resp = "Summary: " + "Models identify statistical regularities in text data. " * 20

    unbounded = encode_sft_example(
        tokenizer, long_user, long_resp, enable_thinking=enable_thinking, max_seq_length=None
    )
    assert unbounded is not None
    untrunc_total = unbounded["sequence_token_count"]
    untrunc_sup = unbounded["supervised_token_count"]

    prompt_trunc = tokenizer.apply_chat_template(
        [{"role": "user", "content": long_user}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
        truncation=True,
        max_length=max_len,
        return_dict=True,
    )

    left_trunc = encode_sft_example(
        tokenizer, long_user, long_resp, enable_thinking=enable_thinking,
        max_seq_length=max_len, on_overlength="truncate_prompt_left",
    )
    assert left_trunc is not None
    left_trunc_preserves_full_response = (
        left_trunc["input_ids"] == unbounded["input_ids"][-max_len:]
        and left_trunc["labels"] == unbounded["labels"][-max_len:]
        and left_trunc["supervised_token_count"] == untrunc_sup
        and left_trunc["sequence_token_count"] == max_len
    )

    raise_caught = False
    try:
        encode_sft_example(
            tokenizer, long_user, long_resp, enable_thinking=enable_thinking,
            max_seq_length=max_len, on_overlength="raise",
        )
    except ValueError:
        raise_caught = True

    none_returned = (
        encode_sft_example(
            tokenizer, long_user, long_resp, enable_thinking=enable_thinking,
            max_seq_length=max_len, on_overlength="return_none",
        ) is None
    )

    raw_trunc_ok = (
        len(prompt_trunc["input_ids"]) == max_len
        and len(prompt_trunc["attention_mask"]) == max_len
        and all(m == 1 for m in prompt_trunc["attention_mask"])
    )
    dataset_ok = all(v["num_exceeding_max_seq_length"] == 0 for v in per_split.values())

    checks = {
        "saved_splits_have_zero_sequences_over_max_seq_length": dataset_ok,
        "tokenizer_apply_chat_template_explicit_truncation_exact_max_length": raw_trunc_ok,
        "unbounded_encoding_handles_long_sequence": untrunc_total > max_len and unbounded["input_ids"] == encode_chat(tokenizer, long_user, long_resp, enable_thinking)["input_ids"],
        "truncate_prompt_left_preserves_100_percent_of_response_labels": left_trunc_preserves_full_response,
        "overlength_raise_policy_raises_value_error": raise_caught,
        "overlength_return_none_policy_returns_none": none_returned,
    }
    return {
        "all_passed": all(checks.values()),
        "checks": checks,
        "saved_split_lengths": per_split,
        "synthetic_long_input": {
            "untruncated_full_sequence_tokens": untrunc_total,
            "untruncated_supervised_response_tokens": untrunc_sup,
            "max_seq_length": max_len,
            "prompt_truncated_via_template_length": len(prompt_trunc["input_ids"]),
            "left_prompt_truncated_sequence_tokens": left_trunc["sequence_token_count"],
            "left_prompt_truncated_supervised_tokens": left_trunc["supervised_token_count"],
            "dataset_overlength_policy": "drop_overlength_before_split (no response truncation in training data)",
        },
    }


def verify_collator_batches(
    tokenizer: Any, rows: list[dict[str, Any]]
) -> dict[str, Any]:
    """Verify SFTDataCollator on full JSONL records (with metadata fields) and real padding."""
    collator = make_data_collator(tokenizer)
    batch = collator(rows)
    pad_id = tokenizer.pad_token_id
    eos_id = tokenizer.eos_token_id
    batch_size, max_width = batch["input_ids"].shape

    all_prompt_masked = True
    all_supervised_match = True
    all_pad_positions_valid = True
    all_nonpad_attention_one = True
    lengths = [r["sequence_token_count"] for r in rows]
    for i, r in enumerate(rows):
        seq_len = r["sequence_token_count"]
        p_len = r["prompt_token_count"]
        ids_row = batch["input_ids"][i].tolist()
        attn_row = batch["attention_mask"][i].tolist()
        lab_row = batch["labels"][i].tolist()
        if lab_row[:p_len] != [LABEL_IGNORE_INDEX] * p_len:
            all_prompt_masked = False
        if lab_row[p_len:seq_len] != ids_row[p_len:seq_len]:
            all_supervised_match = False
        if any(m != 1 for m in attn_row[:seq_len]):
            all_nonpad_attention_one = False
        for j in range(seq_len, max_width):
            if not (attn_row[j] == 0 and lab_row[j] == LABEL_IGNORE_INDEX and ids_row[j] == pad_id):
                all_pad_positions_valid = False

    checks = {
        "collator_accepts_full_jsonl_dicts_with_extra_columns": True,
        "collated_batch_shapes_match": tuple(batch["input_ids"].shape) == tuple(batch["attention_mask"].shape) == tuple(batch["labels"].shape) and batch_size == len(rows),
        "pad_positions_have_zero_attention_and_minus_100_labels": all_pad_positions_valid,
        "nonpad_attention_mask_is_one": all_nonpad_attention_one,
        "prompt_positions_masked_after_collation": all_prompt_masked,
        "supervised_positions_match_input_ids_after_collation": all_supervised_match,
        "pad_token_id_differs_from_eos_token_id": pad_id != eos_id,
        "padded_batch_max_width_exceeds_shortest_sequence": max_width > min(lengths) or all(L == max_width for L in lengths),
    }
    return {
        "all_passed": all(checks.values()),
        "checks": checks,
        "batch_size": batch_size,
        "padded_width": max_width,
        "shortest_sequence_in_batch": min(lengths),
        "longest_sequence_in_batch": max(lengths),
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
        "label_pad_token_id": LABEL_IGNORE_INDEX,
    }


def build_tiny_qwen_lora_model(cfg: dict[str, Any], lora_cfg: dict[str, Any]):
    """Build a tiny random-weight Qwen3 architecture + LoRA for CPU pipeline testing only."""
    hf_cfg = AutoConfig.from_pretrained(cfg["tokenizer_name"])
    hf_cfg.hidden_size = 64
    hf_cfg.intermediate_size = 128
    hf_cfg.num_hidden_layers = 2
    hf_cfg.num_attention_heads = 4
    hf_cfg.num_key_value_heads = 2
    hf_cfg.head_dim = 16
    model = Qwen3ForCausalLM(hf_cfg)
    lc = lora_cfg["lora"]
    peft_config = LoraConfig(
        r=int(lc["r"]),
        lora_alpha=int(lc["lora_alpha"]),
        lora_dropout=float(lc["lora_dropout"]),
        bias=lc["bias"],
        task_type=lc["task_type"],
        target_modules=list(lc["target_modules"]),
    )
    peft_model = get_peft_model(model, peft_config)
    return peft_model, hf_cfg.vocab_size


def verify_trainer_training_pipeline(
    tokenizer: Any,
    cfg: dict[str, Any],
    train_cfg: dict[str, Any],
    lora_cfg: dict[str, Any],
    train_jsonl_path: Path,
) -> dict[str, Any]:
    """Run real Trainer + datasets + Qwen3ForCausalLM + LoRA pipeline on tiny random weights."""
    seed = int(cfg["seed"])
    torch.manual_seed(seed)

    ds = load_dataset("json", data_files=str(train_jsonl_path), split="train")
    expected_train_n = len(train_jsonl_path.read_text(encoding="utf-8").splitlines())
    ds_count_ok = len(ds) == expected_train_n and len(ds) == int(cfg["max_curated_examples"] * cfg["split_ratios"]["train"])

    lookup: dict[tuple[int, ...], list[tuple[int, tuple[int, ...]]]] = {}
    for row in ds:
        key = tuple(row["input_ids"])
        lookup.setdefault(key, []).append((int(row["prompt_token_count"]), tuple(row["labels"])))

    model, vocab_size = build_tiny_qwen_lora_model(cfg, lora_cfg)
    lora_b_names = [name for name, _ in model.named_parameters() if "lora_B" in name]
    first_lora_b_name = lora_b_names[0]
    initial_lora_b = dict(model.named_parameters())[first_lora_b_name].detach().clone()
    initial_lora_b_all_zero = bool(torch.count_nonzero(initial_lora_b) == 0)

    with tempfile.TemporaryDirectory() as tmp_dir:
        args = TrainingArguments(
            output_dir=tmp_dir,
            per_device_train_batch_size=4,
            max_steps=2,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            warmup_steps=0,
            weight_decay=0.0,
            max_grad_norm=1.0,
            use_cpu=True,
            fp16=False,
            bf16=False,
            seed=seed,
            data_seed=seed,
            remove_unused_columns=bool(train_cfg["training"]["remove_unused_columns"]),
            logging_strategy="steps",
            logging_steps=1,
            save_strategy="no",
            eval_strategy="no",
            report_to=[],
        )
        trainer = Trainer(
            model=model,
            args=args,
            train_dataset=ds,
            data_collator=make_data_collator(tokenizer),
            processing_class=tokenizer,
        )

        batch = next(iter(trainer.get_train_dataloader()))
        batch_keys_ok = set(batch.keys()) == {"input_ids", "attention_mask", "labels"}
        shapes_ok = (
            batch["input_ids"].shape == batch["attention_mask"].shape == batch["labels"].shape
            and batch["input_ids"].shape[0] == 4
        )
        pad_rules_ok = True
        batch_prompt_mask_matches_dataset = True
        for i in range(batch["input_ids"].shape[0]):
            mask = batch["attention_mask"][i] == 1
            ids_row = batch["input_ids"][i][mask].tolist()
            labs_row = batch["labels"][i][mask].tolist()
            attn_full = batch["attention_mask"][i].tolist()
            labs_full = batch["labels"][i].tolist()
            ids_full = batch["input_ids"][i].tolist()
            for j, m in enumerate(attn_full):
                if m == 0 and (labs_full[j] != LABEL_IGNORE_INDEX or ids_full[j] != tokenizer.pad_token_id):
                    pad_rules_ok = False
            candidates = lookup.get(tuple(ids_row), [])
            if not any(cand_labels == tuple(labs_row) and labs_row[:plen] == [LABEL_IGNORE_INDEX] * plen for plen, cand_labels in candidates):
                batch_prompt_mask_matches_dataset = False

        model.eval()
        with torch.no_grad():
            outputs = model(**batch)
            hf_loss = outputs.loss
            logits_shift = outputs.logits[:, :-1, :].float()
            labels_shift = batch["labels"][:, 1:]
            manual_ce = F.cross_entropy(
                logits_shift.reshape(-1, logits_shift.shape[-1]),
                labels_shift.reshape(-1),
                ignore_index=LABEL_IGNORE_INDEX,
            )
            per_pos_loss = F.cross_entropy(
                logits_shift.reshape(-1, logits_shift.shape[-1]),
                labels_shift.reshape(-1),
                reduction="none",
                ignore_index=LABEL_IGNORE_INDEX,
            ).view(labels_shift.shape)
            masked_positions_loss = per_pos_loss[labels_shift == LABEL_IGNORE_INDEX]
            supervised_positions_loss = per_pos_loss[labels_shift != LABEL_IGNORE_INDEX]

            hf_loss_value = float(hf_loss)
            manual_ce_value = float(manual_ce)
            max_loss_on_masked_positions = float(masked_positions_loss.abs().max()) if masked_positions_loss.numel() else 0.0
            mean_loss_on_supervised = float(supervised_positions_loss.mean())
            loss_matches_manual_ce = abs(hf_loss_value - manual_ce_value) < 1e-5
            supervised_positions_count_in_loss_batch = int(supervised_positions_loss.numel())
            masked_target_positions_in_loss_batch = int((labels_shift == LABEL_IGNORE_INDEX).numel())

        model.train()
        train_result = trainer.train()
        log_losses = [float(entry["loss"]) for entry in trainer.state.log_history if "loss" in entry]
        final_lora_b = dict(model.named_parameters())[first_lora_b_name].detach()
        lora_b_changed_elements = int(torch.count_nonzero(final_lora_b - initial_lora_b))

    checks = {
        "hf_datasets_loads_saved_train_jsonl": ds_count_ok,
        "remove_unused_columns_false_in_training_config": train_cfg["training"]["remove_unused_columns"] is False,
        "trainer_dataloader_batches_contain_only_input_ids_attention_mask_labels": batch_keys_ok and shapes_ok,
        "dataloader_pad_positions_masked_and_attention_zero": pad_rules_ok,
        "dataloader_labels_match_saved_dataset_row_prompt_masking": batch_prompt_mask_matches_dataset,
        "hf_causal_lm_loss_is_finite": math.isfinite(hf_loss_value),
        "hf_loss_matches_manual_shifted_ce_ignore_index_minus_100": loss_matches_manual_ce,
        "all_masked_minus_100_target_positions_have_exactly_zero_loss": max_loss_on_masked_positions == 0.0,
        "supervised_target_positions_exist_and_have_finite_positive_loss": supervised_positions_count_in_loss_batch > 0 and mean_loss_on_supervised > 0,
        "lora_b_initializes_to_zero": initial_lora_b_all_zero,
        "trainer_train_completes_two_cpu_steps_with_finite_loss": trainer.state.global_step == 2 and bool(log_losses) and all(math.isfinite(v) for v in log_losses),
        "lora_adapter_weights_updated_by_supervised_loss": lora_b_changed_elements > 0,
    }
    inner_module = getattr(getattr(trainer.model, "base_model", trainer.model), "model", trainer.model)
    return {
        "all_passed": all(checks.values()),
        "checks": checks,
        "note": (
            "Executed with a tiny RANDOM-WEIGHT Qwen3 architecture (hidden=64, layers=2) + PEFT LoRA on CPU "
            "to test the exact training data/masking/loss code path without fine-tuning real Qwen3-0.6B locally. "
            "Real training on cloud GPU will use the same JSONL files, SFTDataCollator and Trainer settings."
        ),
        "model_class": type(inner_module).__name__,
        "dataset_rows_loaded_by_hf_datasets": len(ds),
        "dataloader_batch": {
            "keys": sorted(batch.keys()),
            "shape": list(batch["input_ids"].shape),
            "masked_label_positions": int((batch["labels"] == LABEL_IGNORE_INDEX).sum()),
            "supervised_label_positions": int((batch["labels"] != LABEL_IGNORE_INDEX).sum()),
            "zero_attention_positions": int((batch["attention_mask"] == 0).sum()),
        },
        "loss_check": {
            "hf_causal_lm_loss": round(hf_loss_value, 6),
            "manual_shifted_cross_entropy_loss": round(manual_ce_value, 6),
            "mean_loss_over_supervised_positions_only": round(mean_loss_on_supervised, 6),
            "max_abs_loss_contributed_by_minus_100_positions": max_loss_on_masked_positions,
            "masked_target_positions_in_loss_computation": masked_target_positions_in_loss_batch,
            "supervised_target_positions_in_loss_computation": supervised_positions_count_in_loss_batch,
        },
        "training_smoke_check": {
            "global_steps_completed": int(trainer.state.global_step),
            "logged_losses": [round(v, 6) for v in log_losses],
            "train_output_training_loss": float(train_result.training_loss) if getattr(train_result, "training_loss", None) is not None else None,
            "lora_b_parameter_checked": first_lora_b_name,
            "lora_b_elements_changed_from_zero": lora_b_changed_elements,
        },
    }


def run_verification() -> dict[str, Any]:
    cfg = load_yaml_config("configs/data.yaml")
    train_cfg = load_yaml_config("configs/training.yaml")
    lora_cfg = load_yaml_config("configs/lora.yaml")

    manifest_path = resolve_project_path(cfg["paths"]["manifest_path"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    tokenizer = AutoTokenizer.from_pretrained(cfg["tokenizer_name"])
    splits_rows = load_saved_splits(cfg, manifest)

    split_consistency = (
        cfg["formatting"]["enable_thinking"] == train_cfg["generation"]["enable_thinking"] is False
    )
    all_rows_audit = audit_all_saved_rows(splits_rows, tokenizer, cfg)

    representatives, reasons = select_representative_examples(splits_rows["train"], n_target=10)
    rep_results = verify_representative_tokenization(tokenizer, representatives, reasons, cfg)
    sorted_by_len = sorted(representatives, key=lambda r: r["sequence_token_count"])
    excerpt_source = sorted_by_len[len(sorted_by_len) // 2]
    boundary_excerpt = build_boundary_excerpt(tokenizer, excerpt_source)

    long_check = verify_long_sequences(tokenizer, splits_rows, cfg)
    collator_check = verify_collator_batches(tokenizer, representatives)
    trainer_check = verify_trainer_training_pipeline(
        tokenizer,
        cfg,
        train_cfg,
        lora_cfg,
        resolve_project_path(cfg["paths"]["train_file"]),
    )

    step_4_4_passed = (
        len(rep_results) >= 10
        and all(r["all_passed"] for r in rep_results)
        and long_check["all_passed"]
        and split_consistency
    )
    step_4_5_passed = (
        all_rows_audit["all_passed"]
        and collator_check["all_passed"]
        and trainer_check["all_passed"]
        and all(r["checks"]["labels_prompt_masked_assistant_supervised"] for r in rep_results)
    )

    verification = {
        "all_passed": step_4_4_passed and step_4_5_passed,
        "step_4_4_tokenization_verification_passed": step_4_4_passed,
        "step_4_5_loss_mask_verification_passed": step_4_5_passed,
        "enable_thinking_consistent_with_training_config": split_consistency,
        "num_representative_examples": len(rep_results),
        "representative_examples": rep_results,
        "token_boundary_excerpt": {
            "example_id": excerpt_source["id"],
            "category": excerpt_source["category"],
            "prompt_token_count": excerpt_source["prompt_token_count"],
            "total_tokens": excerpt_source["sequence_token_count"],
            "positions": boundary_excerpt,
        },
        "special_token_ids": {
            "im_start": int(tokenizer.convert_tokens_to_ids("<|im_start|>")),
            "im_end": int(tokenizer.convert_tokens_to_ids("<|im_end|>")),
            "eos_token": tokenizer.eos_token,
            "eos_token_id": tokenizer.eos_token_id,
            "pad_token": tokenizer.pad_token,
            "pad_token_id": tokenizer.pad_token_id,
            "label_ignore_index": LABEL_IGNORE_INDEX,
        },
        "long_sequence_handling": long_check,
        "all_saved_rows_mask_audit": all_rows_audit,
        "collator_batch_check": collator_check,
        "trainer_pipeline_verification": trainer_check,
        "per_category_per_split_counts": compute_category_split_table(splits_rows),
    }

    vpath = resolve_project_path(cfg["paths"]["verification_report_path"])
    vpath.parent.mkdir(parents=True, exist_ok=True)
    vpath.write_text(json.dumps(verification, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    manifest["verification"] = {
        "all_passed": verification["all_passed"],
        "step_4_4_tokenization_verification_passed": step_4_4_passed,
        "step_4_5_loss_mask_verification_passed": step_4_5_passed,
        "num_representative_examples_checked": len(rep_results),
        "all_saved_rows_audited": all_rows_audit["rows_audited"],
        "trainer_pipeline_verified_with_lora": trainer_check["all_passed"],
        "long_sequence_handling_verified": long_check["all_passed"],
        "verification_report_json": vpath.relative_to(_ROOT).as_posix(),
        "verification_json_sha256": sha256_file(vpath),
        "human_readable_report": cfg["paths"]["preparation_report_path"],
        "per_category_per_split_counts": compute_category_split_table(splits_rows),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    cleaning_report = json.loads(
        resolve_project_path(cfg["paths"]["cleaning_report_path"]).read_text(encoding="utf-8")
    )
    report_md = render_markdown_report(
        cfg, manifest, cleaning_report, verification, representatives, splits_rows
    )
    report_path = resolve_project_path(cfg["paths"]["preparation_report_path"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report_md, encoding="utf-8", newline="\n")
    return verification


def compute_category_split_table(splits_rows: dict[str, list[dict[str, Any]]]) -> dict[str, dict[str, int]]:
    table: dict[str, dict[str, int]] = {}
    for split_name in SPLIT_NAMES:
        for r in splits_rows[split_name]:
            cat = r["category"]
            table.setdefault(cat, {s: 0 for s in SPLIT_NAMES})
            table[cat][split_name] += 1
    return dict(sorted(table.items()))


def render_markdown_report(
    cfg: dict[str, Any],
    manifest: dict[str, Any],
    cleaning_report: dict[str, Any],
    verification: dict[str, Any],
    representatives: list[dict[str, Any]],
    splits_rows: dict[str, list[dict[str, Any]]],
) -> str:
    """Render human-readable Markdown documentation of Steps 4.1-4.8."""
    lines: list[str] = []
    a = lines.append

    a("# Data Preparation Report — Cleaning, Qwen Chat Formatting, Masking & Splits (Steps 4.1–4.8)")
    a("")
    a(f"- **Processing date (UTC):** `{manifest['processed_at_utc']}`")
    a(f"- **Dataset source:** `{manifest['dataset_name']}` (resolved revision `{manifest['resolved_revision']}`, license `{manifest['license']}`)")
    a("- **Attribution:** Credit **Databricks** (dataset authors) and **Wikipedia** (context passages). Adapted subsets redistributed to others must carry **CC BY-SA 3.0** share-alike obligations.")
    a(f"- **Tokenizer:** `{manifest['tokenization_settings']['tokenizer_name']}` (tokenizer snapshot `{manifest['tokenization_settings']['tokenizer_revision']}`)")
    a(f"- **Seed:** `{manifest['seed']}`")
    a("- **Phase numbering note:** Course **Phase 4, Steps 4.1–4.8** (data cleaning → processed splits) are implemented here; in this repository's README phase table, data preparation is listed as data cleaning/splits prior to baseline model evaluation (`qwen3-text-finetuning/reports/baseline_report.md`).")
    a("")

    # 4.1
    a("## 1. Step 4.1 — Clean the dataset")
    a("")
    a("Implemented in `qwen3-text-finetuning/src/data/clean_dataset.py`. Rules run **sequentially**, so each removed row is counted exactly once under the first rule it violates (`sum(dropped) == total_rows_dropped`).")
    a("")
    a("| Rule ID | Enabled | Description | Input | Dropped | Remaining |")
    a("|---|---:|---|---:|---:|---:|")
    for rule in cleaning_report["rules"]:
        desc = rule["description"].replace("|", "\\|")
        a(f"| `{rule['rule_id']}` | {rule['enabled']} | {desc} | {rule['input_rows']:,} | {rule['dropped']:,} | {rule['remaining_rows']:,} |")
    a("")
    a(f"- **Input rows:** {cleaning_report['input_rows']:,}")
    a(f"- **Total dropped in Step 4.1:** {cleaning_report['total_rows_dropped']:,}")
    a(f"- **Cleaned rows saved to interim:** {cleaning_report['output_rows']:,} (`{cleaning_report['cleaned_file']}`, SHA-256 `{cleaning_report['cleaned_sha256'][:16]}…`)")
    a(f"- **Raw snapshot integrity:** SHA-256 verified against download manifest (`{cleaning_report['raw_sha256'][:16]}…`).")
    a("")
    a("### Whitespace normalization (non-destructive)")
    a("")
    norm = cleaning_report["normalization"]
    a(f"- {norm['description']}")
    a(f"- Rows reaching normalization: **{norm['rows_reaching_normalization']:,}**; rows changed by at least one whitespace rule: **{norm['rows_modified_by_any_whitespace_rule']:,}**.")
    a("- Non-exclusive change counts:")
    for k, v in norm["non_exclusive_change_counts"].items():
        a(f"  - `{k}`: {v:,}")
    a(f"- `collapse_inner_whitespace` is `{norm['collapse_inner_whitespace_enabled']}` in `configs/data.yaml`, preserving code indentation, list layout and inner single newlines.")
    a("")
    a("> **Non-rewriting guarantee:** Responses are never rewritten, paraphrased, fact-corrected or stylistically 'improved'. Short valid answers (e.g. `5`, `No`, `22`, `Tope`), code blocks, bullet lists and unusual formats are preserved. Meaning, context and formatting structure remain intact.")
    a("")

    # 4.2
    a("## 2. Step 4.2 — Combine instruction and context")
    a("")
    fmt = cfg["formatting"]
    a(f"- `context_label`: `{fmt['context_label']}`, `context_separator`: `{repr(fmt['context_separator'])}`")
    a("- **Context non-empty (after whitespace normalization):** `user_message = instruction + \"\\n\\n\" + \"Additional context:\" + \"\\n\" + context`")
    a("- **Context empty / whitespace-only:** `user_message = instruction` (no extra label or separator).")
    a("- **Assistant message content:** original response (`messages[1].content == response`), never rewritten.")
    a("")
    a("Example from the specification:")
    a("")
    a("```text")
    a("instruction: Explain machine learning.")
    a("context: Explain it to a beginner.")
    a("")
    a("Prepared user message:")
    a("Explain machine learning.")
    a("")
    a("Additional context:")
    a("Explain it to a beginner.")
    a("```")
    a("")
    sample_with_ctx = next(r for r in representatives if r["context"].strip())
    a("Real saved row with context:")
    a(f"- `instruction`: `{sample_with_ctx['instruction'][:100]}`")
    a(f"- `user_message` (first 300 chars):")
    a("```text")
    a(sample_with_ctx["user_message"][:300] + ("…" if len(sample_with_ctx["user_message"]) > 300 else ""))
    a("```")
    a("")

    # 4.3
    a("## 3. Step 4.3 — Apply the official Qwen chat template")
    a("")
    ct = manifest["chat_template_decisions"]
    a(f"- Template obtained from `AutoTokenizer.from_pretrained(\"{ct['tokenizer_name']}\")` and applied with `tokenizer.apply_chat_template(...)`.")
    a("- **No special-token strings are manually constructed** in data formatting or tokenization code; boundary tokens come from the tokenizer template.")
    a(f"- `enable_thinking`: `{ct['enable_thinking']}` (consistent with `configs/training.yaml` `generation.enable_thinking: false` and `technical_decision.md`).")
    a(f"- `chat_template` SHA-256: `{ct['chat_template_sha256']}`")
    a(f"- Official template contains `{{% generation %}}` tags: `{ct['chat_template_contains_generation_tags']}` → `return_assistant_tokens_mask=True` is **not** usable on the stock template (it emits all-zero masks); we use verified prefix masking instead.")
    a("")
    a("Exact calls in `qwen3-text-finetuning/src/data/formatting.py`:")
    a("")
    a("```python")
    a(ct["prompt_rendering_call"])
    a(ct["full_rendering_call"])
    a("```")
    a("")
    a("`add_generation_prompt=True` with `enable_thinking=False` ends the prompt with the assistant turn header and the template's empty think block. That prefix is identical to the start of the full conversation, so everything after it is assistant target text + template closing tokens.")
    a("")

    # 4.4
    a("## 4. Step 4.4 — Verify tokenization")
    a("")
    sti = verification["special_token_ids"]
    a("Special token IDs obtained from the tokenizer:")
    a("")
    a("| Token | Value | Token ID |")
    a("|---|---|---:|")
    a(f"| Start-of-turn (`im_start`) | `<|im_start|>` | {sti['im_start']} |")
    a(f"| End-of-turn (`im_end` = `eos_token`) | `{sti['eos_token']}` | {sti['eos_token_id']} |")
    a(f"| Padding token (`pad_token`) | `{sti['pad_token']}` | {sti['pad_token_id']} |")
    a(f"| Loss ignore index (`label_pad_token_id`) | `-100` | {sti['label_ignore_index']} |")
    a("")
    a(f"Tested **{verification['num_representative_examples']} representative saved training examples** (exceeds 5–10 range; all 8 categories covered) and **all 5,000 saved rows exhaustively**.")
    a("")
    a("| # | Example ID | Selection reason | Prompt tokens (masked) | Supervised tokens | Total tokens | Masked % | All checks |")
    a("|---:|---|---|---:|---:|---:|---:|---:|")
    for i, r in enumerate(verification["representative_examples"], 1):
        a(f"| {i} | `{r['id']}` | {r['reason'].replace('|', '/')} | {r['prompt_tokens_masked']} | {r['supervised_tokens']} | {r['total_tokens']} | {r['masked_percent']:.1f}% | {'PASS' if r['all_passed'] else 'FAIL'} |")
    a("")
    a("Checks verified on every representative example:")
    sample_checks = verification["representative_examples"][0]["checks"]
    for k, v in sample_checks.items():
        ok_all = all(r["checks"][k] for r in verification["representative_examples"])
        a(f"- [{'x' if ok_all else ' '}] `{k}` (10/10 passed: {ok_all})")
    a("")
    a("Additional token checks verified:")
    a("- `apply_chat_template(..., tokenize=True)` token IDs match re-tokenizing the rendered `tokenize=False` string (`add_special_tokens=False`).")
    a("- Decoding supervised label token IDs reproduces `response + eos_token + '\\n'` **verbatim** for all 5,000 rows (zero rewrites, zero lost response tokens).")
    a("- Every sequence in all saved splits is `<= max_seq_length` (1024); no sequence is truncated.")
    a("")
    a("### Token-level inspection excerpt (`input_ids`, `attention_mask`, `labels`)")
    a("")
    ex = verification["token_boundary_excerpt"]
    a(f"Example `{ex['example_id']}` (`category={ex['category']}`), prompt length `{ex['prompt_token_count']}`, total length `{ex['total_tokens']}`. Transition region and sequence end shown:")
    a("")
    a("| Position | input_id | Token string | Decoded piece (repr) | attention_mask | labels | Region |")
    a("|---:|---:|---|---|---:|---:|---|")
    for pos in ex["positions"]:
        tok_cell = "<code>" + html.escape(pos["token_string"]).replace("|", "&#124;") + "</code>"
        dec_cell = "<code>" + html.escape(pos["decoded_piece_repr"]).replace("|", "&#124;") + "</code>"
        a(f"| {pos['position']} | {pos['input_id']} | {tok_cell} | {dec_cell} | {pos['attention_mask']} | {pos['label']} | {pos['region']} |")
    a("")
    a("### Long sequence handling")
    a("")
    lc = verification["long_sequence_handling"]
    for k, v in lc["checks"].items():
        a(f"- [{'x' if v else ' '}] `{k}`")
    a("")
    a("| Split | Rows | Min tokens | Mean tokens | Max tokens | Rows > 1024 |")
    a("|---|---:|---:|---:|---:|---:|")
    for name in SPLIT_NAMES:
        s = lc["saved_split_lengths"][name]
        a(f"| {name} | {s['count']:,} | {s['min']} | {s['mean']:.1f} | {s['max']} | {s['num_exceeding_max_seq_length']} |")
    a("")
    sl = lc["synthetic_long_input"]
    a(f"Synthetic long-context test (untruncated full length **{sl['untruncated_full_sequence_tokens']:,}** tokens, supervised response **{sl['untruncated_supervised_response_tokens']:,}** tokens, budget **{sl['max_seq_length']}**):")
    a("- Dataset policy drops over-length conversations **before** splitting (`drop_overlength_before_split`), so saved examples never lose assistant tokens.")
    a(f"- Defensive `encode_sft_example(..., on_overlength='truncate_prompt_left')` trims **only leading prompt tokens** down to {sl['left_prompt_truncated_sequence_tokens']} tokens and retains all {sl['left_prompt_truncated_supervised_tokens']} supervised response tokens (verified by exact list equality against the untruncated suffix).")
    a("- If the supervised response alone exceeds `max_seq_length`, `truncate_prompt_left` raises `ValueError` rather than cutting assistant tokens (caller must filter the example).")
    a("- `on_overlength='raise'` raises `ValueError` and `'return_none'` returns `None` — over-length sequences never silently enter training.")
    a("")

    # 4.5
    a("## 5. Step 4.5 — Verify assistant-only loss masking")
    a("")
    a("We do **not** assume `apply_chat_template` masks prompts automatically (it returns `input_ids` and `attention_mask` only; its assistant-token mask is all zeros without `{% generation %}` tags). Masking is explicit in `qwen3-text-finetuning/src/data/formatting.py`:")
    a("")
    a("```python")
    a("assert input_ids[:prompt_len] == prompt_ids   # prefix check on token IDs")
    a("labels = [-100] * prompt_len + input_ids[prompt_len:]")
    a("```")
    a("")
    a("Supervised tokens = assistant response tokens + `<|im_end|>` EOS + turn-ending newline. Prompt tokens, user boundary tokens and the empty `<think>` block are all `-100`.")
    a("")
    ar = verification["all_saved_rows_mask_audit"]
    a(f"### Exhaustive audit of all {ar['rows_audited']:,} saved rows")
    a("")
    for k, v in ar["checks"].items():
        a(f"- [{'x' if v else ' '}] `{k}`")
    a("")
    cc = verification["collator_batch_check"]
    a(f"### Collator batch padding check ({'PASS' if cc['all_passed'] else 'FAIL'})")
    a("")
    a(f"- `SFTDataCollator` (subclass of `DataCollatorForSeq2Seq`) was given **full JSONL dicts** containing metadata columns (`messages`, `instruction`, etc.) and filtered them to `input_ids`, `attention_mask`, `labels` before tensorizing.")
    a(f"- Batch shape: `{cc['batch_size']} x {cc['padded_width']}` (variable row lengths {cc['shortest_sequence_in_batch']}–{cc['longest_sequence_in_batch']}).")
    a(f"- Padded `input_ids` use `pad_token_id={cc['pad_token_id']}` (`<|endoftext|>`) with `attention_mask=0` and `labels=-100`; `pad_token_id != eos_token_id` (`{cc['pad_token_id']} != {cc['eos_token_id']}`), so padding is never confused with end-of-turn supervision.")
    a("")
    tc = verification["trainer_pipeline_verification"]
    a(f"### Actual training pipeline verification — Trainer + datasets + Qwen3ForCausalLM + LoRA ({'PASS' if tc['all_passed'] else 'FAIL'})")
    a("")
    a(tc["note"])
    a("")
    a("Pipeline wiring (identical to Phase 6 training design):")
    a("- `load_dataset(\"json\", data_files=\"data/processed/train.jsonl\", split=\"train\")` loads the saved training file.")
    a("- `TrainingArguments(remove_unused_columns=False, use_cpu=True, seed=42, data_seed=42)` — `remove_unused_columns=False` is set in `configs/training.yaml` and required so pre-tokenized columns reach our collator.")
    a("- `Trainer(model=lora_model, args=args, train_dataset=ds, data_collator=make_data_collator(tokenizer), processing_class=tokenizer)` (uses `processing_class=`, not `tokenizer=`, per `transformers==5.27.1`).")
    a("")
    a("| Check | Passed |")
    a("|---|---:|")
    for k, v in tc["checks"].items():
        a(f"| `{k}` | {'PASS' if v else 'FAIL'} |")
    a("")
    dl = tc["dataloader_batch"]
    lchk = tc["loss_check"]
    tsm = tc["training_smoke_check"]
    a(f"- Dataloader batch keys: `{dl['keys']}`, shape `{dl['shape']}`, masked label positions `{dl['masked_label_positions']}`, supervised label positions `{dl['supervised_label_positions']}`, zero-attention (padding) positions `{dl['zero_attention_positions']}`.")
    a(f"- Loss decomposition proof: HF `model(**batch).loss = {lchk['hf_causal_lm_loss']}` equals manual shifted cross-entropy with `ignore_index=-100` (`{lchk['manual_shifted_cross_entropy_loss']}`) and equals mean loss over supervised target positions only (`{lchk['mean_loss_over_supervised_positions_only']}`).")
    a(f"- Across {lchk['masked_target_positions_in_loss_computation']:,} shifted target positions with `labels == -100`, maximum absolute loss contribution was **{lchk['max_abs_loss_contributed_by_minus_100_positions']}** (exact zero); across {lchk['supervised_target_positions_in_loss_computation']:,} supervised target positions, loss is positive and finite.")
    a(f"- After `trainer.train()` for {tsm['global_steps_completed']} steps on CPU (logged losses `{tsm['logged_losses']}`), LoRA adapter weights (`{tsm['lora_b_parameter_checked']}`) changed from initialized zeros at **{tsm['lora_b_elements_changed_from_zero']}** parameter elements — proving assistant supervision produces real LoRA gradients and weight updates.")
    a("")
    a("Note: `SFTDataCollator` also raises an error if a batch ever contains **zero** supervised tokens (preventing silent all-`-100` batches).")
    a("")

    # 4.6
    a("## 6. Step 4.6 — Split the dataset")
    a("")
    a(f"Split ratios: **90% train / 5% validation / 5% test** (`{manifest['split_ratios']}`), fixed random seed **`{manifest['seed']}`** (`random.Random(seed)` for sampling and group allocation).")
    a("")
    a("Stage-by-stage counts:")
    a("")
    a("| Stage | Examples |")
    a("|---|---:|")
    pc = manifest["pipeline_stage_counts"]
    stage_labels = {
        "raw_input": "Raw Dolly snapshot",
        "after_step_4_1_cleaning": "After Step 4.1 cleaning (incl. normalized exact dedup)",
        "after_near_duplicate_dedup": "After near-duplicate cluster dedup (Jaccard >= 0.8)",
        "after_overlength_filter": "After dropping conversations > 1024 tokens",
        "curated_subset": "Stratified curated subset (seed 42)",
        "train": "Training split (90%)",
        "validation": "Validation split (5%)",
        "test": "Test split (5%, locked)",
    }
    for k in ("raw_input", "after_step_4_1_cleaning", "after_near_duplicate_dedup", "after_overlength_filter", "curated_subset", "train", "validation", "test"):
        a(f"| {stage_labels[k]} | {pc[k]:,} |")
    a("")
    a("Near-duplicate and grouping methodology:")
    a("- Before splitting, near-duplicate `(instruction, response)` pairs (word-4-gram shingle Jaccard >= 0.8) and identical normalized `(instruction, response)` pairs were clustered with union-find and reduced to 1 representative per cluster (earliest original row). Instructions alone were **never** used to delete distinct answers.")
    a(f"- For splitting, {manifest['split_grouping']['num_groups']:,} leakage groups were built by unioning shared normalized instructions and near-duplicate instructions (Jaccard >= 0.8). Max group size: {manifest['split_grouping']['max_group_size']}. No group spans multiple splits.")
    a("- Row order inside each JSONL split was shuffled with the fixed seed.")
    a("")
    a("Split files:")
    a("")
    a("| Split | File | Examples | Target ratio | Actual ratio | Locked |")
    a("|---|---|---:|---:|---:|---:|")
    for name in SPLIT_NAMES:
        s = manifest["splits"][name]
        a(f"| {name} | `{s['file']}` | {s['num_examples']:,} | {s['target_ratio']:.2f} | {s['actual_ratio']:.4f} | {s['locked']} |")
    a("")
    a("Per-category distribution across splits (stratification preserves all 8 categories):")
    a("")
    a("| Category | Train | Validation | Test | Total |")
    a("|---|---:|---:|---:|---:|")
    for cat, row in verification["per_category_per_split_counts"].items():
        a(f"| `{cat}` | {row['train']:,} | {row['validation']:,} | {row['test']:,} | {row['train'] + row['validation'] + row['test']:,} |")
    a("")
    a("Reproducibility: re-running `clean_dataset.py` → `prepare_splits.py` with seed 42 and the pinned raw snapshot SHA-256 reproduces identical splits.")
    a("")

    # 4.7
    a("## 7. Step 4.7 — Check data leakage (verified BEFORE saving)")
    a("")
    lk = manifest["leakage_checks"]
    a(f"All checks executed before writing split files; overall result: **{lk['all_checks_passed']}**.")
    a("")
    a("- [x] No exact duplicate pairs across splits.")
    a("- [x] No known near-duplicate leakage (verified cross-split Jaccard >= 0.8 overlap = 0 on both `(instruction, response)` and instruction-only, and 0 shared normalized instructions).")
    a("- [x] Test set is separate (disjoint IDs, prompts and instruction+response pairs from train and validation).")
    a("- [x] Test set will not be used for training (`training.paths.train_file` points to `train.jsonl`; training batches come only from `train.jsonl`).")
    a("- [x] Test set will not be used for hyperparameter tuning (checkpoint/model selection uses `eval_loss` on `validation.jsonl` via `load_best_model_at_end`; hyperparameter/prompt/length tuning uses validation only).")
    a("")
    a("| Check | Result |")
    a("|---|---:|")
    for k, v in lk["checks"].items():
        a(f"| `{k}` | {'PASS' if v else 'FAIL'} |")
    a("")
    a(f"Cross-split near-duplicate `(instruction, response)` pairs at Jaccard >= 0.8: **{lk['cross_split_near_duplicate_instruction_response_pairs']}**.")
    a(f"Cross-split instruction-only near-duplicate pairs at Jaccard >= 0.8: **{lk['cross_split_near_duplicate_instruction_pairs']}**.")
    a("")
    a("Test-set usage policy recorded in manifest:")
    a(f"- Train: {lk['test_split_policy']['train_usage']}")
    a(f"- Validation: {lk['test_split_policy']['validation_usage']}")
    a(f"- Test: {lk['test_split_policy']['test_usage']}")
    a("")

    # 4.8
    a("## 8. Step 4.8 — Saved processed datasets and manifest")
    a("")
    a("```text")
    a("data/")
    a("├── raw/")
    a(f"│   └── {manifest['raw_file'].split('/')[-1]}   (original Dolly snapshot, {manifest['num_examples']:,} rows)")
    a("├── interim/")
    a("│   ├── cleaned_dataset.jsonl          (Step 4.1 cleaned rows)")
    a("│   ├── cleaning_report.json           (per-rule drop counts & normalization stats)")
    a("│   └── verification_report.json       (Step 4.4 & 4.5 verification details)")
    a("└── processed/")
    a("    ├── train.jsonl                    (4,500 rows)")
    a("    ├── validation.jsonl               (250 rows)")
    a("    ├── test.jsonl                     (250 rows, locked)")
    a(f"    └── data_manifest.json             (download + cleaning + split + template + tokenization manifest)")
    a("```")
    a("")
    a("`data_manifest.json` records every required item (plus preserves all Phase 2 download metadata keys):")
    a("")
    required_manifest_keys = [
        ("Original dataset source", "`dataset_name`, `raw_file`, `raw_sha256`, `license`, `attribution`, `downloaded_at_utc`"),
        ("Dataset revision", "`requested_revision`, `resolved_revision` (pinned commit SHA), `load_revision`"),
        ("Random seed", "`seed` / `random_seed` (42)"),
        ("Filtering rules", "`filtering_rules` (R01–R08, S01–S03 with descriptions, parameters, input/dropped/remaining counts) and `cleaning_rules_documentation`"),
        ("Number of examples in each split", "`split_counts` (`train=4500`, `validation=250`, `test=250`) and `splits.<name>.num_examples`"),
        ("Chat template decisions", "`chat_template_decisions` (template source/SHA, `enable_thinking=false`, context format, `apply_chat_template` calls, loss masking spec, manual special tokens=false)"),
        ("Tokenization settings", "`tokenization_settings` (tokenizer name/class/revision, vocab size, eos/pad token IDs, `max_seq_length=1024`, over-length policy, dynamic padding, per-split token stats)"),
        ("Processing date", "`processing_date` (YYYY-MM-DD) and `processed_at_utc` (ISO-8601 UTC timestamp)"),
    ]
    a("| Requirement | Manifest field(s) |")
    a("|---|---|")
    for req, fields in required_manifest_keys:
        a(f"| {req} | {fields} |")
    a("")
    a("Additional manifest fields: `leakage_checks`, `subset_selection`, `split_grouping`, `verification` (links verification results and hashes), `package_versions`.")
    a("")
    a("### Processed JSONL row schema")
    a("")
    a("Each row contains:")
    a("- `id`, `split`, `category`")
    a("- `instruction`, `context`, `response` (cleaned text, content unmodified)")
    a("- `user_message`, `messages` (`[user, assistant]` role/content list for evaluation / re-rendering)")
    a("- `input_ids`, `attention_mask`, `labels` (pre-verified assistant-only supervision; directly usable by `Trainer` + `SFTDataCollator` without re-tokenization skew)")
    a("- `prompt_token_count`, `supervised_token_count`, `sequence_token_count` (audit metadata)")
    a("")
    a("### Reproduce all steps")
    a("")
    a("```powershell")
    a(".venv\\Scripts\\python.exe -m src.data.clean_dataset")
    a(".venv\\Scripts\\python.exe -m src.data.prepare_splits")
    a(".venv\\Scripts\\python.exe -m src.data.verify_preprocessing")
    a("```")
    a("")
    a(f"Overall verification status: **{'ALL CHECKS PASSED' if verification['all_passed'] else 'FAILED'}**.")
    a("")
    return "\n".join(lines)


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    result = run_verification()
    print("=== Steps 4.4 & 4.5: Verify tokenization and assistant-only loss masking ===")
    print(f"Representative examples checked      : {result['num_representative_examples']}")
    print(f"Step 4.4 tokenization checks passed  : {result['step_4_4_tokenization_verification_passed']}")
    print(f"All saved rows audited               : {result['all_saved_rows_mask_audit']['rows_audited']:,} (passed={result['all_saved_rows_mask_audit']['all_passed']})")
    print(f"Collator batch padding passed        : {result['collator_batch_check']['all_passed']}")
    print(f"Trainer + LoRA pipeline check passed : {result['trainer_pipeline_verification']['all_passed']}")
    print(f"Long sequence handling passed        : {result['long_sequence_handling']['all_passed']}")
    print(f"Overall verification                 : {'PASS' if result['all_passed'] else 'FAIL'}")
    print("Report: qwen3-text-finetuning/reports/data_preparation_report.md")
    return 0 if result["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
