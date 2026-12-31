# Data Preparation Report — Cleaning, Qwen Chat Formatting, Masking & Splits (Steps 4.1–4.8)

- **Processing date (UTC):** `2026-12-29T17:08:15.889272+00:00`
- **Dataset source:** `databricks/databricks-dolly-15k` (resolved revision `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a`, license `CC BY-SA 3.0`)
- **Attribution:** Credit **Databricks** (dataset authors) and **Wikipedia** (context passages). Adapted subsets redistributed to others must carry **CC BY-SA 3.0** share-alike obligations.
- **Tokenizer:** `Qwen/Qwen3-0.6B` (tokenizer snapshot `c1899de289a04d12100db370d81485cdf75e47ca`)
- **Seed:** `42`
- **Phase numbering note:** Course **Phase 4, Steps 4.1–4.8** (data cleaning → processed splits) are implemented here; in this repository's README phase table, data preparation is listed as data cleaning/splits prior to baseline model evaluation (`qwen3-text-finetuning/reports/baseline_report.md`).

## 1. Step 4.1 — Clean the dataset

Implemented in `qwen3-text-finetuning/src/data/clean_dataset.py`. Rules run **sequentially**, so each removed row is counted exactly once under the first rule it violates (`sum(dropped) == total_rows_dropped`).

| Rule ID | Enabled | Description | Input | Dropped | Remaining |
|---|---:|---|---:|---:|---:|
| `R01_invalid_json_or_non_object` | True | Remove lines that are not valid JSON objects (dicts), including malformed JSON lines and non-object JSON values. | 15,011 | 0 | 15,011 |
| `R02_missing_or_non_string_field` | True | Remove rows missing string `instruction` or `response`, or with non-string non-null `context`/`category`. Null/missing `context` is allowed and treated as absent. | 15,011 | 0 | 15,011 |
| `R03_empty_instruction` | True | Remove rows whose instruction is empty or whitespace-only after whitespace normalization. | 15,011 | 0 | 15,011 |
| `R04_empty_response` | True | Remove rows whose response is empty or whitespace-only after whitespace normalization. | 15,011 | 0 | 15,011 |
| `R05_instruction_below_min_chars` | True | Remove rows with normalized instruction length < 3 characters. | 15,011 | 0 | 15,011 |
| `R06_response_below_min_chars` | True | Remove rows with normalized response length < 1 characters (short valid answers like '5' or 'No' are kept when >= 1). | 15,011 | 0 | 15,011 |
| `R07_empty_category` | False | Relabel blank category to 'unknown' (drop_empty_category=false, so no rows are dropped for this rule). | 15,011 | 0 | 15,011 |
| `R08_exact_normalized_duplicate` | True | Remove duplicate rows sharing the same normalized (instruction, context, response) key, keeping the first row in original file order. Key normalization never alters stored text. | 15,011 | 17 | 14,994 |

- **Input rows:** 15,011
- **Total dropped in Step 4.1:** 17
- **Cleaned rows saved to interim:** 14,994 (`data/interim/cleaned_dataset.jsonl`, SHA-256 `430f971ed91401af…`)
- **Raw snapshot integrity:** SHA-256 verified against download manifest (`672e0a62964d4bda…`).

### Whitespace normalization (non-destructive)

- Whitespace hygiene only (line endings, NBSP, trailing spaces on lines, excessive blank lines, outer strip). Inner code indentation, single line breaks, wording, casing and punctuation are preserved.
- Rows reaching normalization: **15,011**; rows changed by at least one whitespace rule: **1,350**.
- Non-exclusive change counts:
  - `line_endings_normalized`: 0
  - `nbsp_normalized`: 145
  - `trailing_line_spaces_removed`: 1,218
  - `excess_newlines_collapsed`: 80
  - `outer_whitespace_stripped`: 0
  - `inner_whitespace_collapsed`: 0
- `collapse_inner_whitespace` is `False` in `configs/data.yaml`, preserving code indentation, list layout and inner single newlines.

> **Non-rewriting guarantee:** Responses are never rewritten, paraphrased, fact-corrected or stylistically 'improved'. Short valid answers (e.g. `5`, `No`, `22`, `Tope`), code blocks, bullet lists and unusual formats are preserved. Meaning, context and formatting structure remain intact.

## 2. Step 4.2 — Combine instruction and context

- `context_label`: `Additional context:`, `context_separator`: `'\n\n'`
- **Context non-empty (after whitespace normalization):** `user_message = instruction + "\n\n" + "Additional context:" + "\n" + context`
- **Context empty / whitespace-only:** `user_message = instruction` (no extra label or separator).
- **Assistant message content:** original response (`messages[1].content == response`), never rewritten.

Example from the specification:

```text
instruction: Explain machine learning.
context: Explain it to a beginner.

Prepared user message:
Explain machine learning.

Additional context:
Explain it to a beginner.
```

Real saved row with context:
- `instruction`: `Given this paragraph, what is the top speed of a Kia Stinger?`
- `user_message` (first 300 chars):
```text
Given this paragraph, what is the top speed of a Kia Stinger?

Additional context:
Kia claims that the Stinger accelerates from zero to 100 km/h (62 mph) in 7.7, 6 and 4.9 seconds for the 2.2-liter diesel, 2.0-liter petrol and 3.3-liter petrol respectively. Schreyer reportedly drove a pre-production…
```

## 3. Step 4.3 — Apply the official Qwen chat template

- Template obtained from `AutoTokenizer.from_pretrained("Qwen/Qwen3-0.6B")` and applied with `tokenizer.apply_chat_template(...)`.
- **No special-token strings are manually constructed** in data formatting or tokenization code; boundary tokens come from the tokenizer template.
- `enable_thinking`: `False` (consistent with `configs/training.yaml` `generation.enable_thinking: false` and `technical_decision.md`).
- `chat_template` SHA-256: `a55ee1b1660128b7098723e0abcd92caa0788061051c62d51cbe87d9cf1974d8`
- Official template contains `{% generation %}` tags: `False` → `return_assistant_tokens_mask=True` is **not** usable on the stock template (it emits all-zero masks); we use verified prefix masking instead.

Exact calls in `qwen3-text-finetuning/src/data/formatting.py`:

```python
tokenizer.apply_chat_template([user], tokenize=True, add_generation_prompt=True, enable_thinking=False, return_dict=True)
tokenizer.apply_chat_template([user, assistant], tokenize=True, add_generation_prompt=False, enable_thinking=False, return_dict=True)
```

`add_generation_prompt=True` with `enable_thinking=False` ends the prompt with the assistant turn header and the template's empty think block. That prefix is identical to the start of the full conversation, so everything after it is assistant target text + template closing tokens.

## 4. Step 4.4 — Verify tokenization

Special token IDs obtained from the tokenizer:

| Token | Value | Token ID |
|---|---|---:|
| Start-of-turn (`im_start`) | `<|im_start|>` | 151644 |
| End-of-turn (`im_end` = `eos_token`) | `<|im_end|>` | 151645 |
| Padding token (`pad_token`) | `<|endoftext|>` | 151643 |
| Loss ignore index (`label_pad_token_id`) | `-100` | -100 |

Tested **10 representative saved training examples** (exceeds 5–10 range; all 8 categories covered) and **all 5,000 saved rows exhaustively**.

| # | Example ID | Selection reason | Prompt tokens (masked) | Supervised tokens | Total tokens | Masked % | All checks |
|---:|---|---|---:|---:|---:|---:|---:|
| 1 | `dolly-00050` | category=brainstorming, no context, multi-line response | 23 | 47 | 70 | 32.9% | PASS |
| 2 | `dolly-00001` | category=classification, no context | 23 | 4 | 27 | 85.2% | PASS |
| 3 | `dolly-00055` | category=closed_qa, with context | 359 | 28 | 387 | 92.8% | PASS |
| 4 | `dolly-00175` | category=creative_writing, no context, multi-line response | 23 | 459 | 482 | 4.8% | PASS |
| 5 | `dolly-00033` | category=general_qa, no context, multi-line response | 16 | 196 | 212 | 7.5% | PASS |
| 6 | `dolly-00005` | category=information_extraction, with context, multi-line response | 230 | 27 | 257 | 89.5% | PASS |
| 7 | `dolly-00013` | category=open_qa, no context | 17 | 98 | 115 | 14.8% | PASS |
| 8 | `dolly-00036` | category=summarization, with context | 246 | 88 | 334 | 73.7% | PASS |
| 9 | `dolly-04889` | shortest response in train ('5') | 238 | 3 | 241 | 98.8% | PASS |
| 10 | `dolly-05372` | longest sequence in curated train (1018 tokens, near max_seq_length) | 959 | 59 | 1018 | 94.2% | PASS |

Checks verified on every representative example:
- [x] `user_message_formatted` (10/10 passed: True)
- [x] `assistant_message_formatted_original_response` (10/10 passed: True)
- [x] `special_tokens_correct` (10/10 passed: True)
- [x] `token_ids_valid_and_match_reencoding` (10/10 passed: True)
- [x] `attention_mask_valid` (10/10 passed: True)
- [x] `labels_prompt_masked_assistant_supervised` (10/10 passed: True)

Additional token checks verified:
- `apply_chat_template(..., tokenize=True)` token IDs match re-tokenizing the rendered `tokenize=False` string (`add_special_tokens=False`).
- Decoding supervised label token IDs reproduces `response + eos_token + '\n'` **verbatim** for all 5,000 rows (zero rewrites, zero lost response tokens).
- Every sequence in all saved splits is `<= max_seq_length` (1024); no sequence is truncated.

### Token-level inspection excerpt (`input_ids`, `attention_mask`, `labels`)

Example `dolly-00005` (`category=information_extraction`), prompt length `230`, total length `257`. Transition region and sequence end shown:

| Position | input_id | Token string | Decoded piece (repr) | attention_mask | labels | Region |
|---:|---:|---|---|---:|---:|---|
| 0 | 151644 | <code>&lt;&#124;im_start&#124;&gt;</code> | <code>&#x27;&lt;&#124;im_start&#124;&gt;&#x27;</code> | 1 | -100 | prompt (masked) |
| 1 | 872 | <code>user</code> | <code>&#x27;user&#x27;</code> | 1 | -100 | prompt (masked) |
| 2 | 198 | <code>Ċ</code> | <code>&#x27;\n&#x27;</code> | 1 | -100 | prompt (masked) |
| 3 | 2679 | <code>If</code> | <code>&#x27;If&#x27;</code> | 1 | -100 | prompt (masked) |
| 4 | 358 | <code>ĠI</code> | <code>&#x27; I&#x27;</code> | 1 | -100 | prompt (masked) |
| 225 | 198 | <code>Ċ</code> | <code>&#x27;\n&#x27;</code> | 1 | -100 | prompt (masked) |
| 226 | 151667 | <code>&lt;think&gt;</code> | <code>&#x27;&lt;think&gt;&#x27;</code> | 1 | -100 | prompt (masked) |
| 227 | 271 | <code>ĊĊ</code> | <code>&#x27;\n\n&#x27;</code> | 1 | -100 | prompt (masked) |
| 228 | 151668 | <code>&lt;/think&gt;</code> | <code>&#x27;&lt;/think&gt;&#x27;</code> | 1 | -100 | prompt (masked) |
| 229 | 271 | <code>ĊĊ</code> | <code>&#x27;\n\n&#x27;</code> | 1 | -100 | prompt (masked) |
| 230 | 2753 | <code>No</code> | <code>&#x27;No&#x27;</code> | 1 | 2753 | assistant (supervised) |
| 231 | 624 | <code>.Ċ</code> | <code>&#x27;.\n&#x27;</code> | 1 | 624 | assistant (supervised) |
| 232 | 623 | <code>St</code> | <code>&#x27;St&#x27;</code> | 1 | 623 | assistant (supervised) |
| 233 | 1574 | <code>ale</code> | <code>&#x27;ale&#x27;</code> | 1 | 1574 | assistant (supervised) |
| 234 | 18052 | <code>mate</code> | <code>&#x27;mate&#x27;</code> | 1 | 18052 | assistant (supervised) |
| 235 | 374 | <code>Ġis</code> | <code>&#x27; is&#x27;</code> | 1 | 374 | assistant (supervised) |
| 236 | 264 | <code>Ġa</code> | <code>&#x27; a&#x27;</code> | 1 | 264 | assistant (supervised) |
| 237 | 14764 | <code>Ġdrawn</code> | <code>&#x27; drawn&#x27;</code> | 1 | 14764 | assistant (supervised) |
| 252 | 264 | <code>Ġa</code> | <code>&#x27; a&#x27;</code> | 1 | 264 | assistant (supervised) |
| 253 | 10987 | <code>Ġwinning</code> | <code>&#x27; winning&#x27;</code> | 1 | 10987 | assistant (supervised) |
| 254 | 2309 | <code>Ġposition</code> | <code>&#x27; position&#x27;</code> | 1 | 2309 | assistant (supervised) |
| 255 | 151645 | <code>&lt;&#124;im_end&#124;&gt;</code> | <code>&#x27;&lt;&#124;im_end&#124;&gt;&#x27;</code> | 1 | 151645 | assistant (supervised) |
| 256 | 198 | <code>Ċ</code> | <code>&#x27;\n&#x27;</code> | 1 | 198 | assistant (supervised) |

### Long sequence handling

- [x] `saved_splits_have_zero_sequences_over_max_seq_length`
- [x] `tokenizer_apply_chat_template_explicit_truncation_exact_max_length`
- [x] `unbounded_encoding_handles_long_sequence`
- [x] `truncate_prompt_left_preserves_100_percent_of_response_labels`
- [x] `overlength_raise_policy_raises_value_error`
- [x] `overlength_return_none_policy_returns_none`

| Split | Rows | Min tokens | Mean tokens | Max tokens | Rows > 1024 |
|---|---:|---:|---:|---:|---:|
| train | 4,500 | 20 | 171.9 | 1018 | 0 |
| validation | 250 | 25 | 185.8 | 956 | 0 |
| test | 250 | 26 | 153.4 | 897 | 0 |

Synthetic long-context test (untruncated full length **7,406** tokens, supervised response **185** tokens, budget **1024**):
- Dataset policy drops over-length conversations **before** splitting (`drop_overlength_before_split`), so saved examples never lose assistant tokens.
- Defensive `encode_sft_example(..., on_overlength='truncate_prompt_left')` trims **only leading prompt tokens** down to 1024 tokens and retains all 185 supervised response tokens (verified by exact list equality against the untruncated suffix).
- If the supervised response alone exceeds `max_seq_length`, `truncate_prompt_left` raises `ValueError` rather than cutting assistant tokens (caller must filter the example).
- `on_overlength='raise'` raises `ValueError` and `'return_none'` returns `None` — over-length sequences never silently enter training.

## 5. Step 4.5 — Verify assistant-only loss masking

We do **not** assume `apply_chat_template` masks prompts automatically (it returns `input_ids` and `attention_mask` only; its assistant-token mask is all zeros without `{% generation %}` tags). Masking is explicit in `qwen3-text-finetuning/src/data/formatting.py`:

```python
assert input_ids[:prompt_len] == prompt_ids   # prefix check on token IDs
labels = [-100] * prompt_len + input_ids[prompt_len:]
```

Supervised tokens = assistant response tokens + `<|im_end|>` EOS + turn-ending newline. Prompt tokens, user boundary tokens and the empty `<think>` block are all `-100`.

### Exhaustive audit of all 5,000 saved rows

- [x] `lengths_equal_rows_all`
- [x] `attention_mask_all_ones_rows_all`
- [x] `prompt_tokens_masked_minus_100_all`
- [x] `supervised_labels_equal_input_ids_all`
- [x] `positive_supervised_tokens_all`
- [x] `token_ids_in_vocab_range_all`
- [x] `eos_token_supervised_all`
- [x] `no_sequence_exceeds_max_seq_length`
- [x] `user_message_rule_exact_all`
- [x] `chat_template_string_suffix_exact_all`
- [x] `supervised_label_decode_roundtrip_exact_all`

### Collator batch padding check (PASS)

- `SFTDataCollator` (subclass of `DataCollatorForSeq2Seq`) was given **full JSONL dicts** containing metadata columns (`messages`, `instruction`, etc.) and filtered them to `input_ids`, `attention_mask`, `labels` before tensorizing.
- Batch shape: `10 x 1018` (variable row lengths 27–1018).
- Padded `input_ids` use `pad_token_id=151643` (`<|endoftext|>`) with `attention_mask=0` and `labels=-100`; `pad_token_id != eos_token_id` (`151643 != 151645`), so padding is never confused with end-of-turn supervision.

### Actual training pipeline verification — Trainer + datasets + Qwen3ForCausalLM + LoRA (PASS)

Executed with a tiny RANDOM-WEIGHT Qwen3 architecture (hidden=64, layers=2) + PEFT LoRA on CPU to test the exact training data/masking/loss code path without fine-tuning real Qwen3-0.6B locally. Real training on cloud GPU will use the same JSONL files, SFTDataCollator and Trainer settings.

Pipeline wiring (identical to Phase 6 training design):
- `load_dataset("json", data_files="data/processed/train.jsonl", split="train")` loads the saved training file.
- `TrainingArguments(remove_unused_columns=False, use_cpu=True, seed=42, data_seed=42)` — `remove_unused_columns=False` is set in `configs/training.yaml` and required so pre-tokenized columns reach our collator.
- `Trainer(model=lora_model, args=args, train_dataset=ds, data_collator=make_data_collator(tokenizer), processing_class=tokenizer)` (uses `processing_class=`, not `tokenizer=`, per `transformers==5.27.1`).

| Check | Passed |
|---|---:|
| `hf_datasets_loads_saved_train_jsonl` | PASS |
| `remove_unused_columns_false_in_training_config` | PASS |
| `trainer_dataloader_batches_contain_only_input_ids_attention_mask_labels` | PASS |
| `dataloader_pad_positions_masked_and_attention_zero` | PASS |
| `dataloader_labels_match_saved_dataset_row_prompt_masking` | PASS |
| `hf_causal_lm_loss_is_finite` | PASS |
| `hf_loss_matches_manual_shifted_ce_ignore_index_minus_100` | PASS |
| `all_masked_minus_100_target_positions_have_exactly_zero_loss` | PASS |
| `supervised_target_positions_exist_and_have_finite_positive_loss` | PASS |
| `lora_b_initializes_to_zero` | PASS |
| `trainer_train_completes_two_cpu_steps_with_finite_loss` | PASS |
| `lora_adapter_weights_updated_by_supervised_loss` | PASS |

- Dataloader batch keys: `['attention_mask', 'input_ids', 'labels']`, shape `[4, 236]`, masked label positions `789`, supervised label positions `155`, zero-attention (padding) positions `493`.
- Loss decomposition proof: HF `model(**batch).loss = 11.932981` equals manual shifted cross-entropy with `ignore_index=-100` (`11.932982`) and equals mean loss over supervised target positions only (`11.932981`).
- Across 940 shifted target positions with `labels == -100`, maximum absolute loss contribution was **0.0** (exact zero); across 155 supervised target positions, loss is positive and finite.
- After `trainer.train()` for 2 steps on CPU (logged losses `[11.932981, 11.935471]`), LoRA adapter weights (`base_model.model.model.layers.0.self_attn.q_proj.lora_B.default.weight`) changed from initialized zeros at **512** parameter elements — proving assistant supervision produces real LoRA gradients and weight updates.

Note: `SFTDataCollator` also raises an error if a batch ever contains **zero** supervised tokens (preventing silent all-`-100` batches).

## 6. Step 4.6 — Split the dataset

Split ratios: **90% train / 5% validation / 5% test** (`{'train': 0.9, 'validation': 0.05, 'test': 0.05}`), fixed random seed **`42`** (`random.Random(seed)` for sampling and group allocation).

Stage-by-stage counts:

| Stage | Examples |
|---|---:|
| Raw Dolly snapshot | 15,011 |
| After Step 4.1 cleaning (incl. normalized exact dedup) | 14,994 |
| After near-duplicate cluster dedup (Jaccard >= 0.8) | 14,979 |
| After dropping conversations > 1024 tokens | 14,773 |
| Stratified curated subset (seed 42) | 5,000 |
| Training split (90%) | 4,500 |
| Validation split (5%) | 250 |
| Test split (5%, locked) | 250 |

Near-duplicate and grouping methodology:
- Before splitting, near-duplicate `(instruction, response)` pairs (word-4-gram shingle Jaccard >= 0.8) and identical normalized `(instruction, response)` pairs were clustered with union-find and reduced to 1 representative per cluster (earliest original row). Instructions alone were **never** used to delete distinct answers.
- For splitting, 4,959 leakage groups were built by unioning shared normalized instructions and near-duplicate instructions (Jaccard >= 0.8). Max group size: 18. No group spans multiple splits.
- Row order inside each JSONL split was shuffled with the fixed seed.

Split files:

| Split | File | Examples | Target ratio | Actual ratio | Locked |
|---|---|---:|---:|---:|---:|
| train | `data/processed/train.jsonl` | 4,500 | 0.90 | 0.9000 | False |
| validation | `data/processed/validation.jsonl` | 250 | 0.05 | 0.0500 | False |
| test | `data/processed/test.jsonl` | 250 | 0.05 | 0.0500 | True |

Per-category distribution across splits (stratification preserves all 8 categories):

| Category | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| `brainstorming` | 540 | 27 | 29 | 596 |
| `classification` | 652 | 39 | 31 | 722 |
| `closed_qa` | 528 | 26 | 25 | 579 |
| `creative_writing` | 217 | 12 | 7 | 236 |
| `general_qa` | 667 | 36 | 35 | 738 |
| `information_extraction` | 435 | 28 | 23 | 486 |
| `open_qa` | 1,119 | 60 | 83 | 1,262 |
| `summarization` | 342 | 22 | 17 | 381 |

Reproducibility: re-running `clean_dataset.py` → `prepare_splits.py` with seed 42 and the pinned raw snapshot SHA-256 reproduces identical splits.

## 7. Step 4.7 — Check data leakage (verified BEFORE saving)

All checks executed before writing split files; overall result: **True**.

- [x] No exact duplicate pairs across splits.
- [x] No known near-duplicate leakage (verified cross-split Jaccard >= 0.8 overlap = 0 on both `(instruction, response)` and instruction-only, and 0 shared normalized instructions).
- [x] Test set is separate (disjoint IDs, prompts and instruction+response pairs from train and validation).
- [x] Test set will not be used for training (`training.paths.train_file` points to `train.jsonl`; training batches come only from `train.jsonl`).
- [x] Test set will not be used for hyperparameter tuning (checkpoint/model selection uses `eval_loss` on `validation.jsonl` via `load_best_model_at_end`; hyperparameter/prompt/length tuning uses validation only).

| Check | Result |
|---|---:|
| `split_field_matches_container` | PASS |
| `no_within_split_duplicate_ids` | PASS |
| `no_within_split_exact_pair_duplicates` | PASS |
| `no_within_split_normalized_pair_duplicates` | PASS |
| `no_cross_split_duplicate_ids` | PASS |
| `no_cross_split_exact_duplicate_pairs` | PASS |
| `no_cross_split_normalized_duplicate_pairs` | PASS |
| `no_cross_split_exact_triple_duplicates` | PASS |
| `no_cross_split_normalized_triple_duplicates` | PASS |
| `no_cross_split_exact_instructions` | PASS |
| `no_cross_split_normalized_instructions` | PASS |
| `no_cross_split_near_duplicate_instruction_response` | PASS |
| `no_cross_split_near_duplicate_instructions` | PASS |
| `test_split_locked_flag_true` | PASS |
| `train_file_path_is_not_test_file_path` | PASS |
| `validation_file_path_is_not_test_file_path` | PASS |
| `model_selection_metric_is_validation_eval_loss` | PASS |

Cross-split near-duplicate `(instruction, response)` pairs at Jaccard >= 0.8: **0**.
Cross-split instruction-only near-duplicate pairs at Jaccard >= 0.8: **0**.

Test-set usage policy recorded in manifest:
- Train: LoRA supervised fine-tuning optimization (loss/backprop) ONLY.
- Validation: Validation loss for checkpoint selection (load_best_model_at_end on eval_loss), hyperparameter tuning and prompt/length decisions.
- Test: Final held-out evaluation ONLY (Phase 4 baseline comparison reference and Phase 7 one-time final comparison). Never used for training, gradient updates, model selection, prompt design, max_seq_length choice or hyperparameter tuning.

## 8. Step 4.8 — Saved processed datasets and manifest

```text
data/
├── raw/
│   └── databricks-dolly-15k.jsonl   (original Dolly snapshot, 15,011 rows)
├── interim/
│   ├── cleaned_dataset.jsonl          (Step 4.1 cleaned rows)
│   ├── cleaning_report.json           (per-rule drop counts & normalization stats)
│   └── verification_report.json       (Step 4.4 & 4.5 verification details)
└── processed/
    ├── train.jsonl                    (4,500 rows)
    ├── validation.jsonl               (250 rows)
    ├── test.jsonl                     (250 rows, locked)
    └── data_manifest.json             (download + cleaning + split + template + tokenization manifest)
```

`data_manifest.json` records every required item (plus preserves all Phase 2 download metadata keys):

| Requirement | Manifest field(s) |
|---|---|
| Original dataset source | `dataset_name`, `raw_file`, `raw_sha256`, `license`, `attribution`, `downloaded_at_utc` |
| Dataset revision | `requested_revision`, `resolved_revision` (pinned commit SHA), `load_revision` |
| Random seed | `seed` / `random_seed` (42) |
| Filtering rules | `filtering_rules` (R01–R08, S01–S03 with descriptions, parameters, input/dropped/remaining counts) and `cleaning_rules_documentation` |
| Number of examples in each split | `split_counts` (`train=4500`, `validation=250`, `test=250`) and `splits.<name>.num_examples` |
| Chat template decisions | `chat_template_decisions` (template source/SHA, `enable_thinking=false`, context format, `apply_chat_template` calls, loss masking spec, manual special tokens=false) |
| Tokenization settings | `tokenization_settings` (tokenizer name/class/revision, vocab size, eos/pad token IDs, `max_seq_length=1024`, over-length policy, dynamic padding, per-split token stats) |
| Processing date | `processing_date` (YYYY-MM-DD) and `processed_at_utc` (ISO-8601 UTC timestamp) |

Additional manifest fields: `leakage_checks`, `subset_selection`, `split_grouping`, `verification` (links verification results and hashes), `package_versions`.

### Processed JSONL row schema

Each row contains:
- `id`, `split`, `category`
- `instruction`, `context`, `response` (cleaned text, content unmodified)
- `user_message`, `messages` (`[user, assistant]` role/content list for evaluation / re-rendering)
- `input_ids`, `attention_mask`, `labels` (pre-verified assistant-only supervision; directly usable by `Trainer` + `SFTDataCollator` without re-tokenization skew)
- `prompt_token_count`, `supervised_token_count`, `sequence_token_count` (audit metadata)

### Reproduce all steps

```powershell
.venv\Scripts\python.exe -m src.data.clean_dataset
.venv\Scripts\python.exe -m src.data.prepare_splits
.venv\Scripts\python.exe -m src.data.verify_preprocessing
```

Overall verification status: **ALL CHECKS PASSED**.
