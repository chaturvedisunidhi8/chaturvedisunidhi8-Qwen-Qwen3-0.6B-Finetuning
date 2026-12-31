# Dataset Report — Databricks Dolly 15K (Phase 2)

## 1. Dataset overview

- **Purpose:** English instruction-following corpus used as the SFT data source for `Qwen/Qwen3-0.6B` LoRA fine-tuning.
- **Content:** Human-written instructions paired with contexts (when needed) and responses, tagged with a task category.
- **License:** CC BY-SA 3.0. Credit **Databricks** and **Wikipedia** (source attribution); share-alike applies to redistributed derived data.
- **Artifacts:**
  - Raw snapshot: `data/raw/databricks-dolly-15k.jsonl` (JSONL, UTF-8, one record per line; Git-ignored)
  - Download metadata: `data/processed/data_manifest.json` (resolved revision, SHA-256, row/column counts)
  - Analysis statistics: `data/processed/dataset_stats.json` (token lengths, duplicate analysis)
  - Exploration notebook: `notebooks/dataset_exploration.ipynb` (executed, includes histograms and example inspection)
  - Scripts: `python -m src.data.download_dataset`, `python -m src.data.analyze_dataset`

## 2. Dataset source and revision

| Field | Value |
|---|---|
| Hugging Face dataset ID | `databricks/databricks-dolly-15k` |
| Requested revision (`configs/data.yaml`) | `main` |
| Resolved commit SHA | `bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a` (load pinned to this SHA) |
| Raw file SHA-256 | `672e0a62964d4bda9f8fa9a7d4c13632f864fcb923f7b3d971272ee283b875d9` |
| Downloaded at (UTC) | `2026-12-28T16:32:24.604998+00:00` |
| Split loaded | `train` (only split in this dataset) |

Pinning the resolved SHA makes the raw snapshot reproducible; `data/processed/data_manifest.json` records the resolved revision for later phases.

## 3. Total examples

**15,011** examples, **4** columns, no separate validation/test splits provided by the source.

## 4. Column descriptions

| Column | Type | Description | Populated rows |
|---|---|---|---|
| `instruction` | string | Task or question posed by the user | 15,011 (100%) |
| `context` | string | Supporting reference passage; empty for categories that do not need it | 4,467 (29.76%) |
| `response` | string | Human-written target answer / output | 15,011 (100%) |
| `category` | string | Task label (snake_case) | 15,011 (100%) |

Context is strictly category-structured: `closed_qa` (1,773), `information_extraction` (1,506) and `summarization` (1,188) always include context (4,467 total); the other five categories never do.

## 5. Category distribution

This revision has **8** snake_case categories (there is no explicit `generation` or `other` label; `general_qa` and `creative_writing` cover most generation-style tasks).

| Category | Count | Share |
|---|---:|---:|
| `open_qa` | 3,742 | 24.93% |
| `general_qa` | 2,191 | 14.60% |
| `classification` | 2,136 | 14.23% |
| `closed_qa` | 1,773 | 11.81% |
| `brainstorming` | 1,766 | 11.76% |
| `information_extraction` | 1,506 | 10.03% |
| `summarization` | 1,188 | 7.91% |
| `creative_writing` | 709 | 4.72% |
| **Total** | **15,011** | **100%** |

The largest category is ~5.3× the smallest, so Phase 3 should use stratified sampling for the 3,000–5,000 curated subset. A bar chart is embedded in `notebooks/dataset_exploration.ipynb` (Step 3.3).

## 6. Missing values

| Column | Missing (`null` / `NaN`) | Share |
|---|---:|---:|
| `instruction` | 0 | 0.00% |
| `context` | 0 | 0.00% |
| `response` | 0 | 0.00% |
| `category` | 0 | 0.00% |

`context` uses empty strings rather than `null` for the 10,544 rows without a passage; it is treated as absent when blank/whitespace-only.

## 7. Empty records

| Check | Count |
|---|---:|
| Empty / whitespace-only `instruction` | 0 |
| Empty / whitespace-only `response` | 0 |
| `instruction` shorter than config `min_instruction_chars` (3) | 0 |
| `response` shorter than config `min_response_chars` (1) | 0 |

Short but valid responses exist (e.g. `5`, `No`, `22`, `Tope`) and must **not** be removed as "empty".

## 8. Token length statistics

Computed with the official `Qwen/Qwen3-0.6B` tokenizer (`tokenizer_name` in `configs/data.yaml`) and the Qwen3 chat template with `enable_thinking: false`. `prompt` = user message (`instruction` + optional `\n\nContext:\n...`) + generation prompt; `conversation` = `prompt` + response + `<|im_end|>`.

| Field | Mean | Median | p90 | p95 | p99 | Max | Total tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| `instruction` | 16.66 | 12 | 29 | 38 | 69 | 8,317 | 250,113 |
| `context` | 80.77 | 0 | 250 | 385 | 893.2 | 5,842 | 1,212,365 |
| `response` | 79.93 | 45 | 173 | 258.5 | 583 | 5,447 | 1,199,809 |
| `prompt` | 110.08 | 28 | 282 | 423 | 919.8 | 8,329 | 1,652,385 |
| `conversation` | 192.01 | 117 | 400 | 571 | 1,188.5 | 8,609 | 2,882,216 |

Rows exceeding candidate `max_seq_length` values:

| Field | > 512 | > 768 | > 1,024 | > 1,536 | > 2,048 |
|---|---:|---:|---:|---:|---:|
| `response` | 191 | 72 | 30 | 15 | 4 |
| `prompt` | 528 | 207 | 123 | 51 | 25 |
| `conversation` | 952 | 389 | **209** | 81 | 33 |

Histograms for `instruction`, `context`, `response` and `conversation` (with p95 and 1024-token markers) are in `notebooks/dataset_exploration.ipynb` (Step 3.5).

**Implication for `max_seq_length`:** the provisional `1024` covers ~98.6% of full conversations, but 209 rows (1.39%) exceed it and 30 responses alone exceed 1024 tokens — truncating those would cut off answer content. Alternatives: (a) keep `max_seq_length: 1024` and drop/relocate over-length rows **before** splitting (recommended for the 3,000–5,000 curated subset), or (b) raise to `1536` (81 rows over) or `2048` (33 rows over) if long contexts are desired. Log exact truncation/drop counts in Phase 3.

## 9. Duplicate analysis

Method: exact string matching for single fields and pairs/triples, plus normalized matching (lowercase, punctuation removed, whitespace collapsed) and near-duplicate detection using word-4-gram shingle Jaccard ≥ 0.8 on normalized `instruction + response` (inverted index, `max_df=100`, minimum 2 shared shingles). Connected-component clustering combines exact normalized pairs and near-duplicate edges.

| Check | Extra duplicate rows (beyond first) | Unique values |
|---|---:|---:|
| Exact `instruction` | 232 (381 rows total involved) | 14,779 |
| Exact `response` | 71 | 14,940 |
| Exact `(instruction, response)` pair | 15 | 14,996 |
| Exact `(instruction, context, response)` record | 15 | 14,996 |
| Normalized `instruction` | 266 | — |
| Normalized `response` | 83 | — |
| Normalized `(instruction, response)` pair | 17 | — |
| Normalized `(instruction, context, response)` record | 17 | — |

Near-duplicates: **33** instruction+response pairs (63 rows) at Jaccard ≥ 0.8; **1,403** instruction-only near-duplicate pairs (403 rows, mostly distinct tasks with similar wording); **31** duplicate/near-duplicate clusters containing **32** estimated redundant rows.

Examples include exact duplicates with conflicting category labels (e.g. `What books would you recommend someone read to improve their general knowledge of the world?` appears as `creative_writing` and `open_qa` with identical responses) and near-duplicate responses to the same prompt differing by a phrase.

**Leakage rule:** deduplicate **before** splitting; keep all members of each exact/near-duplicate cluster in the same split so no duplicate crosses train/validation/test.

## 10. Data quality observations

Manual inspection of 2 seeded examples per category plus targeted spot checks (notebook Step 3.4):

- **Generally sound:** classification outputs are clear labels (`Tope`; `Gudok is string, Cantaro is percussion.`), closed_qa answers are usually grounded in context, and summaries are relevant.
- **Incorrect / dubious responses:** e.g. `Why can camels survive for long without water?` → "Camels use the fat in their humps to keep them filled with energy and hydration…" repeats the common misconception about water storage in humps.
- **Incomplete or vague instructions:** `Why mobile is bad for human`, `how many limbs are in yoga` (ambiguous).
- **Short valid outputs:** `5`, `No`, `22`, `Tope` are legitimate answers — formatting alone is not a reason to delete.
- **Noisy category labels:** a 27k-character Wikipedia-context `What is a console war in video games?` is labeled `summarization`; a chess stalemate question is labeled `information_extraction`; a persuasive paragraph prompt is labeled `creative_writing`. Also, exact duplicate rows sometimes carry different category labels.
- **Context artifacts:** 4 contexts contain scraped Wikipedia chrome (`From Wikipedia, the free encyclopedia`); some contexts are very long raw article excerpts (up to 5,842 tokens). 4 rows in total contain U+FFFD replacement characters (3 contexts, 1 response) from upstream encoding.
- **Typos / grammar:** e.g. `necklack` in a brainstorming response; inconsistent capitalization and punctuation throughout.
- **No malformed records:** all 15,011 lines parse as JSON with the exact 4 expected string columns; no empty instructions or outputs.

## 11. Dataset limitations

- **Crowd-sourced noise:** factual errors, unsupported claims, typos and ambiguous instructions exist; the model may inherit them.
- **Category label noise:** labels are inconsistent with actual task behavior in some rows and cannot be treated as ground-truth task routing.
- **Wikipedia-derived content:** context passages and some responses reflect Wikipedia coverage and its biases/time snapshot; attribution (Databricks + Wikipedia, CC BY-SA 3.0) is required for redistributed derivatives.
- **Length outliers:** a small tail of very long rows (8,609 tokens max) makes truncation or exclusion necessary for a 1024-token training budget.
- **Duplicates and near-duplicates:** ~32 redundant rows plus 381 rows sharing instructions; naive splitting without cluster-level dedup risks train/test leakage.
- **No built-in splits and no provenance per row:** no validation/test holdout, no quality ratings, and no per-example source URL.
- **Factual reliability:** not suitable for high-stakes or fact-critical uses; evaluation must check for unsupported claims and regressions.

## 12. Proposed cleaning rules (for Phase 3)

Conservative, logged with exact drop counts in `data_manifest.json`:

1. **Whitespace normalization:** strip outer whitespace on `instruction`, `context`, `response`, `category`; preserve meaningful inner newlines/indentation (`collapse_inner_whitespace: false` in `configs/data.yaml`).
2. **Empty/short field filters:** drop rows with empty instruction, empty response, `len(instruction.strip()) < 3`, or `len(response.strip()) < 1` (0 rows expected to be dropped).
3. **Exact + normalized dedup:** deduplicate on normalized `(instruction, context, response)`; keep the first representative per group (≥15 exact, ≥17 normalized redundant rows).
4. **Near-duplicate clustering:** union normalized-exact and shingle-Jaccard ≥ 0.8 `(instruction, response)` pairs into connected components; keep one representative per cluster (~32 redundant rows). **Never** deduplicate on `instruction` alone.
5. **Leakage-safe splitting:** split by cluster (not by row) using seed 42 and 90/5/5 ratios with the test split locked, after deduplication.
6. **Length handling:** with `max_seq_length: 1024`, drop or hold out the 209 rows whose full conversation exceeds 1024 tokens (or switch to 1536/2048), and log per-field truncation counts; ensure assistant responses are not truncated mid-answer.
7. **Stratified curated subset:** sample up to 5,000 examples stratified by category (and context/no-context) to keep all 8 categories represented while respecting the 3,000–5,000 curated guidance.
8. **Keep format diversity:** do not delete short answers, bullet lists, code blocks or unusual formats solely because they differ from a template; review quality issues (factual errors, malformed Wikipedia chrome) only via targeted, logged rules.
9. **Chat formatting:** user message = `instruction` (plus `\n\nContext:\n{context}` when context is non-empty), Qwen3 chat template with `enable_thinking: false`, assistant-only loss (prompt tokens masked with `-100`).
