# Qwen3-0.6B Text Model Fine-Tuning (LoRA SFT)

Reproducible English instruction-following fine-tune of **`Qwen/Qwen3-0.6B`** on a curated subset of **`databricks/databricks-dolly-15k`** using **LoRA + Supervised Fine-Tuning (SFT)**.

- **Text only.** Image/VLM fine-tuning is explicitly out of scope.
- **Local laptop (Windows, CPU-only):** coding, data download/inspection, preprocessing, configuration and lightweight CPU tests. **Never run full fine-tuning on this CPU.**
- **Cloud GPU:** Google Colab free tier (NVIDIA T4 16 GB, FP16), with Kaggle Notebooks (T4) as fallback.

---

## 1. Current progress

| Phase | Status | Main artifacts |
|---|---|---|
| Phase 0 — Discovery & technical verification | Done | `technical_decision.md` |
| Phase 1 — Local environment & repository setup | **Complete (awaiting Phase 1 review)** | `.venv/`, `requirements*.txt`, `configs/*.yaml`, `.gitignore`, `.env.example`, `qwen3-text-finetuning/scripts/check_environment.py`, `qwen3-text-finetuning/tests/`, `README.md` |
| Phase 2 — Dataset download, exploration & audit | Done | `qwen3-text-finetuning/src/data/download_dataset.py`, `notebooks/dataset_exploration.ipynb`, `data/processed/data_manifest.json` |
| Phase 3 — Cleaning, chat formatting & splits (course Phase 4, Steps 4.1–4.8) | **Done** | `qwen3-text-finetuning/src/data/clean_dataset.py`, `qwen3-text-finetuning/src/data/formatting.py`, `qwen3-text-finetuning/src/data/prepare_splits.py`, `qwen3-text-finetuning/src/data/verify_preprocessing.py`, `data/processed/{train,validation,test}.jsonl`, `data/processed/data_manifest.json`, `qwen3-text-finetuning/reports/data_preparation_report.md` |
| Phase 4 — Base-model baseline evaluation | Not started | — |
| Phase 5 — Cloud GPU setup & smoke test | Not started | — |
| Phase 6 — LoRA supervised fine-tuning | Not started | — |
| Phase 7 — Fine-tuned evaluation & comparison | Not started | — |
| Phase 8 — Packaging, inference & optional deployment | Not started | — |
| Phase 9 — Documentation & final handoff | Not started | — |

Data cleaning, chat formatting, tokenization/masking verification and split preparation are implemented and tested. Training (`qwen3-text-finetuning/src/training/train.py`), baseline/fine-tuned evaluation (`qwen3-text-finetuning/src/evaluation/`) and chat inference (`qwen3-text-finetuning/src/inference/chat.py`) scripts remain intentional non-training placeholders that exit immediately with a `"scheduled for Phase ..."` message.

> **Phase numbering note:** the course's **Phase 4, Steps 4.1–4.8** (cleaning → saved processed splits) corresponds to **Phase 3 — Cleaning, chat formatting & splits** in this repository's phase table. Repository Phase 4 here is base-model evaluation (`qwen3-text-finetuning/reports/baseline_report.md`).

---

## 2. Licenses and usage obligations

- **Base model (`Qwen/Qwen3-0.6B`):** Apache 2.0. Always preserve the base model unchanged; train and store LoRA adapters separately.
- **Dataset (`databricks/databricks-dolly-15k`):** CC BY-SA 3.0.
  - Credit **Databricks** and **Wikipedia** (source attribution) whenever sharing data or derived artifacts.
  - Material adapted from Dolly and redistributed to others (cleaned subsets, derived datasets) must carry **share-alike (CC BY-SA 3.0)** obligations.
  - Review current dataset/model cards and seek legal review before commercial use or public redistribution of model artifacts.
- Raw and processed datasets are **not committed to Git** (`data/raw`, `data/interim`, `data/processed/*` ignored, except small JSON manifests/stats).

---

## 3. Verified software stack (installed and tested locally)

Installed on **Python 3.12.10 (Windows 10/11 x64)** and pinned in `requirements.txt`:

| Package | Version | Role |
|---|---|---|
| `torch` | `2.9.1` (CPU wheel locally: `2.9.1+cpu`) | Tensor backend |
| `transformers` | `5.27.1` | Model, tokenizer, `Trainer` / `TrainingArguments` |
| `datasets` | `5.2.0` | Dataset loading and processing |
| `tokenizers` | `0.23.3` | Tokenization backend (version band required by `transformers 5.27.1`) |
| `peft` | `0.22.0` | LoRA adapter training/loading |
| `accelerate` | `1.16.0` | Device/distributed and precision handling |
| `huggingface-hub` | `2.8.0` | Hub downloads (compatible with both `transformers 5.27.1` and `datasets 5.2.0`) |
| `evaluate` | `0.4.6` | Evaluation metric interface |
| `safetensors` | `0.8.0` | Safe adapter checkpoint serialization |
| `PyYAML` | `6.0.5` | Config loading |
| `tensorboard` | `2.22.0` | Local training curve logging (`report_to: ["tensorboard"]`) |
| `pytest` | `9.2.0` | Tests |
| `ipykernel`, `nbformat`, `nbclient` | `7.4.0`, `5.11.1`, `0.11.0` | Run and validate notebooks in VS Code |
| `numpy`, `pandas`, `matplotlib` | `2.5.5`, `3.1.2`, `3.11.2` | Data inspection and plots |

`pip check` reports **no broken requirements**.

### Trainer route decision (verified, not guessed)

We use **Transformers `Trainer` + PEFT** (not TRL `SFTTrainer`) for these verified reasons:
1. The official Qwen3 chat template does **not** contain `{% generation %}` markers, so tag-based assistant-only masking is unavailable without editing the template.
2. With `enable_thinking=False`, `apply_chat_template(..., add_generation_prompt=True, tokenize=False)` produces a string **and** token sequence that is an exact prefix of the full conversation (`add_generation_prompt=False`). Prompt tokens can therefore be masked with `-100` deterministically and verified by inspecting `input_ids` and `labels`.
3. TRL's API changes frequently; explicit preprocessing + our `SFTDataCollator` (a `DataCollatorForSeq2Seq` subclass that strips metadata columns like `messages`/`instruction` before tensorizing) keeps masking logic transparent and unit-testable.

### `transformers==5.27.1` specifics verified during Phase 1 (important for Phases 3–8)

- `Trainer` takes **`processing_class=tokenizer`**, not `tokenizer=...` (verified by running a tiny random-weight Qwen3 + LoRA `Trainer` on CPU, evaluating, saving and reloading an adapter).
- `TrainingArguments` uses **`eval_strategy`** (not `evaluation_strategy`) and **`warmup_steps`** (`warmup_ratio` is **not** accepted in 5.27.1). `overwrite_output_dir` is also removed in 5.27.1 — use a fresh `output_dir` per experiment (e.g. `outputs/lora-run-02`). All 26 keys in `configs/training.yaml` are checked against the installed `TrainingArguments` signature by `qwen3-text-finetuning/tests/test_phase1_setup.py`.
- `tokenizer.apply_chat_template(..., tokenize=True)` returns a **`BatchEncoding`** (`{"input_ids": [...], "attention_mask": [...]}`), **not** a plain list of ints. Use either `["input_ids"]` or `tokenize=False` followed by `tokenizer(text, add_special_tokens=False)["input_ids"]`. Both `full` and `prompt` prefix token IDs were verified to match exactly (25 prompt tokens, 32 full tokens on a sample; target = response + `<|im_end|>` + newline).
- Verified Qwen3 LoRA target modules: `q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`. Never include `lm_head` or `embed_tokens` (tied embeddings, vocab size 151,936).
- Token IDs: `eos_token` = `<|im_end|>` (`151645`), `pad_token` = `<|endoftext|>` (`151643`).
- Windows default console encoding (`cp1252`) fails when printing BPE token strings such as `Ġ`. Project entry scripts reconfigure stdout to UTF-8 (`sys.stdout.reconfigure(encoding="utf-8")`).
- Hugging Face Hub warns on Windows when symlinks are unavailable (Developer Mode off). Caching still works normally.

---

## 4. Repository layout

```text
Model_Fintuning/
├── README.md
├── technical_decision.md          # Phase 0 decisions and cloud plan
├── requirements.txt               # Local CPU pinned dependencies (incl. torch==2.9.1)
├── requirements-colab.txt         # Colab GPU pinned deps (excludes torch to preserve Colab CUDA build)
├── pytest.ini
├── .gitignore
├── .env.example
├── configs/
│   ├── data.yaml                  # Dataset ID, seed, cleaning, context format, split ratios, max_seq_length
│   ├── lora.yaml                  # LoRA rank/alpha/dropout and verified target modules
│   └── training.yaml              # Model ID, Trainer hyperparameters, precision, generation & eval settings
├── data/
│   ├── raw/                       # Downloaded raw snapshots (Git-ignored)
│   ├── processed/                 # train/validation/test JSONL (Git-ignored; manifest/stats JSON allowed)
│   └── test/                      # Held-out test artifacts (Git-ignored)
├── notebooks/
│   ├── dataset_exploration.ipynb  # Phase 2 exploration notebook (executed)
│   ├── colab_t4_setup.ipynb       # Phases 4-7 Colab T4 GPU runtime/dependency/Drive setup
│   ├── evaluation/                # evaluate_base.ipynb, evaluate_finetuned.ipynb, compare_models.ipynb
│   ├── training/                  # train_lora.ipynb
│   └── inference/                 # inference.ipynb
├── outputs/
│   ├── evaluation/                # Evaluation outputs (Git-ignored)
│   ├── predictions/               # Predictions (Git-ignored)
│   └── logs/                      # TensorBoard / training logs (Git-ignored)
├── models/
│   └── lora_adapter/              # Saved LoRA adapters (Git-ignored)
└── qwen3-text-finetuning/
    ├── reports/                   # Human-readable Markdown reports (generated in Phases 2, 3, 4, 7)
    ├── scripts/
    │   └── check_environment.py   # Phase 1 environment/version/structure/Git safety diagnostic
    ├── src/
    │   ├── __init__.py
    │   ├── config_utils.py        # Shared YAML loader and path resolver
    │   ├── data/                  # download_dataset.py, analyze_dataset.py (Phase 2); clean_dataset.py, formatting.py, prepare_splits.py, verify_preprocessing.py (Phase 3)
    │   ├── training/              # Phase 5-6 train.py (placeholder; cloud GPU only)
    │   ├── evaluation/            # Phase 4/7 scripts (placeholders)
    │   └── inference/             # Phase 8 chat.py (placeholder)
    └── tests/
        ├── test_phase1_setup.py       # Config, TrainingArguments API, .gitignore and placeholder tests
        ├── test_phase2_dataset.py     # Raw snapshot, manifest and exploration report tests
        └── test_data_preparation.py   # Cleaning, formatting, masking, collator, split & artifact tests
```

---

## 5. Local setup and usage (Windows PowerShell)

### 5.1 Virtual environment (already created in this workspace)

The `.venv` directory is at the repository root and already has `requirements.txt` installed.

To run Python tools **without activating** (works even if PowerShell blocks activation scripts):

```powershell
.venv\Scripts\python.exe --version
```

Or activate for your current PowerShell session:

```powershell
# If activation is blocked by execution policy, run once for this session:
# Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.venv\Scripts\Activate.ps1
```

To recreate the environment from scratch on another Windows machine:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

> On Windows, PyPI serves the CPU-only `torch==2.9.1` wheel, so no multi-GB CUDA runtime is installed locally. Exact pin installation may take 5–10 minutes on a slow connection; if a shell times out during the first install, simply rerun the same `pip install` command (downloaded wheels are cached).

### 5.2 Run the environment diagnostic (Phase 1 gate)

```powershell
.venv\Scripts\python.exe qwen3-text-finetuning\scripts\check_environment.py
```

This checks: virtual environment usage, imports and versions of all core packages, a PyTorch CPU tensor operation, CUDA/GPU status, folder structure, YAML config loading, `TrainingArguments` parameter names, and Git safety (`.env` ignored, no large/secret files tracked).

### 5.3 Run tests

```powershell
.venv\Scripts\python.exe -m pytest -v
```

### 5.4 VS Code notebook kernel

Open VS Code, install the Microsoft **Python** and **Jupyter** extensions, and select the interpreter `.\.venv\Scripts\python.exe` as the kernel for notebooks (`ipykernel` is already installed).

### 5.5 Run data preparation and verification (repo Phase 3 / course Steps 4.1–4.8)

Run from the repository root using the `.venv` interpreter (CPU-friendly; takes well under a minute; no model weights are downloaded):

```powershell
$env:PYTHONPATH = "qwen3-text-finetuning"
.venv\Scripts\python.exe -m src.data.clean_dataset          # Step 4.1: clean raw Dolly -> interim JSONL + cleaning report
.venv\Scripts\python.exe -m src.data.prepare_splits         # Steps 4.2/4.3/4.6/4.7/4.8: dedup, length filter, group split, leakage checks, JSONLs + manifest
.venv\Scripts\python.exe -m src.data.verify_preprocessing   # Steps 4.4/4.5: verify saved token IDs, masks, collator & tiny-LoRA Trainer loss path
```

Stage counts produced with seed `42` and `max_seq_length: 1024`:

| Stage | Rows |
|---|---:|
| Raw snapshot (`data/raw/databricks-dolly-15k.jsonl`) | 15,011 |
| After Step 4.1 cleaning (`data/interim/cleaned_dataset.jsonl`; 17 normalized-triple duplicates removed; 1,350 rows whitespace-normalized) | 14,994 |
| After `(instruction, response)` near-duplicate cluster dedup (Jaccard >= 0.8; keeps 1 per cluster, never dedups on instruction alone) | 14,979 |
| After dropping full conversations over `max_seq_length=1024` (dropped whole examples, **never** truncated assistant answers) | 14,773 |
| Stratified curated subset across all 8 categories | 5,000 |
| Final splits (`data/processed/train.jsonl`, `validation.jsonl`, `test.jsonl`) | **4,500 / 250 / 250** |

- **Cleaning guarantee:** only documented whitespace hygiene + rule-based quality filters run. Responses are never paraphrased, fact-corrected or stylistically rewritten; short valid answers (`"5"`, `"No"`), code indentation and list line breaks are preserved.
- **User message format (Step 4.2):** non-empty context → `"{instruction}\n\nAdditional context:\n{context}"`; empty/blank context → `"{instruction}"`. Assistant content is the original response. (Phase 2 exploration files used a provisional `Context:` label; final training/eval data uses `Additional context:` everywhere via `configs/data.yaml`.)
- **Chat template & masking (Steps 4.3–4.5):** `tokenizer.apply_chat_template(..., enable_thinking=False, tokenize=True, return_dict=True)` with `add_generation_prompt=True` for the prompt and `False` for the full conversation. Prompt token IDs are asserted to be an exact prefix of full token IDs and masked with `-100`; labels supervise `response + <|im_end|> + "\n"` (closing turn tokens included). `SFTDataCollator` pads dynamically per batch (`input_ids` → `pad_token_id`, `attention_mask` → `0`, `labels` → `-100`) and drops metadata keys.
- **Over-length handling:** saved splits contain **0** sequences over 1,024 tokens and **0** truncated responses. Defensive runtime policies exist in `encode_sft_example` for callers (`"raise"`, `"return_none"`, `"truncate_prompt_left"` — prompt-only left trimming, which raises `ValueError` if the response tail alone exceeds the budget).
- **Verification evidence:** all 5,000 saved rows passed exhaustive label/mask and verbatim decode-roundtrip checks, 10 representative examples were inspected in detail (covering all 8 categories), and a tiny random-weight Qwen3 + LoRA `Trainer` run on CPU proved HF causal-LM loss equals manual shifted cross-entropy over `labels != -100` (zero contribution from `-100` positions) and updates LoRA adapter weights. Full details and a token-level boundary table are in `qwen3-text-finetuning/reports/data_preparation_report.md` and `data/interim/verification_report.json`.
- **Phase 6 training contract (cloud GPU only):** load the pre-tokenized `train.jsonl` and `validation.jsonl` (never `test.jsonl`) via `datasets.load_dataset("json", ...)`, keep `remove_unused_columns: false` (already in `configs/training.yaml`), and instantiate `Trainer(..., processing_class=tokenizer, data_collator=make_data_collator(tokenizer))` from `qwen3-text-finetuning/src/data/formatting.py` so training uses the exact verified masks without re-tokenization drift. On cloud GPU enable `fp16: true` and `use_cpu: false` for the T4 run.

---

## 6. Configuration files

- **`configs/data.yaml`** — `databricks/databricks-dolly-15k`, seed `42`, curated subset target `5000` examples, `90/5/5` train/validation/test ratios, locked test flag (`test_split_locked: true`), user message format (`instruction` + optional `\n\nAdditional context:\n{context}`), `enable_thinking: false`, `assistant_only_loss: true` (`-100` prompt mask), `max_seq_length: 1024` with `overlength_policy: drop_overlength_before_split` (no mid-response truncation in saved data), conservative `cleaning` rules (`collapse_inner_whitespace: false`, `min_instruction_chars: 3`, `min_response_chars: 1`, `remove_exact_duplicates: true` on normalized triple), `near_duplicate_dedup` and `split_grouping` (leakage prevention before splitting).
- **`configs/lora.yaml`** — `r=8`, `lora_alpha=16`, `lora_dropout=0.05`, `bias="none"`, `task_type="CAUSAL_LM"` and the seven verified linear projection target modules.
 - **`configs/training.yaml`** — model ID `Qwen/Qwen3-0.6B`, micro-batch `2`, gradient accumulation `8` (effective batch `16`), learning rate `1e-4`, `cosine` schedule, `warmup_steps: 10`, `1` epoch, gradient checkpointing, evaluation/checkpoint at epoch end with `load_best_model_at_end: true` on `eval_loss`. Local defaults set `fp16: false`, `bf16: false`, `use_cpu: true`. Generation defaults are deterministic (`do_sample: false`, `max_new_tokens: 256`, `enable_thinking: false`) and will be identical for baseline and fine-tuned runs.
 - **`configs/training_colab.yaml`** — same settings for Colab's T4 GPU runtime (`fp16: true`, `bf16: false`, `use_cpu: false`), with `output_dir` and `best_adapter_dir` under `/content/drive/MyDrive/Model_Fintuning/outputs/lora-run-01` for persistent checkpoints.

---

## 7. Secrets handling

- Never put Hugging Face tokens or cloud credentials in code, notebooks, YAML configs, or Git.
- Public models/datasets used here download without a token.
- If higher rate limits are needed, set a token only for your current terminal session:
  ```powershell
  $env:HF_TOKEN = "hf_your_token_here"
  ```
- `.env` is listed in `.gitignore`; `.env.example` contains blank placeholders only. `qwen3-text-finetuning/scripts/check_environment.py` fails if `.env` is tracked or not ignored.

---

## 8. Cloud GPU workflow (for Phases 4–7, not run locally)

Primary route (from Phase 0): **Google Colab free tier, T4 16 GB**. Fallback: **Kaggle Notebooks (T4)**.

1. Copy into the Colab session or Google Drive: `configs/`, `qwen3-text-finetuning/`, `notebooks/`, `requirements-colab.txt`, and the **gitignored** `data/processed/{train,validation,test}.jsonl` from your local machine (the repo has no commits/remote yet, so cloning is not enough). Store notebooks and checkpoints in **Google Drive**; Colab's local disk is temporary and wiped when the runtime disconnects. Run `notebooks/colab_t4_setup.ipynb` first to check all required files.
   - **Phase 4:** open `notebooks/evaluation/evaluate_base.ipynb` (default **Python 3** kernel + **T4 GPU**), which invokes `python -m src.evaluation.evaluate_base --config configs/training.yaml` and writes `outputs/evaluation/baseline_outputs.jsonl`.
2. Use Colab's default **Python 3** kernel and select runtime type **T4 GPU** (`Runtime -> Change runtime type -> T4 GPU`). Run `notebooks/colab_t4_setup.ipynb` first to verify the GPU:
   ```python
   import torch
   print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))
   ```
3. Install pinned libraries from **`requirements-colab.txt`** rather than overwriting Colab's CUDA-matched `torch` build:
   ```python
   # In a Colab cell (after uploading/cloning the repo so requirements-colab.txt is present):
   # !pip install -q -r requirements-colab.txt
   ```
   Colab's preinstalled PyTorch must satisfy `torch>=2.6.0` (required by `accelerate==1.16.0`). Only install a specific CUDA `torch` wheel if Colab's build is older than `2.6.0` or incompatible, and re-check `torch.cuda.is_available()` afterwards. Restart the Colab runtime after installing packages.
4. Precision and batching on **T4**: use **`configs/training_colab.yaml`** (`fp16: true`, `bf16: false`, `use_cpu: false`) because T4 (Turing) lacks native BF16; it also points `output_dir`/`best_adapter_dir` into Google Drive. Effective batch `16` = micro-batch `2` × gradient accumulation `8`; adjust micro-batch only if the Phase 5 smoke test shows safe VRAM headroom.
5. Standard **LoRA (not QLoRA)** is the default. For a 0.6B model on a 16 GB T4, FP16 LoRA with gradient checkpointing is simpler and avoids bitsandbytes/Windows-vs-Linux compatibility issues. Revisit QLoRA only if smoke-test VRAM measurements show it is needed.
6. **Phase 5 gate before full training:** run a tiny smoke test, verify forward/backward loss is finite, monitor VRAM and throughput, save a checkpoint to persistent Drive storage, and reload it.

---

## 9. Reproducibility and data-leakage rules

- Fixed seed `42` (`seed` and `data_seed` in `configs/training.yaml`, `seed` in `configs/data.yaml`). Exact bit-for-bit determinism across GPUs/library versions is not guaranteed.
- Deduplicate (and check near-duplicates) **before** splitting so related examples cannot cross train/validation/test boundaries. Implemented both ways: near-duplicate `(instruction, response)` clusters (Jaccard >= 0.8) are deduplicated before sampling, and splitting assigns whole groups (shared normalized instruction or instruction Jaccard >= 0.8) to a single split.
- Curated subset: `5,000` stratified examples split into exact `4,500 / 250 / 250` (90% / 5% / 5%); all 17 leakage checks (cross-split IDs, exact/normalized pairs & triples, exact/normalized instructions, Jaccard near-duplicates, test lock/path checks) passed before files were written.
- Test split stays **locked** and separate. Never train on it and never tune hyperparameters, prompts, `max_seq_length` or generation settings against it: model/checkpoint selection and hyperparameter tuning use `validation.jsonl` (`metric_for_best_model: eval_loss`, `load_best_model_at_end: true`); `test.jsonl` is reserved strictly for final held-out baseline vs fine-tuned comparison.
- Record in `data_manifest.json` / `run_metadata.json`: dataset and model revisions (commit SHAs), seed, split counts, filters and drop counts, truncation counts, LoRA settings, optimizer, learning rate, batch/accumulation, precision, epochs, hardware and package versions, and code commit hash.
- Do not claim factual reliability or production readiness from Dolly SFT; report limitations, failure cases and any regressions honestly.
