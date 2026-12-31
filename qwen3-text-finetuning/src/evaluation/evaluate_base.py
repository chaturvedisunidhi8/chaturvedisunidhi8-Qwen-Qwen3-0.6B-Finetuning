"""Phase 4: evaluate unmodified Qwen/Qwen3-0.6B on the locked test split."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.config_utils import PROJECT_ROOT, load_yaml_config, resolve_project_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default="configs/training.yaml",
        help="Config file providing generation, evaluation and output paths",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=None,
        help="Override evaluation.max_test_examples (useful for smoke tests)",
    )
    return parser.parse_args()


def require_files(paths: list[Path]) -> None:
    missing = [str(path) for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "Missing required files on this runtime:\n  - "
            + "\n  - ".join(missing)
            + "\nCopy the repository (configs/, qwen3-text-finetuning/, requirements-colab.txt) and the gitignored "
            "data/processed/test.jsonl from your local machine before starting Phase 4."
        )


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")

    args = parse_args()
    train_cfg = load_yaml_config(args.config)
    data_cfg = load_yaml_config("configs/data.yaml")
    model_id = train_cfg["model"]["name"]
    gen = train_cfg["generation"]
    eval_cfg = train_cfg["evaluation"]
    paths_cfg = train_cfg["paths"]

    test_path = resolve_project_path(paths_cfg["test_file"])
    out_path = resolve_project_path(paths_cfg["baseline_outputs"])
    require_files([PROJECT_ROOT / "configs" / "data.yaml", test_path])

    assert data_cfg["tokenizer_name"] == model_id
    assert train_cfg["generation"]["enable_thinking"] == data_cfg["formatting"]["enable_thinking"]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    print("torch:", torch.__version__, "cuda:", torch.version.cuda, "device:", device)
    if device == "cuda":
        print("gpu:", torch.cuda.get_device_name(0))
    else:
        print("WARNING: no CUDA GPU detected; Phase 4 should run on Colab T4 GPU.")

    with test_path.open("r", encoding="utf-8") as f:
        test_rows = [json.loads(line) for line in f if line.strip()]

    max_examples = args.max_examples if args.max_examples is not None else int(eval_cfg["max_test_examples"])
    max_examples = max(1, min(max_examples, len(test_rows)))
    eval_rows = test_rows[:max_examples]
    print(f"locked test split: {len(test_rows)} rows; evaluating {len(eval_rows)} rows")

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()

    outputs = []
    for index, row in enumerate(eval_rows, start=1):
        messages = row["messages"]
        prompt = tokenizer.apply_chat_template(
            messages[:-1],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=gen["enable_thinking"],
        )
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        with torch.inference_mode():
            generated = model.generate(
                **inputs,
                max_new_tokens=gen["max_new_tokens"],
                do_sample=gen["do_sample"],
                repetition_penalty=gen["repetition_penalty"],
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        prediction = tokenizer.decode(
            generated[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )
        outputs.append(
            {
                "id": row.get("id"),
                "category": row.get("category"),
                "instruction": row.get("instruction"),
                "context": row.get("context"),
                "reference": messages[-1]["content"],
                "prediction": prediction,
            }
        )
        if index % 25 == 0 or index == len(eval_rows):
            print(f"generated {index}/{len(eval_rows)}", flush=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in outputs:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"wrote {len(outputs)} predictions to {out_path}")


if __name__ == "__main__":
    main()
