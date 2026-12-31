"""Phase 1 gate tests: configs, Trainer API compatibility, .gitignore and notebook validity."""

import inspect
import subprocess
import sys
from pathlib import Path

import nbformat
import pytest
from transformers import TrainingArguments

from src.config_utils import PROJECT_ROOT, load_yaml_config


def test_configs_load_and_are_consistent():
    data_cfg = load_yaml_config("configs/data.yaml")
    lora_cfg = load_yaml_config("configs/lora.yaml")
    train_cfg = load_yaml_config("configs/training.yaml")

    assert data_cfg["dataset_name"] == "databricks/databricks-dolly-15k"
    assert train_cfg["model"]["name"] == "Qwen/Qwen3-0.6B"
    assert data_cfg["tokenizer_name"] == train_cfg["model"]["name"]
    assert data_cfg["formatting"]["enable_thinking"] is False
    assert train_cfg["generation"]["enable_thinking"] is False
    assert data_cfg["formatting"]["assistant_only_loss"] is True
    assert data_cfg["test_split_locked"] is True

    ratios = data_cfg["split_ratios"]
    assert set(ratios) == {"train", "validation", "test"}
    assert sum(ratios.values()) == pytest.approx(1.0)
    assert 3000 <= data_cfg["max_curated_examples"] <= 5000

    lora = lora_cfg["lora"]
    assert lora["r"] in (8, 16)
    assert "lm_head" not in lora["target_modules"]
    assert "embed_tokens" not in lora["target_modules"]
    expected_targets = {
        "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
    }
    assert set(lora["target_modules"]) == expected_targets


def test_training_config_keys_exist_in_training_arguments():
    train_cfg = load_yaml_config("configs/training.yaml")
    params = inspect.signature(TrainingArguments.__init__).parameters
    unknown = [key for key in train_cfg["training"] if key not in params]
    assert not unknown, f"Unsupported TrainingArguments keys: {unknown}"


def test_requirements_are_pinned_and_match_environment():
    req_text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    lines = [line.strip() for line in req_text.splitlines() if line.strip() and not line.startswith("#")]
    assert lines, "requirements.txt must not be empty"
    assert all("==" in line for line in lines), "Every requirement must be exact-pinned with =="


def test_colab_config_enables_fp16_on_t4_gpu():
    train_cfg = load_yaml_config("configs/training_colab.yaml")
    params = inspect.signature(TrainingArguments.__init__).parameters
    unknown = [key for key in train_cfg["training"] if key not in params]
    assert not unknown, f"Unsupported TrainingArguments keys: {unknown}"

    t = train_cfg["training"]
    assert t["fp16"] is True
    assert t["bf16"] is False
    assert t["use_cpu"] is False
    assert t["per_device_train_batch_size"] * t["gradient_accumulation_steps"] == 16
    assert t["output_dir"].startswith("/content/drive/MyDrive/")
    assert train_cfg["paths"]["best_adapter_dir"].startswith("/content/drive/MyDrive/")
    assert train_cfg["model"]["name"] == "Qwen/Qwen3-0.6B"


def test_requirements_colab_preserves_colab_torch():
    req_text = (PROJECT_ROOT / "requirements-colab.txt").read_text(encoding="utf-8")
    lines = [line.strip() for line in req_text.splitlines() if line.strip() and not line.startswith("#")]
    assert lines, "requirements-colab.txt must not be empty"
    assert all("==" in line for line in lines), "Every requirement must be exact-pinned with =="
    assert not any(line.split("==")[0].lower() == "torch" for line in lines)

    local_text = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8")
    local_lines = [line.strip() for line in local_text.splitlines() if line.strip() and not line.startswith("#")]
    colab_provided = {"torch==2.9.1", "ipykernel==7.4.0", "nbclient==0.11.0", "nbformat==5.11.1"}
    assert set(lines) == set(local_lines) - colab_provided


def _git_check_ignore(path: str) -> bool:
    result = subprocess.run(
        ["git", "check-ignore", "-q", path],
        cwd=PROJECT_ROOT,
        check=False,
    )
    return result.returncode == 0


@pytest.mark.parametrize(
    "ignored_path",
    [
        ".env",
        ".venv/Scripts/python.exe",
        "data/raw/dolly.json",
        "data/processed/train.jsonl",
        "outputs/lora-run-01/checkpoint-100/adapter_model.safetensors",
        "outputs/logs/events.out.tfevents.123",
        "adapter_model.safetensors",
    ],
)
def test_gitignore_ignores_secrets_data_and_checkpoints(ignored_path):
    assert _git_check_ignore(ignored_path), f"{ignored_path} should be ignored by Git"


@pytest.mark.parametrize(
    "tracked_path",
    [
        ".env.example",
        "requirements.txt",
        "configs/data.yaml",
        "configs/lora.yaml",
        "configs/training.yaml",
        "data/raw/.gitkeep",
        "data/processed/data_manifest.json",
    ],
)
def test_gitignore_keeps_configs_and_manifests(tracked_path):
    assert not _git_check_ignore(tracked_path), f"{tracked_path} should NOT be ignored by Git"


@pytest.mark.parametrize(
    "notebook_path",
    [
        "notebooks/dataset_exploration.ipynb",
        "notebooks/colab_t4_setup.ipynb",
        "notebooks/evaluation/evaluate_base.ipynb",
    ],
)
def test_notebook_placeholder_is_valid_nbformat(notebook_path):
    nb_path = Path(PROJECT_ROOT / notebook_path)
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)


def test_evaluate_base_notebook_colab_t4_setup():
    nb = nbformat.read(
        Path(PROJECT_ROOT / "notebooks" / "evaluation" / "evaluate_base.ipynb"),
        as_version=4,
    )
    cells = {cell.id: cell.source for cell in nb.cells if cell.cell_type == "code"}
    assert nb.metadata.kernelspec.display_name == "Python 3"
    assert "assert torch.cuda.is_available()" in cells["gpu-check"]
    assert "requirements-colab.txt" in cells["install-deps"]
    assert "src.evaluation.evaluate_base" in cells["run-eval"]


def test_evaluate_base_script_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "src.evaluation.evaluate_base", "--help"],
        cwd=PROJECT_ROOT / "qwen3-text-finetuning",
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--config" in result.stdout
    assert "--max-examples" in result.stdout

    source = (PROJECT_ROOT / "qwen3-text-finetuning" / "src" / "evaluation" / "evaluate_base.py").read_text(
        encoding="utf-8"
    )
    assert "dtype = torch.float16" in source
    assert "torch_dtype=" not in source


def test_placeholder_scripts_do_not_run_training():
    scripts = [
        "qwen3-text-finetuning/src/training/train.py",
        "qwen3-text-finetuning/src/evaluation/evaluate_finetuned.py",
        "qwen3-text-finetuning/src/evaluation/compare_outputs.py",
        "qwen3-text-finetuning/src/inference/chat.py",
    ]
    for rel in scripts:
        result = subprocess.run(
            [sys.executable, str(PROJECT_ROOT / rel)],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode != 0
        assert "scheduled for Phase" in result.stderr
