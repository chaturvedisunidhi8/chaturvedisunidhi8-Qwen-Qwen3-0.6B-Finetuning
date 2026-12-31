"""Phase 1 environment and version diagnostic script (CPU-friendly, offline-safe).

Usage (PowerShell, from repo root):
    .\\.venv\\Scripts\\python.exe qwen3-text-finetuning\\scripts\\check_environment.py
"""

from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "qwen3-text-finetuning"))

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

CORE_PACKAGES = [
    "torch",
    "transformers",
    "datasets",
    "tokenizers",
    "peft",
    "accelerate",
    "evaluate",
    "safetensors",
    "huggingface_hub",
    "yaml",
    "numpy",
    "pandas",
    "matplotlib",
    "tensorboard",
    "pytest",
    "ipykernel",
    "nbformat",
    "nbclient",
]

REQUIRED_DIRS = [
    "configs",
    "data/raw",
    "data/processed",
    "data/test",
    "notebooks",
    "notebooks/evaluation",
    "notebooks/training",
    "notebooks/inference",
    "outputs",
    "outputs/evaluation",
    "outputs/predictions",
    "outputs/logs",
    "models/lora_adapter",
    "qwen3-text-finetuning",
    "qwen3-text-finetuning/reports",
    "qwen3-text-finetuning/scripts",
    "qwen3-text-finetuning/src",
    "qwen3-text-finetuning/src/data",
    "qwen3-text-finetuning/src/training",
    "qwen3-text-finetuning/src/evaluation",
    "qwen3-text-finetuning/src/inference",
    "qwen3-text-finetuning/tests",
]


def check_git_safety() -> tuple[bool, list[str]]:
    """Verify .env is not tracked and no tracked file exceeds 5 MB."""
    messages: list[str] = []
    ok = True
    inside = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    if inside.returncode != 0:
        return False, ["FAIL Git repository is not initialized in project root."]

    tracked = subprocess.run(
        ["git", "ls-files"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.splitlines()
    for rel in tracked:
        if rel == ".env" or (rel.startswith(".env.") and rel != ".env.example"):
            ok = False
            messages.append(f"FAIL Secret file is tracked by Git: {rel}")
        p = PROJECT_ROOT / rel
        if p.is_file() and p.stat().st_size > 5 * 1024 * 1024:
            ok = False
            messages.append(f"FAIL Tracked file larger than 5 MB: {rel}")

    ignored_env = subprocess.run(
        ["git", "check-ignore", "-q", ".env"],
        cwd=PROJECT_ROOT,
        check=False,
    ).returncode == 0
    if not ignored_env:
        ok = False
        messages.append("FAIL .env is not ignored by .gitignore.")

    if ok:
        messages.append(f"OK   Git initialized; {len(tracked)} tracked file(s), no secrets or large files tracked; .env ignored.")
    return ok, messages


def main() -> int:
    failures = 0
    print("=== Phase 1 Environment Diagnostic ===")
    print(f"Project root      : {PROJECT_ROOT}")
    print(f"Python executable : {sys.executable}")
    print(f"Python version    : {platform.python_version()}")
    print(f"Platform          : {platform.platform()}")
    print(f"CPU cores (logical): {os.cpu_count()}")
    if (sys.version_info.major, sys.version_info.minor) not in [(3, 10), (3, 11), (3, 12)]:
        print("WARN Python outside 3.10-3.12 range recommended by project plan.")

    try:
        import psutil

        mem = psutil.virtual_memory()
        print(f"System RAM        : {mem.total / (1024**3):.1f} GB total, {mem.available / (1024**3):.1f} GB available")
    except ImportError:
        pass

    usage = shutil.disk_usage(PROJECT_ROOT)
    print(f"Disk free         : {usage.free / (1024**3):.1f} GB free of {usage.total / (1024**3):.1f} GB")

    venv_prefix = Path(sys.prefix).resolve() != Path(sys.base_prefix).resolve()
    print(f"Virtual env active: {venv_prefix} ({sys.prefix})")
    if not venv_prefix:
        print("FAIL Please run with the project's .venv interpreter.")
        failures += 1

    print("\n--- Package imports and versions ---")
    for pkg in CORE_PACKAGES:
        try:
            module = importlib.import_module(pkg)
            try:
                version = importlib.metadata.version(pkg if pkg != "yaml" else "PyYAML")
            except importlib.metadata.PackageNotFoundError:
                version = getattr(module, "__version__", "unknown")
            print(f"OK   {pkg:<18} {version}")
        except Exception as exc:
            print(f"FAIL {pkg:<18} import failed: {exc}")
            failures += 1

    try:
        import torch

        result = (torch.ones(2, 2) @ torch.ones(2, 2)).sum().item()
        print(f"\nPyTorch CPU tensor check: {result == 8} (torch={torch.__version__})")
        print(f"CUDA available    : {torch.cuda.is_available()} (expected False on local CPU laptop)")
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            print(f"GPU 0             : {props.name}, VRAM={props.total_memory / (1024**3):.2f} GiB, CUDA={torch.version.cuda}")
        else:
            print("Note              : Local laptop is CPU-only by design; GPU training runs on Colab T4 (Phase 5-6).")
    except Exception as exc:
        print(f"FAIL PyTorch tensor check failed: {exc}")
        failures += 1

    print("\n--- Repository structure & config validation ---")
    for rel in REQUIRED_DIRS:
        exists = (PROJECT_ROOT / rel).is_dir()
        print(f"{'OK  ' if exists else 'FAIL'} dir {rel}")
        if not exists:
            failures += 1

    try:
        from transformers import TrainingArguments
        from src.config_utils import load_yaml_config

        data_cfg = load_yaml_config("configs/data.yaml")
        lora_cfg = load_yaml_config("configs/lora.yaml")
        train_cfg = load_yaml_config("configs/training.yaml")

        valid_args = set(inspect.signature(TrainingArguments.__init__).parameters)
        unknown_keys = [k for k in train_cfg["training"] if k not in valid_args]
        if unknown_keys:
            print(f"FAIL Unknown TrainingArguments keys in configs/training.yaml: {unknown_keys}")
            failures += 1
        else:
            print(f"OK   All {len(train_cfg['training'])} keys in training['training'] match TrainingArguments API")

        assert data_cfg["formatting"]["enable_thinking"] is False
        assert train_cfg["generation"]["enable_thinking"] is False
        assert data_cfg["tokenizer_name"] == train_cfg["model"]["name"]
        assert abs(sum(data_cfg["split_ratios"].values()) - 1.0) < 1e-9
        print(f"OK   Config consistency verified (model={train_cfg['model']['name']}, thinking=False, LoRA r={lora_cfg['lora']['r']})")
    except Exception as exc:
        print(f"FAIL Config validation failed: {exc}")
        failures += 1

    print("\n--- Git safety ---")
    git_ok, git_msgs = check_git_safety()
    for msg in git_msgs:
        print(msg)
    if not git_ok:
        failures += 1

    print("\n=== RESULT ===")
    if failures == 0:
        print("PASS: Phase 1 environment and repository gate checks succeeded.")
        return 0
    print(f"FAIL: {failures} check(s) failed.")
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
