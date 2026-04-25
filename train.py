"""
train.py — Main entry point for GRPO training.

Usage:
    python train.py --config configs/train_config.yaml
    python train.py --config configs/train_config.yaml --wandb_run_name my-run
    python train.py --config configs/train_config.yaml --no_wandb
"""

import os
import sys
import argparse
import random
import yaml
import numpy as np
import torch


def parse_args():
    parser = argparse.ArgumentParser(description="GRPO Trainer for Reasoning LLMs")
    parser.add_argument(
        "--config", type=str, default="configs/train_config.yaml",
        help="Path to YAML config file."
    )
    parser.add_argument(
        "--wandb_run_name", type=str, default=None,
        help="Override W&B run name."
    )
    parser.add_argument(
        "--no_wandb", action="store_true",
        help="Disable W&B logging."
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Resume a W&B run."
    )
    parser.add_argument(
        "--base_model", type=str, default=None,
        help="Override base model from config."
    )
    parser.add_argument(
        "--output_dir", type=str, default=None,
        help="Override output directory."
    )
    return parser.parse_args()


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"[Seed] Set to {seed}")


def main():
    args = parse_args()
    config = load_config(args.config)

    # CLI overrides
    if args.wandb_run_name:
        config["wandb"]["run_name"] = args.wandb_run_name
    if args.base_model:
        config["model"]["base_model"] = args.base_model
    if args.output_dir:
        config["training"]["output_dir"] = args.output_dir
    if args.no_wandb:
        config["wandb"] = {}

    # Seed
    set_seed(config["training"]["seed"])

    # ── Device info ──────────────────────────────────────────────────────────
    if torch.cuda.is_available():
        n_gpus = torch.cuda.device_count()
        for i in range(n_gpus):
            print(f"[GPU {i}] {torch.cuda.get_device_name(i)}")
    else:
        print("[WARNING] No CUDA device found. Training on CPU will be very slow.")

    # ── Imports (after seed) ─────────────────────────────────────────────────
    from src.model import load_model_and_tokenizer, create_reference_model
    from src.grpo  import GRPOTrainer
    from src.data  import load_datasets_from_config
    from src.utils import init_wandb, finish_wandb

    # ── Load model + tokenizer ───────────────────────────────────────────────
    model_cfg = config["model"]
    policy_model, tokenizer = load_model_and_tokenizer(
        model_name=model_cfg["base_model"],
        torch_dtype=model_cfg["torch_dtype"],
        attn_implementation=model_cfg["attn_implementation"],
    )
    ref_model = create_reference_model(policy_model)

    # ── torch.compile ────────────────────────────────────────────────────────
    if config["training"].get("compile", False) and hasattr(torch, "compile"):
        print("[Train] Compiling model with torch.compile...")
        policy_model = torch.compile(policy_model)

    # ── Load datasets ────────────────────────────────────────────────────────
    dataset_cfg = config["dataset"]
    max_train   = dataset_cfg.get("max_train_samples")
    max_eval    = dataset_cfg.get("max_eval_samples", 200)

    train_data = load_datasets_from_config(
        dataset_cfg["train_datasets"],
        max_samples=max_train,
    )
    eval_data = load_datasets_from_config(
        dataset_cfg["eval_datasets"],
        max_samples=max_eval,
    )

    # ── W&B ──────────────────────────────────────────────────────────────────
    wandb_run = init_wandb(config, resume=args.resume)

    # ── Trainer ──────────────────────────────────────────────────────────────
    trainer = GRPOTrainer(
        policy_model=policy_model,
        ref_model=ref_model,
        tokenizer=tokenizer,
        config=config,
        wandb_run=wandb_run,
    )

    # ── Train ────────────────────────────────────────────────────────────────
    trainer.train(train_dataset=train_data, eval_dataset=eval_data)

    # ── Wrap up ──────────────────────────────────────────────────────────────
    finish_wandb(wandb_run)
    print("Done.")


if __name__ == "__main__":
    main()
