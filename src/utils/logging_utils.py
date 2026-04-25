"""
src/utils/logging_utils.py

Weights & Biases initialisation and helper functions.
"""

import os
from typing import Optional, Dict, Any


def init_wandb(config: dict, resume: bool = False):
    """
    Initialise a W&B run.

    Args:
        config : full training config dict
        resume : whether to resume an existing run

    Returns:
        wandb.Run or None if wandb is not configured / disabled
    """
    wandb_cfg = config.get("wandb", {})
    project   = wandb_cfg.get("project", "rl-reasoning-model")
    run_name  = wandb_cfg.get("run_name")
    tags      = wandb_cfg.get("tags", [])

    try:
        import wandb
        run = wandb.init(
            project=project,
            name=run_name,
            tags=tags,
            config={
                "model":    config.get("model", {}),
                "grpo":     config.get("grpo", {}),
                "training": config.get("training", {}),
                "dataset":  config.get("dataset", {}),
            },
            resume="allow" if resume else None,
        )
        print(f"[W&B] Run initialised: {run.url}")
        return run
    except ImportError:
        print("[W&B] wandb not installed — skipping experiment tracking.")
        return None
    except Exception as e:
        print(f"[W&B] Failed to init: {e}. Continuing without logging.")
        return None


def finish_wandb(run):
    """Finalise the W&B run."""
    if run is not None:
        run.finish()
        print("[W&B] Run finished.")
