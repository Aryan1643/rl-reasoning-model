"""
src/model/base_model.py
Loads the base causal LM and tokenizer for GRPO training.
"""

import copy
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from typing import Optional


def load_model_and_tokenizer(
    model_name: str,
    torch_dtype: str = "bfloat16",
    attn_implementation: str = "eager",
    device_map: str = "auto",
    gradient_checkpointing: bool = True,
):
    """
    Load base model + tokenizer from HuggingFace.

    Args:
        model_name: HF model id (e.g. 'Qwen/Qwen2-1.5B')
        torch_dtype: 'bfloat16', 'float16', or 'float32'
        attn_implementation: 'eager', 'sdpa', or 'flash_attention_2'
        device_map: 'auto' for multi-GPU, 'cuda:0' for single GPU
        gradient_checkpointing: Enable gradient checkpointing to reduce VRAM usage.

    Returns:
        model, tokenizer
    """
    dtype_map = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    dtype = dtype_map.get(torch_dtype, torch.bfloat16)

    print(f"[Model] Loading {model_name} | dtype={torch_dtype} | attn={attn_implementation}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        trust_remote_code=True,
    )

    # Ensure pad token is set (Qwen2 uses eos as pad by default)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"  # left-pad for decoder-only generation

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
        attn_implementation=attn_implementation,
        device_map=device_map,
        trust_remote_code=True,
    )
    model.config.use_cache = False  # disable KV cache during training

    # Gradient checkpointing reduces activation memory at the cost of ~30% slower backward
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("[Model] Gradient checkpointing enabled.")

    print(f"[Model] Loaded. Parameters: {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")
    return model, tokenizer


def create_reference_model(policy_model: AutoModelForCausalLM) -> AutoModelForCausalLM:
    """
    Create a frozen reference model from an existing policy model via deepcopy.

    This avoids loading the model from disk twice, saving time and ensuring
    the reference model has identical weights to the policy at init.
    """
    ref_model = copy.deepcopy(policy_model)
    ref_model.gradient_checkpointing_disable()  # ref doesn't need it (no backward)
    for param in ref_model.parameters():
        param.requires_grad = False
    ref_model.eval()
    print("[Model] Reference model created (deepcopy, frozen).")
    return ref_model
