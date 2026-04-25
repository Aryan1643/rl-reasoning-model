"""
src/grpo/rollout.py

Generates G completions per prompt from the policy model (rollout phase).
Also computes token-level log probabilities under the policy and reference model.
"""

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizer
from typing import List, Tuple, Dict


SYSTEM_PROMPT = (
    "You are a helpful assistant that solves math problems step by step. "
    "Always reason inside <think>...</think> tags, then give your final answer "
    "inside <answer>...</answer> tags.\n"
    "Example:\n"
    "<think>\nLet me work through this carefully.\n...\n</think>\n"
    "<answer>42</answer>"
)


def build_prompt(question: str, tokenizer: PreTrainedTokenizer) -> str:
    """
    Format a question using the model's chat template (if available),
    otherwise wrap it manually.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception:
        # Fallback for models without a chat template
        return (
            f"System: {SYSTEM_PROMPT}\n\n"
            f"User: {question}\n\n"
            f"Assistant:"
        )


@torch.no_grad()
def generate_completions(
    model: AutoModelForCausalLM,
    tokenizer: PreTrainedTokenizer,
    prompts: List[str],
    group_size: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> Tuple[List[List[str]], List[torch.Tensor], List[torch.Tensor]]:
    """
    For each prompt generate `group_size` completions.

    Returns:
        completions     : list[list[str]]  shape [B, G]
        prompt_ids_list : list[Tensor]     prompt token ids per item
        completion_ids_list: list[Tensor]  completion token ids [B*G, T]
    """
    model.eval()
    device = next(model.parameters()).device

    all_completions: List[List[str]] = []
    all_prompt_ids: List[torch.Tensor] = []
    all_completion_ids: List[torch.Tensor] = []

    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    ).to(device)

    prompt_len = inputs["input_ids"].shape[1]

    # Repeat prompts G times along batch dimension
    # Interleave so we get: P1, P1... P2, P2...
    input_ids = inputs["input_ids"].repeat_interleave(group_size, dim=0)
    attention_mask = inputs["attention_mask"].repeat_interleave(group_size, dim=0)

    output_ids = model.generate(
        input_ids=input_ids,
        attention_mask=attention_mask,
        max_new_tokens=max_new_tokens,
        do_sample=True,
        temperature=temperature,
        top_p=top_p,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

    # Decode only the new tokens (strip the prompt)
    all_comp_ids = output_ids[:, prompt_len:]  # [B*G, T_new]
    flat_completions = tokenizer.batch_decode(
        all_comp_ids,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=True,
    )

    for i in range(len(prompts)):
        start = i * group_size
        end = (i + 1) * group_size
        
        all_completions.append(flat_completions[start:end])
        all_prompt_ids.append(inputs["input_ids"][i])
        all_completion_ids.append(all_comp_ids[start:end])

    return all_completions, all_prompt_ids, all_completion_ids


@torch.no_grad()
def compute_log_probs(
    model: AutoModelForCausalLM,
    tokenizer: PreTrainedTokenizer,
    prompt_ids: torch.Tensor,
    completion_ids: torch.Tensor,
) -> torch.Tensor:
    """
    Compute per-token log probabilities for each completion.

    Args:
        prompt_ids     : [T_prompt]
        completion_ids : [G, T_completion]

    Returns:
        log_probs : [G, T_completion]  (log p of each completion token)
    """
    device = next(model.parameters()).device
    G, T_comp = completion_ids.shape
    T_prompt = prompt_ids.shape[0]

    # Build full sequences: [G, T_prompt + T_comp]
    prompt_expanded = prompt_ids.unsqueeze(0).expand(G, -1).to(device)
    full_ids = torch.cat([prompt_expanded, completion_ids.to(device)], dim=1)

    # Forward pass
    with torch.no_grad():
        outputs = model(input_ids=full_ids)
    logits = outputs.logits  # [G, T_total, V]

    # Log-softmax over vocab
    log_probs_all = F.log_softmax(logits, dim=-1)  # [G, T_total, V]

    # We want log p(completion_token | context) for positions T_prompt-1 ... T_total-2
    # i.e., the model at position t predicts token t+1
    comp_logprobs = log_probs_all[:, T_prompt - 1 : T_prompt + T_comp - 1, :]  # [G, T_comp, V]

    # Gather log prob of the actual completion tokens
    target = completion_ids.to(device).unsqueeze(-1)  # [G, T_comp, 1]
    token_logprobs = comp_logprobs.gather(-1, target).squeeze(-1)  # [G, T_comp]

    return token_logprobs


def sequence_log_prob(token_logprobs: torch.Tensor, pad_token_id: int, completion_ids: torch.Tensor) -> torch.Tensor:
    """
    Sum token log-probs to get sequence-level log prob,
    masking out padding tokens.

    Args:
        token_logprobs : [G, T]
        pad_token_id   : int
        completion_ids : [G, T]

    Returns:
        seq_logprobs : [G]
    """
    mask = (completion_ids != pad_token_id).float()
    return (token_logprobs * mask).sum(dim=-1)  # [G]
