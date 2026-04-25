"""
src/grpo/rewards.py

Reward functions for GRPO training.

Two reward signals (following DeepSeek-R1-Zero):
  1. Correctness reward  — is the final answer numerically/symbolically correct?
  2. Format reward       — does the response follow <think>...</think><answer>...</answer> structure?

Both are rule-based (verifiable), no learned reward model.
"""

import re
import math
from typing import List, Optional


# ─────────────────────────────────────────────────────────────────────────────
#  Answer extraction helpers
# ─────────────────────────────────────────────────────────────────────────────

def extract_answer_tag(text: str) -> Optional[str]:
    """
    Pull the content inside <answer>...</answer> tags.
    Returns None if not found.
    """
    match = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    if match:
        return match.group(1).strip()
    return None


def extract_boxed_answer(text: str) -> Optional[str]:
    """
    Pull the content inside \\boxed{...} (LaTeX style, used in MATH dataset).
    Handles nested braces.
    """
    idx = text.rfind("\\boxed{")
    if idx == -1:
        return None
    depth = 0
    start = idx + len("\\boxed{")
    for i, ch in enumerate(text[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return text[start:i].strip()
            depth -= 1
    return None


def extract_last_number(text: str) -> Optional[str]:
    """
    Fallback: extract the last number-like token from text.
    Handles integers, decimals, fractions (e.g. 3/4).
    """
    numbers = re.findall(
        r"-?\d+(?:[,\d]*)?(?:\.\d+)?(?:/\d+)?",
        text.replace(",", ""),
    )
    return numbers[-1] if numbers else None


def normalise_number(s: str) -> Optional[float]:
    """
    Try to parse a string as a float. Handles fractions.
    Returns None if unparseable.
    """
    s = s.strip().replace(",", "")
    try:
        if "/" in s:
            num, den = s.split("/", 1)
            return float(num) / float(den)
        return float(s)
    except (ValueError, ZeroDivisionError):
        return None


def answers_are_equal(pred: str, gold: str, tolerance: float = 1e-4) -> bool:
    """
    Compare predicted answer to ground-truth answer.

    Strategy (in order):
      1. Exact string match (after stripping)
      2. Numeric comparison with tolerance
      3. LaTeX fraction/expression normalisation (best-effort)
    """
    pred = pred.strip()
    gold = gold.strip()

    # 1. Exact match
    if pred.lower() == gold.lower():
        return True

    # 2. Numeric
    pred_num = normalise_number(pred)
    gold_num = normalise_number(gold)
    if pred_num is not None and gold_num is not None:
        return abs(pred_num - gold_num) <= tolerance

    # 3. Normalise LaTeX-ish strings: remove $, spaces, trailing zeros
    def clean_latex(x: str) -> str:
        x = re.sub(r"[$\\{}\s]", "", x)
        x = x.replace("dfrac", "frac").replace("tfrac", "frac")
        x = x.lower()
        return x

    return clean_latex(pred) == clean_latex(gold)


# ─────────────────────────────────────────────────────────────────────────────
#  Reward functions
# ─────────────────────────────────────────────────────────────────────────────

def correctness_reward(completions: List[str], gold_answers: List[str]) -> List[float]:
    """
    Binary reward: 1.0 if the model's extracted answer matches gold, else 0.0.

    Extraction priority:
      1. <answer> tag
      2. \\boxed{} expression
      3. Last number in text
    """
    rewards = []
    for completion, gold in zip(completions, gold_answers):
        pred = (
            extract_answer_tag(completion)
            or extract_boxed_answer(completion)
            or extract_last_number(completion)
        )
        if pred is None:
            rewards.append(0.0)
            continue
        rewards.append(1.0 if answers_are_equal(pred, gold) else 0.0)
    return rewards


def format_reward(completions: List[str]) -> List[float]:
    """
    Soft reward for following the <think>...</think><answer>...</answer> format.

    Scoring:
      +0.4  has <think> tag
      +0.4  has </think> tag
      +0.1  has <answer> tag
      +0.1  has </answer> tag

    Max = 1.0
    """
    rewards = []
    for completion in completions:
        score = 0.0
        if "<think>" in completion:
            score += 0.4
        if "</think>" in completion:
            score += 0.4
        if "<answer>" in completion:
            score += 0.1
        if "</answer>" in completion:
            score += 0.1
        rewards.append(score)
    return rewards


def combined_reward(
    completions: List[str],
    gold_answers: List[str],
    format_weight: float = 0.1,
    length_penalty: float = 0.0,
) -> List[float]:
    """
    Weighted combination of correctness and format rewards.

    final_reward = (1 - format_weight) * correctness + format_weight * format_score - length_penalty * len(completion)
    """
    corr = correctness_reward(completions, gold_answers)
    fmt  = format_reward(completions)
    rewards = [
        (1 - format_weight) * c + format_weight * f - length_penalty * len(comp)
        for c, f, comp in zip(corr, fmt, completions)
    ]
    return rewards
