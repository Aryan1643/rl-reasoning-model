"""
src/data/dataset.py

Loads and normalises training/eval datasets.

Supported datasets:
  - gsm8k          (HuggingFace: openai/gsm8k, config='main')
  - lighteval/MATH (HuggingFace: lighteval/MATH)

Both are normalised to a common dict format:
  {
      "question": str,   # problem statement
      "answer":   str,   # ground-truth final answer (numeric or expression)
  }
"""

import re
import random
from typing import List, Dict, Optional
from datasets import load_dataset


# ─────────────────────────────────────────────────────────────────────────────
#  GSM8K
# ─────────────────────────────────────────────────────────────────────────────

def _extract_gsm8k_answer(answer_str: str) -> str:
    """
    GSM8K answers look like:
        '... #### 42'
    Extract the number after ####.
    """
    match = re.search(r"####\s*([\-\d,\.]+)", answer_str)
    if match:
        return match.group(1).replace(",", "").strip()
    # fallback: last number in string
    nums = re.findall(r"-?\d+(?:\.\d+)?", answer_str)
    return nums[-1] if nums else answer_str.strip()


def load_gsm8k(split: str = "train", max_samples: Optional[int] = None) -> List[Dict]:
    """Load GSM8K and normalise to {question, answer}."""
    ds = load_dataset("openai/gsm8k", "main", split=split)
    items = []
    for row in ds:
        items.append({
            "question": row["question"].strip(),
            "answer":   _extract_gsm8k_answer(row["answer"]),
            "source":   "gsm8k",
        })
    if max_samples:
        random.shuffle(items)
        items = items[:max_samples]
    print(f"[Dataset] GSM8K {split}: {len(items)} samples loaded.")
    return items


# ─────────────────────────────────────────────────────────────────────────────
#  MATH (lighteval/MATH)
# ─────────────────────────────────────────────────────────────────────────────

def _extract_math_answer(solution: str) -> str:
    """
    MATH solutions contain \\boxed{...}.
    Extract the content of the last \\boxed{}.
    """
    idx = solution.rfind("\\boxed{")
    if idx == -1:
        return solution.strip()
    depth = 0
    start = idx + len("\\boxed{")
    for i, ch in enumerate(solution[start:], start=start):
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return solution[start:i].strip()
            depth -= 1
    return solution.strip()


def load_math_dataset(split: str = "train", max_samples: Optional[int] = None) -> List[Dict]:
    """Load lighteval/MATH and normalise to {question, answer}."""
    ds = load_dataset("lighteval/MATH", "all", split=split, trust_remote_code=True)
    items = []
    for row in ds:
        items.append({
            "question": row["problem"].strip(),
            "answer":   _extract_math_answer(row["solution"]),
            "source":   "math",
            "level":    row.get("level", ""),
            "type":     row.get("type", ""),
        })
    if max_samples:
        random.shuffle(items)
        items = items[:max_samples]
    print(f"[Dataset] MATH {split}: {len(items)} samples loaded.")
    return items


# ─────────────────────────────────────────────────────────────────────────────
#  Combined loader
# ─────────────────────────────────────────────────────────────────────────────

def load_datasets_from_config(dataset_cfgs: List[Dict], max_samples: Optional[int] = None) -> List[Dict]:
    """
    Load and mix datasets according to config entries.

    Each entry:
      { name: "gsm8k" | "lighteval/MATH", split: "train"|"test", weight: float }

    Weights control up-sampling / down-sampling within the combined dataset.
    """
    all_items = []
    for cfg in dataset_cfgs:
        name   = cfg["name"]
        split  = cfg.get("split", "train")
        weight = cfg.get("weight", 1.0)

        if name == "gsm8k":
            items = load_gsm8k(split=split)
        elif "MATH" in name or name == "lighteval/MATH":
            items = load_math_dataset(split=split)
        else:
            raise ValueError(f"Unknown dataset: {name}")

        # Oversample / undersample by weight
        target_n = int(len(items) * weight)
        if weight > 1.0:
            # oversample with replacement
            items = items + random.choices(items, k=target_n - len(items))
        elif weight < 1.0:
            random.shuffle(items)
            items = items[:target_n]

        all_items.extend(items)

    random.shuffle(all_items)

    if max_samples:
        all_items = all_items[:max_samples]

    print(f"[Dataset] Total combined: {len(all_items)} samples.")
    return all_items
