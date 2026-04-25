"""
evaluate.py — Evaluate a trained checkpoint on GSM8K and MATH benchmarks.

Usage:
    python evaluate.py --checkpoint ./outputs/checkpoints/final --dataset gsm8k
    python evaluate.py --checkpoint ./outputs/checkpoints/final --dataset math
    python evaluate.py --checkpoint ./outputs/checkpoints/final --dataset both
    python evaluate.py --checkpoint ./outputs/checkpoints/final --dataset gsm8k --max_samples 500
"""

import argparse
import json
import os
import re
import torch
from tqdm import tqdm

from src.model import load_model_and_tokenizer
from src.data import load_gsm8k, load_math_dataset
from src.grpo.rollout import build_prompt
from src.grpo.rewards import correctness_reward, extract_answer_tag, extract_boxed_answer, extract_last_number


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate a GRPO-trained model")
    parser.add_argument("--checkpoint", type=str, required=True,
                        help="Path to the model checkpoint directory.")
    parser.add_argument("--dataset", type=str, default="both",
                        choices=["gsm8k", "math", "both"],
                        help="Which benchmark to evaluate on.")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Max samples to evaluate (None = full test set).")
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for inference.")
    parser.add_argument("--output_file", type=str, default=None,
                        help="Path to save evaluation results as JSON.")
    parser.add_argument("--torch_dtype", type=str, default="bfloat16")
    return parser.parse_args()


@torch.no_grad()
def evaluate_dataset(model, tokenizer, dataset, max_new_tokens: int, batch_size: int, desc: str = "Eval"):
    """
    Run greedy evaluation on a dataset.

    Returns:
        results : list of per-sample dicts
        accuracy: float
    """
    device = next(model.parameters()).device
    model.eval()

    results = []
    correct_count = 0

    for start in tqdm(range(0, len(dataset), batch_size), desc=desc):
        batch = dataset[start: start + batch_size]
        prompts = [build_prompt(item["question"], tokenizer) for item in batch]

        inputs = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512,
        ).to(device)

        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

        prompt_len = inputs["input_ids"].shape[1]
        completions = tokenizer.batch_decode(
            output_ids[:, prompt_len:],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True,
        )

        for item, completion in zip(batch, completions):
            pred_answer = (
                extract_answer_tag(completion)
                or extract_boxed_answer(completion)
                or extract_last_number(completion)
            )
            gold_answer = item["answer"]
            r = correctness_reward([completion], [gold_answer])[0]
            is_correct = r > 0.5
            if is_correct:
                correct_count += 1

            results.append({
                "question":    item["question"],
                "gold_answer": gold_answer,
                "pred_answer": pred_answer,
                "completion":  completion,
                "correct":     is_correct,
                "source":      item.get("source", ""),
            })

    accuracy = correct_count / len(results) if results else 0.0
    return results, accuracy


def print_summary(name: str, accuracy: float, results: list):
    correct   = sum(1 for r in results if r["correct"])
    total     = len(results)
    print(f"\n{'─'*50}")
    print(f"  {name}")
    print(f"  Accuracy : {accuracy:.4f}  ({correct}/{total})")

    # Per-source breakdown
    from collections import defaultdict
    by_source = defaultdict(list)
    for r in results:
        by_source[r.get("source", "?")].append(r["correct"])
    for src, vals in by_source.items():
        print(f"  [{src}] {sum(vals)}/{len(vals)}  ({sum(vals)/len(vals):.3f})")
    print(f"{'─'*50}")

    # Show 3 sample completions
    print("\n  Sample completions:")
    for r in results[:3]:
        print(f"  Q: {r['question'][:80]}...")
        print(f"  Gold: {r['gold_answer']}  |  Pred: {r['pred_answer']}  |  Correct: {r['correct']}")
        print()


def main():
    args = parse_args()

    print(f"[Eval] Loading checkpoint: {args.checkpoint}")
    model, tokenizer = load_model_and_tokenizer(
        model_name=args.checkpoint,
        torch_dtype=args.torch_dtype,
        attn_implementation="eager",
    )

    all_results = {}

    if args.dataset in ("gsm8k", "both"):
        gsm8k_data = load_gsm8k(split="test", max_samples=args.max_samples)
        gsm8k_results, gsm8k_acc = evaluate_dataset(
            model, tokenizer, gsm8k_data,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            desc="GSM8K",
        )
        print_summary("GSM8K", gsm8k_acc, gsm8k_results)
        all_results["gsm8k"] = {
            "accuracy": gsm8k_acc,
            "samples": gsm8k_results,
        }

    if args.dataset in ("math", "both"):
        math_data = load_math_dataset(split="test", max_samples=args.max_samples)
        math_results, math_acc = evaluate_dataset(
            model, tokenizer, math_data,
            max_new_tokens=args.max_new_tokens,
            batch_size=args.batch_size,
            desc="MATH",
        )
        print_summary("MATH", math_acc, math_results)
        all_results["math"] = {
            "accuracy": math_acc,
            "samples": math_results,
        }

    if args.output_file:
        os.makedirs(os.path.dirname(os.path.abspath(args.output_file)), exist_ok=True)
        # Don't serialise full completions to keep file small — just metrics + predictions
        summary = {
            k: {
                "accuracy": v["accuracy"],
                "predictions": [
                    {"question": s["question"], "gold": s["gold_answer"],
                     "pred": s["pred_answer"], "correct": s["correct"]}
                    for s in v["samples"]
                ],
            }
            for k, v in all_results.items()
        }
        with open(args.output_file, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"\n[Eval] Results saved to {args.output_file}")


if __name__ == "__main__":
    main()
