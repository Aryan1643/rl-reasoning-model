"""
scripts/infer.py — Quick local inference from a trained checkpoint.

Usage:
    python scripts/infer.py --checkpoint ./outputs/checkpoints/final
    python scripts/infer.py --checkpoint ./outputs/checkpoints/final \
        --question "What is 27 * 38?"
"""

import argparse
import re
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

SYSTEM_PROMPT = (
    "You are a helpful assistant that solves math problems step by step. "
    "Always reason inside <think>...</think> tags, then give your final answer "
    "inside <answer>...</answer> tags."
)

EXAMPLE_QUESTIONS = [
    "Janet's ducks lay 16 eggs per day. She eats 3 for breakfast every morning and bakes muffins for her friends every day with 4933. She sells the remainder at the farmers' market daily for $2 per fresh duck egg. How much in dollars does she make every day at the farmers' market?",
    "If a train travels at 60 miles per hour for 2.5 hours, how far does it travel?",
    "What is the sum of the first 100 positive integers?",
    "Solve for x: 3x + 7 = 22",
]


def build_prompt(question: str, tokenizer) -> str:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user",   "content": question},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return f"System: {SYSTEM_PROMPT}\n\nUser: {question}\n\nAssistant:"


@torch.no_grad()
def infer(model, tokenizer, question: str, max_new_tokens: int = 512) -> str:
    device = next(model.parameters()).device
    prompt = build_prompt(question, tokenizer)
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
    )
    return tokenizer.decode(
        output[0, inputs["input_ids"].shape[1]:],
        skip_special_tokens=True,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--question", type=str, default=None)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    parser.add_argument("--torch_dtype", type=str, default="bfloat16")
    return parser.parse_args()


def main():
    args = parse_args()

    dtype_map = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
    dtype = dtype_map.get(args.torch_dtype, torch.bfloat16)

    print(f"Loading: {args.checkpoint}")
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    print("Model loaded.\n")

    questions = [args.question] if args.question else EXAMPLE_QUESTIONS

    for q in questions:
        print(f"{'='*60}")
        print(f"Q: {q}\n")
        completion = infer(model, tokenizer, q, args.max_new_tokens)
        print(f"Response:\n{completion}")

        # Extract structured parts
        think_m  = re.search(r"<think>(.*?)</think>", completion, re.DOTALL | re.IGNORECASE)
        answer_m = re.search(r"<answer>(.*?)</answer>", completion, re.DOTALL | re.IGNORECASE)
        if think_m:
            print(f"\n[THINKING] {think_m.group(1).strip()[:200]}...")
        if answer_m:
            print(f"[ANSWER] {answer_m.group(1).strip()}")
        print()


if __name__ == "__main__":
    main()
