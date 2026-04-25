"""
serve.py — Serve the trained reasoning model via vLLM + FastAPI.

Exposes:
  POST /generate   — single prompt generation
  POST /chat       — chat-style (question → chain-of-thought + answer)
  GET  /health     — health check

Usage:
    python serve.py --model_path ./outputs/checkpoints/final
    python serve.py --model_path ./outputs/checkpoints/final --port 8000
    python serve.py --config configs/train_config.yaml  # uses config serve section
"""

import argparse
import json
import re
import yaml
from typing import Optional, List

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn


# ─────────────────────────────────────────────────────────────────────────────
#  Request / Response schemas
# ─────────────────────────────────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int = 512
    temperature: float = 0.0       # 0 = greedy by default for serving
    top_p: float = 0.95
    n: int = 1                     # number of completions to return
    stop: Optional[List[str]] = None


class ChatRequest(BaseModel):
    question: str
    max_tokens: int = 512
    temperature: float = 0.0
    top_p: float = 0.95


class GenerateResponse(BaseModel):
    completions: List[str]
    usage: dict


class ChatResponse(BaseModel):
    question: str
    thinking: Optional[str]
    answer: Optional[str]
    full_completion: str


# ─────────────────────────────────────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────────────────────────────────────

SYSTEM_PROMPT = (
    "You are a helpful assistant that solves math problems step by step. "
    "Always reason inside <think>...</think> tags, then give your final answer "
    "inside <answer>...</answer> tags."
)


def extract_think(text: str) -> Optional[str]:
    m = re.search(r"<think>(.*?)</think>", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else None


def extract_answer(text: str) -> Optional[str]:
    m = re.search(r"<answer>(.*?)</answer>", text, re.DOTALL | re.IGNORECASE)
    return m.group(1).strip() if m else None


def build_prompt(question: str, tokenizer) -> str:
    """Build chat-template prompt."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    except Exception:
        return f"System: {SYSTEM_PROMPT}\n\nUser: {question}\n\nAssistant:"


# ─────────────────────────────────────────────────────────────────────────────
#  App factory
# ─────────────────────────────────────────────────────────────────────────────

def create_app(llm, tokenizer, sampling_params_cls):
    """
    Create FastAPI app with vLLM engine and tokenizer injected.
    """
    app = FastAPI(
        title="RL Reasoning Model API",
        description="Serves a GRPO-trained reasoning LLM via vLLM + PagedAttention.",
        version="1.0.0",
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/")
    def root():
        return {
            "model": llm.llm_engine.model_config.model,
            "endpoints": ["/generate", "/chat", "/health"],
        }

    @app.post("/generate", response_model=GenerateResponse)
    def generate(req: GenerateRequest):
        try:
            params = sampling_params_cls(
                n=req.n,
                temperature=req.temperature,
                top_p=req.top_p,
                max_tokens=req.max_tokens,
                stop=req.stop,
            )
            outputs = llm.generate([req.prompt], params)
            completions = [o.text for o in outputs[0].outputs]
            total_tokens = sum(len(o.token_ids) for o in outputs[0].outputs)
            prompt_tokens = len(outputs[0].prompt_token_ids)
            return GenerateResponse(
                completions=completions,
                usage={
                    "prompt_tokens":     prompt_tokens,
                    "completion_tokens": total_tokens,
                    "total_tokens":      prompt_tokens + total_tokens,
                },
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    @app.post("/chat", response_model=ChatResponse)
    def chat(req: ChatRequest):
        try:
            prompt = build_prompt(req.question, tokenizer)
            params = sampling_params_cls(
                temperature=req.temperature,
                top_p=req.top_p,
                max_tokens=req.max_tokens,
            )
            outputs    = llm.generate([prompt], params)
            completion = outputs[0].outputs[0].text

            return ChatResponse(
                question=req.question,
                thinking=extract_think(completion),
                answer=extract_answer(completion),
                full_completion=completion,
            )
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))

    return app


# ─────────────────────────────────────────────────────────────────────────────
#  Entry point
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    parser = argparse.ArgumentParser(description="Serve reasoning model via vLLM")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--config", type=str, default=None,
                        help="YAML config path (uses serve section).")
    parser.add_argument("--host", type=str, default=None)
    parser.add_argument("--port", type=int, default=None)
    parser.add_argument("--gpu_memory_utilization", type=float, default=None)
    parser.add_argument("--max_model_len", type=int, default=None)
    parser.add_argument("--tensor_parallel_size", type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()

    # Load config if provided
    serve_cfg = {}
    if args.config:
        with open(args.config) as f:
            full_cfg = yaml.safe_load(f)
        serve_cfg = full_cfg.get("serve", {})

    model_path = args.model_path or serve_cfg.get("model_path")
    if not model_path:
        raise ValueError("Provide --model_path or --config with a serve.model_path entry.")

    host                   = args.host if args.host is not None else serve_cfg.get("host", "0.0.0.0")
    port                   = args.port if args.port is not None else serve_cfg.get("port", 8000)
    gpu_memory_utilization = args.gpu_memory_utilization if args.gpu_memory_utilization is not None else serve_cfg.get("gpu_memory_utilization", 0.90)
    max_model_len          = args.max_model_len if args.max_model_len is not None else serve_cfg.get("max_model_len", 4096)
    tensor_parallel_size   = args.tensor_parallel_size if args.tensor_parallel_size is not None else serve_cfg.get("tensor_parallel_size", 1)

    print(f"[Serve] Loading model from: {model_path}")
    print(f"[Serve] Host={host}  Port={port}  TP={tensor_parallel_size}")

    try:
        from vllm import LLM, SamplingParams
        from transformers import AutoTokenizer
    except ImportError:
        raise ImportError("vLLM not installed. Run: pip install vllm")

    # Load tokenizer separately (for prompt building)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)

    # Initialise vLLM engine with PagedAttention
    llm = LLM(
        model=model_path,
        tokenizer=model_path,
        tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization,
        max_model_len=max_model_len,
        trust_remote_code=True,
        dtype="bfloat16",
    )
    print("[Serve] vLLM engine ready with PagedAttention.")

    app = create_app(llm, tokenizer, SamplingParams)
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
