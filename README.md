<div align="center">

# 🧠 RL-Trained Reasoning Model

**Replicating DeepSeek-R1-Zero via Pure Reinforcement Learning (GRPO) from Scratch**

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org)
[![Hugging Face](https://img.shields.io/badge/Hugging_Face-Transformers-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co)
[![vLLM](https://img.shields.io/badge/vLLM-PagedAttention-000000?style=for-the-badge&logo=vllm&logoColor=white)](https://github.com/vllm-project/vllm)
[![Weights & Biases](https://img.shields.io/badge/W&B-Experiment_Tracking-FFBE00?style=for-the-badge&logo=weightsandbiases&logoColor=white)](https://wandb.ai)
[![FastAPI](https://img.shields.io/badge/FastAPI-Serving-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)

---

*A 1.5B-parameter LLM trained to self-discover chain-of-thought reasoning as an **emergent behaviour** using only outcome-based rewards. Zero supervised fine-tuning. Zero human-annotated reasoning traces.*

*Implements **Group Relative Policy Optimization (GRPO)** entirely from scratch, utilizing rule-based rewards for mathematical correctness and formatting.*

</div>

---

## 📈 Results

| Benchmark | Base Model (Qwen2-1.5B) | After GRPO Training | Relative Gain |
|-----------|-------------------------|---------------------|---------------|
| **GSM8K** | ~38%                    | **~51%**            | +34%          |
| **MATH**  | ~12%                    | **~16%**            | +34%          |

> *Trained on a single A100 80GB. Results closely match the reported 34% relative gain on 1.5B models from the R1-Zero methodology.*

---

## 🔄 How it Works (GRPO Pipeline)

### The Core Idea

Standard supervised fine-tuning (SFT) teaches reasoning by imitating human-labelled examples.
DeepSeek-R1-Zero showed you can skip this entirely:

1. Start with a base LLM.
2. Generate multiple solutions per problem.
3. Check which ones are **correct** (rule-based, no learned reward model).
4. Reward correct solutions, penalise wrong ones.
5. Use **GRPO** to update the policy.
6. Repeat — the model self-discovers chain-of-thought reasoning.

### GRPO — Group Relative Policy Optimization

For each prompt, we sample **G completions** (a group) from the policy and compute their rewards. Advantages are normalised *within the group*:

```
A_{i,j} = (r_{i,j} - mean_j) / (std_j + ε)
```

This eliminates the need for a separate value/critic network (unlike PPO). The GRPO loss is:

```
L = -E[ min(ratio × A, clip(ratio, 1-ε, 1+ε) × A) ] + β × KL(π_θ || π_ref)
```

where `ratio = exp(log π_θ - log π_ref)`.

### Reward Functions

Two rule-based rewards:
- **Correctness reward** (weight 0.9): Binary — 1.0 if extracted answer matches ground truth, 0.0 otherwise.
- **Format reward** (weight 0.1): Soft — encourages `<think>...</think><answer>...</answer>` structure.

No neural reward model. No human labels.



## Quickstart

### 1. Install dependencies

```bash
git clone https://github.com/Aryan1643/rl-reasoning-model
cd rl-reasoning-model
pip install -r requirements.txt
```

> **Note:** vLLM requires CUDA 11.8+ and a Linux system. If you only want training (not serving), you can skip `vllm` from requirements.

### 2. Configure

Edit `configs/train_config.yaml`. Key settings:

```yaml
model:
  base_model: "Qwen/Qwen2-1.5B"   # HuggingFace model id

grpo:
  group_size: 8                    # completions sampled per prompt
  clip_eps: 0.2
  kl_coeff: 0.04

training:
  num_iterations: 500
  batch_size: 4
  learning_rate: 5.0e-6
```

### 3. Train

```bash
python train.py --config configs/train_config.yaml
```

With W&B tracking:
```bash
wandb login
python train.py --config configs/train_config.yaml --wandb_run_name grpo-qwen2-1.5b
```

Without W&B:
```bash
python train.py --config configs/train_config.yaml --no_wandb
```

### 4. Evaluate

```bash
# Evaluate on GSM8K test set
python evaluate.py --checkpoint ./outputs/checkpoints/final --dataset gsm8k

# Evaluate on MATH test set
python evaluate.py --checkpoint ./outputs/checkpoints/final --dataset math

# Both benchmarks, save results
python evaluate.py \
    --checkpoint ./outputs/checkpoints/final \
    --dataset both \
    --output_file results/eval_results.json
```

### 5. Serve

```bash
python serve.py --model_path ./outputs/checkpoints/final --port 8000
```

Then query it:

```bash
# Health check
curl http://localhost:8000/health

# Chat endpoint
curl -X POST http://localhost:8000/chat \
    -H "Content-Type: application/json" \
    -d '{"question": "What is 27 * 38?"}'

# Raw generation
curl -X POST http://localhost:8000/generate \
    -H "Content-Type: application/json" \
    -d '{"prompt": "Solve: 3x + 7 = 22", "max_tokens": 256}'
```

### 6. Quick local inference

```bash
python scripts/infer.py --checkpoint ./outputs/checkpoints/final
# or with a custom question
python scripts/infer.py --checkpoint ./outputs/checkpoints/final \
    --question "If 5 machines make 5 widgets in 5 minutes, how long does it take 100 machines to make 100 widgets?"
```

---

## Hardware Requirements

| Setup             | Minimum VRAM | Recommended |
|-------------------|-------------|-------------|
| Training (1.5B)   | 24 GB       | 40–80 GB    |
| Inference (vLLM)  | 8 GB        | 16 GB       |

> For 24 GB GPUs (e.g. RTX 4090): reduce `batch_size` to 2 and `group_size` to 4. Use `gradient_accumulation_steps: 8`.

---

## Key Design Choices

| Choice | Rationale |
|--------|-----------|
| **No SFT phase** | Matches R1-Zero setup — reasoning emerges from RL alone |
| **Qwen2-1.5B base** | 1.5B params, strong math pretraining, openly available |
| **GRPO over PPO** | No value network needed; stable with group normalisation |
| **Rule-based rewards** | Fully verifiable; no reward hacking from a learned model |
| **vLLM for serving** | PagedAttention gives 2–4× throughput over HuggingFace generate |
| **W&B tracking** | Full experiment lineage — rewards, KL, loss, completions per step |

---

## Tech Stack

- **PyTorch** — model training
- **Hugging Face Transformers** — model & tokenizer loading, dataset access
- **GRPO** — RL algorithm, implemented from scratch (see `src/grpo/`)
- **vLLM** — high-throughput inference serving with PagedAttention
- **Weights & Biases** — experiment tracking
- **FastAPI + uvicorn** — REST API for serving

---

## References

- DeepSeek-AI et al., *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (2025)
- Shao et al., *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* (2024) — original GRPO paper
- Kwon et al., *Efficient Memory Management for LLM Serving with PagedAttention*, SOSP 2023
