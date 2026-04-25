"""
src/grpo/trainer.py

Group Relative Policy Optimization (GRPO) — implemented from scratch.

Algorithm (per iteration):
  1.  Sample a batch of prompts from the dataset.
  2.  For each prompt, generate G completions from the current policy (rollout).
  3.  Compute rewards r_{i,j} for each completion.
  4.  Normalise rewards within each group:
          A_{i,j} = (r_{i,j} - mean_j(r_i)) / (std_j(r_i) + eps)
  5.  Compute token-level log probs under policy π_θ and reference π_ref.
  6.  Compute GRPO loss:
          L = -E[ min(ratio * A, clip(ratio, 1-ε, 1+ε) * A) ]
              + β * KL(π_θ || π_ref)
      where ratio = exp(logp_θ - logp_old)
  7.  Backward + optimiser step.

Reference: DeepSeek-R1 paper (Guo et al., 2025) / DeepSeekMath GRPO paper (Shao et al., 2024).
"""

import os
import math
import time
import torch
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR
from transformers import PreTrainedTokenizer, AutoModelForCausalLM
from typing import List, Dict, Optional, Tuple

from .rollout import (
    build_prompt,
    generate_completions,
    compute_log_probs,
    sequence_log_prob,
)
from .rewards import combined_reward, correctness_reward, format_reward


class GRPOTrainer:
    """
    GRPO trainer. Handles the full training loop: rollout → reward → advantage → loss → update.
    """

    def __init__(
        self,
        policy_model: AutoModelForCausalLM,
        ref_model: AutoModelForCausalLM,
        tokenizer: PreTrainedTokenizer,
        config: dict,
        wandb_run=None,
    ):
        self.policy = policy_model
        self.ref = ref_model
        self.tokenizer = tokenizer
        self.cfg = config
        self.wandb = wandb_run

        # ── Training hyperparameters ──────────────────────────────────────────
        train_cfg = config["training"]
        grpo_cfg  = config["grpo"]

        self.group_size           = grpo_cfg["group_size"]
        self.clip_eps             = grpo_cfg["clip_eps"]
        self.kl_coeff             = grpo_cfg["kl_coeff"]
        self.ppo_epochs           = grpo_cfg.get("ppo_epochs", 1)
        self.temperature          = grpo_cfg["temperature"]
        self.top_p                = grpo_cfg["top_p"]
        self.format_weight        = grpo_cfg["reward_format_weight"]
        self.normalise_advantages = grpo_cfg["normalize_advantages"]
        self.adv_eps              = grpo_cfg["advantage_eps"]

        self.max_new_tokens      = config["model"]["max_new_tokens"]
        self.batch_size          = train_cfg["batch_size"]
        self.num_iterations      = train_cfg["num_iterations"]
        self.lr                  = train_cfg["learning_rate"]
        self.max_grad_norm       = train_cfg["max_grad_norm"]
        self.warmup_steps        = train_cfg["warmup_steps"]
        self.save_steps          = train_cfg["save_steps"]
        self.eval_steps          = train_cfg["eval_steps"]
        self.logging_steps       = train_cfg["logging_steps"]
        self.output_dir          = train_cfg["output_dir"]

        os.makedirs(self.output_dir, exist_ok=True)

        # ── Optimiser & scheduler ─────────────────────────────────────────────
        self.optimizer = AdamW(
            [p for p in self.policy.parameters() if p.requires_grad],
            lr=self.lr,
            weight_decay=0.01,
            eps=1e-8,
        )

        total_optim_steps = self.num_iterations * self.ppo_epochs

        warmup_scheduler = LinearLR(
            self.optimizer,
            start_factor=1e-3,
            end_factor=1.0,
            total_iters=self.warmup_steps,
        )
        cosine_scheduler = CosineAnnealingLR(
            self.optimizer,
            T_max=max(1, total_optim_steps - self.warmup_steps),
            eta_min=self.lr * 0.1,
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[self.warmup_steps],
        )

        self.global_step    = 0

    # ─────────────────────────────────────────────────────────────────────────
    #  Core GRPO step
    # ─────────────────────────────────────────────────────────────────────────

    def _compute_advantages(self, rewards: List[List[float]]) -> torch.Tensor:
        """
        Group-normalise rewards to produce advantages.

        rewards : list[list[float]]  shape [B, G]
        returns : Tensor             shape [B, G]
        """
        advantages = []
        for group_rewards in rewards:
            r = torch.tensor(group_rewards, dtype=torch.float32)
            if self.normalise_advantages:
                mean = r.mean()
                std  = r.std() + self.adv_eps
                a    = (r - mean) / std
            else:
                a = r - r.mean()
            advantages.append(a)
        return torch.stack(advantages)  # [B, G]

    def _grpo_loss(
        self,
        prompt_ids_list: List[torch.Tensor],
        completion_ids_list: List[torch.Tensor],
        advantages: torch.Tensor,
        old_logprobs_list: List[torch.Tensor],
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute the GRPO surrogate loss + KL penalty.

        Returns: (loss, metrics_dict)
        """
        device = next(self.policy.parameters()).device
        total_loss = torch.tensor(0.0, device=device)
        total_pg_loss  = 0.0
        total_kl_loss  = 0.0
        total_tokens   = 0

        B = len(prompt_ids_list)

        for i in range(B):
            prompt_ids     = prompt_ids_list[i]       # [T_p]
            completion_ids = completion_ids_list[i]   # [G, T_c]
            adv            = advantages[i].to(device) # [G]

            G, T_c = completion_ids.shape

            # ── Policy log probs ─────────────────────────────────────────────
            # We compute these with grad enabled
            self.policy.train()
            token_logprobs_policy = self._compute_log_probs_with_grad(
                self.policy, prompt_ids, completion_ids
            )  # [G, T_c]

            # ── Reference log probs (no grad) ───────────────────────────────
            with torch.no_grad():
                token_logprobs_ref = compute_log_probs(
                    self.ref, self.tokenizer, prompt_ids, completion_ids
                )  # [G, T_c]

            # ── Padding mask ────────────────────────────────────────────────
            pad_id = self.tokenizer.pad_token_id
            is_not_pad = (completion_ids.to(device) != pad_id).float()
            # Include the first pad token (EOS) so the model learns to stop
            mask = torch.cat([
                torch.ones((G, 1), device=device),
                is_not_pad[:, :-1]
            ], dim=1)  # [G, T_c]
            n_tokens = mask.sum().item()
            total_tokens += n_tokens

            # ── Token-level ratio ────────────────────────────────────────────
            # ratio = exp(log π_θ - log π_old)
            # π_old is the frozen policy from rollout time
            old_logprobs = old_logprobs_list[i].to(device).detach()
            log_ratio_ppo = token_logprobs_policy - old_logprobs
            ratio         = torch.exp(log_ratio_ppo)  # [G, T_c]

            # ── PPO clipped objective ────────────────────────────────────────
            adv_expanded = adv.unsqueeze(-1).expand_as(ratio)  # [G, T_c]
            pg_loss1 = ratio * adv_expanded
            pg_loss2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * adv_expanded
            pg_loss  = -torch.min(pg_loss1, pg_loss2)          # [G, T_c]

            # ── Per-token KL: KL(π_θ || π_ref) ───────────────────────────────
            # Using the Schulman estimator: exp(log q - log p) - (log q - log p) - 1
            log_ratio_ref = token_logprobs_ref.to(device) - token_logprobs_policy
            kl_per_token  = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0  # [G, T_c]

            # ── Combined token-level loss ────────────────────────────────────
            token_loss = (pg_loss + self.kl_coeff * kl_per_token) * mask
            loss_i = token_loss.sum() / (mask.sum() + 1e-8)

            total_loss    = total_loss + loss_i
            total_pg_loss += (pg_loss * mask).sum().item() / (n_tokens + 1e-8)
            total_kl_loss += (kl_per_token * mask).sum().item() / (n_tokens + 1e-8)

        total_loss = total_loss / B

        metrics = {
            "loss":    total_loss.item(),
            "pg_loss": total_pg_loss / B,
            "kl_loss": total_kl_loss / B,
        }
        return total_loss, metrics

    def _compute_log_probs_with_grad(
        self,
        model: AutoModelForCausalLM,
        prompt_ids: torch.Tensor,
        completion_ids: torch.Tensor,
    ) -> torch.Tensor:
        """
        Same as rollout.compute_log_probs but WITH gradient tracking.
        """
        device = next(model.parameters()).device
        G, T_comp = completion_ids.shape
        T_prompt = prompt_ids.shape[0]

        prompt_expanded = prompt_ids.unsqueeze(0).expand(G, -1).to(device)
        full_ids        = torch.cat([prompt_expanded, completion_ids.to(device)], dim=1)

        outputs = model(input_ids=full_ids)
        logits  = outputs.logits  # [G, T_total, V]

        log_probs_all = F.log_softmax(logits, dim=-1)
        comp_logprobs = log_probs_all[:, T_prompt - 1 : T_prompt + T_comp - 1, :]

        target          = completion_ids.to(device).unsqueeze(-1)
        token_logprobs  = comp_logprobs.gather(-1, target).squeeze(-1)

        return token_logprobs  # [G, T_comp]

    # ─────────────────────────────────────────────────────────────────────────
    #  Training loop
    # ─────────────────────────────────────────────────────────────────────────

    def train(self, train_dataset, eval_dataset=None):
        """
        Main GRPO training loop.

        Args:
            train_dataset : iterable of dicts with 'question' and 'answer' keys
            eval_dataset  : optional eval set (same format)
        """
        print(f"\n{'='*60}")
        print(f"  GRPO Training — {self.num_iterations} iterations")
        print(f"  Batch size: {self.batch_size}  |  Group size: {self.group_size}")
        print(f"  KL coeff: {self.kl_coeff}  |  Clip eps: {self.clip_eps}")
        print(f"{'='*60}\n")

        data_iter  = self._infinite_dataloader(train_dataset)
        self.optimizer.zero_grad()

        for iteration in range(1, self.num_iterations + 1):
            t0 = time.time()

            # ── Sample batch ─────────────────────────────────────────────────
            batch = [next(data_iter) for _ in range(self.batch_size)]
            questions = [b["question"] for b in batch]
            gold_answers = [b["answer"] for b in batch]

            # Build prompts
            prompts = [build_prompt(q, self.tokenizer) for q in questions]

            # ── Rollout ──────────────────────────────────────────────────────
            with torch.no_grad():
                completions_batch, prompt_ids_list, completion_ids_list = generate_completions(
                    model=self.policy,
                    tokenizer=self.tokenizer,
                    prompts=prompts,
                    group_size=self.group_size,
                    max_new_tokens=self.max_new_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                )

                # Freeze old log probs for PPO ratio computation
                old_logprobs_list = [
                    compute_log_probs(
                        self.policy, self.tokenizer,
                        prompt_ids_list[i], completion_ids_list[i],
                    )
                    for i in range(self.batch_size)
                ]

            # ── Rewards ──────────────────────────────────────────────────────
            rewards_batch = []  # [B, G]
            all_corr_rewards = []
            all_fmt_rewards  = []

            for i in range(self.batch_size):
                completions_i = completions_batch[i]  # G strings
                gold_i = [gold_answers[i]] * self.group_size

                corr = correctness_reward(completions_i, gold_i)
                fmt  = format_reward(completions_i)
                length_penalty = self.cfg["grpo"].get("length_penalty", 0.0)
                combined = [
                    (1 - self.format_weight) * c + self.format_weight * f - length_penalty * len(comp)
                    for c, f, comp in zip(corr, fmt, completions_i)
                ]
                rewards_batch.append(combined)
                all_corr_rewards.extend(corr)
                all_fmt_rewards.extend(fmt)

            # ── Advantages ───────────────────────────────────────────────────
            advantages = self._compute_advantages(rewards_batch)  # [B, G]

            # ── PPO epochs on this rollout batch ─────────────────────────────
            for ppo_epoch in range(self.ppo_epochs):
                loss, metrics = self._grpo_loss(
                    prompt_ids_list,
                    completion_ids_list,
                    advantages,
                    old_logprobs_list,
                )

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.optimizer.step()
                self.scheduler.step()
                self.optimizer.zero_grad()
                self.global_step += 1

            elapsed = time.time() - t0

            # ── Logging ──────────────────────────────────────────────────────
            if iteration % self.logging_steps == 0:
                mean_reward = sum(sum(r) for r in rewards_batch) / (self.batch_size * self.group_size)
                mean_corr   = sum(all_corr_rewards) / len(all_corr_rewards)
                mean_fmt    = sum(all_fmt_rewards) / len(all_fmt_rewards)
                lr_now      = self.scheduler.get_last_lr()[0]

                print(
                    f"[{iteration:4d}/{self.num_iterations}] "
                    f"loss={metrics['loss']:.4f}  "
                    f"pg={metrics['pg_loss']:.4f}  "
                    f"kl={metrics['kl_loss']:.4f}  "
                    f"reward={mean_reward:.3f}  "
                    f"corr={mean_corr:.3f}  "
                    f"fmt={mean_fmt:.3f}  "
                    f"lr={lr_now:.2e}  "
                    f"t={elapsed:.1f}s"
                )

                if self.wandb:
                    log_dict = {
                        "train/loss":            metrics["loss"],
                        "train/pg_loss":         metrics["pg_loss"],
                        "train/kl_loss":         metrics["kl_loss"],
                        "train/mean_reward":     mean_reward,
                        "train/correctness":     mean_corr,
                        "train/format":          mean_fmt,
                        "train/lr":              lr_now,
                        "train/iteration":       iteration,
                    }

                    # Log sample completions to W&B table
                    wandb_cfg = self.cfg.get("wandb", {})
                    if wandb_cfg.get("log_completions") and \
                            iteration % wandb_cfg.get("log_completions_every", 50) == 0:
                        import wandb as _wandb
                        table = _wandb.Table(columns=["question", "completion", "reward", "correct"])
                        for i in range(min(2, self.batch_size)):
                            for j in range(min(2, self.group_size)):
                                table.add_data(
                                    questions[i],
                                    completions_batch[i][j],
                                    rewards_batch[i][j],
                                    all_corr_rewards[i * self.group_size + j],
                                )
                        log_dict["samples"] = table

                    self.wandb.log(log_dict, step=iteration)

            # ── Eval ─────────────────────────────────────────────────────────
            if eval_dataset and iteration % self.eval_steps == 0:
                eval_metrics = self.evaluate(eval_dataset, max_samples=self.cfg["dataset"].get("max_eval_samples", 100))
                print(f"  [EVAL] accuracy={eval_metrics['accuracy']:.4f}")
                if self.wandb:
                    self.wandb.log({f"eval/{k}": v for k, v in eval_metrics.items()}, step=iteration)

            # ── Checkpoint ───────────────────────────────────────────────────
            if iteration % self.save_steps == 0:
                self._save_checkpoint(iteration)

        # Final save
        self._save_checkpoint("final")
        print("\nTraining complete.")

    # ─────────────────────────────────────────────────────────────────────────
    #  Evaluation
    # ─────────────────────────────────────────────────────────────────────────

    @torch.no_grad()
    def evaluate(self, eval_dataset, max_samples: int = 200) -> Dict[str, float]:
        """
        Greedy-decode evaluation on eval_dataset.
        Reports correctness accuracy.
        """
        self.policy.eval()
        device = next(self.policy.parameters()).device

        samples = list(eval_dataset)[:max_samples]
        correct = 0

        # Batch processing
        batch_size = max(4, self.batch_size)
        
        for i in range(0, len(samples), batch_size):
            batch = samples[i:i + batch_size]
            prompts = [build_prompt(item["question"], self.tokenizer) for item in batch]
            inputs = self.tokenizer(
                prompts, return_tensors="pt", truncation=True, max_length=512, padding=True
            ).to(device)

            output_ids = self.policy.generate(
                **inputs,
                max_new_tokens=self.max_new_tokens,
                do_sample=False,  # greedy
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )
            prompt_len = inputs["input_ids"].shape[1]
            completions = self.tokenizer.batch_decode(
                output_ids[:, prompt_len:],
                skip_special_tokens=True,
            )
            gold_answers = [item["answer"] for item in batch]
            r = correctness_reward(completions, gold_answers)
            correct += sum(1 for ri in r if ri > 0.5)

        accuracy = correct / len(samples) if samples else 0.0
        return {"accuracy": accuracy, "correct": correct, "total": len(samples)}

    # ─────────────────────────────────────────────────────────────────────────
    #  Utilities
    # ─────────────────────────────────────────────────────────────────────────

    def _save_checkpoint(self, tag):
        path = os.path.join(self.output_dir, f"checkpoint-{tag}")
        os.makedirs(path, exist_ok=True)
        self.policy.save_pretrained(path)
        self.tokenizer.save_pretrained(path)
        # Save optimizer, scheduler, and training state for resumption
        train_state = {
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "global_step": self.global_step,
        }
        torch.save(train_state, os.path.join(path, "training_state.pt"))
        print(f"  [Checkpoint] Saved → {path}")

    @staticmethod
    def _infinite_dataloader(dataset):
        """Cycle over dataset indefinitely."""
        import random
        items = list(dataset)
        while True:
            random.shuffle(items)
            for item in items:
                yield item
