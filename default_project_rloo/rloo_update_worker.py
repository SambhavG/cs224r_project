"""Ray actor that applies policy-gradient updates for RLOO.

The orchestrator (`rloo.py`) samples responses and computes rewards, then
calls this worker with tokenized sequences to perform gradient updates.

This file is intentionally incomplete. Students are expected to implement
`update(...)` while reusing the data/model/sampling setup provided here.
"""

import os
import warnings
import ray
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForCausalLM
import numpy as np
from typing import Optional

warnings.filterwarnings("ignore")


@ray.remote(num_gpus=1)
class RLOOUpdateWorker:
    """Owns policy/ref models and optimizer state for RLOO updates."""

    def __init__(
        self,
        model_path,
        optimizer_path,
        scheduler_path,
        tokenizer_path=None,
        ref_model_path=None,
        batch_size=64,
        gradient_accumulation_steps=1,
        gradient_clipping=1.0,
        group_size=16,
        entropy_coefficient=0.01,
        kl_divergence_coefficient=0.0,
        importance_weight_clip=10.0,
        lr_schedule="constant",
        learning_rate=1e-5,
        weight_decay=0.01,
        warmup_ratio=0.0,
        num_training_steps=250,
    ):
        self.model_path = model_path
        self.ref_model_path = ref_model_path if ref_model_path is not None else model_path
        self.tokenizer_path = tokenizer_path if tokenizer_path is not None else model_path
        self.optimizer_path = optimizer_path
        self.scheduler_path = scheduler_path
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.gradient_clipping = gradient_clipping
        self.group_size = group_size
        if self.group_size < 2:
            raise ValueError(f"group_size must be >= 2 for RLOO, got {self.group_size}")
        self.entropy_coefficient = entropy_coefficient
        self.kl_divergence_coefficient = kl_divergence_coefficient
        self.importance_weight_clip = importance_weight_clip
        self.lr_schedule = lr_schedule
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.warmup_ratio = warmup_ratio
        if warmup_ratio > 0:
            raise NotImplementedError(
                "Warmup ratio > 0 is not supported for constant learning rate schedule"
            )
        self.num_training_steps = num_training_steps

    def tear_down(self):
        """Release model/optimizer objects and clear GPU memory."""
        import gc

        if hasattr(self, "tokenizer"):
            del self.tokenizer
        if hasattr(self, "model"):
            del self.model
        if hasattr(self, "ref_model"):
            del self.ref_model
        if hasattr(self, "optimizer"):
            del self.optimizer
        if hasattr(self, "scheduler"):
            del self.scheduler
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

    def update_checkpoint_paths(
        self, model_path, optimizer_path, scheduler_path, load_checkpoint=False
    ):
        """Update output paths (and optionally reload state immediately)."""
        self.model_path = model_path
        self.optimizer_path = optimizer_path
        self.scheduler_path = scheduler_path
        if load_checkpoint:
            self.load_checkpoint()

    def load_checkpoint(self):
        """Load policy model, optional reference model, and optimizer/scheduler."""
        self.tear_down()

        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_path,
            torch_dtype=torch.bfloat16,
        ).to(device="cuda")
        self.model.gradient_checkpointing_enable()

        if self.kl_divergence_coefficient > 0:
            self.ref_model = AutoModelForCausalLM.from_pretrained(
                self.ref_model_path,
                torch_dtype=torch.bfloat16,
            ).to(device="cuda")
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad = False

        if (
            self.optimizer_path
            and self.scheduler_path
            and os.path.exists(self.optimizer_path)
            and os.path.exists(self.scheduler_path)
        ):
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
            )
            self.optimizer.load_state_dict(torch.load(self.optimizer_path))
            if self.lr_schedule == "constant":
                self.scheduler = torch.optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0)
            else:
                raise ValueError(f"Invalid learning rate schedule: {self.lr_schedule}")

            self.scheduler.load_state_dict(torch.load(self.scheduler_path))
        else:
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(), lr=self.learning_rate, weight_decay=self.weight_decay
            )

            if self.lr_schedule == "constant":
                self.scheduler = torch.optim.lr_scheduler.ConstantLR(self.optimizer, factor=1.0)
            else:
                raise ValueError(f"Invalid learning rate schedule: {self.lr_schedule}")

        self.model.train()

    def save_checkpoint(self):
        """Persist optimizer/scheduler state plus model+tokenizer weights."""
        torch.save(self.optimizer.state_dict(), self.optimizer_path)
        torch.save(self.scheduler.state_dict(), self.scheduler_path)

        self.model.save_pretrained(self.model_path)
        self.tokenizer.save_pretrained(self.model_path)

    def update_gradient_accumulation(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        is_response_token: np.ndarray,
        rewards: np.ndarray,
        sample_log_probs: Optional[np.ndarray] = None,
        device="cuda",
    ):
        """Split incoming batch into microbatches and call `update(...)`."""
        update_metrics = None
        if self.gradient_accumulation_steps > 1:
            curr_batch_size = input_ids.shape[0]
            assert curr_batch_size % self.gradient_accumulation_steps == 0, (
                f"Flattened batch size {curr_batch_size} must be divisible by gradient_accumulation_steps "
                f"{self.gradient_accumulation_steps}."
            )
            group_per_gradient_accumulation_step = (
                curr_batch_size // self.gradient_accumulation_steps
            )
            # Ensure each microbatch still contains full RLOO groups so the baseline is meaningful
            assert group_per_gradient_accumulation_step % self.group_size == 0, (
                f"Microbatch size {group_per_gradient_accumulation_step} must be divisible by group_size {self.group_size} "
                f"when using gradient_accumulation_steps={self.gradient_accumulation_steps}."
            )
            all_metrics = []
            for i in range(self.gradient_accumulation_steps):
                curr_input_ids = input_ids[
                    i * group_per_gradient_accumulation_step : (i + 1)
                    * group_per_gradient_accumulation_step
                ]
                curr_attention_mask = attention_mask[
                    i * group_per_gradient_accumulation_step : (i + 1)
                    * group_per_gradient_accumulation_step
                ]
                curr_is_response_token = is_response_token[
                    i * group_per_gradient_accumulation_step : (i + 1)
                    * group_per_gradient_accumulation_step
                ]
                curr_rewards = rewards[
                    i * group_per_gradient_accumulation_step : (i + 1)
                    * group_per_gradient_accumulation_step
                ]
                curr_sample_log_probs = None
                if sample_log_probs is not None:
                    curr_sample_log_probs = sample_log_probs[
                        i * group_per_gradient_accumulation_step : (i + 1)
                        * group_per_gradient_accumulation_step
                    ]

                is_update_step = i == self.gradient_accumulation_steps - 1
                curr_update_metrics = self.update(
                    curr_input_ids,
                    curr_attention_mask,
                    curr_is_response_token,
                    curr_rewards,
                    curr_sample_log_probs,
                    is_update_step,
                    device,
                )
                all_metrics.append(curr_update_metrics)
            update_metrics = {}
            for metric_name in all_metrics[0].keys():
                update_metrics[metric_name] = np.mean(
                    [metric[metric_name] for metric in all_metrics]
                ).item()
        else:
            update_metrics = self.update(
                input_ids,
                attention_mask,
                is_response_token,
                rewards,
                sample_log_probs,
                True,
                device,
            )

        return update_metrics

    # `is_update_step` is False on intermediate microbatches so we can
    # accumulate gradients before stepping optimizer/scheduler.
    def update(
        self,
        input_ids: np.ndarray,
        attention_mask: np.ndarray,
        is_response_token: np.ndarray,
        rewards: np.ndarray,
        sample_log_probs: Optional[np.ndarray] = None,
        is_update_step: bool = True,
        device="cuda",
    ):
        # TODO(student): implement one RLOO policy update.
        # Inputs arrive flattened as [batch_size * group_size, seq_len].
        # Required pieces:
        # 1) Compute per-token log-probs on target tokens under current policy.
        # 2) Build leave-one-out baseline within each response group.
        # 3) Compute policy-gradient loss using advantages (and importance weights
        #    if sample_log_probs are provided).
        # 4) Add entropy regularization and optional KL penalty to ref model.
        # 5) Backward pass; if `is_update_step`, clip and step optimizer/scheduler.
        # 6) Return scalar metrics used by trainer logging.

        # convert inputs to tensors
        # input_ids (batch_size * group_size, seq_len)
        input_ids = torch.as_tensor(input_ids, dtype=torch.long, device=device)
        # attention_mask (batch_size * group_size, seq_len)
        attention_mask = torch.as_tensor(attention_mask, dtype=torch.long, device=device)
        # is_response_token (batch_size * group_size, seq_len)
        is_response_token = torch.as_tensor(is_response_token, dtype=torch.bool, device=device)
        # rewards (batch_size * group_size)
        rewards = torch.as_tensor(rewards, dtype=torch.float32, device=device)

        flattened_batch_size = input_ids.shape[0]

        assert flattened_batch_size % self.group_size == 0

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        logits = outputs.logits  # (flattened_batch_size, seq_len, vocab_size)
        shift_logits = logits[:, :-1, :].contiguous()  # same but with last token cut off
        shift_labels = input_ids[
            :, 1:
        ].contiguous()  #  same but with first token cut off, so shift_labels labels the correct output for shift_logits at the same position
        shift_response_mask = is_response_token[:, 1:].contiguous()
        shift_response_mask &= attention_mask[:, 1:].contiguous().bool()

        # numerically stable softmax
        log_probs = F.log_softmax(shift_logits, dim=-1)
        probs = log_probs.exp()
        # gather gives (flattened_batch_size, seq_len) where we select the prob at the correct label's position. unsqueezed last dim to match shapes, then squeeze off vocab_size dim at the end
        token_log_probs = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(
            -1
        )
        response_token_counts = shift_response_mask.sum(dim=-1).clamp(min=1)
        # sum log probs of each token to get the log prob of the entire sequence
        sequence_log_probs = (token_log_probs * shift_response_mask).sum(dim=-1).float()

        # just groups, so gives (batch_size, group_size) rewards
        grouped_rewards = rewards.view(-1, self.group_size)
        # baseline of each reward is average of all other rewards in the group
        loo_baselines = (grouped_rewards.sum(dim=1, keepdim=True) - grouped_rewards) / (
            self.group_size - 1
        )
        # so advantage is "how much better than the avg of everyone else did I do?"
        advantages = (grouped_rewards - loo_baselines).reshape(-1).detach()

        # importance weights are just the ratio current_policy_prob / sample_policy_prob for each sequence
        # Requires sample_log_probs to compute, otherwise we assume 1
        importance_weights = torch.ones_like(sequence_log_probs)
        if sample_log_probs is not None:
            sample_log_probs = torch.as_tensor(sample_log_probs, dtype=torch.float32, device=device)
            # take ratio in log space for numerical stability
            log_importance_weights = sequence_log_probs.detach() - sample_log_probs
            if self.importance_weight_clip > 0:
                log_importance_weights = log_importance_weights.clamp(
                    max=np.log(self.importance_weight_clip)
                )
            importance_weights = torch.exp(log_importance_weights)

        # quality is proportional to importance, advantage, and log prob of the sequence
        policy_loss = -(importance_weights * advantages * sequence_log_probs).mean()

        # want to not overspecialize - add a loss for probs*logprobs, meaning we don't want to predict with too high confidence too often
        entropy = (
            -(probs * log_probs).sum(dim=-1) * shift_response_mask
        ).sum() / shift_response_mask.sum().clamp(min=1)
        entropy_loss = -self.entropy_coefficient * entropy

        # sample ref model log probs and compute kl divergence if coefficient is nonzero
        kl_loss = logits.new_tensor(0.0)
        if self.kl_divergence_coefficient > 0:
            with torch.no_grad():
                ref_outputs = self.ref_model(input_ids=input_ids, attention_mask=attention_mask)
                ref_shift_logits = ref_outputs.logits[:, :-1, :].contiguous()
                ref_log_probs = F.log_softmax(ref_shift_logits, dim=-1)

            token_kl = (probs * (log_probs - ref_log_probs)).sum(dim=-1)
            kl_loss = (
                self.kl_divergence_coefficient
                * (token_kl * shift_response_mask).sum()
                / shift_response_mask.sum().clamp(min=1)
            )

        total_loss = policy_loss + entropy_loss + kl_loss
        (total_loss / self.gradient_accumulation_steps).backward()

        grad_norm = logits.new_tensor(0.0)
        if is_update_step:
            if self.gradient_clipping > 0:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.gradient_clipping
                )
            self.optimizer.step()
            self.scheduler.step()
            self.optimizer.zero_grad()

        with torch.no_grad():
            response_lengths = response_token_counts.float()
            metrics = {
                "loss": total_loss.detach().item(),
                "policy_loss": policy_loss.detach().item(),
                "entropy_loss": entropy_loss.detach().item(),
                "entropy": entropy.detach().item(),
                "kl_loss": kl_loss.detach().item(),
                "reward_mean": rewards.mean().item(),
                "reward_std": rewards.std(unbiased=False).item(),
                "advantage_mean": advantages.mean().item(),
                "advantage_std": advantages.std(unbiased=False).item(),
                "sequence_log_prob_mean": sequence_log_probs.mean().item(),
                "sequence_log_prob_std": sequence_log_probs.std(unbiased=False).item(),
                "importance_weight_mean": importance_weights.mean().item(),
                "importance_weight_std": importance_weights.std(unbiased=False).item(),
                "importance_weight_max": importance_weights.max().item(),
                "response_length_mean": response_lengths.mean().item(),
                "grad_norm": grad_norm.detach().item(),
                "lr": self.scheduler.get_last_lr()[0],
            }

        return metrics
