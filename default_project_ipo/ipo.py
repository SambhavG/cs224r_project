"""Starter IPO training entrypoint for the class project.

This script wires model loading, data loading, and optimizer setup.
Students are expected to implement `train(...)` for the IPO objective.
"""

import sys
from pathlib import Path

# Allow `python ipo_trainer/ipo.py` to resolve imports from project root.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
import gc
import argparse
import os
from ipo_trainer.ipo_dataset import get_dataloaders
import wandb
import torch.nn.functional as F
import tqdm.auto as tqdm
import copy
# os.environ['WANDB_MODE'] = 'offline'


def get_model(model_name, device, use_gradient_checkpointing=True, ref_model_name=None):
    """Load trainable policy model and frozen reference model."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Enable gradient checkpointing to reduce memory (trades compute for memory)
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled")

    model.train()

    # IPO compares policy preferences to a fixed SFT/reference policy.
    if ref_model_name is None or ref_model_name == model_name:
        reference_model = copy.deepcopy(model)
    else:
        reference_model = AutoModelForCausalLM.from_pretrained(
            ref_model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
    for param in reference_model.parameters():
        param.requires_grad = False
    reference_model.eval()
    return model, tokenizer, reference_model


def clear_cache(model):
    """Best-effort GPU/CPU cache cleanup between heavy steps."""
    torch.cuda.empty_cache()
    gc.collect()


def get_response_mask(is_response_token, attention_mask):
    shift_response_mask = is_response_token[:, 1:].contiguous().bool()
    if attention_mask is not None:
        shift_response_mask &= attention_mask[:, 1:].contiguous().bool()
    return shift_response_mask


def compute_sequence_log_probs(
    logits, input_ids, is_response_token, attention_mask=None, average=False
):
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_mask = get_response_mask(is_response_token, attention_mask)

    log_probs = F.log_softmax(shift_logits, dim=-1)
    per_token_logprobs = torch.gather(log_probs, dim=-1, index=shift_labels.unsqueeze(-1)).squeeze(
        -1
    )

    masked_logprobs = per_token_logprobs * shift_mask
    token_counts = shift_mask.sum(dim=-1).clamp(min=1)
    if average:
        return masked_logprobs.sum(dim=-1) / token_counts
    return masked_logprobs.sum(dim=-1)


def compute_preference_loss(
    pi_logps_w,
    pi_logps_l,
    ref_logps_w,
    ref_logps_l,
    beta=0.1,
    loss_type="ipo",
):
    pi_logratios = pi_logps_w - pi_logps_l
    ref_logratios = ref_logps_w - ref_logps_l
    logits = pi_logratios - ref_logratios

    assert loss_type in ["dpo", "ipo"]
    loss = None

    if loss_type == "dpo":
        loss = -F.logsigmoid(beta * logits).mean()
    elif loss_type == "ipo":
        # minimize avg squared distance of logits from 1/(2*beta)
        loss = ((logits - 1 / (2 * beta)) ** 2).mean()

    return loss, logits


def save_checkpoint(model, tokenizer, optimizer, scheduler, output_dir):
    """Save model/tokenizer plus optimizer/scheduler states."""
    os.makedirs(output_dir, exist_ok=True)

    model_dir = os.path.join(output_dir, "model")
    os.makedirs(model_dir, exist_ok=True)

    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    print(f"Model and tokenizer saved to {model_dir}")

    torch.save(
        {
            "scheduler": scheduler.state_dict(),
            "optimizer": optimizer.state_dict(),
        },
        os.path.join(output_dir, "train_states.pth"),
    )
    print(f"Model saved to {output_dir}")


def train(
    model,
    tokenizer,
    reference_model,
    train_dataloader,
    test_dataloader,
    optimizer,
    scheduler,
    num_epochs,
    device="cuda",
    save_model=1,
    output_dir="sft_model",
    gradient_accumulation_steps=1,
    gradient_clipping=1.0,
    beta=0.1,
    average_logps=False,
    loss_type="ipo",
    eval_every_steps=1000,
):
    # TODO(student): implement IPO/DPO-style pairwise optimization.
    # Expected high-level flow:
    # 1) Compute policy log-probs for chosen/rejected responses.
    # 2) Compute frozen-reference log-probs for chosen/rejected responses.
    # 3) Build the pairwise objective (IPO or related variant).
    # 4) Apply gradient accumulation, clipping, logging, and checkpointing.
    average_logps = bool(average_logps)
    device = next(model.parameters()).device
    step = 0

    def forward_log_probs(curr_model, input_ids, attention_mask, is_response_token):
        outputs = curr_model(input_ids=input_ids, attention_mask=attention_mask)
        return compute_sequence_log_probs(
            outputs.logits,
            input_ids,
            is_response_token,
            attention_mask,
            average=average_logps,
        )

    def get_pair_tensors(batch):
        return (
            batch["input_ids_w"].to(device),
            batch["attention_mask_w"].to(device),
            batch["is_response_token_w"].to(device),
            batch["input_ids_l"].to(device),
            batch["attention_mask_l"].to(device),
            batch["is_response_token_l"].to(device),
        )

    def compute_batch_metrics(batch):
        (
            input_ids_w,
            attention_mask_w,
            is_response_token_w,
            input_ids_l,
            attention_mask_l,
            is_response_token_l,
        ) = get_pair_tensors(batch)

        pi_logps_w = forward_log_probs(model, input_ids_w, attention_mask_w, is_response_token_w)
        pi_logps_l = forward_log_probs(model, input_ids_l, attention_mask_l, is_response_token_l)

        with torch.no_grad():
            ref_logps_w = forward_log_probs(
                reference_model, input_ids_w, attention_mask_w, is_response_token_w
            )
            ref_logps_l = forward_log_probs(
                reference_model, input_ids_l, attention_mask_l, is_response_token_l
            )

        loss, logits = compute_preference_loss(
            pi_logps_w,
            pi_logps_l,
            ref_logps_w,
            ref_logps_l,
            beta=beta,
            loss_type=loss_type,
        )
        rewards_w = beta * (pi_logps_w - ref_logps_w)
        rewards_l = beta * (pi_logps_l - ref_logps_l)

        return {
            "loss": loss,
            "logits": logits,
            "rewards_w": rewards_w,
            "rewards_l": rewards_l,
            "reward_accuracy": (rewards_w > rewards_l).float().mean(),
            "reward_margin": (rewards_w - rewards_l).mean(),
        }

    def evaluate(eval_step):
        model.eval()
        test_losses = []
        test_reward_accuracies = []
        test_reward_margins = []
        for batch in tqdm.tqdm(test_dataloader, desc="Eval"):
            with torch.no_grad():
                metrics = compute_batch_metrics(batch)
                test_losses.append(metrics["loss"].item())
                test_reward_accuracies.append(metrics["reward_accuracy"].item())
                test_reward_margins.append(metrics["reward_margin"].item())

        if test_losses:
            wandb.log(
                {
                    "test/loss": sum(test_losses) / len(test_losses),
                    "test/reward_accuracy": sum(test_reward_accuracies)
                    / len(test_reward_accuracies),
                    "test/reward_margin": sum(test_reward_margins) / len(test_reward_margins),
                },
                step=eval_step,
            )
        model.train()
        clear_cache(model)

    last_eval_step = None
    for epoch in tqdm.tqdm(range(num_epochs), desc="Epochs"):
        model.train()
        for batch_idx, batch in enumerate(tqdm.tqdm(train_dataloader, desc="Batches")):
            metrics = compute_batch_metrics(batch)
            loss = metrics["loss"]

            (loss / gradient_accumulation_steps).backward()

            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                if gradient_clipping > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            wandb.log(
                {
                    "train/loss": loss.item(),
                    "train/reward_chosen": metrics["rewards_w"].mean().item(),
                    "train/reward_rejected": metrics["rewards_l"].mean().item(),
                    "train/reward_margin": metrics["reward_margin"].item(),
                    "train/reward_accuracy": metrics["reward_accuracy"].item(),
                    "train/logits": metrics["logits"].mean().item(),
                },
                step=step,
            )
            step += 1

            if eval_every_steps > 0 and step % eval_every_steps == 0:
                evaluate(step)
                last_eval_step = step

    if step > 0 and last_eval_step != step:
        evaluate(step)

    if save_model:
        save_checkpoint(model, tokenizer, optimizer, scheduler, output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="asingh15/qwen-sft-countdown-defaultproj")
    parser.add_argument("--ref_model_name", type=str, default=None)
    parser.add_argument("--dataset_name", type=str, default="asingh15/countdown_tasks_3to4-dpo")
    parser.add_argument("--output_dir", type=str, default="ipo_model")
    parser.add_argument("--max_prompt_length", type=int, default=512)
    parser.add_argument("--max_response_length", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--wandb_project", type=str, default="ipo_default_project")
    parser.add_argument("--wandb_name", type=str, default="test")
    parser.add_argument("--save_model", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", type=int, default=1)
    parser.add_argument("--gradient_clipping", type=float, default=1.0)
    parser.add_argument("--beta", type=float, default=0.1)
    parser.add_argument("--average_logps", type=int, default=0)
    parser.add_argument("--loss_type", type=str, default="ipo")
    parser.add_argument("--eval_every_steps", type=int, default=1000)
    args = parser.parse_args()

    wandb.init(project=args.wandb_project, name=args.wandb_name)
    wandb.config.update(vars(args))

    model, tokenizer, reference_model = get_model(
        args.model_name,
        args.device,
        use_gradient_checkpointing=args.gradient_checkpointing,
        ref_model_name=args.ref_model_name,
    )

    dataloaders = get_dataloaders(
        dataset_name=args.dataset_name,
        tokenizer=tokenizer,
        max_prompt_length=args.max_prompt_length,
        max_response_length=args.max_response_length,
        batch_size=args.batch_size,
        splits=["train", "test"],
        pin_memory=True,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    train_dataloader, test_dataloader = dataloaders["train"], dataloaders["test"]
    # Scheduler steps happen only after an optimizer step, so account for
    # gradient accumulation when estimating total training steps.
    num_steps = len(train_dataloader) * args.num_epochs // args.gradient_accumulation_steps
    warmup_steps = int(num_steps * args.warmup_ratio)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=warmup_steps, num_training_steps=num_steps
    )

    full_output_dir = os.path.join(args.output_dir, args.wandb_project, args.wandb_name)
    os.makedirs(full_output_dir, exist_ok=True)

    train(
        model,
        tokenizer,
        reference_model,
        train_dataloader,
        test_dataloader,
        optimizer,
        scheduler,
        args.num_epochs,
        args.device,
        args.save_model,
        full_output_dir,
        args.gradient_accumulation_steps,
        args.gradient_clipping,
        args.beta,
        args.average_logps,
        args.loss_type,
        args.eval_every_steps,
    )


if __name__ == "__main__":
    main()
