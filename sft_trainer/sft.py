"""Starter SFT training entrypoint for the class project.

This file is intentionally incomplete. Students are expected to implement
`train(...)` while reusing the data/model setup provided here.
"""

import sys
from pathlib import Path

# Allow `python sft_trainer/sft.py` to resolve imports from project root.
PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup
import gc
import argparse
import os
from sft_trainer.sft_dataset import get_dataloaders
import wandb
import torch.nn.functional as F
import tqdm.auto as tqdm

# os.environ['WANDB_MODE'] = 'offline'
import time


def get_model(model_name, device="cuda", use_gradient_checkpointing=True):
    """Load policy model + tokenizer for SFT training."""
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Enable gradient checkpointing to reduce memory (trades compute for memory)
    if use_gradient_checkpointing:
        model.gradient_checkpointing_enable()
        print("Gradient checkpointing enabled")

    model.train()
    return model, tokenizer


def clear_cache(model):
    """Best-effort GPU/CPU cache cleanup between heavy steps."""
    torch.cuda.empty_cache()
    gc.collect()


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


def get_response_mask(is_response_token, attention_mask):
    """Mask shifted next-token positions that correspond to real response tokens."""
    shift_response_mask = is_response_token[:, 1:].contiguous().bool()
    if attention_mask is not None:
        shift_response_mask &= attention_mask[:, 1:].contiguous().bool()
    return shift_response_mask


def compute_response_loss(logits, input_ids, is_response_token, attention_mask=None):
    """Compute next-token CE loss over response tokens only."""
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    shift_response_mask = get_response_mask(is_response_token, attention_mask)

    token_losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    ).view_as(shift_labels)
    if shift_response_mask.sum() == 0:
        return token_losses.new_tensor(0.0)
    return token_losses[shift_response_mask].mean()


def compute_response_token_accuracy_counts(
    logits, input_ids, is_response_token, attention_mask=None
):
    """Count argmax next-token matches over non-padding response tokens."""
    shift_labels = input_ids[:, 1:].contiguous()
    shift_response_mask = get_response_mask(is_response_token, attention_mask)
    total_tokens = shift_response_mask.sum()
    if total_tokens == 0:
        return logits.new_tensor(0), total_tokens

    predictions = logits[:, :-1, :].argmax(dim=-1)
    correct_tokens = (predictions == shift_labels) & shift_response_mask
    return correct_tokens.sum(), total_tokens


def compute_response_token_accuracy(logits, input_ids, is_response_token, attention_mask=None):
    """Compute argmax next-token accuracy over non-padding response tokens."""
    correct_tokens, total_tokens = compute_response_token_accuracy_counts(
        logits, input_ids, is_response_token, attention_mask
    )
    if total_tokens == 0:
        return logits.new_tensor(0.0)
    return correct_tokens.float() / total_tokens.float()


def train(
    model,
    tokenizer,
    train_dataloader,
    test_dataloader,
    optimizer,
    scheduler,
    num_epochs,
    device="cuda",
    save_model=100,
    output_dir="sft_model",
    gradient_accumulation_steps=1,
    gradient_clipping=1.0,
):
    # TODO(student): implement the SFT optimization loop.
    # Expected high-level flow:
    # 1) Forward pass on `input_ids` and compute token-level log-probs.
    # 2) Mask loss to response tokens only using `is_response_token`.
    # 3) Backprop, optionally clip gradients, then optimizer/scheduler steps.
    # 4) Periodically evaluate on `test_dataloader` and log metrics to W&B.
    # 5) Save checkpoints under `output_dir` when requested.
    step = 0
    model = torch.compile(model)

    for epoch in tqdm.tqdm(range(num_epochs), desc="Epochs"):
        for batch_idx, batch in tqdm.tqdm(enumerate(train_dataloader), desc="Batches"):
            start_time = time.time()
            input_ids, attention_mask, is_response_token = (
                batch["input_ids"],
                batch["attention_mask"],
                batch["is_response_token"],
            )
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            is_response_token = is_response_token.to(device)

            forward_pass = model(input_ids, attention_mask=attention_mask)
            loss = compute_response_loss(
                forward_pass.logits, input_ids, is_response_token, attention_mask
            )
            token_accuracy = compute_response_token_accuracy(
                forward_pass.logits, input_ids, is_response_token, attention_mask
            )
            (loss / gradient_accumulation_steps).backward()
            end_time = time.time()
            wandb.log(
                {
                    "train/loss": loss.item(),
                    "train/token_accuracy": token_accuracy.item(),
                },
                step=step,
            )
            print(
                f"Step: {step}, Loss: {loss.item()}, "
                f"Token Acc: {token_accuracy.item():.4f}, "
                f"time: {(end_time - start_time) * 1000:.2f}ms"
            )
            if (batch_idx + 1) % gradient_accumulation_steps == 0:
                if gradient_clipping > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), gradient_clipping)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

            step += 1

        # test
        model.eval()
        test_losses = []
        test_correct_tokens = 0
        test_total_tokens = 0
        for batch_idx, batch in enumerate(tqdm.tqdm(test_dataloader, desc="Batches")):
            input_ids, attention_mask, is_response_token = (
                batch["input_ids"],
                batch["attention_mask"],
                batch["is_response_token"],
            )
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            is_response_token = is_response_token.to(device)
            with torch.no_grad():
                forward_pass = model(input_ids, attention_mask=attention_mask)
                loss = compute_response_loss(
                    forward_pass.logits, input_ids, is_response_token, attention_mask
                )
                correct_tokens, total_tokens = compute_response_token_accuracy_counts(
                    forward_pass.logits, input_ids, is_response_token, attention_mask
                )
                test_losses.append(loss.item())
                test_correct_tokens += correct_tokens.item()
                test_total_tokens += total_tokens.item()
        if test_losses:
            wandb.log(
                {
                    "test/loss": sum(test_losses) / len(test_losses),
                    "test/token_accuracy": test_correct_tokens / max(test_total_tokens, 1),
                },
                step=step,
            )
        model.train()

    if save_model:
        save_checkpoint(model, tokenizer, optimizer, scheduler, output_dir)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--dataset_name", type=str, default="Asap7772/cog_behav_all_strategies")
    parser.add_argument("--output_dir", type=str, default="sft_model")
    parser.add_argument("--max_prompt_length", type=int, default=512)
    parser.add_argument("--max_response_length", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_epochs", type=int, default=1)
    parser.add_argument("--learning_rate", type=float, default=5e-6)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--wandb_project", type=str, default="sft_default_project")
    parser.add_argument("--wandb_name", type=str, default="test")
    parser.add_argument("--save_model", type=int, default=1)
    parser.add_argument("--gradient_checkpointing", type=int, default=1)
    parser.add_argument("--gradient_clipping", type=float, default=1.0)
    args = parser.parse_args()

    wandb.init(project=args.wandb_project, name=args.wandb_name)
    wandb.config.update(vars(args))

    model, tokenizer = get_model(
        args.model_name, args.device, use_gradient_checkpointing=args.gradient_checkpointing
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
    )


if __name__ == "__main__":
    main()
