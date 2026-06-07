from __future__ import annotations

import math
import copy
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_trainable(model_name: str, device: str = "cuda", gradient_checkpointing: bool = True):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )
    model.to(torch.device(device if torch.cuda.is_available() else "cpu"))
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
    model.train()
    return model, tokenizer


def clone_reference(model):
    ref = copy.deepcopy(model)
    for param in ref.parameters():
        param.requires_grad = False
    ref.eval()
    return ref


def save_model(model, tokenizer, output_dir: str | Path) -> str:
    model_dir = Path(output_dir) / "model"
    if model_dir.exists():
        shutil.rmtree(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    return str(model_dir)


def tokenize_prompt_response(
    tokenizer,
    prompts: list[str],
    responses: list[str],
    max_prompt_length: int = 512,
    max_response_length: int = 1024,
) -> dict[str, torch.Tensor]:
    pad_id = tokenizer.pad_token_id
    prompt_ids = [tokenizer(p, add_special_tokens=False)["input_ids"][-max_prompt_length:] for p in prompts]
    response_ids = [
        tokenizer(r, add_special_tokens=False)["input_ids"][:max_response_length] for r in responses
    ]
    prompt_width = max(len(x) for x in prompt_ids)
    response_width = max(max(len(x), 1) for x in response_ids)
    input_rows = []
    attention_rows = []
    response_mask_rows = []
    for p_ids, r_ids in zip(prompt_ids, response_ids):
        p_pad = [pad_id] * (prompt_width - len(p_ids))
        r_pad = [pad_id] * (response_width - len(r_ids))
        input_rows.append(p_pad + p_ids + r_ids + r_pad)
        attention_rows.append([0] * len(p_pad) + [1] * len(p_ids) + [1] * len(r_ids) + [0] * len(r_pad))
        response_mask_rows.append([0] * (len(p_pad) + len(p_ids)) + [1] * len(r_ids) + [0] * len(r_pad))
    return {
        "input_ids": torch.tensor(input_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attention_rows, dtype=torch.long),
        "is_response_token": torch.tensor(response_mask_rows, dtype=torch.long),
    }


def response_token_mask(is_response_token, attention_mask):
    mask = is_response_token[:, 1:].contiguous().bool()
    if attention_mask is not None:
        mask &= attention_mask[:, 1:].contiguous().bool()
    return mask


def sequence_log_probs(
    model,
    input_ids,
    attention_mask,
    is_response_token,
    average: bool = True,
) -> torch.Tensor:
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :].contiguous()
    labels = input_ids[:, 1:].contiguous()
    mask = response_token_mask(is_response_token, attention_mask)
    log_probs = F.log_softmax(logits, dim=-1)
    token_logps = torch.gather(log_probs, dim=-1, index=labels.unsqueeze(-1)).squeeze(-1)
    summed = (token_logps * mask).sum(dim=-1)
    if average:
        return summed / mask.sum(dim=-1).clamp(min=1)
    return summed


def per_sequence_ce_loss(
    model,
    tokenizer,
    prompts: list[str],
    responses: list[str],
    max_prompt_length: int = 512,
    max_response_length: int = 1024,
) -> torch.Tensor:
    device = next(model.parameters()).device
    toks = tokenize_prompt_response(tokenizer, prompts, responses, max_prompt_length, max_response_length)
    input_ids = toks["input_ids"].to(device)
    attention_mask = toks["attention_mask"].to(device)
    is_response_token = toks["is_response_token"].to(device)
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs.logits[:, :-1, :].contiguous()
    labels = input_ids[:, 1:].contiguous()
    mask = response_token_mask(is_response_token, attention_mask)
    losses = F.cross_entropy(
        logits.view(-1, logits.size(-1)),
        labels.view(-1),
        reduction="none",
    ).view_as(labels)
    return (losses * mask).sum(dim=-1) / mask.sum(dim=-1).clamp(min=1)


def sample_rollouts_hf(
    model,
    tokenizer,
    prompts: list[str],
    group_size: int,
    temperature: float = 0.7,
    top_p: float = 0.95,
    top_k: int = 20,
    max_new_tokens: int = 512,
    max_model_len: int = 2048,
    generation_batch_size: int = 64,
) -> tuple[list[list[str]], float]:
    start = time.time()
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    texts = [prompt for prompt in prompts for _ in range(group_size)]
    flat_responses = []
    generation_batch_size = max(1, generation_batch_size)
    with torch.no_grad():
        for chunk_start in range(0, len(texts), generation_batch_size):
            chunk = texts[chunk_start : chunk_start + generation_batch_size]
            encoded = tokenizer(
                chunk,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_model_len - max_new_tokens,
            ).to(device)
            start_width = int(encoded["input_ids"].shape[1])
            outputs = model.generate(
                **encoded,
                do_sample=temperature > 0,
                temperature=max(temperature, 1e-5),
                top_p=top_p,
                top_k=top_k,
                max_new_tokens=max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            for row in outputs:
                flat_responses.append(tokenizer.decode(row[start_width:], skip_special_tokens=True))
    responses = []
    cursor = 0
    for _ in prompts:
        group = []
        for _ in range(group_size):
            group.append(flat_responses[cursor])
            cursor += 1
        responses.append(group)
    if was_training:
        model.train()
    return responses, time.time() - start


def teacher_avg_logps(
    teacher_model,
    tokenizer,
    prompts: list[str],
    responses: list[str],
    batch_size: int = 4,
) -> list[float]:
    device = next(teacher_model.parameters()).device
    scores = []
    teacher_model.eval()
    with torch.no_grad():
        for start in range(0, len(prompts), batch_size):
            toks = tokenize_prompt_response(
                tokenizer,
                prompts[start : start + batch_size],
                responses[start : start + batch_size],
            )
            input_ids = toks["input_ids"].to(device)
            attention_mask = toks["attention_mask"].to(device)
            mask = toks["is_response_token"].to(device)
            scores.extend(sequence_log_probs(teacher_model, input_ids, attention_mask, mask, average=True).float().cpu().tolist())
    return scores


def weighted_sft_update(
    model,
    tokenizer,
    optimizer,
    prompts: list[str],
    responses: list[str],
    weights: list[float],
    microbatch_size: int = 32,
) -> float:
    if not prompts:
        return 0.0
    model.train()
    weight_np = np.asarray(weights, dtype=np.float32)
    weight_np = weight_np / max(float(weight_np.mean()), 1e-6)
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    total_count = max(len(prompts), 1)
    for start in range(0, len(prompts), microbatch_size):
        end = min(start + microbatch_size, len(prompts))
        losses = per_sequence_ce_loss(
            model,
            tokenizer,
            prompts[start:end],
            responses[start:end],
        )
        weight_t = torch.tensor(weight_np[start:end], dtype=losses.dtype, device=losses.device)
        loss = (losses * weight_t).sum() / total_count
        loss.backward()
        total_loss += float(loss.detach().cpu())
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return total_loss


def rloo_update(
    model,
    tokenizer,
    optimizer,
    prompts: list[str],
    grouped_responses: list[list[str]],
    grouped_rewards: list[list[float]],
) -> float:
    flat_prompts = [prompt for prompt, group in zip(prompts, grouped_responses) for _ in group]
    flat_responses = [response for group in grouped_responses for response in group]
    group_size = len(grouped_responses[0]) if grouped_responses else 1
    rewards = torch.tensor([r for group in grouped_rewards for r in group], dtype=torch.float32)
    device = next(model.parameters()).device
    toks = tokenize_prompt_response(tokenizer, flat_prompts, flat_responses)
    input_ids = toks["input_ids"].to(device)
    attention_mask = toks["attention_mask"].to(device)
    mask = toks["is_response_token"].to(device)
    rewards = rewards.to(device)
    logps = sequence_log_probs(model, input_ids, attention_mask, mask, average=False)
    grouped = rewards.view(-1, group_size)
    baseline = (grouped.sum(dim=1, keepdim=True) - grouped) / max(group_size - 1, 1)
    advantages = (grouped - baseline).reshape(-1).detach()
    loss = -(advantages * logps).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach().cpu())


def margin_ipo_update(
    model,
    ref_model,
    tokenizer,
    optimizer,
    pairs: list[dict[str, Any]],
    beta: float = 0.1,
    margin_alpha: float = 1.0,
) -> float:
    if not pairs:
        return 0.0
    prompts = [p["prompt"] for p in pairs]
    chosen = [p["chosen"] for p in pairs]
    rejected = [p["rejected"] for p in pairs]
    margins = torch.tensor([margin_alpha * p["margin"] for p in pairs], dtype=torch.float32)
    device = next(model.parameters()).device
    toks_c = tokenize_prompt_response(tokenizer, prompts, chosen)
    toks_r = tokenize_prompt_response(tokenizer, prompts, rejected)
    ids_c, attn_c, mask_c = (
        toks_c["input_ids"].to(device),
        toks_c["attention_mask"].to(device),
        toks_c["is_response_token"].to(device),
    )
    ids_r, attn_r, mask_r = (
        toks_r["input_ids"].to(device),
        toks_r["attention_mask"].to(device),
        toks_r["is_response_token"].to(device),
    )
    pi_c = sequence_log_probs(model, ids_c, attn_c, mask_c, average=True)
    pi_r = sequence_log_probs(model, ids_r, attn_r, mask_r, average=True)
    with torch.no_grad():
        ref_c = sequence_log_probs(ref_model, ids_c, attn_c, mask_c, average=True)
        ref_r = sequence_log_probs(ref_model, ids_r, attn_r, mask_r, average=True)
    logits = beta * ((pi_c - pi_r) - (ref_c - ref_r)) - margins.to(device)
    loss = -F.logsigmoid(logits).mean()
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    return float(loss.detach().cpu())


def softmax_group_weights(group_scores: list[float], temperature: float = 1.0) -> list[float]:
    values = np.asarray(group_scores, dtype=np.float64) / max(temperature, 1e-6)
    values = values - values.max()
    probs = np.exp(values)
    probs = probs / max(probs.sum(), 1e-12)
    return probs.astype(np.float32).tolist()


def verifier_gate(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=np.float32)
    std = float(arr.std())
    if std < 1e-6:
        return [float(v > arr.mean()) for v in arr]
    adv = (arr - arr.mean()) / (std + 1e-6)
    return np.clip(adv, 0.0, 2.0).astype(np.float32).tolist()
