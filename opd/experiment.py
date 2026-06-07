from __future__ import annotations

import csv
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import wandb

from opd.countdown import (
    load_countdown_records,
    save_jsonl,
    summarize_eval,
    support_bucket,
    verification_to_dict,
    verifier_value,
    verify_response,
)
from opd.modeling import (
    clone_reference,
    load_trainable,
    margin_ipo_update,
    rloo_update,
    sample_rollouts_hf,
    save_model,
    softmax_group_weights,
    teacher_avg_logps,
    verifier_gate,
    weighted_sft_update,
)
from opd.plots import save_training_plots


def flatten_prompt_major(prompts: list[str], groups: list[list[str]]) -> tuple[list[str], list[str]]:
    return [p for p, group in zip(prompts, groups) for _ in group], [r for group in groups for r in group]


def verify_groups(responses: list[list[str]], ground_truths: list[dict[str, Any]]):
    return [[verify_response(response, gt) for response in group] for group, gt in zip(responses, ground_truths)]


def build_generation_table(
    step: int,
    prompts: list[str],
    responses: list[list[str]],
    verifications,
    max_rows: int = 32,
) -> wandb.Table:
    rows = []
    for prompt, group, group_vs in zip(prompts, responses, verifications):
        for response, v in zip(group, group_vs):
            rows.append((prompt, response, v))
    rows = rows[:max_rows]
    table = wandb.Table(
        columns=[
            "step",
            "prompt",
            "response",
            "correct",
            "valid_expression",
            "valid_number_use",
            "score",
            "target_error",
            "tokens",
            "answer",
        ]
    )
    for prompt, response, v in rows:
        table.add_data(
            step,
            prompt,
            response,
            v.correct,
            v.valid_expression,
            v.valid_number_use,
            v.score,
            v.target_error,
            v.tokens,
            v.answer,
        )
    return table


def build_support_map(
    model,
    tokenizer,
    records: list[dict[str, Any]],
    k: int,
    output_path: str | Path,
    batch_size: int,
    temperature: float,
    max_new_tokens: int,
    generation_batch_size: int,
) -> dict[str, Any]:
    rows = []
    all_verifications = []
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        print(f"support_map {start + len(batch)}/{len(records)} prompts", flush=True)
        prompts = [r["prompt"] for r in batch]
        gts = [r["ground_truth"] for r in batch]
        responses, _ = sample_rollouts_hf(
            model,
            tokenizer,
            prompts,
            group_size=k,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            generation_batch_size=generation_batch_size,
        )
        verifications = verify_groups(responses, gts)
        all_verifications.extend(verifications)
        for idx, (record, group, group_vs) in enumerate(zip(batch, responses, verifications), start=start):
            corrects = [bool(v.correct) for v in group_vs]
            rows.append(
                {
                    "idx": idx,
                    "prompt": record["prompt"],
                    "ground_truth": record["ground_truth"],
                    "correct_count": int(sum(corrects)),
                    "first_correct": bool(corrects[0]) if corrects else False,
                    "bucket": support_bucket(int(sum(corrects)), k),
                    "responses": group,
                    "verifications": [verification_to_dict(v) for v in group_vs],
                }
            )
    save_jsonl(output_path, rows)
    correct_counts = [row["correct_count"] for row in rows]
    first_corrects = [row["first_correct"] for row in rows]
    return {
        "rows": rows,
        "correct_counts": correct_counts,
        "first_corrects": first_corrects,
        "base_pass_at_1": float(np.mean(first_corrects)) if first_corrects else 0.0,
        "base_pass_at_k": float(np.mean([c > 0 for c in correct_counts])) if correct_counts else 0.0,
    }


def evaluate_by_support(
    model,
    tokenizer,
    records: list[dict[str, Any]],
    support_map: dict[str, Any],
    eval_k: int,
    batch_size: int,
    temperature: float,
    max_new_tokens: int,
    generation_batch_size: int,
) -> tuple[dict[str, float], wandb.Table]:
    grouped_verifications = []
    table = None
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        print(f"eval_sample {start + len(batch)}/{len(records)} prompts", flush=True)
        prompts = [r["prompt"] for r in batch]
        gts = [r["ground_truth"] for r in batch]
        responses, _ = sample_rollouts_hf(
            model,
            tokenizer,
            prompts,
            group_size=eval_k,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            generation_batch_size=generation_batch_size,
        )
        verifications = verify_groups(responses, gts)
        grouped_verifications.extend(verifications)
        if table is None:
            table = build_generation_table(0, prompts, responses, verifications)
    metrics = summarize_eval(
        grouped_verifications,
        base_support_counts=support_map["correct_counts"],
        base_k=len(support_map["rows"][0]["responses"]) if support_map.get("rows") else eval_k,
        base_first_corrects=support_map["first_corrects"],
        eval_k_values=tuple(k for k in (1, 4, 16, 64) if k <= eval_k),
    )
    base_pass1 = support_map.get("base_pass_at_1", 0.0)
    base_passk = support_map.get("base_pass_at_k", 0.0)
    denom = max(base_passk - base_pass1, 1e-8)
    metrics["conversion_rate"] = float((metrics.get("pass_at_1", 0.0) - base_pass1) / denom)
    metrics["base_pass_at_1"] = base_pass1
    metrics["base_pass_at_support_k"] = base_passk
    return metrics, table or wandb.Table(columns=["step"])


def batch_records(records: list[dict[str, Any]], step: int, batch_size: int) -> list[dict[str, Any]]:
    start = (step * batch_size) % len(records)
    batch = records[start : start + batch_size]
    if len(batch) < batch_size:
        batch = batch + records[: batch_size - len(batch)]
    return batch


def build_margin_pairs(prompts, responses, verifications, max_pairs_per_prompt: int = 2):
    pairs = []
    for prompt, group, group_vs in zip(prompts, responses, verifications):
        ranked = sorted(zip(group, group_vs), key=lambda x: x[1].score, reverse=True)
        if len(ranked) < 2:
            continue
        best_response, best_v = ranked[0]
        for rejected, rejected_v in ranked[-max_pairs_per_prompt:]:
            margin = max(0.0, verifier_value(best_v) - verifier_value(rejected_v))
            if margin > 0 and best_response != rejected:
                pairs.append({"prompt": prompt, "chosen": best_response, "rejected": rejected, "margin": margin})
    return pairs


def run_countdown_opd_experiment(
    method: str,
    student_model: str,
    teacher_model: str,
    dataset_name: str,
    output_root: str,
    wandb_project: str,
    wandb_name: str,
    train_split: str = "train",
    eval_split: str = "test",
    train_size: int = 2048,
    eval_size: int = 256,
    support_k: int = 64,
    eval_k: int = 16,
    num_steps: int = 200,
    batch_size: int = 8,
    group_size: int = 8,
    pre_sft_batch_size: int = 8,
    train_microbatch_size: int = 32,
    generation_batch_size: int = 64,
    eval_every: int = 25,
    learning_rate: float = 2e-6,
    weight_decay: float = 0.01,
    temperature: float = 0.7,
    max_new_tokens: int = 512,
    device: str = "cuda",
    seed: int = 0,
    support_map_override: dict[str, Any] | None = None,
) -> str:
    assert method in {
        "baseline",
        "opd_vanilla",
        "opd_verifier_gated",
        "opd_correct_only",
        "opd_valid_only",
        "margin_ipo",
        "rloo",
        "rloo_then_opd",
        "opd_then_rloo",
        "adaptive_rloo_opd",
    }
    output_dir = Path(output_root) / method
    output_dir.mkdir(parents=True, exist_ok=True)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    train_records = load_countdown_records(dataset_name, train_split, train_size)
    eval_records = load_countdown_records(dataset_name, eval_split, eval_size)
    model, tokenizer = load_trainable(student_model, device=device)
    needs_teacher = method in {
        "opd_vanilla",
        "opd_verifier_gated",
        "opd_correct_only",
        "opd_valid_only",
        "rloo_then_opd",
        "opd_then_rloo",
        "adaptive_rloo_opd",
    }
    needs_ref = method == "margin_ipo"
    teacher = None
    if needs_teacher:
        teacher, _ = load_trainable(teacher_model, device=device)
        teacher.eval()
    ref_model = clone_reference(model) if needs_ref else None
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    run = wandb.init(project=wandb_project, name=wandb_name)
    wandb.config.update(
        {
            "method": method,
            "student_model": student_model,
            "teacher_model": teacher_model,
            "dataset_name": dataset_name,
            "train_size": train_size,
            "eval_size": eval_size,
            "support_k": support_k,
            "eval_k": eval_k,
            "num_steps": num_steps,
            "batch_size": batch_size,
            "group_size": group_size,
            "pre_sft_batch_size": pre_sft_batch_size,
            "train_microbatch_size": train_microbatch_size,
            "generation_batch_size": generation_batch_size,
            "learning_rate": learning_rate,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "seed": seed,
        }
    )

    history_path = output_dir / "history.csv"
    support_path = output_dir / "base_support_map.jsonl"
    if support_map_override is None:
        support_map = build_support_map(
            model,
            tokenizer,
            eval_records,
            support_k,
            support_path,
            batch_size=max(1, pre_sft_batch_size),
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            generation_batch_size=generation_batch_size,
        )
    else:
        support_map = support_map_override
        save_jsonl(support_path, support_map.get("rows", []))
    history_rows: list[dict[str, float]] = []

    def log_eval(step: int) -> None:
        metrics, table = evaluate_by_support(
            model,
            tokenizer,
            eval_records,
            support_map,
            eval_k=eval_k,
            batch_size=max(1, pre_sft_batch_size),
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            generation_batch_size=generation_batch_size,
        )
        row = {"step": float(step)}
        row.update({f"eval/{k}": v for k, v in metrics.items()})
        history_rows.append(row)
        wandb.log({**row, "eval/generations": table}, step=step)
        print(
            f"eval step={step} pass1={metrics.get('pass_at_1', 0.0):.3f} "
            f"passK={metrics.get(f'pass_at_{eval_k}', 0.0):.3f} "
            f"conversion={metrics.get('conversion_rate', 0.0):.3f}",
            flush=True,
        )

    log_eval(0)
    if method == "baseline":
        save_model(model, tokenizer, output_dir / "final")
        run.finish()
        return str(output_dir)

    for step in range(1, num_steps + 1):
        step_start = time.time()
        batch = batch_records(train_records, step - 1, batch_size)
        prompts = [r["prompt"] for r in batch]
        gts = [r["ground_truth"] for r in batch]
        responses, sample_seconds = sample_rollouts_hf(
            model,
            tokenizer,
            prompts,
            group_size=group_size,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            generation_batch_size=generation_batch_size,
        )
        verifications = verify_groups(responses, gts)
        rewards = [[v.score for v in group] for group in verifications]
        flat_prompts, flat_responses = flatten_prompt_major(prompts, responses)
        loss = 0.0
        compatibility_metrics: dict[str, float] = {}

        phase_method = method
        if method == "rloo_then_opd":
            phase_method = "rloo" if step <= num_steps // 2 else "opd_verifier_gated"
        elif method == "opd_then_rloo":
            phase_method = "opd_verifier_gated" if step <= num_steps // 2 else "rloo"
        elif method == "adaptive_rloo_opd":
            batch_success = float(np.mean([any(v.correct for v in group) for group in verifications]))
            phase_method = "rloo" if batch_success < 0.25 else "opd_verifier_gated"

        if phase_method == "rloo":
            loss = rloo_update(model, tokenizer, optimizer, prompts, responses, rewards)
        elif phase_method == "margin_ipo":
            if ref_model is None:
                ref_model = clone_reference(model)
            pairs = build_margin_pairs(prompts, responses, verifications)
            loss = margin_ipo_update(model, ref_model, tokenizer, optimizer, pairs)
        else:
            if teacher is None:
                teacher, _ = load_trainable(teacher_model, device=device)
                teacher.eval()
            teacher_scores = teacher_avg_logps(teacher, tokenizer, flat_prompts, flat_responses)
            with torch.no_grad():
                student_scores = teacher_avg_logps(model, tokenizer, flat_prompts, flat_responses)
            advantages = np.asarray(teacher_scores) - np.asarray(student_scores)
            compatibility_metrics = {
                "train/teacher_advantage_mean": float(advantages.mean()),
                "train/teacher_advantage_std": float(advantages.std()),
                "train/teacher_logp_mean": float(np.mean(teacher_scores)),
                "train/student_logp_mean": float(np.mean(student_scores)),
            }
            flat_weights = []
            cursor = 0
            for group_vs in verifications:
                group_scores = teacher_scores[cursor : cursor + len(group_vs)]
                teacher_weights = softmax_group_weights(group_scores, temperature=0.5)
                gates = [1.0 for _ in group_vs]
                if phase_method == "opd_verifier_gated":
                    gates = verifier_gate([v.score for v in group_vs])
                elif phase_method == "opd_correct_only":
                    gates = [float(v.correct) for v in group_vs]
                elif phase_method == "opd_valid_only":
                    gates = [float(v.valid_expression and v.valid_number_use) for v in group_vs]
                weighted = [tw * gate for tw, gate in zip(teacher_weights, gates)]
                if sum(weighted) <= 1e-8:
                    weighted = [1.0 / len(group_vs) for _ in group_vs]
                flat_weights.extend(weighted)
                cursor += len(group_vs)
            loss = weighted_sft_update(
                model,
                tokenizer,
                optimizer,
                flat_prompts,
                flat_responses,
                flat_weights,
                microbatch_size=train_microbatch_size,
            )

        flat_vs = [v for group in verifications for v in group]
        train_metrics = {
            "train/reward": float(np.mean([v.score for v in flat_vs])),
            "train/pass_at_1_sample": float(np.mean([v.correct for v in flat_vs])),
            "train/valid_expression_rate": float(np.mean([v.valid_expression for v in flat_vs])),
            "train/avg_tokens": float(np.mean([v.tokens for v in flat_vs])),
            "train/loss": float(loss),
            "train/sample_seconds": sample_seconds,
            "train/step_seconds": time.time() - step_start,
        }
        train_metrics.update(compatibility_metrics)
        wandb.log(
            {
                "step": step,
                **train_metrics,
                "train/generations": build_generation_table(step, prompts, responses, verifications),
            },
            step=step,
        )
        if step % 5 == 0 or step == 1:
            print(
                f"step={step} method={phase_method} reward={train_metrics['train/reward']:.3f} "
                f"correct={train_metrics['train/pass_at_1_sample']:.3f} loss={loss:.4f}",
                flush=True,
            )
        if eval_every > 0 and step % eval_every == 0:
            log_eval(step)
            save_model(model, tokenizer, output_dir / "checkpoints" / f"step_{step}")

    save_model(model, tokenizer, output_dir / "final")
    if history_rows:
        keys = sorted({k for row in history_rows for k in row})
        with history_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(history_rows)
        figures = save_training_plots(history_path, output_dir / "figures")
        wandb.log({"figures": [wandb.Image(path) for path in figures]}, step=num_steps + 1)
    run.finish()
    return str(output_dir)
