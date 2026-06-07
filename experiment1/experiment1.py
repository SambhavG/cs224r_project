from __future__ import annotations

import os
import random
import time
from pathlib import Path
from typing import Any

import modal

from opd.modal_common import REMOTE_PROJECT_ROOT, function_kwargs, volume


app = modal.App("countdown-large-teacher-support-study")


@app.function(**function_kwargs())
def run_experiment(
    mode: str = "opd",
    student_model: str = "asingh15/qwen-sft-countdown-defaultproj",
    teacher_model: str = "Qwen/Qwen2.5-7B-Instruct",
    dataset_name: str = "asingh15/countdown_tasks_3to4",
    split: str = "train",
    output_root: str = "/vol/results/countdown_opd_large_teacher_support",
    wandb_project: str = "countdown_opd_large_teacher_support",
    wandb_name: str | None = None,
    seed: int = 224,
    train_size: int = 2048,
    eval_size: int = 100,
    eval_samples: int = 16,
    num_steps: int = 200,
    batch_size: int = 64,
    group_size: int = 4,
    eval_every: int = 50,
    learning_rate: float = 2e-6,
    weight_decay: float = 0.01,
    temperature: float = 0.7,
    max_new_tokens: int = 768,
    generation_batch_size: int = 64,
    train_microbatch_size: int = 32,
) -> str:
    os.chdir(REMOTE_PROJECT_ROOT)

    import numpy as np
    import torch
    import wandb
    from datasets import load_dataset

    from opd.countdown import normalize_record, verify_response
    from opd.experiment import batch_records, flatten_prompt_major, verify_groups
    from opd.modeling import (
        load_trainable,
        sample_rollouts_hf,
        save_model,
        softmax_group_weights,
        teacher_avg_logps,
        sequence_log_probs,
        tokenize_prompt_response,
        weighted_sft_update,
    )

    assert mode in {"opd", "rloo"}

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    def load_fixed_records() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        ds = load_dataset(dataset_name, split=split).shuffle(seed=seed)
        total = min(eval_size + train_size, len(ds))
        rows = [normalize_record(dict(row)) for row in ds.select(range(total))]
        return rows[:eval_size], rows[eval_size:]

    def bucket_name(successes: int) -> str:
        if successes == 0:
            return "support_0_of_16"
        if successes == 1:
            return "support_1_of_16"
        if successes <= 3:
            return "support_2_to_3_of_16"
        return "support_4_plus_of_16"

    def build_full_table(
        records: list[dict[str, Any]],
        student_groups: list[list[str]],
        teacher_groups: list[list[str]],
        student_vs,
        teacher_vs,
    ) -> tuple[wandb.Table, list[str], list[int]]:
        columns = [
            "prompt_idx",
            "bucket",
            "student_pass_at_1",
            "student_pass_at_16",
            "student_successes_of_16",
            "student_success_rate",
            "teacher_pass_at_1",
            "teacher_pass_at_16",
            "teacher_successes_of_16",
            "teacher_success_rate",
            "numbers",
            "target",
            "prompt",
        ]
        for i in range(eval_samples):
            columns.extend(
                [
                    f"student_response_{i}",
                    f"student_correct_{i}",
                    f"teacher_response_{i}",
                    f"teacher_correct_{i}",
                ]
            )
        table = wandb.Table(columns=columns)
        buckets: list[str] = []
        counts: list[int] = []
        for idx, (record, s_group, t_group, s_vg, t_vg) in enumerate(
            zip(records, student_groups, teacher_groups, student_vs, teacher_vs)
        ):
            s_correct = [bool(v.correct) for v in s_vg]
            t_correct = [bool(v.correct) for v in t_vg]
            s_count = int(sum(s_correct))
            t_count = int(sum(t_correct))
            bucket = bucket_name(s_count)
            buckets.append(bucket)
            counts.append(s_count)
            row: list[Any] = [
                idx,
                bucket,
                int(s_correct[0]) if s_correct else 0,
                int(any(s_correct)),
                s_count,
                s_count / max(len(s_correct), 1),
                int(t_correct[0]) if t_correct else 0,
                int(any(t_correct)),
                t_count,
                t_count / max(len(t_correct), 1),
                ",".join(str(x) for x in record["ground_truth"]["numbers"]),
                record["ground_truth"]["target"],
                record["prompt"],
            ]
            for i in range(eval_samples):
                row.extend([s_group[i], int(s_correct[i]), t_group[i], int(t_correct[i])])
            table.add_data(*row)
        return table, buckets, counts

    def metric_dict(grouped_vs, buckets: list[str]) -> dict[str, float]:
        correct = np.array([[bool(v.correct) for v in group] for group in grouped_vs], dtype=bool)
        out: dict[str, float] = {
            "overall/pass_at_1": float(correct[:, 0].mean()),
            "overall/pass_at_16": float(correct.any(axis=1).mean()),
            "overall/success_rate": float(correct.mean()),
            "overall/successes_total": float(correct.sum()),
            "overall/num_prompts": float(correct.shape[0]),
            "overall/num_samples": float(correct.shape[1]),
        }
        bucket_arr = np.array(buckets)
        for name in [
            "support_0_of_16",
            "support_1_of_16",
            "support_2_to_3_of_16",
            "support_4_plus_of_16",
        ]:
            mask = bucket_arr == name
            out[f"{name}/num_prompts"] = float(mask.sum())
            if mask.any():
                sub = correct[mask]
                out[f"{name}/pass_at_1"] = float(sub[:, 0].mean())
                out[f"{name}/pass_at_16"] = float(sub.any(axis=1).mean())
                out[f"{name}/success_rate"] = float(sub.mean())
        return out

    def eval_student(
        step: int, model, tokenizer, records: list[dict[str, Any]], buckets: list[str]
    ) -> dict[str, float]:
        all_vs = []
        table = wandb.Table(
            columns=[
                "step",
                "prompt_idx",
                "bucket",
                "pass_at_1",
                "pass_at_16",
                "successes_of_16",
                "success_rate",
                "prompt",
            ]
            + [f"response_{i}" for i in range(eval_samples)]
            + [f"correct_{i}" for i in range(eval_samples)]
        )
        for start in range(0, len(records), max(1, batch_size)):
            batch = records[start : start + batch_size]
            print(
                f"eval step={step} sample {start + len(batch)}/{len(records)} prompts", flush=True
            )
            prompts = [r["prompt"] for r in batch]
            gts = [r["ground_truth"] for r in batch]
            responses, _ = sample_rollouts_hf(
                model,
                tokenizer,
                prompts,
                group_size=eval_samples,
                temperature=temperature,
                max_new_tokens=max_new_tokens,
                generation_batch_size=generation_batch_size,
            )
            verifications = verify_groups(responses, gts)
            all_vs.extend(verifications)
            for local_idx, (record, group, group_vs) in enumerate(
                zip(batch, responses, verifications)
            ):
                prompt_idx = start + local_idx
                corrects = [bool(v.correct) for v in group_vs]
                row: list[Any] = [
                    step,
                    prompt_idx,
                    buckets[prompt_idx],
                    int(corrects[0]) if corrects else 0,
                    int(any(corrects)),
                    int(sum(corrects)),
                    int(sum(corrects)) / max(len(corrects), 1),
                    record["prompt"],
                ]
                row.extend(group)
                row.extend([int(x) for x in corrects])
                table.add_data(*row)
        metrics = metric_dict(all_vs, buckets)
        wandb.log(
            {f"eval/{k}": v for k, v in metrics.items()} | {"eval/generations": table}, step=step
        )
        print(
            f"eval step={step} pass1={metrics['overall/pass_at_1']:.3f} "
            f"pass16={metrics['overall/pass_at_16']:.3f} "
            f"success={metrics['overall/success_rate']:.3f}",
            flush=True,
        )
        return metrics

    def rloo_update_microbatched(
        model,
        tokenizer,
        optimizer,
        prompts: list[str],
        grouped_responses: list[list[str]],
        grouped_rewards: list[list[float]],
        microbatch_size: int,
    ) -> float:
        flat_prompts = [prompt for prompt, group in zip(prompts, grouped_responses) for _ in group]
        flat_responses = [response for group in grouped_responses for response in group]
        group_n = len(grouped_responses[0]) if grouped_responses else 1
        rewards = torch.tensor([r for group in grouped_rewards for r in group], dtype=torch.float32)
        grouped = rewards.view(-1, group_n)
        baseline = (grouped.sum(dim=1, keepdim=True) - grouped) / max(group_n - 1, 1)
        advantages = (grouped - baseline).reshape(-1)
        device = next(model.parameters()).device
        optimizer.zero_grad(set_to_none=True)
        total_loss = 0.0
        total = max(len(flat_prompts), 1)
        for start in range(0, len(flat_prompts), microbatch_size):
            end = min(start + microbatch_size, len(flat_prompts))
            toks = tokenize_prompt_response(
                tokenizer, flat_prompts[start:end], flat_responses[start:end]
            )
            input_ids = toks["input_ids"].to(device)
            attention_mask = toks["attention_mask"].to(device)
            mask = toks["is_response_token"].to(device)
            logps = sequence_log_probs(model, input_ids, attention_mask, mask, average=False)
            adv = advantages[start:end].to(device)
            loss = -(adv.detach() * logps).sum() / total
            loss.backward()
            total_loss += float(loss.detach().cpu())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return total_loss

    output_dir = Path(output_root) / mode
    output_dir.mkdir(parents=True, exist_ok=True)
    eval_records, train_records = load_fixed_records()

    student, student_tokenizer = load_trainable(student_model, device="cuda")
    teacher, teacher_tokenizer = load_trainable(teacher_model, device="cuda")
    teacher.eval()

    run = wandb.init(project=wandb_project, name=wandb_name or f"experiment1_{mode}")
    wandb.config.update(
        {
            "mode": mode,
            "student_model": student_model,
            "teacher_model": teacher_model,
            "dataset_name": dataset_name,
            "split": split,
            "seed": seed,
            "train_size": train_size,
            "eval_size": eval_size,
            "eval_samples": eval_samples,
            "num_steps": num_steps,
            "batch_size": batch_size,
            "group_size": group_size,
            "eval_every": eval_every,
            "learning_rate": learning_rate,
            "temperature": temperature,
            "max_new_tokens": max_new_tokens,
            "generation_batch_size": generation_batch_size,
            "train_microbatch_size": train_microbatch_size,
        }
    )

    print("building initial student/teacher support table", flush=True)
    prompts = [r["prompt"] for r in eval_records]
    gts = [r["ground_truth"] for r in eval_records]
    student_groups, _ = sample_rollouts_hf(
        student,
        student_tokenizer,
        prompts,
        group_size=eval_samples,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        generation_batch_size=generation_batch_size,
    )
    teacher_groups, _ = sample_rollouts_hf(
        teacher,
        teacher_tokenizer,
        prompts,
        group_size=eval_samples,
        temperature=temperature,
        max_new_tokens=max_new_tokens,
        generation_batch_size=generation_batch_size,
    )
    student_vs = verify_groups(student_groups, gts)
    teacher_vs = verify_groups(teacher_groups, gts)
    support_table, buckets, support_counts = build_full_table(
        eval_records, student_groups, teacher_groups, student_vs, teacher_vs
    )
    base_student_metrics = metric_dict(student_vs, buckets)
    base_teacher_metrics = metric_dict(teacher_vs, buckets)
    wandb.log(
        {
            "initial/support_table": support_table,
            **{f"initial/student/{k}": v for k, v in base_student_metrics.items()},
            **{f"initial/teacher/{k}": v for k, v in base_teacher_metrics.items()},
            "initial/student/mean_support_count": float(np.mean(support_counts)),
        },
        step=0,
    )
    print(
        f"initial student pass1={base_student_metrics['overall/pass_at_1']:.3f} "
        f"pass16={base_student_metrics['overall/pass_at_16']:.3f} "
        f"success={base_student_metrics['overall/success_rate']:.3f}",
        flush=True,
    )
    print(
        f"initial teacher pass1={base_teacher_metrics['overall/pass_at_1']:.3f} "
        f"pass16={base_teacher_metrics['overall/pass_at_16']:.3f} "
        f"success={base_teacher_metrics['overall/success_rate']:.3f}",
        flush=True,
    )

    if mode == "rloo":
        del teacher
        del teacher_tokenizer
        torch.cuda.empty_cache()

    optimizer = torch.optim.AdamW(student.parameters(), lr=learning_rate, weight_decay=weight_decay)
    eval_student(0, student, student_tokenizer, eval_records, buckets)

    for step in range(1, num_steps + 1):
        step_start = time.time()
        batch = batch_records(train_records, step - 1, batch_size)
        train_prompts = [r["prompt"] for r in batch]
        train_gts = [r["ground_truth"] for r in batch]
        responses, sample_seconds = sample_rollouts_hf(
            student,
            student_tokenizer,
            train_prompts,
            group_size=group_size,
            temperature=temperature,
            max_new_tokens=max_new_tokens,
            generation_batch_size=generation_batch_size,
        )
        verifications = verify_groups(responses, train_gts)
        correct_rewards = [[float(v.correct) for v in group] for group in verifications]
        flat_prompts, flat_responses = flatten_prompt_major(train_prompts, responses)

        if mode == "rloo":
            loss = rloo_update_microbatched(
                student,
                student_tokenizer,
                optimizer,
                train_prompts,
                responses,
                correct_rewards,
                microbatch_size=train_microbatch_size,
            )
            train_extra: dict[str, float] = {}
        else:
            teacher_scores = teacher_avg_logps(
                teacher, teacher_tokenizer, flat_prompts, flat_responses, batch_size=8
            )
            flat_weights: list[float] = []
            cursor = 0
            for group in responses:
                group_scores = teacher_scores[cursor : cursor + len(group)]
                flat_weights.extend(softmax_group_weights(group_scores, temperature=0.5))
                cursor += len(group)
            loss = weighted_sft_update(
                student,
                student_tokenizer,
                optimizer,
                flat_prompts,
                flat_responses,
                flat_weights,
                microbatch_size=train_microbatch_size,
            )
            train_extra = {
                "train/teacher_logp_mean": float(np.mean(teacher_scores)),
                "train/teacher_logp_std": float(np.std(teacher_scores)),
            }

        flat_correct = np.array([v.correct for group in verifications for v in group], dtype=bool)
        train_metrics = {
            "train/loss": float(loss),
            "train/pass_at_1_sample": float(flat_correct.mean()),
            "train/batch_pass_at_16": float(
                np.mean([any(v.correct for v in group) for group in verifications])
            ),
            "train/sample_seconds": float(sample_seconds),
            "train/step_seconds": float(time.time() - step_start),
            **train_extra,
        }
        wandb.log(train_metrics, step=step)
        if step == 1 or step % 5 == 0:
            print(
                f"step={step} mode={mode} acc={train_metrics['train/pass_at_1_sample']:.3f} "
                f"batch_pass16={train_metrics['train/batch_pass_at_16']:.3f} "
                f"loss={loss:.4f}",
                flush=True,
            )
        if eval_every > 0 and step % eval_every == 0:
            eval_student(step, student, student_tokenizer, eval_records, buckets)

    final_dir = output_dir / "final"
    save_model(student, student_tokenizer, final_dir)
    volume.commit()
    run.finish()
    return str(final_dir)


@app.local_entrypoint()
def main(
    mode: str = "opd",
    student_model: str = "asingh15/qwen-sft-countdown-defaultproj",
    teacher_model: str = "Qwen/Qwen2.5-7B-Instruct",
    dataset_name: str = "asingh15/countdown_tasks_3to4",
    split: str = "train",
    output_root: str = "/vol/results/countdown_opd_large_teacher_support",
    wandb_project: str = "countdown_opd_large_teacher_support",
    wandb_name: str | None = None,
    seed: int = 224,
    train_size: int = 2048,
    eval_size: int = 100,
    eval_samples: int = 16,
    num_steps: int = 200,
    batch_size: int = 64,
    group_size: int = 4,
    eval_every: int = 50,
    learning_rate: float = 2e-6,
    weight_decay: float = 0.01,
    temperature: float = 0.7,
    max_new_tokens: int = 768,
    generation_batch_size: int = 64,
    train_microbatch_size: int = 32,
) -> None:
    print(
        run_experiment.remote(
            mode,
            student_model,
            teacher_model,
            dataset_name,
            split,
            output_root,
            wandb_project,
            wandb_name,
            seed,
            train_size,
            eval_size,
            eval_samples,
            num_steps,
            batch_size,
            group_size,
            eval_every,
            learning_rate,
            weight_decay,
            temperature,
            max_new_tokens,
            generation_batch_size,
            train_microbatch_size,
        )
    )
