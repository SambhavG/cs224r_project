"""Batch evaluation script for Countdown checkpoints using vLLM."""

import argparse
import os

import numpy as np
import wandb
from datasets import Dataset, load_dataset
from tenacity import retry, stop_after_attempt, wait_exponential
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams

from evaluation.countdown import compute_score


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=15))
def load_checkpoint(
    model_path,
    max_model_len=2048,
    gpu_memory_utilization=0.9,
    max_num_batched_tokens=4096,
    enable_chunked_prefill=True,
    max_num_seqs=16,
):
    """Load tokenizer + vLLM engine with simple retry for transient failures."""
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    llm = LLM(
        model=model_path,
        max_model_len=max_model_len,
        gpu_memory_utilization=gpu_memory_utilization,
        max_num_batched_tokens=max_num_batched_tokens,
        enable_chunked_prefill=enable_chunked_prefill,
        max_num_seqs=max_num_seqs,
    )
    return tokenizer, llm


def parse_pass_at_k_values(raw_values):
    """Parse comma-separated pass@k values."""
    return [int(value.strip()) for value in raw_values.split(",") if value.strip()]


def pass_at_k(n, c, k):
    """Compute the unbiased pass@k estimator from Codex evaluation."""
    if k > n:
        raise ValueError(f"k={k} cannot be greater than number of samples n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1))


def calculate_pass_at_k(scores, k_values):
    """Calculate average pass@k from per-problem sampled correctness scores."""
    correctness_matrix = np.asarray([[score == 1.0 for score in row] for row in scores])
    if correctness_matrix.size == 0:
        return {}

    n_problems, n_samples = correctness_matrix.shape
    pass_at_k_metrics = {}
    for k in k_values:
        if k > n_samples:
            continue
        per_problem = [
            pass_at_k(n_samples, int(correctness_matrix[problem_idx].sum()), k)
            for problem_idx in range(n_problems)
        ]
        pass_at_k_metrics[f"eval/pass_at_{k}"] = float(np.mean(per_problem))
    return pass_at_k_metrics


def parse_args():
    """Parse command line arguments for evaluation run."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--max_model_len", type=int, default=2048)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)
    parser.add_argument("--max_num_batched_tokens", type=int, default=4096)
    parser.add_argument("--enable_chunked_prefill", type=bool, default=True)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--top_k", type=int, default=20)
    parser.add_argument("--min_p", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=1024)
    parser.add_argument("--max_num_seqs", type=int, default=16)
    parser.add_argument("--model_path", type=str, default="PATH_TO_CHECKPOINT")
    parser.add_argument("--eval_dataset", type=str, default="asingh15/countdown_tasks_3to4")
    parser.add_argument("--output_dir", type=str, default="evaluation/eval_results")
    parser.add_argument("--output_name", type=str, default="OUTPUT_NAME")
    parser.add_argument("--num_responses", type=int, default=16)
    parser.add_argument("--pass_at_k_values", type=str, default="1,2,4,8,16")
    parser.add_argument("--wandb_project", type=str, default="eval_default_project")
    parser.add_argument("--wandb_name", type=str, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    wandb.init(project=args.wandb_project, name=args.wandb_name or args.output_name)
    wandb.config.update(vars(args))

    # 1) Load model checkpoint into vLLM runtime.
    tokenizer, llm = load_checkpoint(
        args.model_path,
        args.max_model_len,
        args.gpu_memory_utilization,
        args.max_num_batched_tokens,
        args.enable_chunked_prefill,
        args.max_num_seqs,
    )

    # 2) Configure sampling with pass@k style multiple responses.
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        min_p=args.min_p,
        max_tokens=args.max_tokens,
        n=args.num_responses,
    )

    # 3) Load evaluation prompts and generate responses in batch.
    loaded_dataset = load_dataset(args.eval_dataset, split="test")
    prompt_df = loaded_dataset.to_pandas()
    outputs = llm.generate(prompt_df["prompt"], sampling_params)

    response = []
    scores = []
    for i, output in enumerate(outputs):
        row = prompt_df.iloc[i]
        curr_response = []
        curr_scores = []
        for o in output.outputs:
            generated_text = o.text

            # Compute task reward per sampled response.
            ground_truth = {"target": row["target"], "numbers": row["nums"]}
            score = compute_score(generated_text, ground_truth)
            curr_response.append(generated_text)
            curr_scores.append(score)
        response.append(curr_response)
        scores.append(curr_scores)

    prompt_df["response"] = response
    prompt_df["scores"] = scores

    k_values = parse_pass_at_k_values(args.pass_at_k_values)
    pass_at_k_metrics = calculate_pass_at_k(scores, k_values)
    exact_correctness = [any(score == 1.0 for score in row) for row in scores]
    mean_score = float(np.mean([score for row in scores for score in row])) if scores else 0.0
    wandb.log(
        {
            **pass_at_k_metrics,
            "eval/mean_score": mean_score,
            "eval/any_correct_rate": float(np.mean(exact_correctness))
            if exact_correctness
            else 0.0,
            "eval/num_problems": len(scores),
            "eval/num_responses": args.num_responses,
        }
    )
    print(f"Pass@k metrics: {pass_at_k_metrics}")

    # Persist per-prompt sampled responses and scores as JSON for analysis.
    os.makedirs(args.output_dir, exist_ok=True)
    output_ds = Dataset.from_pandas(prompt_df)
    output_ds.to_json(f"{args.output_dir}/{args.output_name}.json")
