from __future__ import annotations

import ast
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np


ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)
BOXED_RE = re.compile(r"\\boxed\{(.*?)\}", re.DOTALL)
NUMBER_RE = re.compile(r"\d+")


@dataclass
class Verification:
    correct: bool
    valid_format: bool
    valid_expression: bool
    valid_number_use: bool
    target_error: float | None
    tokens: int
    answer: str | None
    score: float


def extract_answer(text: str) -> str | None:
    matches = list(ANSWER_RE.finditer(text))
    if matches:
        return matches[-1].group(1).strip()
    boxed = list(BOXED_RE.finditer(text))
    return boxed[-1].group(1).strip() if boxed else None


def _eval_ast(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _eval_ast(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp):
        left = _eval_ast(node.left)
        right = _eval_ast(node.right)
        if isinstance(node.op, ast.Add):
            return left + right
        if isinstance(node.op, ast.Sub):
            return left - right
        if isinstance(node.op, ast.Mult):
            return left * right
        if isinstance(node.op, ast.Div):
            if abs(right) < 1e-12:
                raise ZeroDivisionError("division by zero")
            return left / right
    raise ValueError(f"unsupported expression node: {type(node).__name__}")


def safe_eval_expression(expr: str) -> float | None:
    if not re.fullmatch(r"[\d+\-*/().\s]+", expr):
        return None
    try:
        value = _eval_ast(ast.parse(expr, mode="eval"))
    except Exception:
        return None
    return value if math.isfinite(value) else None


def validate_number_use(expr: str, numbers: list[int]) -> bool:
    try:
        observed = sorted(int(n) for n in NUMBER_RE.findall(expr))
    except Exception:
        return False
    return observed == sorted(int(n) for n in numbers)


def verifier_value(v: Verification) -> float:
    distance_penalty = 0.0
    if v.target_error is not None:
        distance_penalty = 0.05 * math.log1p(abs(v.target_error))
    return (
        float(v.correct)
        + 0.2 * float(v.valid_expression)
        + 0.1 * float(v.valid_number_use)
        - distance_penalty
        - 0.001 * float(v.tokens)
    )


def verify_response(response: str, ground_truth: dict[str, Any]) -> Verification:
    answer = extract_answer(response)
    tokens = len(response.split())
    if answer is None:
        v = Verification(False, False, False, False, None, tokens, None, 0.0)
        v.score = verifier_value(v)
        return v

    numbers = [int(x) for x in ground_truth["numbers"]]
    target = float(ground_truth["target"])
    valid_number_use = validate_number_use(answer, numbers)
    value = safe_eval_expression(answer)
    valid_expression = value is not None
    target_error = None if value is None else abs(value - target)
    correct = bool(valid_expression and valid_number_use and target_error is not None and target_error < 1e-5)
    v = Verification(
        correct=correct,
        valid_format=True,
        valid_expression=valid_expression,
        valid_number_use=valid_number_use,
        target_error=target_error,
        tokens=tokens,
        answer=answer,
        score=0.0,
    )
    v.score = verifier_value(v)
    return v


def normalize_record(row: dict[str, Any]) -> dict[str, Any]:
    numbers = row.get("nums", row.get("numbers"))
    target = row.get("target")
    if numbers is None or target is None:
        raise KeyError(f"Countdown row missing nums/numbers or target: {row.keys()}")
    prompt = row.get("prompt")
    if prompt is None:
        nums = ", ".join(str(int(x)) for x in numbers)
        prompt = (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n"
            f"Using the numbers [{nums}], create an arithmetic expression that equals {target}. "
            "Use each number exactly once and only +, -, *, and /. "
            "Return the final expression in <answer> </answer> tags.\n"
            "<|im_end|>\n<|im_start|>assistant\n"
        )
    hidden = row.get("solution") or row.get("answer") or row.get("expression")
    return {
        "prompt": prompt,
        "ground_truth": {"numbers": [int(x) for x in numbers], "target": float(target)},
        "hidden_solution": hidden,
    }


def load_countdown_records(dataset_name: str, split: str, limit: int | None = None) -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset(dataset_name, split=split)
    if limit is not None:
        ds = ds.select(range(min(limit, len(ds))))
    return [normalize_record(dict(row)) for row in ds]


def support_bucket(correct_count: int, k: int) -> str:
    if correct_count == 0:
        return "unsupported"
    if correct_count == 1:
        return "rare-support"
    if correct_count <= min(8, k):
        return "medium-support"
    return "high-support"


def pass_at_k(n: int, c: int, k: int) -> float:
    if k > n:
        return float(c > 0)
    if n - c < k:
        return 1.0
    return float(1.0 - np.prod(1.0 - k / np.arange(n - c + 1, n + 1)))


def summarize_eval(
    grouped_verifications: list[list[Verification]],
    base_support_counts: list[int] | None = None,
    base_k: int | None = None,
    base_first_corrects: list[bool] | None = None,
    eval_k_values: tuple[int, ...] = (1, 4, 16, 64),
) -> dict[str, float]:
    if not grouped_verifications:
        return {}
    correct = np.array([[v.correct for v in group] for group in grouped_verifications], dtype=bool)
    n, samples = correct.shape
    metrics: dict[str, float] = {"num_prompts": float(n), "num_samples": float(samples)}
    for k in eval_k_values:
        if k <= samples:
            metrics[f"pass_at_{k}"] = float(np.mean([pass_at_k(samples, int(row.sum()), k) for row in correct]))
    metrics["mean_score"] = float(np.mean([v.score for group in grouped_verifications for v in group]))
    metrics["valid_expression_rate"] = float(
        np.mean([v.valid_expression for group in grouped_verifications for v in group])
    )
    metrics["avg_tokens"] = float(np.mean([v.tokens for group in grouped_verifications for v in group]))
    unique_answers = [
        len({v.answer for v in group if v.answer is not None})
        for group in grouped_verifications
    ]
    unique_correct = [
        len({v.answer for v in group if v.correct and v.answer is not None})
        for group in grouped_verifications
    ]
    metrics["unique_valid_expressions_per_prompt"] = float(np.mean(unique_answers))
    metrics["unique_correct_expressions_per_prompt"] = float(np.mean(unique_correct))
    if "pass_at_1" in metrics and f"pass_at_{max(eval_k_values)}" in metrics:
        metrics["pass_at_k_minus_pass_at_1"] = metrics[f"pass_at_{max(eval_k_values)}"] - metrics["pass_at_1"]

    if base_support_counts is not None and base_k is not None:
        base_correct = np.array(base_support_counts, dtype=np.int64)
        base_first = (
            np.array(base_first_corrects, dtype=bool)
            if base_first_corrects is not None
            else np.zeros_like(base_correct, dtype=bool)
        )
        current_pass1 = correct[:, 0]
        current_any = correct.any(axis=1)
        supported = base_correct > 0
        unsupported = base_correct == 0
        if supported.any():
            metrics["support_sharpening"] = float(current_pass1[supported].mean())
        if unsupported.any():
            metrics["support_expansion"] = float(current_any[unsupported].mean())
        for bucket in ["unsupported", "rare-support", "medium-support", "high-support"]:
            mask = np.array([support_bucket(int(c), base_k) == bucket for c in base_correct])
            if mask.any():
                metrics[f"{bucket}/pass_at_1"] = float(current_pass1[mask].mean())
                metrics[f"{bucket}/pass_at_eval_k"] = float(current_any[mask].mean())

        base_pass_at_1 = float(base_first.mean()) if len(base_first) else 0.0
        base_pass_at_k = float(np.mean(base_correct > 0))
        denom = max(base_pass_at_k - base_pass_at_1, 1e-8)
        metrics["conversion_rate"] = float((metrics.get("pass_at_1", 0.0) - base_pass_at_1) / denom)
    return metrics


def save_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")


def verification_to_dict(v: Verification) -> dict[str, Any]:
    return asdict(v)
