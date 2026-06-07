from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def save_training_plots(history_csv: str | Path, figure_dir: str | Path) -> list[str]:
    history_path = Path(history_csv)
    figure_path = Path(figure_dir)
    figure_path.mkdir(parents=True, exist_ok=True)
    if not history_path.exists():
        return []
    df = pd.read_csv(history_path)
    if df.empty:
        return []
    sns.set_theme(style="whitegrid")
    outputs: list[str] = []

    def line_plot(columns: list[str], title: str, filename: str) -> None:
        available = [c for c in columns if c in df.columns]
        if not available:
            return
        melted = df.melt(id_vars=["step"], value_vars=available, var_name="metric", value_name="value")
        plt.figure(figsize=(7, 4.2))
        sns.lineplot(data=melted, x="step", y="value", hue="metric", marker="o")
        plt.title(title)
        plt.tight_layout()
        out = figure_path / filename
        plt.savefig(out, dpi=220)
        plt.close()
        outputs.append(str(out))

    line_plot(["eval/pass_at_1", "eval/pass_at_16", "eval/pass_at_64"], "Pass@k Over Training", "pass_at_k.png")
    line_plot(["eval/support_sharpening", "eval/support_expansion"], "Support Sharpening vs Expansion", "support.png")
    line_plot(["eval/conversion_rate"], "Support Conversion Rate", "conversion_rate.png")
    line_plot(["train/reward", "train/valid_expression_rate"], "Training Signal", "train_signal.png")

    bucket_cols = [
        "eval/unsupported/pass_at_1",
        "eval/rare-support/pass_at_1",
        "eval/medium-support/pass_at_1",
        "eval/high-support/pass_at_1",
    ]
    line_plot(bucket_cols, "Pass@1 by Base Support Bucket", "bucket_pass1.png")
    return outputs
