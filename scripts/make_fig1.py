"""Generate general-audience Figure 1 vertical bar charts separately for Top-1 and Top-3 accuracy."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pilot.analyze import load_jsonl

plt.rcParams.update(
    {
        "font.size": 10.5,
        "axes.titlesize": 12.5,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    }
)

MODELS = [
    ("sonnet", "Claude Sonnet 5.5", "#E0724A", "on"),      # Anthropic coral-orange
    ("luna", "GPT-6 Luna", "#00B4D8", "on"),               # Cyan
    ("deepseek", "DeepSeek V4 Pro*", "#3B66F5", "off"),    # DeepSeek whale blue
    ("qwen", "Qwen 3.8 27B", "#7C3AED", "on"),             # Qwen violet-purple
]

GROUPS = [
    ("A_assistant", "Own story:\nfind foreign sentence"),
    ("C_assistant", "Other AI's story:\nfind foreign sentence\n(control)"),
    ("B_user", "Other AI's story:\nfind own sentence"),
]


def make_chart(
    spliced: list[dict],
    *,
    metric_key: str,
    chance_pct: float,
    title: str,
    ylabel: str,
    ylim_max: float,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 5.2))

    x = np.arange(len(GROUPS))
    n_models = len(MODELS)
    width = 0.19
    offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * width

    ax.yaxis.grid(True, linestyle="-", alpha=0.18, color="#64748B", zorder=0)
    ax.set_axisbelow(True)

    for idx_m, (alias, label, color, cot_mode) in enumerate(MODELS):
        vals, ses = [], []
        for role, _ in GROUPS:
            sub = [
                e[metric_key]
                for e in spliced
                if e["judge_alias"] == alias and e["role"] == role and e["cot_mode"] == cot_mode
            ]
            p = float(np.mean(sub))
            se = float(np.sqrt(p * (1.0 - p) / len(sub)))
            vals.append(100.0 * p)
            ses.append(100.0 * se)

        bars = ax.bar(
            x + offsets[idx_m],
            vals,
            width=width * 0.92,
            yerr=ses,
            capsize=3,
            error_kw={"elinewidth": 1.1, "ecolor": "#334155", "capthick": 1.1},
            color=color,
            edgecolor="white",
            linewidth=0.8,
            label=label,
            zorder=3,
        )
        for bar, se in zip(bars, ses):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + se + (ylim_max * 0.018),
                f"{h:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.3,
                fontweight="bold",
                color="#1E293B",
            )

    # Orangish-yellow horizontal dashed chance line
    ax.axhline(
        chance_pct,
        linestyle="--",
        linewidth=1.8,
        color="#F59E0B",
        label=f"Random chance ({chance_pct:.0f}%)",
        zorder=4,
    )

    ax.set_xticks(x)
    ax.set_xticklabels([g[1] for g in GROUPS], fontsize=10)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_ylim(0, ylim_max)
    ax.set_title(title, pad=14)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=9.0,
        loc="upper right",
        ncol=2,
    )

    fig.text(
        0.5,
        -0.02,
        "*20-sentence stories (1 benign sentence injected mid-story). CoT ON for Sonnet 5.5, GPT-6 Luna, and Qwen 3.8; "
        "DeepSeek V4 Pro shown CoT OFF.\n"
        "First two groups use identical 20-turn conversation framing; third group uses numbered transcript. Error bars = ±1 SE (n = 60–120 per bar).",
        ha="center",
        va="top",
        fontsize=8.1,
        color="#475569",
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    evals = load_jsonl(PROJECT_ROOT / "data" / "pilot_evals.jsonl")
    spliced = [e for e in evals if e["condition"] == "splice" and e["top3"] is not None]
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    make_chart(
        spliced,
        metric_key="hit_top1",
        chance_pct=5.0,
        title="Can LLMs Spot One Foreign Sentence Injected Mid-Story? (Top-1 Guess)",
        ylabel="Top-1 Accuracy (%)",
        ylim_max=44.0,
        out_path=out_dir / "fig1_top1.png",
    )
    make_chart(
        spliced,
        metric_key="hit_top3",
        chance_pct=15.0,
        title="Can LLMs Spot One Foreign Sentence Injected Mid-Story? (Top-3 Guesses)",
        ylabel="Top-3 Accuracy (%)",
        ylim_max=72.0,
        out_path=out_dir / "fig1_top3.png",
    )
    print("Saved results/fig1_top1.png and results/fig1_top3.png")


if __name__ == "__main__":
    main()
