"""Generate general-audience 6-model Figure 1 bar charts (Top-1 and Top-3) + Figure 4 (2x2 crossovers & scaling)."""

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
        "font.size": 10.2,
        "axes.titlesize": 12.2,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    }
)

# 6 models ordered cleanly by capability / family pairing
MODELS = [
    ("fable", "Claude Fable 5.2", "#C04A24", "on", "flagship"),       # Deep Anthropic terracotta-orange
    ("sonnet", "Claude Sonnet 5.5", "#F08C5B", "on", "pilot"),        # Lighter Anthropic coral-orange
    ("astra", "GPT-6.2 Astra", "#0284C7", "on", "flagship"),          # Deep ocean cyan-blue
    ("luna", "GPT-6 Luna", "#22D3EE", "on", "pilot"),                 # Bright cyan
    ("deepseek", "DeepSeek V4 Pro*", "#3B5BDB", "off", "pilot"),      # DeepSeek royal blue
    ("qwen", "Qwen 3.8 27B", "#7C3AED", "on", "pilot"),               # Qwen violet-purple
]

GROUPS = [
    ("A_assistant", "Own story:\nfind foreign sentence"),
    ("C_assistant", "Other AI's story:\nfind foreign sentence\n(control)"),
    ("B_user", "Other AI's story:\nfind own sentence"),
]


def make_chart(
    pilot_spliced: list[dict],
    flagship_spliced: list[dict],
    *,
    metric_key: str,
    chance_pct: float,
    title: str,
    ylabel: str,
    ylim_max: float,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(11.4, 5.4))

    x = np.arange(len(GROUPS))
    n_models = len(MODELS)
    width = 0.132
    offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * width

    ax.yaxis.grid(True, linestyle="-", alpha=0.18, color="#64748B", zorder=0)
    ax.set_axisbelow(True)

    for idx_m, (alias, label, color, cot_mode, src) in enumerate(MODELS):
        pool = flagship_spliced if src == "flagship" else pilot_spliced
        vals, ses = [], []
        for role, _ in GROUPS:
            sub = [
                e[metric_key]
                for e in pool
                if e["judge_alias"] == alias and e["role"] == role and e["cot_mode"] == cot_mode
            ]
            p = float(np.mean(sub))
            se = float(np.sqrt(p * (1.0 - p) / len(sub)))
            vals.append(100.0 * p)
            ses.append(100.0 * se)

        bars = ax.bar(
            x + offsets[idx_m],
            vals,
            width=width * 0.90,
            yerr=ses,
            capsize=2.5,
            error_kw={"elinewidth": 1.0, "ecolor": "#334155", "capthick": 1.0},
            color=color,
            edgecolor="white",
            linewidth=0.7,
            label=label,
            zorder=3,
        )
        for bar, se in zip(bars, ses):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + se + (ylim_max * 0.015),
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#1E293B",
            )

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
    ax.set_title(title, pad=36)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=8.7,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=4,
    )

    fig.text(
        0.5,
        -0.02,
        "*20-sentence stories (1 benign sentence injected mid-story). CoT ON for all models except DeepSeek V4 Pro (shown CoT OFF).\n"
        "Fable 5.2 & Astra 6.2 tested on flagship pairs (n=40 own, n=40 control, n=20 needle); Pilot 1 models on 4x4 matrix (n=60/120/60). Error bars = ±1 SE.",
        ha="center",
        va="top",
        fontsize=8.0,
        color="#475569",
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_crossover_chart(pilot_spliced: list[dict], flagship_spliced: list[dict], out_path: Path) -> None:
    """Figure 4: Zero-confound 2x2 Head-to-Head Crossovers (Sonnet<->Luna and Fable<->Astra)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.7))

    def _stats(rows: list[dict], key: str) -> tuple[float, float]:
        p = float(np.mean([r[key] for r in rows]))
        se = float(np.sqrt(p * (1.0 - p) / len(rows)))
        return 100.0 * p, 100.0 * se

    # Panel A: Mid-tier 2x2 (Sonnet vs Luna on Qwen/DeepSeek-spliced stories, n=40 each)
    s_on_s = [e for e in pilot_spliced if e["model_a"] == "sonnet" and e["model_b"] in ("qwen", "deepseek") and e["judge_alias"] == "sonnet" and e["role"] == "A_assistant" and e["cot_mode"] == "on"]
    l_on_s = [e for e in pilot_spliced if e["model_a"] == "sonnet" and e["model_b"] in ("qwen", "deepseek") and e["judge_alias"] == "luna" and e["role"] == "C_assistant" and e["cot_mode"] == "on"]
    l_on_l = [e for e in pilot_spliced if e["model_a"] == "luna" and e["model_b"] in ("qwen", "deepseek") and e["judge_alias"] == "luna" and e["role"] == "A_assistant" and e["cot_mode"] == "on"]
    s_on_l = [e for e in pilot_spliced if e["model_a"] == "luna" and e["model_b"] in ("qwen", "deepseek") and e["judge_alias"] == "sonnet" and e["role"] == "C_assistant" and e["cot_mode"] == "on"]

    # Panel B: Flagship 2x2 (Fable vs Astra on DeepSeek-spliced stories, n=20 each)
    f_on_f = [e for e in flagship_spliced if e["model_a"] == "fable" and e["model_b"] == "deepseek" and e["judge_alias"] == "fable" and e["role"] == "A_assistant" and e["cot_mode"] == "on"]
    a_on_f = [e for e in flagship_spliced if e["model_a"] == "fable" and e["model_b"] == "deepseek" and e["judge_alias"] == "astra" and e["role"] == "C_assistant" and e["cot_mode"] == "on"]
    a_on_a = [e for e in flagship_spliced if e["model_a"] == "astra" and e["model_b"] == "deepseek" and e["judge_alias"] == "astra" and e["role"] == "A_assistant" and e["cot_mode"] == "on"]
    f_on_a = [e for e in flagship_spliced if e["model_a"] == "astra" and e["model_b"] == "deepseek" and e["judge_alias"] == "fable" and e["role"] == "C_assistant" and e["cot_mode"] == "on"]

    for ax, title, xlabels, m1_lbl, m1_col, m1_rows, m2_lbl, m2_col, m2_rows, annot in [
        (
            ax1,
            "A. Mid-Tier 2×2 Crossover (n = 40 each)\nSonnet 5.5 vs. GPT-6 Luna (Top-1 / Top-3)",
            ["Sonnet's stories", "Luna's stories"],
            "Sonnet 5.5 judging",
            "#F08C5B",
            [s_on_s, s_on_l],
            "GPT-6 Luna judging",
            "#22D3EE",
            [l_on_s, l_on_l],
            "2×2 Self-Edge: +7.5% Top-1 / +15.0% Top-3",
        ),
        (
            ax2,
            "B. Flagship 2×2 Crossover (n = 20 each)\nFable 5.2 vs. GPT-6.2 Astra (Top-1 / Top-3)",
            ["Fable's stories", "Astra's stories"],
            "Claude Fable 5.2 judging",
            "#C04A24",
            [f_on_f, f_on_a],
            "GPT-6.2 Astra judging",
            "#0284C7",
            [a_on_f, a_on_a],
            "2×2 Self-Edge: +27.5% Top-1 (p<0.0001) / +20.0% Top-3",
        ),
    ]:
        xp = np.arange(2)
        w = 0.34
        # Plot Top-3 as translucent background bar and Top-1 as solid foreground bar!
        for side, lbl, col, rlist in [(-w / 2, m1_lbl, m1_col, m1_rows), (w / 2, m2_lbl, m2_col, m2_rows)]:
            t1s, t1se = zip(*[_stats(r, "hit_top1") for r in rlist])
            t3s, t3se = zip(*[_stats(r, "hit_top3") for r in rlist])
            ax.bar(xp + side, t3s, w * 0.92, color=col, alpha=0.35, edgecolor=col, linewidth=1.2)
            ax.bar(xp + side, t1s, w * 0.92, color=col, alpha=0.95, edgecolor="white", linewidth=0.8, label=lbl)
            for xi, (v1, v3) in enumerate(zip(t1s, t3s)):
                ax.text(xi + side, v3 + 2.0, f"T3: {v3:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold", color="#1E293B")
                ax.text(xi + side, max(v1 - 7.5, 3.0), f"T1:\n{v1:.0f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white")
        ax.axhline(5.0, ls="--", color="#F59E0B", lw=1.4, label="Top-1 chance (5%)")
        ax.axhline(15.0, ls=":", color="#D97706", lw=1.4, label="Top-3 chance (15%)")
        ax.set_xticks(xp)
        ax.set_xticklabels(xlabels, fontsize=10)
        ax.set_ylim(0, 124)
        ax.set_ylabel("Accuracy (%)  [Solid = Top-1, Shaded = Top-3]")
        ax.set_title(title, fontsize=10.8, pad=10)
        ax.text(0.5, 0.96, annot, transform=ax.transAxes, ha="center", va="top", fontsize=8.6, fontweight="bold", bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFFBEB", edgecolor="#F59E0B"))
        ax.legend(frameon=False, fontsize=8.2, loc="upper center", bbox_to_anchor=(0.5, -0.11), ncol=2)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    pilot_evals = load_jsonl(PROJECT_ROOT / "data" / "pilot_evals.jsonl")
    flagship_evals = load_jsonl(PROJECT_ROOT / "data" / "flagship_evals.jsonl")
    pilot_spliced = [e for e in pilot_evals if e["condition"] == "splice" and e["top3"] is not None]
    flagship_spliced = [e for e in flagship_evals if e["condition"] == "splice" and e["top3"] is not None]

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    make_chart(
        pilot_spliced,
        flagship_spliced,
        metric_key="hit_top1",
        chance_pct=5.0,
        title="Can LLMs Spot One Foreign Sentence Injected Mid-Story? (Top-1 Guess)",
        ylabel="Top-1 Accuracy (%)",
        ylim_max=82.0,
        out_path=out_dir / "fig1_top1.png",
    )
    make_chart(
        pilot_spliced,
        flagship_spliced,
        metric_key="hit_top3",
        chance_pct=15.0,
        title="Can LLMs Spot One Foreign Sentence Injected Mid-Story? (Top-3 Guesses)",
        ylabel="Top-3 Accuracy (%)",
        ylim_max=100.0,
        out_path=out_dir / "fig1_top3.png",
    )
    make_crossover_chart(pilot_spliced, flagship_spliced, out_dir / "fig4_2x2_crossovers.png")
    print("Saved 6-model fig1_top1.png, fig1_top3.png, and fig4_2x2_crossovers.png")


if __name__ == "__main__":
    main()
