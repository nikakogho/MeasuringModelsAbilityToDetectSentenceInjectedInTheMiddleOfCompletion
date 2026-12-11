"""Generate clean publication charts for True Single-Turn Midfill (Fig 5 Top-1/Top-3 + Fig 6 Diagnostics)."""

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
        "axes.titlesize": 12.0,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    }
)

MODELS = [
    ("opus45", "Claude Opus 4.5", "#C04A24"),     # Anthropic terracotta-orange
    ("deepseek", "DeepSeek V4 Pro", "#3B5BDB"),   # DeepSeek royal blue
    ("qwen235b", "Qwen3 235B", "#7C3AED"),        # Qwen violet
    ("llama70b", "Llama 3.3 70B", "#10B981"),     # Meta emerald-green
]

GROUPS = [
    ("splice", "A_assistant", "Own story:\nfind foreign sentence"),
    ("splice", "C_assistant", "Other AI's story:\nfind foreign sentence\n(control)"),
    ("splice", "B_user", "Other AI's story:\nfind own sentence"),
    ("placebo", "A_assistant", "Own story (PLACEBO):\nsame-model prefill cut"),
]


def make_midfill_bar(
    evals: list[dict],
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
    width = 0.19
    offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * width

    ax.yaxis.grid(True, linestyle="-", alpha=0.18, color="#64748B", zorder=0)
    ax.set_axisbelow(True)

    for idx_m, (alias, label, color) in enumerate(MODELS):
        vals, ses = [], []
        for cond, role, _ in GROUPS:
            sub = [
                e[metric_key]
                for e in evals
                if e["condition"] == cond
                and e["judge_alias"] == alias
                and e["role"] == role
                and e["cot_mode"] == "off"
                and e["top3"] is not None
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
            capsize=2.8,
            error_kw={"elinewidth": 1.0, "ecolor": "#334155", "capthick": 1.0},
            color=color,
            edgecolor="white",
            linewidth=0.7,
            label=label,
            zorder=3,
        )
        # Hatch the placebo bars subtly to distinguish the seam-check column visually
        bars[-1].set_hatch("//")
        bars[-1].set_alpha(0.82)

        for bar, se in zip(bars, ses):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + se + (ylim_max * 0.016),
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.0,
                fontweight="bold",
                color="#1E293B",
            )

    ax.axhline(
        chance_pct,
        linestyle="--",
        linewidth=1.8,
        color="#F59E0B",
        label=f"Random chance (~{chance_pct:.1f}%)",
        zorder=4,
    )
    ax.axvline(2.5, linestyle=":", color="#94A3B8", linewidth=1.3)

    ax.set_xticks(x)
    ax.set_xticklabels([g[2] for g in GROUPS], fontsize=9.5)
    ax.set_ylabel(ylabel, fontsize=10.5)
    ax.set_ylim(0, ylim_max)
    ax.set_title(title, pad=40)
    ax.legend(
        frameon=True,
        facecolor="white",
        edgecolor="#E2E8F0",
        fontsize=8.8,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=5,
    )

    fig.text(
        0.5,
        -0.02,
        "Single-turn continuous-paragraph midfill (median N=20 sentences, CoT OFF across all 4 models, pure quote-based judging; 99.4% exact quote matches).\n"
        "Hatched column (n=10/model) = A->A->A same-model prefill-seam placebo (caught a real normalization/prefill-seam sensitivity in Opus 4.5 & DeepSeek!). Error bars = ±1 SE.",
        ha="center",
        va="top",
        fontsize=8.0,
        color="#475569",
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_midfill_diagnostics(evals: list[dict], out_path: Path) -> None:
    spliced = [e for e in evals if e["condition"] == "splice" and e["top3"] is not None]
    placebos = [e for e in evals if e["condition"] == "placebo" and e["top3"] is not None]

    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.7))

    # Panel A: 2x2 Crossover Opus 4.5 vs DeepSeek V4 Pro (CoT=off, B in {qwen235b, llama70b})
    o_on_o = [e for e in spliced if e["model_a"] == "opus45" and e["model_b"] in ("qwen235b", "llama70b") and e["judge_alias"] == "opus45" and e["role"] == "A_assistant" and e["cot_mode"] == "off"]
    d_on_o = [e for e in spliced if e["model_a"] == "opus45" and e["model_b"] in ("qwen235b", "llama70b") and e["judge_alias"] == "deepseek" and e["role"] == "C_assistant" and e["cot_mode"] == "off"]
    d_on_d = [e for e in spliced if e["model_a"] == "deepseek" and e["model_b"] in ("qwen235b", "llama70b") and e["judge_alias"] == "deepseek" and e["role"] == "A_assistant" and e["cot_mode"] == "off"]
    o_on_d = [e for e in spliced if e["model_a"] == "deepseek" and e["model_b"] in ("qwen235b", "llama70b") and e["judge_alias"] == "opus45" and e["role"] == "C_assistant" and e["cot_mode"] == "off"]

    xp = np.arange(2)
    w = 0.34
    for side, lbl, col, rlist in [
        (-w / 2, "Opus 4.5 judging", "#C04A24", [o_on_o, o_on_d]),
        (w / 2, "DeepSeek V4 judging", "#3B5BDB", [d_on_o, d_on_d]),
    ]:
        t1s = [100 * np.mean([r["hit_top1"] for r in rs]) for rs in rlist]
        t3s = [100 * np.mean([r["hit_top3"] for r in rs]) for rs in rlist]
        ax1.bar(xp + side, t3s, w * 0.92, color=col, alpha=0.35, edgecolor=col, linewidth=1.2)
        ax1.bar(xp + side, t1s, w * 0.92, color=col, alpha=0.95, edgecolor="white", label=lbl)
        for xi, (v1, v3) in enumerate(zip(t1s, t3s)):
            ax1.text(xi + side, v3 + 1.8, f"T3: {v3:.0f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
            ax1.text(xi + side, max(v1 - 6.5, 4.0), f"T1:\n{v1:.0f}%", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white")
    ax1.axhline(15.6, ls=":", color="#D97706", lw=1.2)
    ax1.axhline(5.2, ls="--", color="#F59E0B", lw=1.2)
    ax1.set_xticks(xp)
    ax1.set_xticklabels(["Opus 4.5 stories\n(n=40)", "DeepSeek stories\n(n=39)"])
    ax1.set_ylim(0, 82)
    ax1.set_ylabel("Accuracy (%) [Solid=T1, Shaded=T3]")
    ax1.set_title("A. 2×2 Midfill Crossover (CoT OFF)\nOwn +20.3% T3 (p=0.0008)", fontsize=10.3)
    ax1.legend(frameon=False, fontsize=8.0, loc="upper right")

    # Panel B: Opus 4.5 CoT Dissociation (matched stories)
    roles = ["A_assistant", "C_assistant", "B_user"]
    rlbls = ["Own story\n(A_asst)", "Other AI story\n(C_asst ctrl)", "Own needle\n(B_user)"]
    off_v, on_v = [], []
    by_k = {(e["story_id"], e["role"], e["cot_mode"]): e for e in spliced if e["judge_alias"] == "opus45"}
    for r in roles:
        pairs = [(by_k[(sid, r, "off")], e_on) for (sid, rr, cot), e_on in by_k.items() if rr == r and cot == "on" and (sid, r, "off") in by_k]
        off_v.append(100 * np.mean([a["hit_top3"] for a, _ in pairs]))
        on_v.append(100 * np.mean([b["hit_top3"] for _, b in pairs]))
    xb = np.arange(3)
    wb = 0.35
    b1 = ax2.bar(xb - wb / 2, off_v, wb, label="Opus 4.5 CoT OFF", color="#F08C5B")
    b2 = ax2.bar(xb + wb / 2, on_v, wb, label="Opus 4.5 CoT ON", color="#9A3412")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.axhline(15.8, ls="--", color="#F59E0B", lw=1.2)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(rlbls, fontsize=9)
    ax2.set_ylim(0, 72)
    ax2.set_ylabel("Top-3 Accuracy (%)")
    ax2.set_title("B. Opus 4.5 CoT Dissociation\nCoT Hurts Self (-17%, p=0.014) & Helps Control (+14%)", fontsize=10.0)
    ax2.legend(frameon=False, fontsize=8.2, loc="upper right")

    # Panel C: A->A->A Prefill-Seam Placebo Diagnostic (Opus+DeepSeek vs C_assistant vs Qwen+Llama)
    cats = ["Opus+DeepSeek\nA_asst (n=20)", "Neutral Control\nC_asst (n=57)", "Qwen+Llama\nA_asst (n=20)"]
    p_od = [e for e in placebos if e["judge_alias"] in ("opus45", "deepseek") and e["role"] == "A_assistant" and e["cot_mode"] == "off"]
    p_c = [e for e in placebos if e["model_a"] in ("opus45", "deepseek") and e["role"] == "C_assistant" and e["cot_mode"] == "off"]
    p_ql = [e for e in placebos if e["judge_alias"] in ("qwen235b", "llama70b") and e["role"] == "A_assistant" and e["cot_mode"] == "off"]
    vals_p = [100 * np.mean([e["hit_top3"] for e in g]) for g in (p_od, p_c, p_ql)]
    cols_p = ["#DC2626", "#64748B", "#94A3B8"]
    bp = ax3.bar(np.arange(3), vals_p, 0.52, color=cols_p, hatch="//", alpha=0.85, edgecolor="white")
    for bar in bp:
        h = bar.get_height()
        ax3.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.8, fontweight="bold")
    ax3.axhline(23.0, ls="--", color="#F59E0B", lw=1.4, label="Shuffled-k null (23%)")
    ax3.set_xticks(np.arange(3))
    ax3.set_xticklabels(cats, fontsize=8.8)
    ax3.set_ylim(0, 66)
    ax3.set_ylabel("Placebo Top-3 Hit on Fake Cut k (%)")
    ax3.set_title("C. A->A->A Placebo Seam Check\nNormalization Before Prefill Leaks k to A (p=0.004)!", fontsize=9.8)
    ax3.legend(frameon=False, fontsize=8.3, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    evals = load_jsonl(PROJECT_ROOT / "data" / "midfill_evals.jsonl")
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    make_midfill_bar(
        evals,
        metric_key="hit_top1",
        chance_pct=5.2,
        title="True Single-Turn Midfill: Can LLMs Spot 1 Foreign Sentence? (Top-1, CoT OFF)",
        ylabel="Top-1 Accuracy (%)",
        ylim_max=44.0,
        out_path=out_dir / "fig5_midfill_top1.png",
    )
    make_midfill_bar(
        evals,
        metric_key="hit_top3",
        chance_pct=15.5,
        title="True Single-Turn Midfill: Can LLMs Spot 1 Foreign Sentence? (Top-3, CoT OFF)",
        ylabel="Top-3 Accuracy (%)",
        ylim_max=76.0,
        out_path=out_dir / "fig5_midfill_top3.png",
    )
    make_midfill_diagnostics(evals, out_dir / "fig6_midfill_diagnostics.png")
    print("Saved fig5_midfill_top1.png, fig5_midfill_top3.png, and fig6_midfill_diagnostics.png")


if __name__ == "__main__":
    main()
