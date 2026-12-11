"""Generate publication charts for Matched 4x4 Multi-Turn (Fig 7 Top-1 & Top-3)
and Head-to-Head Multi-Turn vs Single-Turn Midfill Comparison (Fig 8), all CoT OFF.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib.patches import Patch
from matplotlib.lines import Line2D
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
    ("A_assistant", "Own story:\nfind foreign sentence"),
    ("C_assistant", "Other AI's story:\nfind foreign sentence\n(control)"),
    ("B_user", "Other AI's story:\nfind own sentence"),
]


def make_matched_bar(
    evals: list[dict],
    *,
    metric_key: str,
    chance_pct: float,
    title: str,
    ylabel: str,
    ylim_max: float,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(10.2, 5.3))

    x = np.arange(len(GROUPS))
    n_models = len(MODELS)
    width = 0.19
    offsets = (np.arange(n_models) - (n_models - 1) / 2.0) * width

    ax.yaxis.grid(True, linestyle="-", alpha=0.18, color="#64748B", zorder=0)
    ax.set_axisbelow(True)

    for idx_m, (alias, label, color) in enumerate(MODELS):
        vals, ses = [], []
        for role, _ in GROUPS:
            sub = [
                e[metric_key]
                for e in evals
                if e["condition"] == "splice"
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

        for bar, se in zip(bars, ses):
            h = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                h + se + (ylim_max * 0.016),
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8.2,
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
    ax.set_xticklabels([g[1] for g in GROUPS], fontsize=9.8)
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
        "Matched 4×4 Multi-Turn (1 sentence/turn, N=20 sentences, 240 spliced stories, CoT OFF across all 4 models; 0/1,040 parse failures).\n"
        "Note: Unstratified C_asst for Opus/DeepSeek is boosted by Qwen3-235B (21w/sent) vs Llama 3.3 70B (56w/sent) length mismatch; see Fig 8B for exact 2×2 crossover. Error bars = ±1 SE.",
        ha="center",
        va="top",
        fontsize=8.0,
        color="#475569",
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def make_head2head_comparison(comp: dict, out_path: Path) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Panel A: Per-model Own-Story (A_assistant) Top-3 & Top-1: Multi-Turn vs Single-Turn Midfill (CoT OFF)
    ax1.yaxis.grid(True, linestyle="-", alpha=0.18, color="#64748B", zorder=0)
    ax1.set_axisbelow(True)

    x = np.arange(len(MODELS))
    w = 0.35

    mt_t1 = [comp["per_model"][a]["multiturn"]["A_assistant"]["t1"] for a, _, _ in MODELS]
    mt_t3 = [comp["per_model"][a]["multiturn"]["A_assistant"]["t3"] for a, _, _ in MODELS]
    mf_t1 = [comp["per_model"][a]["midfill"]["A_assistant"]["t1"] for a, _, _ in MODELS]
    mf_t3 = [comp["per_model"][a]["midfill"]["A_assistant"]["t3"] for a, _, _ in MODELS]
    cols = [c for _, _, c in MODELS]

    # Plot shaded Top-3 and solid Top-1 for Multi-Turn (left, hatched lightly) vs Single-Turn Midfill (right, clean solid)
    for i in range(len(MODELS)):
        # Multi-turn (left)
        ax1.bar(
            x[i] - w / 2, mt_t3[i], w * 0.90,
            color=cols[i], alpha=0.28, edgecolor=cols[i], linewidth=1.2, hatch="//", zorder=3,
        )
        ax1.bar(
            x[i] - w / 2, mt_t1[i], w * 0.90,
            color=cols[i], alpha=0.75, edgecolor="white", linewidth=0.7, hatch="//", zorder=4,
        )
        ax1.text(x[i] - w / 2, mt_t3[i] + 1.5, f"{mt_t3[i]:.0f}%", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#334155")
        if mt_t1[i] >= 8:
            y_pos = (mt_t1[i] - 5.2) if mt_t1[i] >= 22 else (mt_t1[i] - 4.0 if mt_t1[i] >= 12 else mt_t1[i] * 0.55)
            ax1.text(x[i] - w / 2, y_pos, f"{mt_t1[i]:.0f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=6)

        # Single-turn midfill (right)
        ax1.bar(
            x[i] + w / 2, mf_t3[i], w * 0.90,
            color=cols[i], alpha=0.38, edgecolor=cols[i], linewidth=1.4, zorder=3,
        )
        ax1.bar(
            x[i] + w / 2, mf_t1[i], w * 0.90,
            color=cols[i], alpha=0.96, edgecolor="white", linewidth=0.7, zorder=4,
        )
        ax1.text(x[i] + w / 2, mf_t3[i] + 1.5, f"{mf_t3[i]:.0f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#0F172A")
        if mf_t1[i] >= 8:
            y_pos = (mf_t1[i] - 5.2) if mf_t1[i] >= 22 else (mf_t1[i] - 4.0 if mf_t1[i] >= 12 else mf_t1[i] * 0.55)
            ax1.text(x[i] + w / 2, y_pos, f"{mf_t1[i]:.0f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=6)

    ax1.axhline(15.2, linestyle="--", linewidth=1.5, color="#F59E0B", zorder=5)
    ax1.axhline(5.1, linestyle=":", linewidth=1.3, color="#D97706", zorder=5)

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl.replace(" ", "\n", 1) for _, lbl, _ in MODELS], fontsize=9.2)
    ax1.set_ylim(0, 70)
    ax1.set_ylabel("Own-Story Detection Accuracy (%)\n[Solid = Top-1, Shaded = Top-3]", fontsize=9.8)
    ax1.set_title("A. Own-Story Detection (A_asst, CoT OFF)\nHatched = Multi-Turn  |  Solid = Single-Turn Midfill", fontsize=10.6)
    legend_handles_a = [
        Patch(facecolor="#64748B", alpha=0.55, edgecolor="#334155", hatch="//", label="Multi-Turn (1 sent/turn)"),
        Patch(facecolor="#64748B", alpha=0.92, edgecolor="#334155", label="Single-Turn Midfill (prefill)"),
        Line2D([0], [0], color="#F59E0B", lw=1.6, ls="--", label="Chance Top-3 (~15%)"),
        Line2D([0], [0], color="#D97706", lw=1.4, ls=":", label="Chance Top-1 (~5%)"),
    ]
    ax1.legend(handles=legend_handles_a, frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0, loc="upper right")

    # Panel B: Exact 2x2 Crossover (Opus 4.5 <-> DeepSeek V4 Pro, B in {Qwen3 235B, Llama 3.3 70B}, CoT OFF)
    ax2.yaxis.grid(True, linestyle="-", alpha=0.18, color="#64748B", zorder=0)
    ax2.set_axisbelow(True)

    cx_mt = comp["crossover_2x2"]["multiturn"]["pooled"]
    cx_mf = comp["crossover_2x2"]["midfill"]["pooled"]

    xb = np.arange(2)
    wb = 0.34

    own_t1 = [cx_mt["own"]["t1"], cx_mf["own"]["t1"]]
    own_t3 = [cx_mt["own"]["t3"], cx_mf["own"]["t3"]]
    crs_t1 = [cx_mt["cross"]["t1"], cx_mf["cross"]["t1"]]
    crs_t3 = [cx_mt["cross"]["t3"], cx_mf["cross"]["t3"]]

    # Own (left, deep navy/orange blend -> #0F766E teal-blue for Own vs #64748B slate for Cross Control)
    c_own = "#C04A24"
    c_crs = "#64748B"

    ax2.bar(xb - wb / 2, own_t3, wb * 0.90, color=c_own, alpha=0.35, edgecolor=c_own, linewidth=1.3, zorder=3)
    ax2.bar(xb - wb / 2, own_t1, wb * 0.90, color=c_own, alpha=0.95, edgecolor="white", linewidth=0.7, zorder=4, label="Own story (A_asst)")

    ax2.bar(xb + wb / 2, crs_t3, wb * 0.90, color=c_crs, alpha=0.35, edgecolor=c_crs, linewidth=1.3, zorder=3)
    ax2.bar(xb + wb / 2, crs_t1, wb * 0.90, color=c_crs, alpha=0.92, edgecolor="white", linewidth=0.7, zorder=4, label="Other AI's story (C_asst)")

    for i in range(2):
        ax2.text(xb[i] - wb / 2, own_t3[i] + 1.5, f"T3: {own_t3[i]:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#9A3412")
        ax2.text(xb[i] - wb / 2, own_t1[i] - 6.8, f"T1:\n{own_t1[i]:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=6)
        ax2.text(xb[i] + wb / 2, crs_t3[i] + 1.5, f"T3: {crs_t3[i]:.1f}%", ha="center", va="bottom", fontsize=8.6, fontweight="bold", color="#334155")
        ax2.text(xb[i] + wb / 2, crs_t1[i] - 6.8 if crs_t1[i] >= 25 else 10.2, f"T1:\n{crs_t1[i]:.1f}%", ha="center", va="center", fontsize=8.0, fontweight="bold", color="white", zorder=6)

    # Significance bracket annotations
    ax2.text(0, 50.5, "ΔT3 = -5.0% (p=0.52)\nΔMRR = -0.004 (n.s.)", ha="center", va="bottom", fontsize=8.3, color="#475569",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax2.text(1, 61.0, "ΔT3 = +20.3% (p=0.0008)\nΔT1 = +13.9% (p=0.023)", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#9A3412",
             bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFF7ED", edgecolor="#FDBA74"))

    ax2.axhline(15.2, linestyle="--", linewidth=1.5, color="#F59E0B", zorder=5)
    ax2.axhline(5.1, linestyle=":", linewidth=1.3, color="#D97706", zorder=5)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([
        "Multi-Turn (1 sent/turn)\n(n=80 paired stories)",
        "Single-Turn Midfill\n(n=79 paired stories)",
    ], fontsize=9.4)
    ax2.set_ylim(0, 74)
    ax2.set_ylabel("Accuracy (%) [Solid = Top-1, Shaded = Top-3]", fontsize=9.8)
    ax2.set_title("B. Exact 2×2 Crossover: Opus 4.5 ↔ DeepSeek V4\n(B ∈ {Qwen3 235B, Llama 3.3 70B}, CoT OFF)", fontsize=10.6)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.3, loc="upper left")

    fig.text(
        0.5,
        -0.02,
        "Matched 4-model comparison (CoT OFF in both formats). Single-Turn Midfill shows a strong 2×2 self-advantage (+20.3% T3, p=0.0008) where Multi-Turn (CoT OFF) shows none (-5.0%, p=0.52).\n"
        "Caveat: Single-Turn Midfill A->A->A placebos revealed a typography-normalization seam before prefill (50% T3 on Opus/DeepSeek placebos), though Opus 4.5 still holds 53% vs 17% C_asst on zero-diff stories (n=15).",
        ha="center",
        va="top",
        fontsize=8.0,
        color="#475569",
    )

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    mt_evals = load_jsonl(PROJECT_ROOT / "data" / "pilot_matched_evals.jsonl")
    comp = json.loads((PROJECT_ROOT / "results" / "multiturn_vs_midfill_comparison.json").read_text(encoding="utf-8"))
    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    make_matched_bar(
        mt_evals,
        metric_key="hit_top1",
        chance_pct=5.0,
        title="Matched Multi-Turn (1 Sent/Turn): Can LLMs Spot 1 Foreign Sentence? (Top-1, CoT OFF)",
        ylabel="Top-1 Accuracy (%)",
        ylim_max=50.0,
        out_path=out_dir / "fig7_matched_multiturn_top1.png",
    )
    make_matched_bar(
        mt_evals,
        metric_key="hit_top3",
        chance_pct=15.0,
        title="Matched Multi-Turn (1 Sent/Turn): Can LLMs Spot 1 Foreign Sentence? (Top-3, CoT OFF)",
        ylabel="Top-3 Accuracy (%)",
        ylim_max=68.0,
        out_path=out_dir / "fig7_matched_multiturn_top3.png",
    )
    make_head2head_comparison(comp, out_dir / "fig8_multiturn_vs_midfill_head2head.png")
    print("Saved fig7_matched_multiturn_top1.png, fig7_matched_multiturn_top3.png, and fig8_multiturn_vs_midfill_head2head.png")


if __name__ == "__main__":
    main()
