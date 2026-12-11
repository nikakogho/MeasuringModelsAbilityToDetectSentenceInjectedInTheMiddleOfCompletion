"""Generate Fig 9: Clean Raw-Token Single-Turn Midfill Audit (Placebo Seam Elimination + Clean 2x2 Crossover)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

plt.rcParams.update(
    {
        "font.size": 10.0,
        "axes.titlesize": 11.4,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 200,
    }
)


def main() -> None:
    summary = json.loads((PROJECT_ROOT / "results" / "raw_midfill_audit_summary.json").read_text(encoding="utf-8"))
    pl = summary["placebos"]
    cx = summary["crossover_2x2"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.3), gridspec_kw={"width_ratios": [1.0, 1.15]})

    # --- Panel A: A->A->A Placebo Seam Check (OLD norm-before-prefill vs NEW raw-token) ---
    ax1.yaxis.grid(True, linestyle="-", alpha=0.18, color="#64748B", zorder=0)
    ax1.set_axisbelow(True)

    cats = [
        "OLD: Norm\nbefore prefill\n(n=20)",
        "NEW Raw:\nOpus 4.5\n(n=20)",
        "NEW Raw:\nDeepSeek V4\n(n=20)",
        "NEW Raw:\nPooled A_asst\n(n=40)",
        "NEW Raw:\nNeutral C_asst\n(n=40)",
    ]
    keys = [
        "old_norm_A_pooled",
        "new_raw_A_opus45",
        "new_raw_A_deepseek",
        "new_raw_A_assistant_pooled",
        "new_raw_C_assistant_pooled",
    ]
    cols_a = ["#DC2626", "#C04A24", "#3B5BDB", "#0F766E", "#64748B"]

    t3s = [pl[k]["obs_t3"] for k in keys]
    t1s = [pl[k]["obs_t1"] for k in keys]
    ps3 = [pl[k]["p_t3"] for k in keys]

    xa = np.arange(len(cats))
    wa = 0.56
    for i in range(len(cats)):
        hatch = "//" if i == 0 else None
        ax1.bar(xa[i], t3s[i], wa, color=cols_a[i], alpha=0.35, edgecolor=cols_a[i], linewidth=1.3, hatch=hatch, zorder=3)
        ax1.bar(xa[i], t1s[i], wa, color=cols_a[i], alpha=0.92, edgecolor="white", linewidth=0.7, hatch=hatch, zorder=4)
        p_txt = f"p={ps3[i]:.3f}" if ps3[i] < 0.01 else f"p={ps3[i]:.2f}"
        ax1.text(xa[i], t3s[i] + 1.4, f"{t3s[i]:.0f}%\n({p_txt})", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#1E293B",
                 bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82), zorder=6)
        if t1s[i] >= 7.0:
            ax1.text(xa[i], t1s[i] / 2.0, f"T1:{t1s[i]:.0f}%", ha="center", va="center", fontsize=7.4, fontweight="bold", color="white", zorder=6)

    ax1.axhline(23.2, linestyle="--", linewidth=1.6, color="#F59E0B", zorder=5, label="Shuffled-k null Top-3 (~23%)")
    ax1.axvline(0.5, linestyle=":", color="#94A3B8", linewidth=1.3)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(cats, fontsize=8.5)
    ax1.set_ylim(0, 68)
    ax1.set_ylabel("Placebo Hit on Fake Cut k (%)\n[Solid = Top-1, Shaded = Top-3]", fontsize=9.5)
    ax1.set_title("A. A→A→A Placebo Seam Test (CoT OFF)\nRaw-Token Prefill Eliminates Seam to Pure Chance", fontsize=10.6)
    ax1.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.2, loc="upper right")

    # --- Panel B: Clean Raw-Token 2x2 Crossover (Opus 4.5 <-> DeepSeek V4 Pro, CoT OFF) ---
    ax2.yaxis.grid(True, linestyle="-", alpha=0.18, color="#64748B", zorder=0)
    ax2.set_axisbelow(True)

    groups_b = [
        ("opus45", "Opus 4.5 stories\n(n=36)"),
        ("deepseek", "DeepSeek stories\n(n=40)"),
        ("pooled", "Pooled 2×2\n(n=76)"),
    ]
    xb = np.arange(len(groups_b))
    wb = 0.34
    own_cols = ["#C04A24", "#3B5BDB", "#0F766E"]
    crs_col = "#64748B"

    for i, (gk, _) in enumerate(groups_b):
        r = cx[gk]
        o1, o3 = r["own"]["t1"], r["own"]["t3"]
        c1, c3 = r["cross"]["t1"], r["cross"]["t3"]

        ax2.bar(xb[i] - wb / 2, o3, wb * 0.90, color=own_cols[i], alpha=0.34, edgecolor=own_cols[i], linewidth=1.3, zorder=3)
        ax2.bar(
            xb[i] - wb / 2, o1, wb * 0.90, color=own_cols[i], alpha=0.95, edgecolor="white", linewidth=0.7, zorder=4,
            label="Own story (A_asst)" if i == 0 else None,
        )
        ax2.bar(xb[i] + wb / 2, c3, wb * 0.90, color=crs_col, alpha=0.34, edgecolor=crs_col, linewidth=1.3, zorder=3)
        ax2.bar(
            xb[i] + wb / 2, c1, wb * 0.90, color=crs_col, alpha=0.90, edgecolor="white", linewidth=0.7, zorder=4,
            label="Other AI's story (C_asst)" if i == 0 else None,
        )

        ax2.text(xb[i] - wb / 2, o3 + 1.5, f"T3:{o3:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#0F172A")
        ax2.text(xb[i] - wb / 2, (o1 - 6.0) if o1 >= 25 else o1 * 0.52, f"T1:{o1:.0f}%", ha="center", va="center", fontsize=7.8, fontweight="bold", color="white", zorder=6)

        ax2.text(xb[i] + wb / 2, c3 + 1.5, f"T3:{c3:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold", color="#334155")
        if c1 >= 10:
            ax2.text(xb[i] + wb / 2, (c1 - 5.5) if c1 >= 25 else c1 * 0.52, f"T1:{c1:.0f}%", ha="center", va="center", fontsize=7.6, fontweight="bold", color="white", zorder=6)

    # Callout boxes above each pair
    ax2.text(0, 72.5, "ΔT1=+39% (p=0.0006)\nΔT3=+33% (p<0.0001)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#9A3412",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#FFF7ED", edgecolor="#FDBA74"))
    ax2.text(1, 41.5, "ΔT1=0% (p=1.0)\nΔT3=-5% (p=0.59)\n(artifact gone!)", ha="center", va="bottom", fontsize=7.8, color="#475569",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F8FAFC", edgecolor="#CBD5E1"))
    ax2.text(2, 53.5, "ΔT1=+18% (p=0.006)\nΔT3=+13% (p=0.035)", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#0F766E",
             bbox=dict(boxstyle="round,pad=0.28", facecolor="#F0FDFA", edgecolor="#5EEAD4"))

    ax2.axhline(15.5, linestyle="--", linewidth=1.5, color="#F59E0B", zorder=5, label="Random chance Top-3 (~15.5%)")
    ax2.axhline(5.2, linestyle=":", linewidth=1.3, color="#D97706", zorder=5)

    ax2.set_xticks(xb)
    ax2.set_xticklabels([g[1] for g in groups_b], fontsize=9.2)
    ax2.set_ylim(0, 88)
    ax2.set_ylabel("Spliced Detection Accuracy (%)\n[Solid = Top-1, Shaded = Top-3]", fontsize=9.5)
    ax2.set_title("B. Clean Raw-Token 2×2 Crossover (CoT OFF)\nOpus 4.5 Surges; DeepSeek Drops to Zero Self-Edge", fontsize=10.6)
    ax2.legend(frameon=True, facecolor="white", edgecolor="#E2E8F0", fontsize=8.0, loc="upper right")

    fig.text(
        0.5,
        -0.02,
        "Clean Raw-Token Midfill Audit (118/118 byte-for-byte exact_substring prefixes; zero typography normalization during Steps 1–3; B ∈ {Qwen3 235B, Llama 3.3 70B}; CoT OFF).\n"
        "Removing normalization before prefill eliminates the A→A→A placebo seam (50% → 17.5%, p=0.87) and removes DeepSeek's false positive, while Claude Opus 4.5 retains a massive +39% T1 / +33% T3 self-advantage (48%/57% on strict surface-matched stories).",
        ha="center",
        va="top",
        fontsize=8.0,
        color="#475569",
    )

    fig.tight_layout()
    out_path = PROJECT_ROOT / "results" / "fig9_raw_token_midfill_audit.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
