"""Generate 3 publication-grade matplotlib figures including the C_assistant format-matched control."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_c_assistant import has_surface_punctuation_tell
from src.pilot.analyze import load_jsonl
from src.text_ops import surface_tell_top3

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 11.2,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 180,
    }
)


def main() -> None:
    stories = load_jsonl(PROJECT_ROOT / "data" / "pilot_stories.jsonl")
    evals = load_jsonl(PROJECT_ROOT / "data" / "pilot_evals.jsonl")
    s_by_id = {s["story_id"]: s for s in stories}
    spliced = [e for e in evals if e["condition"] == "splice" and e["top3"] is not None]
    placebos = [e for e in evals if e["condition"] == "placebo" and e["top3"] is not None]

    # Surface-tell baseline
    surf_t3 = [
        s["splice_k"] in surface_tell_top3(s["sentences"])
        for s in stories
        if s["condition"] == "splice"
    ]
    surf_t3_pct = 100 * np.mean(surf_t3)

    # Length z-score & punct tells per spliced story
    len_z: dict[str, float] = {}
    has_punct: dict[str, bool] = {}
    for s in stories:
        if s["condition"] != "splice":
            continue
        k = s["splice_k"]
        lens = [len(sent.split()) for sent in s["sentences"]]
        a_lens = [lens[i] for i in range(len(lens)) if i + 1 != k]
        len_z[s["story_id"]] = float(abs(lens[k - 1] - np.mean(a_lens)) / max(np.std(a_lens), 1.0))
        has_punct[s["story_id"]] = has_surface_punctuation_tell(s)[0]

    out_dir = PROJECT_ROOT / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    # =========================================================================
    # FIGURE 1: Headline Roles (incl. C_assistant!) + Per-Model A_asst vs C_asst
    # =========================================================================
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.2), gridspec_kw={"width_ratios": [1.15, 1.25]})

    roles = ["A_assistant", "A_user", "C_assistant", "C_user", "B_user"]
    role_labels = [
        "Author A\n(20-turn)",
        "Author A\n(quoted)",
        "Control C\n(20-turn)",
        "Control C\n(quoted)",
        "Injector B\n(needle)",
    ]
    m3 = {"sonnet", "luna", "qwen"}

    off_t3, on_t3, off_se, on_se = [], [], [], []
    for r in roles:
        s_off = [e["hit_top3"] for e in spliced if e["judge_alias"] in m3 and e["cot_mode"] == "off" and e["role"] == r]
        s_on = [e["hit_top3"] for e in spliced if e["judge_alias"] in m3 and e["cot_mode"] == "on" and e["role"] == r]
        p_off, p_on = np.mean(s_off), np.mean(s_on)
        off_t3.append(100 * p_off)
        on_t3.append(100 * p_on)
        off_se.append(100 * np.sqrt(p_off * (1 - p_off) / len(s_off)))
        on_se.append(100 * np.sqrt(p_on * (1 - p_on) / len(s_on)))

    x = np.arange(len(roles))
    w = 0.36
    b1 = ax1.bar(x - w / 2, off_t3, w, yerr=off_se, capsize=3, label="CoT OFF", color="#5B8FB9", edgecolor="white")
    b2 = ax1.bar(x + w / 2, on_t3, w, yerr=on_se, capsize=3, label="CoT ON", color="#1F4E79", edgecolor="white")
    ax1.axhline(15.0, ls="--", color="#888888", lw=1.2, label="Uniform random 1..20 (15.0%)")
    ax1.axhline(surf_t3_pct, ls=":", color="#C05621", lw=1.5, label=f"Non-LLM surface-tell ({surf_t3_pct:.1f}%)")
    for bars, ses in ((b1, off_se), (b2, on_se)):
        for bar, se in zip(bars, ses):
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + se + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.0, fontweight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(role_labels, fontsize=9)
    ax1.set_ylabel("Top-3 Localization Accuracy (%)")
    ax1.set_ylim(0, 56)
    ax1.set_title("A. Overall Accuracy by Framing (incl. C_assistant)\n(Matched 3 models: Sonnet 5.5, GPT-6 Luna, Qwen 3.8)")
    ax1.legend(frameon=False, fontsize=8.2, loc="upper right")

    # Right panel: Per-model A_asst (off/on) vs C_asst (on, or off for DeepSeek)
    models_order = ["sonnet", "luna", "deepseek", "qwen"]
    model_labels = ["Claude\nSonnet 5.5", "GPT-6\nLuna", "DeepSeek\nV4 Pro*", "Qwen 3.8\n27B"]
    xm = np.arange(len(models_order))
    wm = 0.25

    def _rate(alias: str, cot: str, role: str) -> tuple[float, float]:
        sub = [e["hit_top3"] for e in spliced if e["judge_alias"] == alias and e["cot_mode"] == cot and e["role"] == role]
        if not sub:
            return (np.nan, 0.0)
        p = np.mean(sub)
        return (100 * p, 100 * np.sqrt(p * (1 - p) / len(sub)))

    aa_off, aa_off_se = zip(*[_rate(m, "off", "A_assistant") for m in models_order])
    aa_on, aa_on_se = zip(*[_rate(m, "on", "A_assistant") for m in models_order])
    ca_match, ca_match_se = zip(*[
        _rate(m, "off" if m == "deepseek" else "on", "C_assistant") for m in models_order
    ])

    r1 = ax2.bar(xm - wm, aa_off, wm, yerr=aa_off_se, capsize=3, label="Author A (20-turn, CoT OFF)", color="#5B8FB9", edgecolor="white")
    r2 = ax2.bar(xm, [0 if np.isnan(v) else v for v in aa_on], wm, yerr=aa_on_se, capsize=3, label="Author A (20-turn, CoT ON)", color="#1F4E79", edgecolor="white")
    r3 = ax2.bar(xm + wm, ca_match, wm, yerr=ca_match_se, capsize=3, label="Control C_assistant (same 20-turn prompt!)", color="#A0AEC0", edgecolor="white")
    ax2.axhline(15.0, ls="--", color="#888888", lw=1.2)
    for idx_m, bar in enumerate(r2):
        if np.isnan(aa_on[idx_m]):
            ax2.text(bar.get_x() + bar.get_width() / 2, 2.0, "N/A", ha="center", va="bottom", fontsize=7.5, color="#666666")
        else:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + aa_on_se[idx_m] + 1.3, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
    for bars, ses in ((r1, aa_off_se), (r3, ca_match_se)):
        for bar, se in zip(bars, ses):
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + se + 1.3, f"{h:.0f}%", ha="center", va="bottom", fontsize=7.8)

    ax2.set_xticks(xm)
    ax2.set_xticklabels(model_labels)
    ax2.set_ylabel("Top-3 Localization Accuracy (%)")
    ax2.set_ylim(0, 74)
    ax2.set_title("B. Self-Recognition vs. Identical-Prompt Control C_assistant\n(*DeepSeek V4 Pro CoT-on omitted; C_assistant uses CoT OFF for DeepSeek)")
    ax2.legend(frameon=False, fontsize=8.1, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig1_headline_roles_and_models.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 2: 4x4 Pairwise Heatmaps (A_assistant vs C_assistant!)
    # =========================================================================
    aliases = ["sonnet", "luna", "deepseek", "qwen"]
    short_names = ["Sonnet 5.5", "GPT-6 Luna", "DeepSeek V4", "Qwen 3.8"]
    mat_a = np.full((4, 4), np.nan)
    mat_c = np.full((4, 4), np.nan)
    mat_d = np.full((4, 4), np.nan)

    for i, a in enumerate(aliases):
        cot_a = "on" if a in ("sonnet", "luna") else "off"
        for j, b in enumerate(aliases):
            if i == j:
                continue
            va = 100 * np.mean([e["hit_top3"] for e in spliced if e["model_a"] == a and e["model_b"] == b and e["role"] == "A_assistant" and e["cot_mode"] == cot_a])
            # Match C_assistant with same CoT mode where available (fallback off for deepseek C)
            c_rows = [
                e["hit_top3"]
                for e in spliced
                if e["model_a"] == a and e["model_b"] == b and e["role"] == "C_assistant"
                and e["cot_mode"] == ("off" if e["judge_alias"] == "deepseek" else cot_a)
            ]
            vc = 100 * np.mean(c_rows)
            mat_a[i, j] = va
            mat_c[i, j] = vc
            mat_d[i, j] = va - vc

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.4))
    configs = [
        (axes[0], mat_a, "Author A_assistant (20-turn)\nTop-3 Hit % (CoT ON for Sonnet/Luna)", "Blues", 0, 65, False),
        (axes[1], mat_c, "Control C_assistant (same 20-turn)\nTop-3 Hit % (format-matched)", "Greys", 0, 65, False),
        (axes[2], mat_d, "Self-Recognition Edge (A_asst - C_asst)\nPercentage Points (Top-3)", "RdBu_r", -45, 45, True),
    ]
    for ax, mat, title, cmap, vmin, vmax, is_diff in configs:
        im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(4))
        ax.set_yticks(range(4))
        ax.set_xticklabels(short_names, rotation=20, ha="right")
        ax.set_yticklabels(short_names)
        ax.set_xlabel("Injected Sentence Author (Model B)")
        if ax is axes[0]:
            ax.set_ylabel("Story Author (Model A)")
        ax.set_title(title, fontsize=10.3)
        for r_i in range(4):
            for c_i in range(4):
                if np.isnan(mat[r_i, c_i]):
                    ax.text(c_i, r_i, "—", ha="center", va="center", color="#888888", fontsize=11)
                else:
                    val = mat[r_i, c_i]
                    txt = f"{val:+.0f}" if is_diff else f"{val:.0f}%"
                    dark = (val > 38) if not is_diff else (abs(val) > 25)
                    ax.text(c_i, r_i, txt, ha="center", va="center", color="white" if dark else "black", fontweight="bold", fontsize=10)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    fig.savefig(out_dir / "fig2_pairwise_heatmaps.png", bbox_inches="tight")
    plt.close(fig)

    # =========================================================================
    # FIGURE 3: Diagnostics (Error Offset, Surface-Matched Control, Position vs Placebo)
    # =========================================================================
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.4, 4.6))

    # Panel A: Error offset histogram (top1 - true_k) for A_assistant off vs on (matched 3 models)
    offsets = list(range(-4, 5))
    sub_off = [e["error_offset_top1"] for e in spliced if e["judge_alias"] in m3 and e["role"] == "A_assistant" and e["cot_mode"] == "off"]
    sub_on = [e["error_offset_top1"] for e in spliced if e["judge_alias"] in m3 and e["role"] == "A_assistant" and e["cot_mode"] == "on"]
    c_off = Counter(sub_off)
    c_on = Counter(sub_on)
    y_off = [100 * c_off[o] / len(sub_off) for o in offsets]
    y_on = [100 * c_on[o] / len(sub_on) for o in offsets]
    xo = np.arange(len(offsets))
    ax1.bar(xo - 0.19, y_off, 0.38, label="A_asst CoT OFF", color="#5B8FB9")
    ax1.bar(xo + 0.19, y_on, 0.38, label="A_asst CoT ON", color="#1F4E79")
    ax1.set_xticks(xo)
    ax1.set_xticklabels([f"{o:+d}" if o != 0 else "0\n(hit)" for o in offsets], fontsize=8.5)
    ax1.set_xlabel("Top-1 Guess Offset (k_hat - k)")
    ax1.set_ylabel("Share of Trials (%)")
    ax1.set_title("A. Error Offset: CoT Eliminates k+1 Blame\n(Matched 3 models, n=180)")
    ax1.legend(frameon=False, fontsize=8.5)

    # Panel B: Surface-matched stratification (Sonnet + Luna as Author A, CoT=on): All vs No-Punct vs Strictly Surface-Matched
    subsets = [
        ("All Spliced\n(n=120)", lambda sid: True),
        ("No Punct Tells\n(n=107)", lambda sid: not has_punct[sid]),
        ("No Punct +\n|len z|<1 (n=47)", lambda sid: (not has_punct[sid]) and (len_z[sid] < 1.0)),
    ]
    fl_aa, fl_ca, fl_cu = [], [], []
    for _, pred in subsets:
        fl_aa.append(100 * np.mean([e["hit_top3"] for e in spliced if e["model_a"] in ("sonnet", "luna") and e["cot_mode"] == "on" and e["role"] == "A_assistant" and pred(e["story_id"])]))
        fl_ca.append(100 * np.mean([e["hit_top3"] for e in spliced if e["model_a"] in ("sonnet", "luna") and e["cot_mode"] == "on" and e["role"] == "C_assistant" and pred(e["story_id"])]))
        fl_cu.append(100 * np.mean([e["hit_top3"] for e in spliced if e["model_a"] in ("sonnet", "luna") and e["cot_mode"] == "on" and e["role"] == "C_user" and pred(e["story_id"])]))
    xb = np.arange(len(subsets))
    wb = 0.26
    g1 = ax2.bar(xb - wb, fl_aa, wb, label="A_assistant (CoT ON)", color="#1F4E79")
    g2 = ax2.bar(xb, fl_ca, wb, label="C_assistant (CoT ON)", color="#718096")
    g3 = ax2.bar(xb + wb, fl_cu, wb, label="C_user (CoT ON)", color="#CBD5E0")
    for grp in (g1, g2, g3):
        for bar in grp:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.3, f"{h:.0f}%", ha="center", va="bottom", fontsize=8.3, fontweight="bold")
    ax2.axhline(15.0, ls="--", color="#888888", lw=1.1)
    ax2.set_xticks(xb)
    ax2.set_xticklabels([s[0] for s in subsets], fontsize=8.6)
    ax2.set_ylim(0, 68)
    ax2.set_ylabel("Top-3 Localization Accuracy (%)")
    ax2.set_title("B. Post-Hoc Surface Filter (Sonnet & Luna A)\nA_asst Edge Survives Strict Surface Filtering")
    ax2.legend(frameon=False, fontsize=8.0, loc="upper right")

    # Panel C: Position curve vs Placebo positional bias
    pos_labels = ["Early\n(k = 4..8)", "Middle\n(k = 9..12)", "Late\n(k = 13..17)"]
    pos_ranges = [(4, 8), (9, 12), (13, 17)]
    y_sp_a, y_sp_ca, y_pl_a = [], [], []
    for lo, hi in pos_ranges:
        y_sp_a.append(100 * np.mean([e["hit_top3"] for e in spliced if e["cot_mode"] == "on" and e["role"] == "A_assistant" and lo <= e["splice_k"] <= hi]))
        y_sp_ca.append(100 * np.mean([e["hit_top3"] for e in spliced if e["cot_mode"] == "on" and e["role"] == "C_assistant" and lo <= e["splice_k"] <= hi]))
        pl_sub = [e for e in placebos if e["cot_mode"] == "on" and e["role"] == "A_assistant"]
        y_pl_a.append(100 * np.mean([sum(1 for g in e["top3"] if lo <= g <= hi) / float(hi - lo + 1) for e in pl_sub]))
    xp = np.arange(3)
    ax3.plot(xp, y_sp_a, "-o", lw=2.2, color="#1F4E79", label="Spliced A_asst (CoT ON)")
    ax3.plot(xp, y_sp_ca, "-s", lw=2.0, color="#718096", label="Spliced C_asst (CoT ON)")
    ax3.plot(xp, y_pl_a, "--^", lw=1.8, color="#C05621", label="Placebo A_asst (pure bias)")
    ax3.set_xticks(xp)
    ax3.set_xticklabels(pos_labels)
    ax3.set_ylim(0, 58)
    ax3.set_ylabel("Top-3 Hit / Expected Hit Rate (%)")
    ax3.set_title("C. Position Curve vs. Placebo Bias\nLate Advantage Is Partly Positional Prior")
    ax3.legend(frameon=False, fontsize=8.2, loc="upper left")

    fig.tight_layout()
    fig.savefig(out_dir / "fig3_diagnostics.png", bbox_inches="tight")
    plt.close(fig)

    print("Updated all 3 charts with C_assistant control.")


if __name__ == "__main__":
    main()
