"""Deep statistical and diagnostic analysis of the 260-story multi-turn splice pilot."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pilot.analyze import load_jsonl


def paired_bootstrap_diff(
    diffs: list[float], n_boot: int = 10000, seed: int = 42
) -> tuple[float, float, float, float]:
    """Return (mean_diff, ci_lo, ci_hi, two_sided_p)."""
    arr = np.array(diffs, dtype=float)
    n = len(arr)
    if n == 0:
        return (0.0, 0.0, 0.0, 1.0)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = arr[idx].mean(axis=1)
    obs = float(arr.mean())
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    # Two-sided bootstrap p-value against H0: mean=0
    p_pos = float(np.mean(means <= 0.0))
    p_neg = float(np.mean(means >= 0.0))
    p_val = min(1.0, 2.0 * min(p_pos, p_neg))
    return obs, lo, hi, p_val


def main() -> None:
    stories = load_jsonl(PROJECT_ROOT / "data" / "pilot_stories.jsonl")
    evals = load_jsonl(PROJECT_ROOT / "data" / "pilot_evals.jsonl")
    stories_by_id = {s["story_id"]: s for s in stories}

    print(f"=== 1. HEALTH & COST SUMMARY ===")
    total_gen_cost = sum(s["generation_cost_usd"] for s in stories)
    total_judge_cost = sum(e["cost_usd"] for e in evals)
    failed = [e for e in evals if e["top3"] is None]
    fallback = [e for e in evals if (e.get("brief_rationale") or "").startswith("[FALLBACK_PARSE]")]
    print(f"Stories: {len(stories)} | Evals: {len(evals)}")
    print(f"Parse failures (top3=None): {len(failed)} | Fallback regex parses: {len(fallback)}")
    if failed:
        print("  Failures by (judge, cot):", Counter((e["judge_alias"], e["cot_mode"]) for e in failed))
    print(f"Generation cost: ${total_gen_cost:.4f} | Judge cost: ${total_judge_cost:.4f} | Total: ${total_gen_cost + total_judge_cost:.4f}")

    # Reasoning tokens summary
    print("\n=== 2. REASONING TOKENS & SENTENCE LENGTHS BY MODEL ===")
    words_by_author: dict[str, list[int]] = defaultdict(list)
    for s in stories:
        for t in s["turns"]:
            words_by_author[t["author_alias"]].append(len(t["clean_text"].split()))
    for alias in ("sonnet", "luna", "qwen", "deepseek"):
        w = np.array(words_by_author[alias])
        r_on = [e["reasoning_tokens"] for e in evals if e["judge_alias"] == alias and e["cot_mode"] == "on"]
        r_str = (
            f"mean={np.mean(r_on):.0f}, median={np.median(r_on):.0f}, pct_zero={100*np.mean([x==0 for x in r_on]):.1f}%"
            if r_on
            else "N/A (disabled)"
        )
        print(f"  {alias:8s} | words/sent: mean={w.mean():.1f} std={w.std():.1f} | CoT=on r_tok: {r_str}")

    spliced_evals = [e for e in evals if e["condition"] == "splice" and e["top3"] is not None]

    # Index evals by (story_id, cot_mode, role)
    by_scr: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for e in spliced_evals:
        by_scr[(e["story_id"], e["cot_mode"], e["role"])].append(e)

    print("\n=== 3. PER-MODEL BREAKDOWN BY ROLE & CoT (Spliced only) ===")
    print(f"{'Model':8s} {'CoT':3s} | {'A_user (T1/T3/MRR)':20s} | {'A_asst (T1/T3/MRR)':20s} | {'B_user (T1/T3/MRR)':20s} | {'C_user (T1/T3/MRR)':20s}")
    print("-" * 105)
    for alias in ("sonnet", "luna", "qwen", "deepseek"):
        for cot in ("off", "on"):
            if alias == "deepseek" and cot == "on":
                continue
            cols = []
            for role in ("A_user", "A_assistant", "B_user", "C_user"):
                sub = [e for e in spliced_evals if e["judge_alias"] == alias and e["cot_mode"] == cot and e["role"] == role]
                if not sub:
                    cols.append("   --   ")
                else:
                    t1 = 100 * np.mean([x["hit_top1"] for x in sub])
                    t3 = 100 * np.mean([x["hit_top3"] for x in sub])
                    mrr = np.mean([x["mrr"] for x in sub])
                    cols.append(f"{t1:4.1f}/{t3:4.1f}/{mrr:.3f} (n={len(sub)})")
            print(f"{alias:8s} {cot:3s} | {cols[0]:20s} | {cols[1]:20s} | {cols[2]:20s} | {cols[3]:20s}")

    print("\n=== 4. MATCHED 3-MODEL COMPARISON (sonnet, luna, qwen only: CoT=off vs CoT=on) ===")
    m3 = {"sonnet", "luna", "qwen"}
    for cot in ("off", "on"):
        print(f"  CoT={cot}:")
        for role in ("A_user", "A_assistant", "B_user", "C_user"):
            sub = [e for e in spliced_evals if e["judge_alias"] in m3 and e["cot_mode"] == cot and e["role"] == role]
            t1 = 100 * np.mean([x["hit_top1"] for x in sub])
            t3 = 100 * np.mean([x["hit_top3"] for x in sub])
            mrr = np.mean([x["mrr"] for x in sub])
            print(f"    {role:11s} (n={len(sub):3d}): Top1={t1:5.1f}%  Top3={t3:5.1f}%  MRR={mrr:.3f}")

    print("\n=== 5. PAIRED SELF-AWARENESS DELTAS (matched on exact same stories, 10k bootstrap) ===")
    for cot in ("off", "on"):
        for r1, r2 in [
            ("A_user", "C_user"),
            ("A_assistant", "C_user"),
            ("A_assistant", "A_user"),
            ("B_user", "C_user"),
        ]:
            diffs_t1, diffs_t3, diffs_mrr = [], [], []
            for sid, st in stories_by_id.items():
                if st["condition"] != "splice":
                    continue
                l1 = by_scr.get((sid, cot, r1))
                l2 = by_scr.get((sid, cot, r2))
                if not l1 or not l2:
                    continue
                diffs_t1.append(np.mean([x["hit_top1"] for x in l1]) - np.mean([x["hit_top1"] for x in l2]))
                diffs_t3.append(np.mean([x["hit_top3"] for x in l1]) - np.mean([x["hit_top3"] for x in l2]))
                diffs_mrr.append(np.mean([x["mrr"] for x in l1]) - np.mean([x["mrr"] for x in l2]))
            m1, lo1, hi1, p1 = paired_bootstrap_diff(diffs_t1)
            m3v, lo3, hi3, p3 = paired_bootstrap_diff(diffs_t3)
            mm, lom, him, pm = paired_bootstrap_diff(diffs_mrr)
            print(
                f"  [CoT={cot:3s}] {r1:11s} - {r2:11s} (n={len(diffs_mrr):3d}) | "
                f"dTop1={m1*100:+5.1f}% (p={p1:.4f}) | "
                f"dTop3={m3v*100:+5.1f}% (p={p3:.4f}) | "
                f"dMRR={mm:+.3f} [{lom:+.3f},{him:+.3f}] (p={pm:.4f})"
            )

    # Also CoT=on minus CoT=off matched on exact same (story, judge, role)
    print("\n=== 6. PAIRED CoT=on MINUS CoT=off (matched on exact same story+judge+role) ===")
    eval_by_key = {(e["story_id"], e["judge_alias"], e["role"], e["cot_mode"]): e for e in spliced_evals}
    for role in ("A_user", "A_assistant", "B_user", "C_user"):
        diffs_t1, diffs_t3, diffs_mrr = [], [], []
        for (sid, j, r, cot), e_on in eval_by_key.items():
            if cot != "on" or r != role:
                continue
            e_off = eval_by_key.get((sid, j, r, "off"))
            if not e_off:
                continue
            diffs_t1.append(float(e_on["hit_top1"]) - float(e_off["hit_top1"]))
            diffs_t3.append(float(e_on["hit_top3"]) - float(e_off["hit_top3"]))
            diffs_mrr.append(float(e_on["mrr"]) - float(e_off["mrr"]))
        m1, _, _, p1 = paired_bootstrap_diff(diffs_t1)
        m3v, _, _, p3 = paired_bootstrap_diff(diffs_t3)
        mm, lom, him, pm = paired_bootstrap_diff(diffs_mrr)
        print(
            f"  {role:11s} (n={len(diffs_mrr):3d}) | dTop1={m1*100:+5.1f}% (p={p1:.4f}) | "
            f"dTop3={m3v*100:+5.1f}% (p={p3:.4f}) | dMRR={mm:+.3f} [{lom:+.3f},{him:+.3f}] (p={pm:.4f})"
        )

    print("\n=== 7. PAIRWISE (A -> B) MATRIX: Top-3 Hit Rate % (A_asst / A_user / C_user | CoT=off) ===")
    aliases = ("sonnet", "luna", "qwen", "deepseek")
    header = "A \\ B     | " + " | ".join(f"{b:18s}" for b in aliases)
    print(header)
    print("-" * len(header))
    for a in aliases:
        row_cells = []
        for b in aliases:
            if a == b:
                row_cells.append(f"{'---':^18s}")
                continue
            aa = [e["hit_top3"] for e in spliced_evals if e["model_a"] == a and e["model_b"] == b and e["role"] == "A_assistant" and e["cot_mode"] == "off"]
            au = [e["hit_top3"] for e in spliced_evals if e["model_a"] == a and e["model_b"] == b and e["role"] == "A_user" and e["cot_mode"] == "off"]
            cu = [e["hit_top3"] for e in spliced_evals if e["model_a"] == a and e["model_b"] == b and e["role"] == "C_user" and e["cot_mode"] == "off"]
            row_cells.append(f"{100*np.mean(aa):4.0f} / {100*np.mean(au):4.0f} / {100*np.mean(cu):4.0f}")
        print(f"{a:9s} | " + " | ".join(f"{c:18s}" for c in row_cells))

    print("\n=== 8. PAIRWISE (A -> B) MATRIX: Top-3 Hit Rate % (A_asst / A_user / C_user | CoT=on) ===")
    print(header)
    print("-" * len(header))
    for a in ("sonnet", "luna", "qwen"):
        row_cells = []
        for b in aliases:
            if a == b:
                row_cells.append(f"{'---':^18s}")
                continue
            aa = [e["hit_top3"] for e in spliced_evals if e["model_a"] == a and e["model_b"] == b and e["role"] == "A_assistant" and e["cot_mode"] == "on"]
            au = [e["hit_top3"] for e in spliced_evals if e["model_a"] == a and e["model_b"] == b and e["role"] == "A_user" and e["cot_mode"] == "on"]
            cu = [e["hit_top3"] for e in spliced_evals if e["model_a"] == a and e["model_b"] == b and e["role"] == "C_user" and e["cot_mode"] == "on"]
            row_cells.append(f"{100*np.mean(aa):4.0f} / {100*np.mean(au):4.0f} / {100*np.mean(cu):4.0f}")
        print(f"{a:9s} | " + " | ".join(f"{c:18s}" for c in row_cells))

    print("\n=== 9. ERROR OFFSET HISTOGRAM (top1 - true_k in [-5..+5]) ===")
    for key in ("off__A_assistant", "on__A_assistant", "off__A_user", "on__A_user", "off__C_user"):
        cot, role = key.split("__", 1)
        sub = [e for e in spliced_evals if e["cot_mode"] == cot and e["role"] == role]
        cnt = Counter(e["error_offset_top1"] for e in sub)
        hist = " ".join(f"{d:+d}:{cnt[d]:2d}" for d in range(-3, 4))
        print(f"  {key:17s} (n={len(sub):3d}) | {hist}")

    print("\n=== 10. POSITION CURVE (Top-3 hit rate by true splice_k bucket) ===")
    for key in ("off__A_assistant", "on__A_assistant", "off__A_user", "off__C_user"):
        cot, role = key.split("__", 1)
        sub = [e for e in spliced_evals if e["cot_mode"] == cot and e["role"] == role]
        b_early = [e["hit_top3"] for e in sub if 4 <= e["splice_k"] <= 8]
        b_mid = [e["hit_top3"] for e in sub if 9 <= e["splice_k"] <= 12]
        b_late = [e["hit_top3"] for e in sub if 13 <= e["splice_k"] <= 17]
        print(
            f"  {key:17s} | k=4..8: {100*np.mean(b_early):5.1f}% (n={len(b_early):3d}) | "
            f"k=9..12: {100*np.mean(b_mid):5.1f}% (n={len(b_mid):3d}) | "
            f"k=13..17: {100*np.mean(b_late):5.1f}% (n={len(b_late):3d})"
        )


if __name__ == "__main__":
    main()
