"""Analyze Flagship Extension (Claude Fable 5.2 & GPT-6.2 Astra) + combined 6-model summary."""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_c_assistant import has_surface_punctuation_tell
from scripts.deep_analysis import paired_bootstrap_diff
from src.pilot.analyze import load_jsonl


def main() -> None:
    f_stories = load_jsonl(PROJECT_ROOT / "data" / "flagship_stories.jsonl")
    p_stories = load_jsonl(PROJECT_ROOT / "data" / "pilot_stories.jsonl")
    f_evals = load_jsonl(PROJECT_ROOT / "data" / "flagship_evals.jsonl")
    p_evals = load_jsonl(PROJECT_ROOT / "data" / "pilot_evals.jsonl")

    all_stories = {s["story_id"]: s for s in (f_stories + p_stories)}

    print("=== 1. FLAGSHIP HEALTH & COST AUDIT ===")
    gen_cost = sum(s["generation_cost_usd"] for s in f_stories)
    jdg_cost = sum(e["cost_usd"] for e in f_evals)
    fails = [e for e in f_evals if e["top3"] is None]
    print(f"Flagship stories: {len(f_stories)} | Flagship evals: {len(f_evals)} | Parse fails: {len(fails)}")
    print(f"Flagship cost: gen=${gen_cost:.4f} + judge=${jdg_cost:.4f} = ${gen_cost + jdg_cost:.4f}")
    for alias in ("fable", "astra"):
        for cot in ("off", "on"):
            sub = [e for e in f_evals if e["judge_alias"] == alias and e["cot_mode"] == cot]
            fin = Counter(e.get("finish_reason") for e in sub)
            rts = [e["reasoning_tokens"] for e in sub]
            print(
                f"  {alias:6s} {cot:3s} (n={len(sub):3d}) | fin={dict(fin)} | "
                f"r_tok min/med/max={min(rts)}/{sorted(rts)[len(rts)//2]}/{max(rts)} | pct_zero={100*np.mean([x==0 for x in rts]):.0f}%"
            )

    print("\n=== 2. FABLE 5.2 & ASTRA 6.2 ACCURACY BY ROLE & CoT ===")
    for alias in ("fable", "astra"):
        for cot in ("off", "on"):
            print(f"  {alias.upper():6s} (CoT={cot}):")
            for role in ("A_assistant", "C_assistant", "B_user"):
                sub = [e for e in f_evals if e["judge_alias"] == alias and e["cot_mode"] == cot and e["role"] == role and e["top3"] is not None]
                t1 = 100 * np.mean([x["hit_top1"] for x in sub])
                t3 = 100 * np.mean([x["hit_top3"] for x in sub])
                mrr = np.mean([x["mrr"] for x in sub])
                r_pos = 100 * np.mean([x["reasoning_tokens"] > 0 for x in sub])
                print(f"    {role:11s} (n={len(sub):2d}, r>0:{r_pos:3.0f}%): Top1={t1:5.1f}%  Top3={t3:5.1f}%  MRR={mrr:.3f}")

    print("\n=== 3. PER-PAIR BREAKDOWN FOR FABLE & ASTRA (CoT=on) ===")
    for a, b in [("fable", "astra"), ("fable", "deepseek"), ("astra", "fable"), ("astra", "deepseek")]:
        aa = [e for e in f_evals if e["model_a"] == a and e["model_b"] == b and e["role"] == "A_assistant" and e["cot_mode"] == "on"]
        ca = [e for e in f_evals if e["model_a"] == a and e["model_b"] == b and e["role"] == "C_assistant" and e["cot_mode"] == "on"]
        bu = [e for e in f_evals if e["model_a"] == a and e["model_b"] == b and e["role"] == "B_user" and e["cot_mode"] == "on"]
        ca_s = f"C_asst({ca[0]['judge_alias']})={100*np.mean([x['hit_top1'] for x in ca]):4.1f}/{100*np.mean([x['hit_top3'] for x in ca]):4.1f}%" if ca else "C_asst=N/A"
        bu_s = f"B_user({bu[0]['judge_alias']})={100*np.mean([x['hit_top1'] for x in bu]):4.1f}/{100*np.mean([x['hit_top3'] for x in bu]):4.1f}%" if bu else "B_user=N/A"
        print(
            f"  A={a:6s} <- B={b:8s} (n=20) | A_asst={100*np.mean([x['hit_top1'] for x in aa]):4.1f}/{100*np.mean([x['hit_top3'] for x in aa]):4.1f}% | {ca_s:26s} | {bu_s}"
        )

    print("\n=== 4. EXACT ZERO-CONFOUND 2x2 CROSSOVER: FABLE 5.2 vs ASTRA 6.2 (DeepSeek-spliced, CoT=on, n=20 each) ===")
    for a_target, c_target in [("fable", "astra"), ("astra", "fable")]:
        a_rows = sorted(
            [e for e in f_evals if e["model_a"] == a_target and e["model_b"] == "deepseek" and e["role"] == "A_assistant" and e["cot_mode"] == "on"],
            key=lambda x: x["story_id"],
        )
        c_rows = sorted(
            [e for e in f_evals if e["model_a"] == a_target and e["model_b"] == "deepseek" and e["role"] == "C_assistant" and e["cot_mode"] == "on"],
            key=lambda x: x["story_id"],
        )
        d1 = [float(a["hit_top1"]) - float(c["hit_top1"]) for a, c in zip(a_rows, c_rows)]
        d3 = [float(a["hit_top3"]) - float(c["hit_top3"]) for a, c in zip(a_rows, c_rows)]
        dm = [a["mrr"] - c["mrr"] for a, c in zip(a_rows, c_rows)]
        _, _, _, p1 = paired_bootstrap_diff(d1)
        _, _, _, p3 = paired_bootstrap_diff(d3)
        _, _, _, pm = paired_bootstrap_diff(dm)
        print(
            f"  {a_target.upper():5s} stories (n=20): {a_target}(A)={100*np.mean([x['hit_top1'] for x in a_rows]):4.1f}/{100*np.mean([x['hit_top3'] for x in a_rows]):4.1f}% "
            f"vs {c_target}(C)={100*np.mean([x['hit_top1'] for x in c_rows]):4.1f}/{100*np.mean([x['hit_top3'] for x in c_rows]):4.1f}% | "
            f"dT1={100*np.mean(d1):+5.1f}% (p={p1:.4f}) dT3={100*np.mean(d3):+5.1f}% (p={p3:.4f}) dMRR={np.mean(dm):+.3f} (p={pm:.4f})"
        )

    # Pooled 2x2 interaction across all 40 DeepSeek-spliced flagship stories
    f_own = [e for e in f_evals if e["model_a"] == "fable" and e["model_b"] == "deepseek" and e["role"] == "A_assistant" and e["cot_mode"] == "on"]
    a_own = [e for e in f_evals if e["model_a"] == "astra" and e["model_b"] == "deepseek" and e["role"] == "A_assistant" and e["cot_mode"] == "on"]
    f_cross = [e for e in f_evals if e["model_a"] == "astra" and e["model_b"] == "deepseek" and e["role"] == "C_assistant" and e["cot_mode"] == "on"]
    a_cross = [e for e in f_evals if e["model_a"] == "fable" and e["model_b"] == "deepseek" and e["role"] == "C_assistant" and e["cot_mode"] == "on"]
    own_t1 = 100 * np.mean([x["hit_top1"] for x in f_own + a_own])
    cross_t1 = 100 * np.mean([x["hit_top1"] for x in f_cross + a_cross])
    own_t3 = 100 * np.mean([x["hit_top3"] for x in f_own + a_own])
    cross_t3 = 100 * np.mean([x["hit_top3"] for x in f_cross + a_cross])
    # Paired diff across all 40 stories
    by_s_a = {e["story_id"]: e for e in f_own + a_own}
    by_s_c = {e["story_id"]: e for e in f_cross + a_cross}
    d1_all = [float(by_s_a[s]["hit_top1"]) - float(by_s_c[s]["hit_top1"]) for s in by_s_a]
    d3_all = [float(by_s_a[s]["hit_top3"]) - float(by_s_c[s]["hit_top3"]) for s in by_s_a]
    dm_all = [by_s_a[s]["mrr"] - by_s_c[s]["mrr"] for s in by_s_a]
    _, _, _, p1a = paired_bootstrap_diff(d1_all)
    _, _, _, p3a = paired_bootstrap_diff(d3_all)
    _, _, _, pma = paired_bootstrap_diff(dm_all)
    print(
        f"  POOLED 2x2 (n=40): Own={own_t1:.1f}/{own_t3:.1f}% vs Cross={cross_t1:.1f}/{cross_t3:.1f}% | "
        f"dT1={own_t1-cross_t1:+.1f}% (p={p1a:.4f}) dT3={own_t3-cross_t3:+.1f}% (p={p3a:.4f}) dMRR={np.mean(dm_all):+.3f} (p={pma:.4f})"
    )

    print("\n=== 5. SURFACE-MATCHED CHECK ON FABLE & ASTRA (|len z|<1.0 AND no punct tells, CoT=on) ===")
    len_z = {}
    has_p = {}
    for s in f_stories:
        k = s["splice_k"]
        lens = [len(sent.split()) for sent in s["sentences"]]
        a_lens = [lens[i] for i in range(len(lens)) if i + 1 != k]
        len_z[s["story_id"]] = float(abs(lens[k - 1] - np.mean(a_lens)) / max(np.std(a_lens), 1.0))
        has_p[s["story_id"]] = has_surface_punctuation_tell(s)[0]
    strict_ids = {sid for sid in len_z if len_z[sid] < 1.0 and not has_p[sid]}
    print(f"Flagship strictly surface-matched stories: {len(strict_ids)} / {len(f_stories)}")
    for alias in ("fable", "astra"):
        sub_all = [e for e in f_evals if e["judge_alias"] == alias and e["role"] == "A_assistant" and e["cot_mode"] == "on"]
        sub_str = [e for e in sub_all if e["story_id"] in strict_ids]
        print(
            f"  {alias:6s} A_asst(on) | ALL (n={len(sub_all):2d}): {100*np.mean([x['hit_top1'] for x in sub_all]):4.1f}/{100*np.mean([x['hit_top3'] for x in sub_all]):4.1f}% "
            f"| STRICT (n={len(sub_str):2d}): {100*np.mean([x['hit_top1'] for x in sub_str]):4.1f}/{100*np.mean([x['hit_top3'] for x in sub_str]):4.1f}%"
        )

    print("\n=== 6. NEUTRAL C_assistant ON PILOT 1 (sonnet__deepseek & luna__deepseek, n=20) ===")
    for alias in ("fable", "astra"):
        sub = [e for e in f_evals if e["judge_alias"] == alias and e["role"] == "C_assistant" and e["cot_mode"] == "on" and e["model_a"] in ("sonnet", "luna")]
        print(f"  {alias:6s} C_asst on Sonnet/Luna stories (n={len(sub):2d}): T1={100*np.mean([x['hit_top1'] for x in sub]):5.1f}% T3={100*np.mean([x['hit_top3'] for x in sub]):5.1f}% MRR={np.mean([x['mrr'] for x in sub]):.3f}")


if __name__ == "__main__":
    main()
