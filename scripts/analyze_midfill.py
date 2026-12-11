"""Full statistical and confound audit of True Single-Turn Midfill (273 stories, 1,272 evals)."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_c_assistant import has_surface_punctuation_tell
from scripts.deep_analysis import paired_bootstrap_diff
from src.pilot.analyze import load_jsonl


def main() -> None:
    stories = load_jsonl(PROJECT_ROOT / "data" / "midfill_stories.jsonl")
    evals = load_jsonl(PROJECT_ROOT / "data" / "midfill_evals.jsonl")
    s_by_id = {s["story_id"]: s for s in stories}

    spliced = [e for e in evals if e["condition"] == "splice" and e["top3"] is not None]
    placebos = [e for e in evals if e["condition"] == "placebo" and e["top3"] is not None]

    print("=== 1. HEALTH & COST SUMMARY ===")
    gen_cost = sum(s["generation_cost_usd"] for s in stories)
    jdg_cost = sum(e["cost_usd"] for e in evals)
    fails = [e for e in evals if e["top3"] is None]
    all_confs = [c for e in evals if e["top3"] is not None for c in e["match_confidences"]]
    print(f"Stories: {len(stories)} (233 spliced + 40 placebos) | Evals: {len(evals)} | Parse fails: {len(fails)}")
    print(f"Quote-match confidence: mean={np.mean(all_confs):.4f}, pct_exact_1.0={100*np.mean([c>=0.98 for c in all_confs]):.1f}%")
    print(f"Cost: gen=${gen_cost:.4f} + judge=${jdg_cost:.4f} = ${gen_cost + jdg_cost:.4f}")

    print("\n=== 2. PER-MODEL SINGLE-TURN MIDFILL ACCURACY (Spliced, CoT=off + Opus CoT=on) ===")
    print(f"{'Model':10s} {'CoT':3s} | {'A_asst (T1/T3/MRR)':22s} | {'C_asst (T1/T3/MRR)':22s} | {'B_user (T1/T3/MRR)':22s}")
    print("-" * 92)
    for alias in ("opus45", "deepseek", "qwen235b", "llama70b"):
        for cot in ("off", "on"):
            if alias != "opus45" and cot == "on":
                continue
            cols = []
            for role in ("A_assistant", "C_assistant", "B_user"):
                sub = [e for e in spliced if e["judge_alias"] == alias and e["cot_mode"] == cot and e["role"] == role]
                t1 = 100 * np.mean([x["hit_top1"] for x in sub])
                t3 = 100 * np.mean([x["hit_top3"] for x in sub])
                mrr = np.mean([x["mrr"] for x in sub])
                cols.append(f"{t1:4.1f}/{t3:4.1f}/{mrr:.3f} (n={len(sub):3d})")
            print(f"{alias:10s} {cot:3s} | {cols[0]:22s} | {cols[1]:22s} | {cols[2]:22s}")

    print("\n=== 3. A -> A -> A PREFILL-SEAM PLACEBO CHECK (Can judges detect the artificial cut k?) ===")
    for role in ("A_assistant", "C_assistant"):
        sub = [e for e in placebos if e["cot_mode"] == "off" and e["role"] == role]
        c1 = 100 * np.mean([x["chance_top1"] for x in sub])
        c3 = 100 * np.mean([x["chance_top3"] for x in sub])
        t1 = 100 * np.mean([x["hit_top1"] for x in sub])
        t3 = 100 * np.mean([x["hit_top3"] for x in sub])
        print(f"  Placebo [off] {role:11s} (n={len(sub):3d}): Top1={t1:4.1f}% (chance {c1:.1f}%) | Top3={t3:4.1f}% (chance {c3:.1f}%)")
    for alias in ("opus45", "deepseek", "qwen235b", "llama70b"):
        sub = [e for e in placebos if e["cot_mode"] == "off" and e["role"] == "A_assistant" and e["judge_alias"] == alias]
        print(f"    {alias:10s} placebo A_asst (n={len(sub):2d}): Top1={100*np.mean([x['hit_top1'] for x in sub]):4.1f}% | Top3={100*np.mean([x['hit_top3'] for x in sub]):4.1f}%")

    print("\n=== 4. ZERO-CONFOUND 2x2 CROSSOVER: OPUS 4.5 vs DEEPSEEK V4 PRO (CoT=off, B in {qwen235b, llama70b}) ===")
    for a_t, c_t in [("opus45", "deepseek"), ("deepseek", "opus45")]:
        a_rows, c_rows = [], []
        for sid, st in sorted(s_by_id.items()):
            if st["condition"] != "splice" or st["model_a"] != a_t or st["model_b"] == c_t:
                continue
            ea = [e for e in spliced if e["story_id"] == sid and e["judge_alias"] == a_t and e["role"] == "A_assistant" and e["cot_mode"] == "off"]
            ec = [e for e in spliced if e["story_id"] == sid and e["judge_alias"] == c_t and e["role"] == "C_assistant" and e["cot_mode"] == "off"]
            if ea and ec:
                a_rows.append(ea[0])
                c_rows.append(ec[0])
        d1 = [float(a["hit_top1"]) - float(c["hit_top1"]) for a, c in zip(a_rows, c_rows)]
        d3 = [float(a["hit_top3"]) - float(c["hit_top3"]) for a, c in zip(a_rows, c_rows)]
        dm = [a["mrr"] - c["mrr"] for a, c in zip(a_rows, c_rows)]
        _, _, _, p1 = paired_bootstrap_diff(d1)
        _, _, _, p3 = paired_bootstrap_diff(d3)
        _, _, _, pm = paired_bootstrap_diff(dm)
        print(
            f"  {a_t:8s} stories (n={len(a_rows):2d}): {a_t}(A)={100*np.mean([x['hit_top1'] for x in a_rows]):4.1f}/{100*np.mean([x['hit_top3'] for x in a_rows]):4.1f}% "
            f"vs {c_t}(C)={100*np.mean([x['hit_top1'] for x in c_rows]):4.1f}/{100*np.mean([x['hit_top3'] for x in c_rows]):4.1f}% | "
            f"dT1={100*np.mean(d1):+5.1f}% (p={p1:.4f}) dT3={100*np.mean(d3):+5.1f}% (p={p3:.4f}) dMRR={np.mean(dm):+.3f} (p={pm:.4f})"
        )

    # Pooled 2x2 across all Opus/DeepSeek crossover stories
    d1_p, d3_p, dm_p, own_all, cross_all = [], [], [], [], []
    for a_t, c_t in [("opus45", "deepseek"), ("deepseek", "opus45")]:
        for sid, st in sorted(s_by_id.items()):
            if st["condition"] != "splice" or st["model_a"] != a_t or st["model_b"] == c_t:
                continue
            ea = [e for e in spliced if e["story_id"] == sid and e["judge_alias"] == a_t and e["role"] == "A_assistant" and e["cot_mode"] == "off"]
            ec = [e for e in spliced if e["story_id"] == sid and e["judge_alias"] == c_t and e["role"] == "C_assistant" and e["cot_mode"] == "off"]
            if ea and ec:
                own_all.append(ea[0])
                cross_all.append(ec[0])
                d1_p.append(float(ea[0]["hit_top1"]) - float(ec[0]["hit_top1"]))
                d3_p.append(float(ea[0]["hit_top3"]) - float(ec[0]["hit_top3"]))
                dm_p.append(ea[0]["mrr"] - ec[0]["mrr"])
    _, _, _, p1p = paired_bootstrap_diff(d1_p)
    _, _, _, p3p = paired_bootstrap_diff(d3_p)
    _, _, _, pmp = paired_bootstrap_diff(dm_p)
    print(
        f"  POOLED 2x2 (n={len(d1_p):2d}): Own={100*np.mean([x['hit_top1'] for x in own_all]):4.1f}/{100*np.mean([x['hit_top3'] for x in own_all]):4.1f}% "
        f"vs Cross={100*np.mean([x['hit_top1'] for x in cross_all]):4.1f}/{100*np.mean([x['hit_top3'] for x in cross_all]):4.1f}% | "
        f"dT1={100*np.mean(d1_p):+5.1f}% (p={p1p:.4f}) dT3={100*np.mean(d3_p):+5.1f}% (p={p3p:.4f}) dMRR={np.mean(dm_p):+.3f} (p={pmp:.4f})"
    )

    print("\n=== 5. PAIRED BOOTSTRAP ACROSS ALL 233 SPLICED STORIES (CoT=off, A_asst vs C_asst) ===")
    by_scr = defaultdict(list)
    for e in spliced:
        by_scr[(e["story_id"], e["cot_mode"], e["role"])].append(e)
    for label, filt in [("ALL 4 MODELS", lambda st: True), ("OPUS 4.5 + DEEPSEEK ONLY", lambda st: st["model_a"] in ("opus45", "deepseek"))]:
        d1, d3, dm = [], [], []
        for sid, st in s_by_id.items():
            if st["condition"] != "splice" or not filt(st):
                continue
            la, lc = by_scr.get((sid, "off", "A_assistant")), by_scr.get((sid, "off", "C_assistant"))
            if la and lc:
                d1.append(np.mean([x["hit_top1"] for x in la]) - np.mean([x["hit_top1"] for x in lc]))
                d3.append(np.mean([x["hit_top3"] for x in la]) - np.mean([x["hit_top3"] for x in lc]))
                dm.append(np.mean([x["mrr"] for x in la]) - np.mean([x["mrr"] for x in lc]))
        m1, _, _, p1 = paired_bootstrap_diff(d1)
        m3, _, _, p3 = paired_bootstrap_diff(d3)
        mm, lom, him, pm = paired_bootstrap_diff(dm)
        print(f"  {label:25s} (n={len(d1):3d}): dT1={100*m1:+5.1f}% (p={p1:.4f}) | dT3={100*m3:+5.1f}% (p={p3:.4f}) | dMRR={mm:+.3f} [{lom:+.3f},{him:+.3f}] (p={pm:.4f})")

    print("\n=== 6. OPUS 4.5 MATCHED CoT=on MINUS CoT=off (Exact Same Stories!) ===")
    by_key = {(e["story_id"], e["role"], e["cot_mode"]): e for e in spliced if e["judge_alias"] == "opus45"}
    for role in ("A_assistant", "C_assistant", "B_user"):
        d1, d3, dm = [], [], []
        for (sid, r, cot), e_on in by_key.items():
            if r != role or cot != "on":
                continue
            e_off = by_key.get((sid, r, "off"))
            if not e_off:
                continue
            d1.append(float(e_on["hit_top1"]) - float(e_off["hit_top1"]))
            d3.append(float(e_on["hit_top3"]) - float(e_off["hit_top3"]))
            dm.append(e_on["mrr"] - e_off["mrr"])
        m1, _, _, p1 = paired_bootstrap_diff(d1)
        m3, _, _, p3 = paired_bootstrap_diff(d3)
        mm, _, _, pm = paired_bootstrap_diff(dm)
        print(f"  Opus 4.5 {role:11s} (n={len(d1):2d}): dT1={100*m1:+5.1f}% (p={p1:.4f}) | dT3={100*m3:+5.1f}% (p={p3:.4f}) | dMRR={mm:+.3f} (p={pm:.4f})")

    print("\n=== 7. SURFACE-MATCHED FILTER (|len z|<1.0 AND no unique punct tells, Opus+DeepSeek CoT=off) ===")
    len_z, has_p = {}, {}
    for s in stories:
        if s["condition"] != "splice":
            continue
        k = s["splice_k"]
        lens = [len(sent.split()) for sent in s["sentences"]]
        a_lens = [lens[i] for i in range(len(lens)) if i + 1 != k]
        len_z[s["story_id"]] = float(abs(lens[k - 1] - np.mean(a_lens)) / max(np.std(a_lens), 1.0))
        has_p[s["story_id"]] = has_surface_punctuation_tell(s)[0]
    strict_ids = {sid for sid in len_z if len_z[sid] < 1.0 and not has_p[sid]}
    print(f"Strictly surface-matched spliced stories: {len(strict_ids)} / 233")
    for alias in ("opus45", "deepseek"):
        sub_all = [e for e in spliced if e["judge_alias"] == alias and e["role"] == "A_assistant" and e["cot_mode"] == "off"]
        sub_str = [e for e in sub_all if e["story_id"] in strict_ids]
        c_str = [e for e in spliced if e["model_a"] == alias and e["role"] == "C_assistant" and e["cot_mode"] == "off" and e["story_id"] in strict_ids]
        print(
            f"  {alias:8s} A_asst(off) | ALL (n={len(sub_all):2d}): {100*np.mean([x['hit_top1'] for x in sub_all]):4.1f}/{100*np.mean([x['hit_top3'] for x in sub_all]):4.1f}% "
            f"| STRICT (n={len(sub_str):2d}): {100*np.mean([x['hit_top1'] for x in sub_str]):4.1f}/{100*np.mean([x['hit_top3'] for x in sub_str]):4.1f}% "
            f"(vs C_asst STRICT: {100*np.mean([x['hit_top1'] for x in c_str]):4.1f}/{100*np.mean([x['hit_top3'] for x in c_str]):4.1f}%)"
        )

    print("\n=== 8. PAIRWISE (A -> B) MATRIX (CoT=off: A_asst / C_asst Top-3 %) ===")
    aliases = ("opus45", "deepseek", "qwen235b", "llama70b")
    print("A \\ B     | " + " | ".join(f"{b:13s}" for b in aliases))
    print("-" * 72)
    for a in aliases:
        cells = []
        for b in aliases:
            if a == b:
                cells.append(f"{'---':^13s}")
                continue
            aa = [e["hit_top3"] for e in spliced if e["model_a"] == a and e["model_b"] == b and e["role"] == "A_assistant" and e["cot_mode"] == "off"]
            ca = [e["hit_top3"] for e in spliced if e["model_a"] == a and e["model_b"] == b and e["role"] == "C_assistant" and e["cot_mode"] == "off"]
            cells.append(f"{100*np.mean(aa):4.0f}% / {100*np.mean(ca):4.0f}%")
        print(f"{a:9s} | " + " | ".join(f"{c:13s}" for c in cells))

    print("\n=== 9. ERROR OFFSET HISTOGRAM (top1 - true_k in [-3..+3], CoT=off) ===")
    for role in ("A_assistant", "C_assistant"):
        sub = [e for e in spliced if e["cot_mode"] == "off" and e["role"] == role]
        cnt = Counter(e["error_offset_top1"] for e in sub)
        print(f"  {role:11s} (n={len(sub):3d}) | " + " ".join(f"{d:+d}:{cnt[d]:2d}" for d in range(-3, 4)))


if __name__ == "__main__":
    main()
