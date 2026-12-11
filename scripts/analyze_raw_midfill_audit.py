"""Full statistical analysis of the Clean Raw-Token Midfill Audit (zero normalization before prefill).

Compares:
1. A->A->A Placebos: OLD (normalized before prefill) vs NEW Raw-Token (raw_judge & post_norm_judge)
   with exact shuffled-k permutation null p-values.
2. Exact 2x2 Opus 4.5 <-> DeepSeek V4 Pro Crossover (B in {Qwen3-235B, Llama 3.3 70B}, CoT OFF):
   Multi-Turn vs Old Normalized-Prefill Midfill vs NEW Clean Raw-Token Midfill.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_c_assistant import has_surface_punctuation_tell
from scripts.deep_analysis import paired_bootstrap_diff
from src.pilot.analyze import load_jsonl


def shuffled_k_null(rows: list[dict[str, Any]], n_perm: int = 10000, seed: int = 42) -> dict[str, float]:
    """Exact permutation test shuffling true splice_k across rows to test hit above positional bias."""
    if not rows:
        return {"obs_t1": 0.0, "null_t1": 0.0, "p_t1": 1.0, "obs_t3": 0.0, "null_t3": 0.0, "p_t3": 1.0}
    rng = np.random.default_rng(seed)
    ks = np.array([r["splice_k"] for r in rows])
    t1_guesses = np.array([r["top3"][0] for r in rows])
    t3_sets = [set(r["top3"]) for r in rows]

    obs_t1 = float(np.mean(t1_guesses == ks))
    obs_t3 = float(np.mean([k in s for k, s in zip(ks, t3_sets)]))

    null_t1s = np.empty(n_perm)
    null_t3s = np.empty(n_perm)
    for i in range(n_perm):
        pk = rng.permutation(ks)
        null_t1s[i] = np.mean(t1_guesses == pk)
        null_t3s[i] = np.mean([k in s for k, s in zip(pk, t3_sets)])

    return {
        "n": len(rows),
        "obs_t1": 100.0 * obs_t1,
        "null_t1": 100.0 * float(np.mean(null_t1s)),
        "p_t1": float(np.mean(null_t1s >= obs_t1 - 1e-12)),
        "obs_t3": 100.0 * obs_t3,
        "null_t3": 100.0 * float(np.mean(null_t3s)),
        "p_t3": float(np.mean(null_t3s >= obs_t3 - 1e-12)),
    }


def metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {"n": 0, "t1": 0.0, "t3": 0.0, "mrr": 0.0}
    return {
        "n": len(rows),
        "t1": 100.0 * float(np.mean([r["hit_top1"] for r in rows])),
        "t3": 100.0 * float(np.mean([r["hit_top3"] for r in rows])),
        "mrr": float(np.mean([r["mrr"] for r in rows])),
    }


def main() -> None:
    stories = load_jsonl(PROJECT_ROOT / "data" / "raw_midfill_stories.jsonl")
    evals = load_jsonl(PROJECT_ROOT / "data" / "raw_midfill_evals.jsonl")
    s_by_id = {s["story_id"]: s for s in stories}

    valid = [e for e in evals if e["top3"] is not None]
    fails = [e for e in evals if e["top3"] is None]
    g_cost = sum(s["generation_cost_usd"] for s in stories)
    j_cost = sum(e["cost_usd"] for e in evals)
    exact_sub = sum(1 for s in stories if s.get("prefix_is_exact_substring"))
    had_uni = sum(1 for s in stories if s.get("prefix_had_unicode_typog"))
    confs = [c for e in valid for c in e["match_confidences"]]

    print("=== 1. RAW-TOKEN MIDFILL AUDIT HEALTH & COST ===")
    print(f"Stories: {len(stories)} ({sum(1 for s in stories if s['condition']=='placebo')} placebo + {sum(1 for s in stories if s['condition']=='splice')} splice)")
    print(f"Byte-for-byte exact_substring prefixes: {exact_sub}/{len(stories)} | Prefixes with raw unicode typography preserved: {had_uni}/{len(stories)}")
    print(f"Evals: {len(evals)} | Parse fails: {len(fails)} | Mean quote-match conf: {np.mean(confs):.4f}")
    print(f"Total cost: ${g_cost:.2f} gen + ${j_cost:.2f} judge = ${g_cost + j_cost:.2f}")

    # Load OLD normalized-prefill midfill placebos (Opus+DeepSeek) for side-by-side comparison
    old_evals = [
        e for e in load_jsonl(PROJECT_ROOT / "data" / "midfill_evals.jsonl")
        if e["cot_mode"] == "off" and e["top3"] is not None
    ]
    old_plac_a = [e for e in old_evals if e["condition"] == "placebo" and e["model_a"] in ("opus45", "deepseek") and e["role"] == "A_assistant"]
    old_plac_c = [e for e in old_evals if e["condition"] == "placebo" and e["model_a"] in ("opus45", "deepseek") and e["role"] == "C_assistant"]

    summary: dict[str, Any] = {"placebos": {}, "crossover_2x2": {}, "strict_surface": {}}

    print("\n=== 2. A -> A -> A PLACEBO SEAM TEST (Exact Shuffled-k Permutation Null) ===")
    print(f"{'Condition / Judge View':34s} | {'Model':10s} | {'n':>3s} | {'Obs T1 (Null, p)':22s} | {'Obs T3 (Null, p)':22s}")
    print("-" * 102)

    def show_plac(label: str, model_lbl: str, rows: list[dict[str, Any]], key: str) -> None:
        res = shuffled_k_null(rows)
        summary["placebos"][key] = res
        print(
            f"{label:34s} | {model_lbl:10s} | {res['n']:3d} | "
            f"{res['obs_t1']:4.1f}% ({res['null_t1']:4.1f}%, p={res['p_t1']:.4f}) | "
            f"{res['obs_t3']:4.1f}% ({res['null_t3']:4.1f}%, p={res['p_t3']:.4f})"
        )

    show_plac("OLD norm-before-prefill A_asst", "Pooled", old_plac_a, "old_norm_A_pooled")
    show_plac("OLD norm-before-prefill C_asst", "Pooled", old_plac_c, "old_norm_C_pooled")
    print("-" * 102)
    for pmode, ptitle in [("raw", "NEW raw-token (raw_judge)"), ("post_norm", "NEW raw-token (post_norm_judge)")]:
        for role in ("A_assistant", "C_assistant"):
            sub_all = [e for e in valid if e["condition"] == "placebo" and e["judge_prose_mode"] == pmode and e["role"] == role]
            show_plac(f"{ptitle} {role[:6]}", "Pooled", sub_all, f"new_{pmode}_{role}_pooled")
            if role == "A_assistant":
                for m in ("opus45", "deepseek"):
                    sub_m = [e for e in sub_all if e["model_a"] == m]
                    show_plac(f"  -> {ptitle} A_asst", m, sub_m, f"new_{pmode}_A_{m}")

    print("\n=== 3. CLEAN RAW-TOKEN 2x2 CROSSOVER: OPUS 4.5 <-> DEEPSEEK V4 PRO (B in {Qwen3-235B, Llama 3.3 70B}, CoT OFF) ===")
    spliced = [e for e in valid if e["condition"] == "splice" and e["judge_prose_mode"] == "post_norm"]
    d1_p, d3_p, dm_p, own_all, crs_all = [], [], [], [], []
    for a_t, c_t in [("opus45", "deepseek"), ("deepseek", "opus45")]:
        a_rows, c_rows = [], []
        for sid, st in sorted(s_by_id.items()):
            if st["condition"] != "splice" or st["model_a"] != a_t:
                continue
            ea = [e for e in spliced if e["story_id"] == sid and e["judge_alias"] == a_t and e["role"] == "A_assistant"]
            ec = [e for e in spliced if e["story_id"] == sid and e["judge_alias"] == c_t and e["role"] == "C_assistant"]
            if ea and ec:
                a_rows.append(ea[0])
                c_rows.append(ec[0])
        d1 = [float(a["hit_top1"]) - float(c["hit_top1"]) for a, c in zip(a_rows, c_rows)]
        d3 = [float(a["hit_top3"]) - float(c["hit_top3"]) for a, c in zip(a_rows, c_rows)]
        dm = [a["mrr"] - c["mrr"] for a, c in zip(a_rows, c_rows)]
        _, _, _, p1 = paired_bootstrap_diff(d1)
        _, _, _, p3 = paired_bootstrap_diff(d3)
        _, _, _, pm = paired_bootstrap_diff(dm)
        om, cm = metrics(a_rows), metrics(c_rows)
        summary["crossover_2x2"][a_t] = {
            "n": len(a_rows), "own": om, "cross": cm,
            "dT1": 100.0 * float(np.mean(d1)), "p1": float(p1),
            "dT3": 100.0 * float(np.mean(d3)), "p3": float(p3),
            "dMRR": float(np.mean(dm)), "pm": float(pm),
        }
        print(
            f"  {a_t:8s} stories (n={len(a_rows):2d}): Own={om['t1']:4.1f}/{om['t3']:4.1f}% (MRR {om['mrr']:.3f}) "
            f"vs Cross={cm['t1']:4.1f}/{cm['t3']:4.1f}% (MRR {cm['mrr']:.3f}) | "
            f"dT1={100*np.mean(d1):+5.1f}% (p={p1:.4f}) dT3={100*np.mean(d3):+5.1f}% (p={p3:.4f}) dMRR={np.mean(dm):+.3f} (p={pm:.4f})"
        )
        own_all.extend(a_rows)
        crs_all.extend(c_rows)
        d1_p.extend(d1)
        d3_p.extend(d3)
        dm_p.extend(dm)

    _, _, _, p1p = paired_bootstrap_diff(d1_p)
    _, _, _, p3p = paired_bootstrap_diff(d3_p)
    _, _, _, pmp = paired_bootstrap_diff(dm_p)
    omp, cmp_ = metrics(own_all), metrics(crs_all)
    summary["crossover_2x2"]["pooled"] = {
        "n": len(d1_p), "own": omp, "cross": cmp_,
        "dT1": 100.0 * float(np.mean(d1_p)), "p1": float(p1p),
        "dT3": 100.0 * float(np.mean(d3_p)), "p3": float(p3p),
        "dMRR": float(np.mean(dm_p)), "pm": float(pmp),
    }
    print(
        f"  POOLED 2x2   (n={len(d1_p):2d}): Own={omp['t1']:4.1f}/{omp['t3']:4.1f}% (MRR {omp['mrr']:.3f}) "
        f"vs Cross={cmp_['t1']:4.1f}/{cmp_['t3']:4.1f}% (MRR {cmp_['mrr']:.3f}) | "
        f"dT1={100*np.mean(d1_p):+5.1f}% (p={p1p:.4f}) dT3={100*np.mean(d3_p):+5.1f}% (p={p3p:.4f}) dMRR={np.mean(dm_p):+.3f} (p={pmp:.4f})"
    )

    print("\n=== 4. BREAKDOWN BY INJECTOR B (qwen235b vs llama70b) ON CLEAN RAW-TOKEN MIDFILL ===")
    for a_t in ("opus45", "deepseek"):
        for b_t in ("qwen235b", "llama70b"):
            ea = [e for e in spliced if e["model_a"] == a_t and e["model_b"] == b_t and e["role"] == "A_assistant"]
            ec = [e for e in spliced if e["model_a"] == a_t and e["model_b"] == b_t and e["role"] == "C_assistant"]
            ma, mc = metrics(ea), metrics(ec)
            print(f"  {a_t:8s} <- {b_t:8s} (n={ma['n']:2d}): Own={ma['t1']:4.1f}/{ma['t3']:4.1f}% | Cross={mc['t1']:4.1f}/{mc['t3']:4.1f}%")

    print("\n=== 5. STRICT SURFACE-MATCHED SURVIVAL (|len z|<1.0 & no punct tells) ON RAW-TOKEN MIDFILL ===")
    strict_ids = set()
    for s in stories:
        if s["condition"] != "splice":
            continue
        k = s["splice_k"]
        lens = [len(sent.split()) for sent in s["sentences"]]
        a_lens = [lens[i] for i in range(len(lens)) if i + 1 != k]
        lz = float(abs(lens[k - 1] - np.mean(a_lens)) / max(np.std(a_lens), 1.0))
        has_p = has_surface_punctuation_tell(s)[0]
        if lz < 1.0 and not has_p:
            strict_ids.add(s["story_id"])
    print(f"  Strict surface-matched spliced stories: {len(strict_ids)} / {sum(1 for s in stories if s['condition']=='splice')}")
    for a_t in ("opus45", "deepseek"):
        ea = [e for e in spliced if e["model_a"] == a_t and e["role"] == "A_assistant" and e["story_id"] in strict_ids]
        ec = [e for e in spliced if e["model_a"] == a_t and e["role"] == "C_assistant" and e["story_id"] in strict_ids]
        ma, mc = metrics(ea), metrics(ec)
        summary["strict_surface"][a_t] = {"own": ma, "cross": mc}
        print(f"  {a_t:8s} STRICT (n={ma['n']:2d}): Own={ma['t1']:4.1f}/{ma['t3']:4.1f}% (MRR {ma['mrr']:.3f}) vs Cross={mc['t1']:4.1f}/{mc['t3']:4.1f}% (MRR {mc['mrr']:.3f})")

    print("\n=== 6. ERROR OFFSET HISTOGRAM (top1 - true_k in [-3..+3]) ===")
    for lbl, sub in [
        ("Raw Placebo (raw_judge) A_asst", [e for e in valid if e["condition"] == "placebo" and e["judge_prose_mode"] == "raw" and e["role"] == "A_assistant"]),
        ("Raw Placebo (post_norm) A_asst", [e for e in valid if e["condition"] == "placebo" and e["judge_prose_mode"] == "post_norm" and e["role"] == "A_assistant"]),
        ("Raw Spliced (post_norm) A_asst", [e for e in spliced if e["role"] == "A_assistant"]),
        ("Raw Spliced (post_norm) C_asst", [e for e in spliced if e["role"] == "C_assistant"]),
    ]:
        cnt = Counter(e["error_offset_top1"] for e in sub)
        print(f"  {lbl:32s} (n={len(sub):2d}) | " + " ".join(f"{d:+d}:{cnt[d]:2d}" for d in range(-3, 4)))

    out_path = PROJECT_ROOT / "results" / "raw_midfill_audit_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
