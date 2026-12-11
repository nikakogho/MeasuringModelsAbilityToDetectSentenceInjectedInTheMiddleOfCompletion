"""Head-to-head statistical comparison of Matched Multi-Turn (1-sent/turn) vs True Single-Turn Midfill
on the exact same 4 models (Opus 4.5, DeepSeek V4 Pro, Qwen3-235B, Llama 3.3 70B), all CoT OFF.
"""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_c_assistant import has_surface_punctuation_tell
from scripts.deep_analysis import paired_bootstrap_diff
from src.pilot.analyze import load_jsonl

ALIASES = ("opus45", "deepseek", "qwen235b", "llama70b")
NAMES = {
    "opus45": "Claude Opus 4.5",
    "deepseek": "DeepSeek V4 Pro",
    "qwen235b": "Qwen3 235B",
    "llama70b": "Llama 3.3 70B",
}


def load_dataset(name: str, stories_path: Path, evals_path: Path) -> dict[str, Any]:
    stories = load_jsonl(stories_path)
    evals = [e for e in load_jsonl(evals_path) if e["cot_mode"] == "off"]
    return {
        "name": name,
        "stories": stories,
        "s_by_id": {s["story_id"]: s for s in stories},
        "evals": evals,
        "spliced": [e for e in evals if e["condition"] == "splice" and e["top3"] is not None],
        "placebos": [e for e in evals if e["condition"] == "placebo" and e["top3"] is not None],
        "parse_fails": [e for e in evals if e["top3"] is None],
    }


def compute_strict_ids(stories: list[dict[str, Any]]) -> set[str]:
    strict = set()
    for s in stories:
        if s["condition"] != "splice":
            continue
        k = s["splice_k"]
        lens = [len(sent.split()) for sent in s["sentences"]]
        a_lens = [lens[i] for i in range(len(lens)) if i + 1 != k]
        lz = float(abs(lens[k - 1] - np.mean(a_lens)) / max(np.std(a_lens), 1.0))
        has_p = has_surface_punctuation_tell(s)[0]
        if lz < 1.0 and not has_p:
            strict.add(s["story_id"])
    return strict


def metrics(rows: list[dict[str, Any]]) -> dict[str, float]:
    if not rows:
        return {"n": 0, "t1": 0.0, "t3": 0.0, "mrr": 0.0}
    return {
        "n": len(rows),
        "t1": 100.0 * float(np.mean([r["hit_top1"] for r in rows])),
        "t3": 100.0 * float(np.mean([r["hit_top3"] for r in rows])),
        "mrr": float(np.mean([r["mrr"] for r in rows])),
    }


def crossover_2x2(ds: dict[str, Any], m1: str = "opus45", m2: str = "deepseek") -> dict[str, Any]:
    s_by_id = ds["s_by_id"]
    spliced = ds["spliced"]
    out: dict[str, Any] = {}
    d1_p, d3_p, dm_p, own_all, cross_all = [], [], [], [], []
    for a_t, c_t in [(m1, m2), (m2, m1)]:
        a_rows, c_rows = [], []
        for sid, st in sorted(s_by_id.items()):
            if st["condition"] != "splice" or st["model_a"] != a_t or st["model_b"] == c_t:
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
        out[a_t] = {
            "n": len(a_rows),
            "own": metrics(a_rows),
            "cross": metrics(c_rows),
            "dT1": 100.0 * float(np.mean(d1)),
            "p1": float(p1),
            "dT3": 100.0 * float(np.mean(d3)),
            "p3": float(p3),
            "dMRR": float(np.mean(dm)),
            "pm": float(pm),
        }
        own_all.extend(a_rows)
        cross_all.extend(c_rows)
        d1_p.extend(d1)
        d3_p.extend(d3)
        dm_p.extend(dm)
    _, _, _, p1p = paired_bootstrap_diff(d1_p)
    _, _, _, p3p = paired_bootstrap_diff(d3_p)
    _, _, _, pmp = paired_bootstrap_diff(dm_p)
    out["pooled"] = {
        "n": len(d1_p),
        "own": metrics(own_all),
        "cross": metrics(cross_all),
        "dT1": 100.0 * float(np.mean(d1_p)),
        "p1": float(p1p),
        "dT3": 100.0 * float(np.mean(d3_p)),
        "p3": float(p3p),
        "dMRR": float(np.mean(dm_p)),
        "pm": float(pmp),
    }
    return out


def main() -> None:
    mt = load_dataset(
        "Multi-Turn (1 sent/turn)",
        PROJECT_ROOT / "data" / "pilot_matched_stories.jsonl",
        PROJECT_ROOT / "data" / "pilot_matched_evals.jsonl",
    )
    st = load_dataset(
        "Single-Turn Midfill",
        PROJECT_ROOT / "data" / "midfill_stories.jsonl",
        PROJECT_ROOT / "data" / "midfill_evals.jsonl",
    )

    print("=== 1. DATASET HEALTH & COST (CoT OFF ONLY) ===")
    for ds in (mt, st):
        g_cost = sum(s["generation_cost_usd"] for s in ds["stories"])
        j_cost = sum(e["cost_usd"] for e in ds["evals"])
        n_sp = sum(1 for s in ds["stories"] if s["condition"] == "splice")
        n_pl = sum(1 for s in ds["stories"] if s["condition"] == "placebo")
        print(
            f"  {ds['name']:26s} | stories={len(ds['stories'])} ({n_sp} splice + {n_pl} placebo) | "
            f"evals={len(ds['evals'])} | parse_fails={len(ds['parse_fails'])} | "
            f"cost=${g_cost:.2f} gen + ${j_cost:.2f} judge = ${g_cost+j_cost:.2f}"
        )

    print("\n=== 2. PER-MODEL HEAD-TO-HEAD: MULTI-TURN vs SINGLE-TURN MIDFILL (Spliced, CoT OFF) ===")
    print(f"{'Model':16s} | {'Format':12s} | {'A_asst (T1 / T3 / MRR)':23s} | {'C_asst (T1 / T3 / MRR)':23s} | {'B_user (T1 / T3 / MRR)':23s} | {'Own-Ctrl dT1 / dT3':18s}")
    print("-" * 128)
    comparison_json: dict[str, Any] = {"per_model": {}, "crossover_2x2": {}, "placebos": {}, "strict_surface": {}}
    for alias in ALIASES:
        comparison_json["per_model"][alias] = {}
        for tag, ds in (("multiturn", mt), ("midfill", st)):
            r_a = metrics([e for e in ds["spliced"] if e["judge_alias"] == alias and e["role"] == "A_assistant"])
            r_c = metrics([e for e in ds["spliced"] if e["judge_alias"] == alias and e["role"] == "C_assistant"])
            r_b = metrics([e for e in ds["spliced"] if e["judge_alias"] == alias and e["role"] == "B_user"])
            comparison_json["per_model"][alias][tag] = {"A_assistant": r_a, "C_assistant": r_c, "B_user": r_b}
            dt1 = r_a["t1"] - r_c["t1"]
            dt3 = r_a["t3"] - r_c["t3"]
            print(
                f"{NAMES[alias]:16s} | {tag:12s} | "
                f"{r_a['t1']:4.1f}% / {r_a['t3']:4.1f}% / {r_a['mrr']:.3f}  | "
                f"{r_c['t1']:4.1f}% / {r_c['t3']:4.1f}% / {r_c['mrr']:.3f}  | "
                f"{r_b['t1']:4.1f}% / {r_b['t3']:4.1f}% / {r_b['mrr']:.3f}  | "
                f"{dt1:+5.1f}% / {dt3:+5.1f}%"
            )
        print("-" * 128)

    print("\n=== 3. EXACT 2x2 CROSSOVER: OPUS 4.5 <-> DEEPSEEK V4 PRO (B in {qwen235b, llama70b}, CoT OFF) ===")
    for tag, ds in (("multiturn", mt), ("midfill", st)):
        cx = crossover_2x2(ds, "opus45", "deepseek")
        comparison_json["crossover_2x2"][tag] = cx
        print(f"  [{ds['name']}]")
        for k in ("opus45", "deepseek", "pooled"):
            r = cx[k]
            print(
                f"    {k:10s} (n={r['n']:2d}): Own={r['own']['t1']:4.1f}/{r['own']['t3']:4.1f}% (MRR {r['own']['mrr']:.3f}) "
                f"vs Cross={r['cross']['t1']:4.1f}/{r['cross']['t3']:4.1f}% (MRR {r['cross']['mrr']:.3f}) | "
                f"dT1={r['dT1']:+5.1f}% (p={r['p1']:.4f}) dT3={r['dT3']:+5.1f}% (p={r['p3']:.4f}) dMRR={r['dMRR']:+.3f} (p={r['pm']:.4f})"
            )

    print("\n=== 4. ALL-4-MODELS 2x2 CROSSOVER (EVERY MODEL AS JUDGE: OWN STORIES vs OTHER STORIES) ===")
    for tag, ds in (("multiturn", mt), ("midfill", st)):
        print(f"  [{ds['name']}]")
        for alias in ALIASES:
            # Paired comparison on stories where alias is A vs C? No, story-level A_asst vs C_asst ON THIS MODEL'S OWN STORIES
            s_ids = [s["story_id"] for s in ds["stories"] if s["condition"] == "splice" and s["model_a"] == alias]
            d1, d3, dm = [], [], []
            for sid in s_ids:
                la = [e for e in ds["spliced"] if e["story_id"] == sid and e["role"] == "A_assistant"]
                lc = [e for e in ds["spliced"] if e["story_id"] == sid and e["role"] == "C_assistant"]
                if la and lc:
                    d1.append(np.mean([x["hit_top1"] for x in la]) - np.mean([x["hit_top1"] for x in lc]))
                    d3.append(np.mean([x["hit_top3"] for x in la]) - np.mean([x["hit_top3"] for x in lc]))
                    dm.append(np.mean([x["mrr"] for x in la]) - np.mean([x["mrr"] for x in lc]))
            m1, _, _, p1 = paired_bootstrap_diff(d1)
            m3, _, _, p3 = paired_bootstrap_diff(d3)
            mm, _, _, pm = paired_bootstrap_diff(dm)
            print(f"    Author={alias:8s} (n={len(d1):2d}): A_asst - mean(C_asst) | dT1={100*m1:+5.1f}% (p={p1:.4f}) dT3={100*m3:+5.1f}% (p={p3:.4f}) dMRR={mm:+.3f} (p={pm:.4f})")

    print("\n=== 5. STRICT SURFACE-MATCHED SURVIVAL (|len z|<1.0 AND zero unique punct tells) ===")
    for tag, ds in (("multiturn", mt), ("midfill", st)):
        strict_ids = compute_strict_ids(ds["stories"])
        comparison_json["strict_surface"][tag] = {"n_strict": len(strict_ids), "n_total": sum(1 for s in ds["stories"] if s["condition"] == "splice")}
        print(f"  [{ds['name']}] strict={len(strict_ids)} / {comparison_json['strict_surface'][tag]['n_total']}")
        for alias in ALIASES:
            a_all = metrics([e for e in ds["spliced"] if e["judge_alias"] == alias and e["role"] == "A_assistant"])
            a_str = metrics([e for e in ds["spliced"] if e["judge_alias"] == alias and e["role"] == "A_assistant" and e["story_id"] in strict_ids])
            c_str = metrics([e for e in ds["spliced"] if e["judge_alias"] == alias and e["role"] == "C_assistant" and e["story_id"] in strict_ids])
            comparison_json["strict_surface"][tag][alias] = {"A_all": a_all, "A_strict": a_str, "C_strict": c_str}
            print(
                f"    {alias:8s} | A_all={a_all['t1']:4.1f}/{a_all['t3']:4.1f}% (n={a_all['n']:2d}) -> "
                f"A_strict={a_str['t1']:4.1f}/{a_str['t3']:4.1f}% (n={a_str['n']:2d}) | "
                f"C_strict={c_str['t1']:4.1f}/{c_str['t3']:4.1f}% (n={c_str['n']:3d})"
            )

    print("\n=== 6. PAIRWISE (A -> B) TOP-3 MATRIX IN MULTI-TURN (A_asst / C_asst) ===")
    print("A \\ B     | " + " | ".join(f"{b:13s}" for b in ALIASES))
    print("-" * 72)
    for a in ALIASES:
        cells = []
        for b in ALIASES:
            if a == b:
                cells.append(f"{'---':^13s}")
                continue
            aa = [e["hit_top3"] for e in mt["spliced"] if e["model_a"] == a and e["model_b"] == b and e["role"] == "A_assistant"]
            ca = [e["hit_top3"] for e in mt["spliced"] if e["model_a"] == a and e["model_b"] == b and e["role"] == "C_assistant"]
            cells.append(f"{100*np.mean(aa):4.0f}% / {100*np.mean(ca):4.0f}%")
        print(f"{a:9s} | " + " | ".join(f"{c:13s}" for c in cells))

    print("\n=== 7. PLACEBO POSITION BIAS (Multi-Turn A->A->A has no cut k; Single-Turn Midfill has artificial prefill cut k) ===")
    # Multi-turn placebos have splice_k=None; inspect their top1/top3 position distributions and expected hit rate on splice_k distribution
    mt_k_dist = Counter(s["splice_k"] for s in mt["stories"] if s["condition"] == "splice")
    mt_n_sp = sum(mt_k_dist.values())
    for role in ("A_assistant", "C_assistant"):
        p_rows = [e for e in mt["placebos"] if e["role"] == role]
        # Empirical top1 and top3 rate if placebo guesses were scored against real splice_k distribution
        emp_t1 = np.mean([mt_k_dist[e["top3"][0]] / mt_n_sp for e in p_rows]) * 100
        emp_t3 = np.mean([sum(mt_k_dist[g] for g in set(e["top3"])) / mt_n_sp for e in p_rows]) * 100
        print(f"  Multi-Turn Placebo {role:11s} (n={len(p_rows):2d}): empirical positional baseline T1={emp_t1:.1f}% | T3={emp_t3:.1f}%")
    for role in ("A_assistant", "C_assistant"):
        p_rows = [e for e in st["placebos"] if e["role"] == role]
        m = metrics(p_rows)
        print(f"  Single-Turn Placebo {role:11s} (n={m['n']:3d}): hit on fake cut k -> T1={m['t1']:.1f}% | T3={m['t3']:.1f}%")

    print("\n=== 8. ERROR OFFSET HISTOGRAM (top1 - true_k in [-3..+3], CoT OFF) ===")
    for tag, ds in (("Multi-Turn", mt), ("Midfill   ", st)):
        for role in ("A_assistant", "C_assistant"):
            sub = [e for e in ds["spliced"] if e["role"] == role]
            cnt = Counter(e["error_offset_top1"] for e in sub)
            print(f"  {tag} {role:11s} (n={len(sub):3d}) | " + " ".join(f"{d:+d}:{cnt[d]:2d}" for d in range(-3, 4)))

    out_path = PROJECT_ROOT / "results" / "multiturn_vs_midfill_comparison.json"
    out_path.write_text(json.dumps(comparison_json, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
