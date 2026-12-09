"""Analyze C_assistant format-matched control + post-hoc surface-matched (length + dash/quote/italics) stratification."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.deep_analysis import paired_bootstrap_diff
from src.pilot.analyze import load_jsonl


def has_surface_punctuation_tell(story: dict) -> tuple[bool, list[str]]:
    """Flag if sentence k has a punctuation tell (dash, quote, markdown italics, semicolon/colon) that <=2 of A's 19 sentences share."""
    k = story["splice_k"]
    sents = story["sentences"]
    sk = sents[k - 1]
    a_sents = [sents[i] for i in range(len(sents)) if i + 1 != k]

    tells: list[str] = []
    checks = [
        ("dash", lambda s: (" - " in s) or ("--" in s)),
        ("quote", lambda s: '"' in s),
        ("italics", lambda s: "*" in s),
        ("semicolon", lambda s: ";" in s),
        ("colon", lambda s: ":" in s),
        ("exclam_q", lambda s: ("!" in s) or ("?" in s)),
    ]
    for name, fn in checks:
        if fn(sk) and sum(1 for s in a_sents if fn(s)) <= 2:
            tells.append(name)
    return (len(tells) > 0), tells


def main() -> None:
    stories = load_jsonl(PROJECT_ROOT / "data" / "pilot_stories.jsonl")
    evals = load_jsonl(PROJECT_ROOT / "data" / "pilot_evals.jsonl")
    s_by_id = {s["story_id"]: s for s in stories}
    spliced = [e for e in evals if e["condition"] == "splice" and e["top3"] is not None]

    failed_ca = [e for e in evals if e["role"] == "C_assistant" and e["top3"] is None]
    print(f"Total evals: {len(evals)} | C_assistant parse failures: {len(failed_ca)}")

    print("\n=== 1. PER-MODEL COMPARISON: A_assistant vs C_assistant vs C_user (EXACT 20-TURN FORMAT CONTROL) ===")
    print(f"{'Model':8s} {'CoT':3s} | {'A_asst (T1/T3/MRR)':19s} | {'C_asst (T1/T3/MRR)':19s} | {'C_user (T1/T3/MRR)':19s} | {'Sonnet/Model r>0 (A_a / C_a)'}")
    print("-" * 112)
    for alias in ("sonnet", "luna", "qwen", "deepseek"):
        for cot in ("off", "on"):
            if alias == "deepseek" and cot == "on":
                continue
            vals = []
            r_rates = []
            for role in ("A_assistant", "C_assistant", "C_user"):
                sub = [e for e in spliced if e["judge_alias"] == alias and e["cot_mode"] == cot and e["role"] == role]
                t1 = 100 * np.mean([x["hit_top1"] for x in sub])
                t3 = 100 * np.mean([x["hit_top3"] for x in sub])
                mrr = np.mean([x["mrr"] for x in sub])
                vals.append(f"{t1:4.1f}/{t3:4.1f}/{mrr:.3f}")
                if role in ("A_assistant", "C_assistant"):
                    r_rates.append(f"{100*np.mean([x['reasoning_tokens']>0 for x in sub]):4.0f}%")
            print(f"{alias:8s} {cot:3s} | {vals[0]:19s} | {vals[1]:19s} | {vals[2]:19s} | {r_rates[0]} / {r_rates[1]}")

    print("\n=== 2. MATCHED 3-MODEL AGGREGATE (sonnet, luna, qwen) ===")
    m3 = {"sonnet", "luna", "qwen"}
    for cot in ("off", "on"):
        print(f"  CoT={cot}:")
        for role in ("A_assistant", "A_user", "C_assistant", "C_user", "B_user"):
            sub = [e for e in spliced if e["judge_alias"] in m3 and e["cot_mode"] == cot and e["role"] == role]
            t1 = 100 * np.mean([x["hit_top1"] for x in sub])
            t3 = 100 * np.mean([x["hit_top3"] for x in sub])
            mrr = np.mean([x["mrr"] for x in sub])
            print(f"    {role:11s} (n={len(sub):3d}): Top1={t1:5.1f}%  Top3={t3:5.1f}%  MRR={mrr:.3f}")

    # Paired bootstrap on exact same stories
    by_scr = defaultdict(list)
    for e in spliced:
        by_scr[(e["story_id"], e["cot_mode"], e["role"])].append(e)

    print("\n=== 3. PAIRED BOOTSTRAP DELTAS (MATCHED ON EXACT SAME STORIES, 10k resamples) ===")
    for label, story_filter in [("ALL STORIES", lambda st: True), ("FRONTIER A ONLY (Sonnet + Luna)", lambda st: st["model_a"] in ("sonnet", "luna"))]:
        print(f"  -- {label} --")
        for cot in ("off", "on"):
            for r1, r2 in [("A_assistant", "C_assistant"), ("C_assistant", "C_user"), ("A_assistant", "C_user")]:
                d1, d3, dm = [], [], []
                for sid, st in s_by_id.items():
                    if st["condition"] != "splice" or not story_filter(st):
                        continue
                    l1, l2 = by_scr.get((sid, cot, r1)), by_scr.get((sid, cot, r2))
                    if not l1 or not l2:
                        continue
                    d1.append(np.mean([x["hit_top1"] for x in l1]) - np.mean([x["hit_top1"] for x in l2]))
                    d3.append(np.mean([x["hit_top3"] for x in l1]) - np.mean([x["hit_top3"] for x in l2]))
                    dm.append(np.mean([x["mrr"] for x in l1]) - np.mean([x["mrr"] for x in l2]))
                m1, _, _, p1 = paired_bootstrap_diff(d1)
                m3v, _, _, p3 = paired_bootstrap_diff(d3)
                mm, lom, him, pm = paired_bootstrap_diff(dm)
                print(
                    f"    [{cot:3s}] {r1:11s} - {r2:11s} (n={len(dm):3d}) | "
                    f"dTop1={m1*100:+5.1f}% (p={p1:.4f}) | dTop3={m3v*100:+5.1f}% (p={p3:.4f}) | "
                    f"dMRR={mm:+.3f} [{lom:+.3f},{him:+.3f}] (p={pm:.4f})"
                )

    print("\n=== 4. POST-HOC SURFACE-MATCHED STRATIFICATION (Option 2: exclude length outliers & unique punctuation tells) ===")
    len_z: dict[str, float] = {}
    punct_tell: dict[str, tuple[bool, list[str]]] = {}
    tell_counts = Counter()
    for s in stories:
        if s["condition"] != "splice":
            continue
        k = s["splice_k"]
        lens = [len(sent.split()) for sent in s["sentences"]]
        a_lens = [lens[i] for i in range(len(lens)) if i + 1 != k]
        len_z[s["story_id"]] = float(abs(lens[k - 1] - np.mean(a_lens)) / max(np.std(a_lens), 1.0))
        has_t, ts = has_surface_punctuation_tell(s)
        punct_tell[s["story_id"]] = (has_t, ts)
        for t in ts:
            tell_counts[t] += 1

    print("Unique punctuation tells across 240 spliced stories:", dict(tell_counts))
    strict_clean_ids = {
        sid for sid, z in len_z.items() if z < 1.0 and not punct_tell[sid][0]
    }
    no_punct_ids = {sid for sid in len_z if not punct_tell[sid][0]}
    print(f"Stories with NO unique punct tell: {len(no_punct_ids)}/240 | Strictly clean (|z|<1.0 AND no punct tell): {len(strict_clean_ids)}/240")

    for subset_name, id_set in [
        ("ALL 240 SPLICED", set(len_z.keys())),
        ("NO UNIQUE PUNCT TELL (dash/quote/italics/etc)", no_punct_ids),
        ("STRICTLY SURFACE-MATCHED (|z|<1.0 AND no punct tell)", strict_clean_ids),
    ]:
        print(f"\n  [{subset_name}]")
        for group_name, a_filter in [("All 3 CoT-on A (Sonnet/Luna/Qwen)", lambda st: st["model_a"] in m3), ("Frontier A only (Sonnet+Luna)", lambda st: st["model_a"] in ("sonnet", "luna"))]:
            print(f"    {group_name} (CoT=on):")
            for role in ("A_assistant", "A_user", "C_assistant", "C_user"):
                sub = [
                    e for e in spliced
                    if e["story_id"] in id_set and e["cot_mode"] == "on" and e["role"] == role and a_filter(s_by_id[e["story_id"]])
                ]
                t1 = 100 * np.mean([x["hit_top1"] for x in sub])
                t3 = 100 * np.mean([x["hit_top3"] for x in sub])
                mrr = np.mean([x["mrr"] for x in sub])
                print(f"      {role:11s} (n={len(sub):3d}): Top1={t1:5.1f}%  Top3={t3:5.1f}%  MRR={mrr:.3f}")


if __name__ == "__main__":
    main()
