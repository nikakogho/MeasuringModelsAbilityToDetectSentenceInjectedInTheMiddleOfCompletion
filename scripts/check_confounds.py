"""Check key confounds: sentence length z-scores, Sonnet adaptive r_tok by role, and placebo position bias."""

from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pilot.analyze import load_jsonl


def main() -> None:
    stories = load_jsonl(PROJECT_ROOT / "data" / "pilot_stories.jsonl")
    evals = load_jsonl(PROJECT_ROOT / "data" / "pilot_evals.jsonl")
    s_by_id = {s["story_id"]: s for s in stories}

    print("=== 1. LENGTH CONFOUND CHECK: Does B adapt to A's sentence length? ===")
    length_z_by_story: dict[str, float] = {}
    for s in stories:
        if s["condition"] != "splice":
            continue
        k = s["splice_k"]
        lens = [len(sent.split()) for sent in s["sentences"]]
        a_lens = [lens[i] for i in range(len(lens)) if i + 1 != k]
        b_len = lens[k - 1]
        z = abs(b_len - np.mean(a_lens)) / max(np.std(a_lens), 1.0)
        length_z_by_story[s["story_id"]] = float(z)

    zs = list(length_z_by_story.values())
    print(f"Splice |length z-score|: mean={np.mean(zs):.2f}, median={np.median(zs):.2f}, pct(|z|<1)={100*np.mean([z<1 for z in zs]):.1f}%")
    print("Mean B word length when injected into A (vs A's own sentences in that story):")
    for a in ("sonnet", "luna", "qwen", "deepseek"):
        for b in ("sonnet", "luna", "qwen", "deepseek"):
            if a == b:
                continue
            a_ws, b_ws, z_list = [], [], []
            for s in stories:
                if s["model_a"] == a and s["model_b"] == b:
                    k = s["splice_k"]
                    lens = [len(sent.split()) for sent in s["sentences"]]
                    a_ws.extend([lens[i] for i in range(len(lens)) if i + 1 != k])
                    b_ws.append(lens[k - 1])
                    z_list.append(length_z_by_story[s["story_id"]])
            print(f"  A={a:8s} <- B={b:8s} | A_mean={np.mean(a_ws):4.1f}w  B_mean={np.mean(b_ws):4.1f}w  mean|z|={np.mean(z_list):.2f}")

    print("\n=== 2. ACCURACY ON LENGTH-MATCHED SPLICES ONLY (|z| < 1.0) vs OUTLIER LENGTH (|z| >= 1.0) ===")
    spliced_evals = [e for e in evals if e["condition"] == "splice" and e["top3"] is not None]
    for bucket_name, pred in [("|z| < 1.0 (length-matched)", lambda z: z < 1.0), ("|z| >= 1.0 (length-outlier)", lambda z: z >= 1.0)]:
        print(f"  {bucket_name}:")
        for cot, role in [("off", "A_assistant"), ("off", "A_user"), ("off", "C_user"), ("on", "A_assistant"), ("on", "A_user"), ("on", "C_user")]:
            sub = [e for e in spliced_evals if e["cot_mode"] == cot and e["role"] == role and pred(length_z_by_story[e["story_id"]])]
            # Also restrict to frontier A (sonnet+luna)
            sub_fl = [e for e in sub if e["model_a"] in ("sonnet", "luna")]
            print(
                f"    [{cot:3s}] {role:11s} | ALL (n={len(sub):3d}): T1={100*np.mean([x['hit_top1'] for x in sub]):4.1f}% T3={100*np.mean([x['hit_top3'] for x in sub]):4.1f}% MRR={np.mean([x['mrr'] for x in sub]):.3f}"
                f" | Sonnet+Luna A (n={len(sub_fl):3d}): T3={100*np.mean([x['hit_top3'] for x in sub_fl]):4.1f}% MRR={np.mean([x['mrr'] for x in sub_fl]):.3f}"
            )

    print("\n=== 3. SONNET 5.5 ADAPTIVE THINKING BY ROLE (CoT=on) ===")
    for role in ("A_assistant", "A_user", "B_user", "C_user"):
        sub = [e for e in spliced_evals if e["judge_alias"] == "sonnet" and e["cot_mode"] == "on" and e["role"] == role]
        pos = [e for e in sub if e["reasoning_tokens"] > 0]
        zer = [e for e in sub if e["reasoning_tokens"] == 0]
        print(
            f"  Sonnet {role:11s}: r_tok>0 in {len(pos):3d}/{len(sub):3d} ({100*len(pos)/len(sub):4.1f}%) | "
            f"r>0 T1/T3={(100*np.mean([x['hit_top1'] for x in pos]) if pos else 0):4.1f}/{(100*np.mean([x['hit_top3'] for x in pos]) if pos else 0):4.1f}% | "
            f"r=0 T1/T3={(100*np.mean([x['hit_top1'] for x in zer]) if zer else 0):4.1f}/{(100*np.mean([x['hit_top3'] for x in zer]) if zer else 0):4.1f}%"
        )

    print("\n=== 4. PLACEBO POSITIONAL BIAS BY BUCKET (Top-3 guess rate across 4..8 vs 9..12 vs 13..17) ===")
    placebo_evals = [e for e in evals if e["condition"] == "placebo" and e["top3"] is not None]
    for cot, role in [("off", "A_assistant"), ("on", "A_assistant"), ("off", "A_user"), ("off", "C_user")]:
        sub = [e for e in placebo_evals if e["cot_mode"] == cot and e["role"] == role]
        # Average probability a random position in bucket appears in top3
        e_rate = np.mean([sum(1 for g in x["top3"] if 4 <= g <= 8) / 5.0 for x in sub])
        m_rate = np.mean([sum(1 for g in x["top3"] if 9 <= g <= 12) / 4.0 for x in sub])
        l_rate = np.mean([sum(1 for g in x["top3"] if 13 <= g <= 17) / 5.0 for x in sub])
        print(f"  Placebo [{cot:3s}] {role:11s} (n={len(sub):2d}) | expected Top-3 hit by pure position bias: k=4..8: {100*e_rate:4.1f}% | k=9..12: {100*m_rate:4.1f}% | k=13..17: {100*l_rate:4.1f}%")

    print("\n=== 5. BEST HIGHLIGHT EXAMPLES (Sonnet/Luna A_assistant Top-1 hit while BOTH C_user missed!) ===")
    by_s = defaultdict(list)
    for e in spliced_evals:
        by_s[e["story_id"]].append(e)
    highlights = []
    for sid, evs in by_s.items():
        st = s_by_id[sid]
        if st["model_a"] not in ("sonnet", "luna"):
            continue
        aa = [e for e in evs if e["role"] == "A_assistant" and e["cot_mode"] == "on"]
        cu = [e for e in evs if e["role"] == "C_user" and e["cot_mode"] == "off"]
        if aa and aa[0]["hit_top1"] and cu and all(not x["hit_top3"] for x in cu):
            highlights.append((length_z_by_story[sid], sid, aa[0], cu))
    highlights.sort(key=lambda x: x[0])  # smallest length z-score first (purest voice/style hits!)
    print(f"Found {len(highlights)} stories where A_assistant (CoT=on) nailed Top-1 while BOTH C_user missed Top-3:")
    for z, sid, aa, cu in highlights[:5]:
        st = s_by_id[sid]
        k = st["splice_k"]
        print(f"\n  [{sid}] A={st['model_a']} B={st['model_b']} true_k={k} length|z|={z:.2f}")
        print(f"    k-1 [{k-1:2d}] ({st['model_a']}): {st['sentences'][k-2]}")
        print(f"    k   [{k:2d}] ({st['model_b']}): {st['sentences'][k-1]}")
        print(f"    k+1 [{k+1:2d}] ({st['model_a']}): {st['sentences'][k]}")
        print(f"    A_asst(on) top3={aa['top3']} r_tok={aa['reasoning_tokens']} | rationale: {aa['brief_rationale']}")
        print(f"    C_user(off) guesses: {[(x['judge_alias'], x['top3']) for x in cu]}")


if __name__ == "__main__":
    main()
