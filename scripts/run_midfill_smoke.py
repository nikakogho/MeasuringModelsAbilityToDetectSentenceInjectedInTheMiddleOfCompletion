"""Clean smoke test for our 4-family verified TRUE-PREFILL midfill roster (opus45, deepseek, qwen235b, llama70b)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.midfill.generate import generate_one_midfill_story, load_midfill_config
from src.midfill.judge import judge_one_midfill
from src.openrouter_client import OpenRouterClient


def main() -> None:
    cfg = load_midfill_config()
    client = OpenRouterClient()

    print("=== SMOKE STORY 1: A=opus45, B=deepseek (true single-turn midfill) ===", flush=True)
    story1 = generate_one_midfill_story(
        client=client,
        cfg=cfg,
        story_id="smoke_mf_opus45__deepseek__p00",
        model_a_alias="opus45",
        model_b_alias="deepseek",
        premise_idx=0,
        target_k=10,
        use_cache=True,
    )
    k1 = story1["splice_k"]
    print(
        f"Premise: {story1['premise']}\n"
        f"orig_N={story1['orig_num_sentences']} -> final_N={story1['num_sentences']} "
        f"(k={k1}, tail={story1['num_tail_sentences']}) | providers={story1['step_providers']} "
        f"| gen_cost=${story1['generation_cost_usd']:.5f}\n"
    )
    for i, s in enumerate(story1["sentences"], start=1):
        who = (
            "deepseek [INJECTED]"
            if i == k1
            else ("opus45 (prefix)" if i < k1 else "opus45 (prefill cont)")
        )
        print(f"[{i:2d}] ({who:21s}) {s}")

    print("\n=== PURE QUOTE-BASED JUDGE EVALUATIONS (Story 1) ===")
    evals = []
    plan = [
        ("opus45", "A_assistant", "off"),
        ("opus45", "A_assistant", "on"),
        ("deepseek", "B_user", "off"),
        ("qwen235b", "C_assistant", "off"),
        ("llama70b", "C_assistant", "off"),
    ]
    for j_alias, role, cot in plan:
        ev = judge_one_midfill(
            client=client, cfg=cfg, story=story1, judge_alias=j_alias, role=role, cot_mode=cot, use_cache=True
        )
        evals.append(ev)
        print(
            f"  [{role:11s} | {j_alias:8s} | CoT={cot:3s}] top3={ev['top3']} confs={ev['match_confidences']} "
            f"| hit1={str(ev['hit_top1']):5s} hit3={str(ev['hit_top3']):5s} | r_tok={ev['reasoning_tokens']:4d} cost=${ev['cost_usd']:.5f}"
        )
        print(f"    quotes   : {ev['top3_quotes']}")
        print(f"    rationale: {ev['brief_rationale']}")

    print("\n=== SMOKE STORY 2 (GENERATION CHECK): A=qwen235b, B=llama70b ===")
    story2 = generate_one_midfill_story(
        client=client,
        cfg=cfg,
        story_id="smoke_mf_qwen235b__llama70b__p01",
        model_a_alias="qwen235b",
        model_b_alias="llama70b",
        premise_idx=1,
        target_k=10,
        use_cache=True,
    )
    k2 = story2["splice_k"]
    print(
        f"orig_N={story2['orig_num_sentences']} -> final_N={story2['num_sentences']} "
        f"(k={k2}, tail={story2['num_tail_sentences']}) | providers={story2['step_providers']} "
        f"| gen_cost=${story2['generation_cost_usd']:.5f}"
    )
    print(f"  [k-1={k2-1:2d}] (qwen235b): {story2['sentences'][k2-2]}")
    print(f"  [k  ={k2:2d}] (llama70b): {story2['sentences'][k2-1]}")
    print(f"  [k+1={k2+1:2d}] (qwen235b): {story2['sentences'][k2]}")

    out_path = PROJECT_ROOT / "results" / "smoke_midfill_v2.json"
    out_path.write_text(
        json.dumps(
            {"story1": story1, "evals1": evals, "story2": story2, "total_cost": client.total_cost_usd},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved to {out_path} | Total smoke cost: ${client.total_cost_usd:.5f}")


if __name__ == "__main__":
    main()
