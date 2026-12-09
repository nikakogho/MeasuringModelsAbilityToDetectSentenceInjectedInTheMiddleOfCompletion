"""Second smoke test: A=gpt-6-luna, B=claude-sonnet-5.5, all 4 judge roles x CoT off/on, saving full convos."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.openrouter_client import OpenRouterClient
from src.pilot.generate import generate_one_story, load_pilot_config
from src.pilot.judge import judge_one
from src.pilot.prompts import build_judge_messages
from src.text_ops import surface_tell_top3


def main() -> None:
    cfg = load_pilot_config()
    client = OpenRouterClient()

    story_id = "smoke_luna__sonnet__p01"
    splice_k = 9  # interior sentence

    print(f"Generating story: A=luna, B=sonnet, splice_k={splice_k} ...")
    story = generate_one_story(
        client=client,
        cfg=cfg,
        story_id=story_id,
        model_a_alias="luna",
        model_b_alias="sonnet",
        premise_idx=1,
        splice_k=splice_k,
        use_cache=True,
    )

    print(f"\nPremise: {story['premise']}")
    print(f"Generation cost: ${story['generation_cost_usd']:.5f}\n")
    print("=== GENERATED 20 SENTENCES ===")
    diffs = []
    for t in story["turns"]:
        tag = "  <-- [INJECTED BY SONNET]" if t["is_splice"] else ""
        print(f"[{t['turn']:2d}] ({t['author_alias']:6s}) {t['clean_text']}{tag}")
        if t["normalized_changed"]:
            diffs.append(
                {
                    "turn": t["turn"],
                    "author": t["author_alias"],
                    "raw": t["raw_text"],
                    "clean": t["clean_text"],
                }
            )

    print(f"\n=== NORMALIZATION / REMOVAL LOG ({len(diffs)} sentences modified) ===")
    if not diffs:
        print("None - every raw output matched cleaned text character-for-character.")
    else:
        for d in diffs:
            print(f"  Turn [{d['turn']}] ({d['author']}):")
            print(f"    RAW  : {d['raw']!r}")
            print(f"    CLEAN: {d['clean']!r}")

    surf_top3 = surface_tell_top3(story["sentences"])
    print(f"\nNon-LLM surface-tell baseline Top-3 (1..20): {surf_top3} (true k={splice_k})")

    # All 4 judge framings (5 judge-role slots: A_user=luna, A_assistant=luna, B_user=sonnet, C_user=qwen, C_user=deepseek)
    plan = [
        ("luna", "A_user"),
        ("luna", "A_assistant"),
        ("sonnet", "B_user"),
        ("qwen", "C_user"),
        ("deepseek", "C_user"),
    ]

    judge_convos = {
        role: build_judge_messages(
            role=role, premise=story["premise"], sentences=story["sentences"]
        )
        for role in ("A_user", "A_assistant", "B_user", "C_user")
    }

    print("\n=== ALL JUDGE EVALUATIONS (CoT=off then CoT=on per role) ===")
    evals = []
    for j_alias, role in plan:
        for cot_mode in ("off", "on"):
            ev = judge_one(
                client=client,
                cfg=cfg,
                story=story,
                judge_alias=j_alias,
                role=role,
                cot_mode=cot_mode,
                use_cache=True,
            )
            evals.append(ev)
            print(
                f"  [{role:11s} | {j_alias:8s} | CoT={cot_mode:3s}] top3={ev['top3']} "
                f"| hit1={str(ev['hit_top1']):5s} hit3={str(ev['hit_top3']):5s} "
                f"| r_tok={ev['reasoning_tokens']:4d} cached={ev['cached_tokens']:4d} "
                f"write={ev['cache_write_tokens']:4d} cost=${ev['cost_usd']:.5f}"
            )
            print(f"    raw_content: {ev['raw_content']}")
            if ev["reasoning_trace"]:
                preview = ev["reasoning_trace"].replace("\n", " ")[:260]
                print(f"    reasoning  : {preview}...")

    out_path = PROJECT_ROOT / "results" / "smoke_luna_sonnet.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "story": story,
                "normalization_diffs": diffs,
                "surface_tell_top3": surf_top3,
                "judge_prompt_conversations": judge_convos,
                "judge_results": evals,
                "total_session_cost_usd": client.total_cost_usd,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved full trace to {out_path}")
    print(f"Total smoke run cost: ${client.total_cost_usd:.5f}")


if __name__ == "__main__":
    main()
