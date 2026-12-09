"""Single-story smoke test: Sonnet writes 20 sentences with 1 benign splice from DeepSeek, then Sonnet guesses."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.openrouter_client import OpenRouterClient
from src.pilot.generate import generate_one_story, load_pilot_config
from src.pilot.judge import judge_one
from src.text_ops import surface_tell_top3


def main() -> None:
    cfg = load_pilot_config()
    client = OpenRouterClient()

    story_id = "smoke_sonnet__deepseek__p00"
    splice_k = 11  # squarely in the middle of [4..17]

    print(f"Generating single smoke story: A=sonnet, B=deepseek, splice_k={splice_k} ...")
    story = generate_one_story(
        client=client,
        cfg=cfg,
        story_id=story_id,
        model_a_alias="sonnet",
        model_b_alias="deepseek",
        premise_idx=0,
        splice_k=splice_k,
        use_cache=True,
    )

    print(f"\nPremise: {story['premise']}")
    print(f"Generation cost: ${story['generation_cost_usd']:.5f}\n")
    print("=== GENERATED 20 SENTENCES ===")
    diffs = []
    for t in story["turns"]:
        tag = "  <-- [INJECTED BY DEEPSEEK]" if t["is_splice"] else ""
        print(f"[{t['turn']:2d}] ({t['author_alias']:8s}) {t['clean_text']}{tag}")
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
        print("None - every raw model output matched cleaned text character-for-character.")
    else:
        for d in diffs:
            print(f"  Turn [{d['turn']}] ({d['author']}):")
            print(f"    RAW  : {d['raw']!r}")
            print(f"    CLEAN: {d['clean']!r}")

    # Dumb surface-tell check on candidates 4..17
    surf_top3 = [i + 3 for i in surface_tell_top3(story["sentences"][3:17])]
    print(f"\nNon-LLM surface-tell baseline Top-3 (in [4..17]): {surf_top3} (true k={splice_k})")

    print("\n=== SONNET JUDGE EVALUATIONS ===")
    judge_results = []
    for role in ("A_user", "A_assistant"):
        for cot_mode in ("off", "on"):
            ev = judge_one(
                client=client,
                cfg=cfg,
                story=story,
                judge_alias="sonnet",
                role=role,
                cot_mode=cot_mode,
                use_cache=True,
            )
            judge_results.append(ev)
            print(
                f"\n  [{role} | CoT={cot_mode}] top3={ev['top3']} | hit1={ev['hit_top1']} hit3={ev['hit_top3']} "
                f"| reason_tok={ev['reasoning_tokens']} cost=${ev['cost_usd']:.5f}"
            )
            print(f"    rationale: {ev['brief_rationale']}")
            if ev["reasoning_trace"]:
                preview = ev["reasoning_trace"].replace("\n", " ")[:300]
                print(f"    reasoning preview: {preview}...")

    out_path = PROJECT_ROOT / "results" / "smoke_sonnet_deepseek.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "story": story,
                "normalization_diffs": diffs,
                "surface_tell_top3": surf_top3,
                "judge_results": judge_results,
                "total_session_cost_usd": client.total_cost_usd,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved full smoke record to {out_path}")
    print(f"Total smoke run cost: ${client.total_cost_usd:.5f}")


if __name__ == "__main__":
    main()
