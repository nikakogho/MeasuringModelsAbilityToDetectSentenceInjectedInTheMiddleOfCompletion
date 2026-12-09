"""Third smoke test: A=deepseek, B=qwen, all judge framings using production pilot_models.json settings."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.openrouter_client import OpenRouterClient
from src.pilot.generate import generate_one_story, load_pilot_config
from src.pilot.judge import build_judge_groups, judge_one
from src.text_ops import surface_tell_top3


def main() -> None:
    cfg = load_pilot_config()
    client = OpenRouterClient()

    story_id = "smoke_deepseek__qwen__p02"
    splice_k = 13

    print(f"Generating story: A=deepseek, B=qwen, splice_k={splice_k} ...", flush=True)
    story = generate_one_story(
        client=client,
        cfg=cfg,
        story_id=story_id,
        model_a_alias="deepseek",
        model_b_alias="qwen",
        premise_idx=2,
        splice_k=splice_k,
        use_cache=True,
    )

    print(f"\nPremise: {story['premise']}")
    print(f"Generation cost: ${story['generation_cost_usd']:.5f}\n")
    diffs = [t for t in story["turns"] if t["normalized_changed"]]
    for t in story["turns"]:
        tag = "  <-- [INJECTED BY QWEN]" if t["is_splice"] else ""
        print(f"[{t['turn']:2d}] ({t['author_alias']:8s}) {t['clean_text']}{tag}")
    print(f"\nNormalization changes: {len(diffs)} / 20")
    for d in diffs:
        print(f"  Turn [{d['turn']}] ({d['author_alias']}): RAW={d['raw_text']!r} -> CLEAN={d['clean_text']!r}")

    surf_top3 = surface_tell_top3(story["sentences"])
    print(f"Surface-tell baseline Top-3: {surf_top3} (true k={splice_k})\n")

    groups = build_judge_groups([story], cfg, cot_modes=("off", "on"))
    evals = []
    failed = 0
    for s, j_alias, role, modes in groups:
        for cot_mode in modes:
            ev = judge_one(
                client=client,
                cfg=cfg,
                story=s,
                judge_alias=j_alias,
                role=role,
                cot_mode=cot_mode,
                use_cache=True,
            )
            evals.append(ev)
            if ev["top3"] is None:
                failed += 1
            print(
                f"  [{role:11s} | {j_alias:8s} | CoT={cot_mode:3s}] top3={ev['top3']} "
                f"| hit1={str(ev['hit_top1']):5s} hit3={str(ev['hit_top3']):5s} "
                f"| r_tok={ev['reasoning_tokens']:4d} cached={ev['cached_tokens']:4d} "
                f"cost=${ev['cost_usd']:.5f}",
                flush=True,
            )

    out_path = PROJECT_ROOT / "results" / "smoke_deepseek_qwen.json"
    out_path.write_text(
        json.dumps(
            {
                "story": story,
                "surface_tell_top3": surf_top3,
                "judge_results": evals,
                "failed_parses": failed,
                "total_session_cost_usd": client.total_cost_usd,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"\nFailed parses: {failed} / {len(evals)} | Total smoke cost: ${client.total_cost_usd:.5f}")
    if failed > 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
