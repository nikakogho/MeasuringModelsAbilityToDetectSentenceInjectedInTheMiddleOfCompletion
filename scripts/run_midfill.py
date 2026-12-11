"""CLI entrypoint for True Single-Turn Midfill experiment (generate -> judge -> analyze)."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.midfill.generate import run_midfill_generation_batch
from src.midfill.judge import run_midfill_judging_batch
from src.pilot.analyze import load_jsonl


def summarize_midfill(evals: list[dict], stories_by_id: dict[str, dict]) -> dict:
    spliced = [e for e in evals if e["condition"] == "splice" and e["top3"] is not None]
    placebos = [e for e in evals if e["condition"] == "placebo" and e["top3"] is not None]

    def _agg(rows: list[dict]) -> dict:
        if not rows:
            return {"n": 0}
        return {
            "n": len(rows),
            "mean_N": float(np.mean([r["num_sentences"] for r in rows])),
            "chance_top1": float(np.mean([r["chance_top1"] for r in rows])),
            "chance_top3": float(np.mean([r["chance_top3"] for r in rows])),
            "top1": float(np.mean([r["hit_top1"] for r in rows])),
            "top3": float(np.mean([r["hit_top3"] for r in rows])),
            "mrr": float(np.mean([r["mrr"] for r in rows])),
        }

    by_mode_role = defaultdict(list)
    by_model_mode_role = defaultdict(list)
    for e in spliced:
        by_mode_role[f"{e['cot_mode']}__{e['role']}"].append(e)
        by_model_mode_role[f"{e['judge_alias']}__{e['cot_mode']}__{e['role']}"].append(e)

    # Check A->A->A prefill-seam placebos: can judges spot the artificial prefill cut k?!
    placebo_by_mr = defaultdict(list)
    for e in placebos:
        placebo_by_mr[f"{e['cot_mode']}__{e['role']}"].append(e)

    return {
        "n_stories": len(stories_by_id),
        "n_evals": len(evals),
        "parse_failures": sum(1 for e in evals if e["top3"] is None),
        "spliced_by_mode_role": {k: _agg(v) for k, v in sorted(by_mode_role.items())},
        "spliced_by_model_mode_role": {k: _agg(v) for k, v in sorted(by_model_mode_role.items())},
        "placebo_seam_check": {k: _agg(v) for k, v in sorted(placebo_by_mr.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run True Single-Turn Midfill experiment.")
    parser.add_argument("stage", choices=["generate", "judge", "analyze", "all"])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cot-modes", nargs="+", default=["off", "on"], choices=["off", "on"])
    args = parser.parse_args()

    stories_path = PROJECT_ROOT / "data" / "midfill_stories.jsonl"
    evals_path = PROJECT_ROOT / "data" / "midfill_evals.jsonl"
    summary_path = PROJECT_ROOT / "results" / "midfill_summary.json"

    if args.stage in ("generate", "all"):
        run_midfill_generation_batch(stories_path, max_workers=args.workers, limit=args.limit)

    if args.stage in ("judge", "all"):
        run_midfill_judging_batch(
            stories_path, evals_path, cot_modes=tuple(args.cot_modes), max_workers=args.workers
        )

    if args.stage in ("analyze", "all"):
        stories = {s["story_id"]: s for s in load_jsonl(stories_path)}
        evals = load_jsonl(evals_path)
        summary = summarize_midfill(evals, stories)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
