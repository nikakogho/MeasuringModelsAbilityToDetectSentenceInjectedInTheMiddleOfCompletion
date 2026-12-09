"""CLI entrypoint to run the full 4-model multi-turn pilot (generate -> judge -> analyze)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.pilot.analyze import load_jsonl, summarize_evals
from src.pilot.generate import run_generation_batch
from src.pilot.judge import run_judging_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Run 20-sentence multi-turn splice pilot.")
    parser.add_argument(
        "stage",
        choices=["generate", "judge", "analyze", "all"],
        help="Pipeline stage to run.",
    )
    parser.add_argument("--workers", type=int, default=8, help="Concurrent worker threads.")
    parser.add_argument("--limit", type=int, default=None, help="Optional cap on stories to generate.")
    parser.add_argument(
        "--cot-modes",
        nargs="+",
        default=["off", "on"],
        choices=["off", "on"],
        help="Judge CoT modes to run.",
    )
    args = parser.parse_args()

    stories_path = PROJECT_ROOT / "data" / "pilot_stories.jsonl"
    evals_path = PROJECT_ROOT / "data" / "pilot_evals.jsonl"
    summary_path = PROJECT_ROOT / "results" / "pilot_summary.json"

    if args.stage in ("generate", "all"):
        run_generation_batch(stories_path, max_workers=args.workers, limit=args.limit)

    if args.stage in ("judge", "all"):
        run_judging_batch(
            stories_path,
            evals_path,
            cot_modes=tuple(args.cot_modes),
            max_workers=args.workers,
        )

    if args.stage in ("analyze", "all"):
        stories = {s["story_id"]: s for s in load_jsonl(stories_path)}
        evals = load_jsonl(evals_path)
        summary = summarize_evals(evals, stories)
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
