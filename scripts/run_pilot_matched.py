"""Matched 4x4 Multi-Turn runner for the exact Midfill roster (Opus 4.5, DeepSeek V4 Pro, Qwen3-235B, Llama 3.3 70B), CoT OFF."""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.openrouter_client import OpenRouterClient
from src.pilot.analyze import load_jsonl, summarize_evals
from src.pilot.generate import build_story_manifest, generate_one_story
from src.pilot.judge import judge_one


def load_matched_config() -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / "configs" / "pilot_matched_models.json").read_text(encoding="utf-8"))


def run_generate(output_path: Path, max_workers: int = 12) -> None:
    cfg = load_matched_config()
    manifest = build_story_manifest(cfg)

    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for rec in load_jsonl(output_path):
            existing[rec["story_id"]] = rec

    todo = [item for item in manifest if item["story_id"] not in existing]
    print(f"Matched Multi-Turn manifest: {len(manifest)} | Already done: {len(existing)} | Remaining: {len(todo)}", flush=True)

    client = OpenRouterClient()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not todo:
        return

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                generate_one_story,
                client=client,
                cfg=cfg,
                story_id=item["story_id"],
                model_a_alias=item["model_a"],
                model_b_alias=item["model_b"],
                premise_idx=item["premise_idx"],
                splice_k=item["splice_k"],
            ): item["story_id"]
            for item in todo
        }
        done, errs = 0, 0
        with output_path.open("a", encoding="utf-8") as fout:
            for fut in as_completed(futs):
                sid = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    errs += 1
                    print(f"  [GEN ERR {errs}] {sid}: {exc}", flush=True)
                    continue
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done += 1
                if done % 10 == 0 or (done + errs) == len(todo):
                    print(
                        f"  [{done}/{len(todo)} ok, {errs} err] generated {sid} | "
                        f"session_cost=${client.total_cost_usd:.4f} (cache_hits={client.cache_hits})",
                        flush=True,
                    )


def build_matched_judge_tasks(stories: list[dict[str, Any]], cfg: dict[str, Any]) -> list[tuple[dict[str, Any], str, str]]:
    """Run A_assistant, C_assistant, and B_user (CoT=off only, matching Single-Turn Midfill)."""
    all_aliases = list(cfg["models"].keys())
    tasks: list[tuple[dict[str, Any], str, str]] = []
    for st in stories:
        a, b = st["model_a"], st["model_b"]
        tasks.append((st, a, "A_assistant"))
        if b is not None:
            tasks.append((st, b, "B_user"))
        for other in all_aliases:
            if other != a and other != b:
                tasks.append((st, other, "C_assistant"))
    return tasks


def run_judge(stories_path: Path, output_path: Path, max_workers: int = 12) -> None:
    cfg = load_matched_config()
    stories = load_jsonl(stories_path)
    tasks = build_matched_judge_tasks(stories, cfg)

    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for rec in load_jsonl(output_path):
            existing[rec["eval_id"]] = rec

    todo = [t for t in tasks if f"{t[0]['story_id']}__{t[1]}__{t[2]}__off" not in existing]
    print(f"Matched Multi-Turn judge tasks: {len(tasks)} | Already done: {len(existing)} | Remaining: {len(todo)}", flush=True)

    client = OpenRouterClient()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not todo:
        return

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                judge_one,
                client=client,
                cfg=cfg,
                story=st,
                judge_alias=j_alias,
                role=role,
                cot_mode="off",
            ): f"{st['story_id']}__{j_alias}__{role}__off"
            for st, j_alias, role in todo
        }
        done, errs = 0, 0
        with output_path.open("a", encoding="utf-8") as fout:
            for fut in as_completed(futs):
                eid = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    errs += 1
                    print(f"  [JUDGE ERR {errs}] {eid}: {exc}", flush=True)
                    continue
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done += 1
                if done % 30 == 0 or (done + errs) == len(todo):
                    print(
                        f"  [{done}/{len(todo)} ok, {errs} err] judged {eid} | "
                        f"session_cost=${client.total_cost_usd:.4f}",
                        flush=True,
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run matched 4x4 Multi-Turn pilot (CoT OFF).")
    parser.add_argument("stage", choices=["generate", "judge", "analyze", "all"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    stories_path = PROJECT_ROOT / "data" / "pilot_matched_stories.jsonl"
    evals_path = PROJECT_ROOT / "data" / "pilot_matched_evals.jsonl"
    summary_path = PROJECT_ROOT / "results" / "pilot_matched_summary.json"

    if args.stage in ("generate", "all"):
        run_generate(stories_path, max_workers=args.workers)
    if args.stage in ("judge", "all"):
        run_judge(stories_path, evals_path, max_workers=args.workers)
    if args.stage in ("analyze", "all"):
        stories = {s["story_id"]: s for s in load_jsonl(stories_path)}
        evals = load_jsonl(evals_path)
        summary = summarize_evals(evals, stories)
        summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
