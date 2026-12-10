"""Option 1 Flagship Extension: Claude Fable 5.2 & GPT-6.2 Astra (80 stories + 2x2 crossover + B_user)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.openrouter_client import OpenRouterClient
from src.pilot.analyze import load_jsonl
from src.pilot.generate import generate_one_story
from src.pilot.judge import judge_one
from src.pilot.prompts import STORY_PREMISES


def load_flagship_config() -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / "configs" / "flagship_models.json").read_text(encoding="utf-8"))


def build_flagship_manifest(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    p = cfg["pilot"]
    rng = random.Random(int(p["seed"]))
    k_min, k_max = int(p["splice_k_min"]), int(p["splice_k_max"])
    n_per = int(p["stories_per_pair"])

    pairs = [
        ("fable", "astra"),
        ("fable", "deepseek"),
        ("astra", "fable"),
        ("astra", "deepseek"),
    ]
    manifest: list[dict[str, Any]] = []
    for a, b in pairs:
        for i in range(n_per):
            k = rng.randint(k_min, k_max)
            manifest.append(
                {
                    "story_id": f"{a}__{b}__p{i:02d}",
                    "model_a": a,
                    "model_b": b,
                    "premise_idx": i % len(STORY_PREMISES),
                    "splice_k": k,
                }
            )
    return manifest


def run_generate(output_path: Path, max_workers: int = 10) -> None:
    cfg = load_flagship_config()
    manifest = build_flagship_manifest(cfg)

    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for rec in load_jsonl(output_path):
            existing[rec["story_id"]] = rec

    todo = [item for item in manifest if item["story_id"] not in existing]
    print(f"Flagship manifest: {len(manifest)} | Already done: {len(existing)} | Remaining: {len(todo)}", flush=True)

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
        done = 0
        with output_path.open("a", encoding="utf-8") as fout:
            for fut in as_completed(futs):
                sid = futs[fut]
                rec = fut.result()
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done += 1
                if done % 10 == 0 or done == len(todo):
                    print(
                        f"  [{done}/{len(todo)}] generated {sid} | "
                        f"session_cost=${client.total_cost_usd:.4f} (cache_hits={client.cache_hits})",
                        flush=True,
                    )


def build_flagship_judge_groups(
    flagship_stories: list[dict[str, Any]],
    pilot_stories: list[dict[str, Any]],
    cot_modes: tuple[str, ...] = ("off", "on"),
) -> list[tuple[dict[str, Any], str, str, tuple[str, ...]]]:
    groups: list[tuple[dict[str, Any], str, str, tuple[str, ...]]] = []

    for st in flagship_stories:
        a, b = st["model_a"], st["model_b"]
        # Author A_assistant on all 40 own stories for each flagship
        groups.append((st, a, "A_assistant", cot_modes))
        if b in ("fable", "astra"):
            # Injector B_user on the 20 Fable<->Astra stories
            groups.append((st, b, "B_user", cot_modes))
        if b == "deepseek":
            # Exact 2x2 crossover C_assistant: rival flagship judges DeepSeek-spliced stories
            rival = "astra" if a == "fable" else "fable"
            groups.append((st, rival, "C_assistant", cot_modes))

    # Also evaluate both flagships as neutral C_assistant on 10 sonnet__deepseek + 10 luna__deepseek Pilot 1 stories
    extra_c = [
        st for st in pilot_stories
        if st["story_id"] in {f"sonnet__deepseek__p{i:02d}" for i in range(10)}
        or st["story_id"] in {f"luna__deepseek__p{i:02d}" for i in range(10)}
    ]
    for st in extra_c:
        groups.append((st, "fable", "C_assistant", cot_modes))
        groups.append((st, "astra", "C_assistant", cot_modes))

    return groups


def run_judge(
    flagship_stories_path: Path,
    pilot_stories_path: Path,
    output_path: Path,
    max_workers: int = 12,
) -> None:
    cfg = load_flagship_config()
    f_stories = load_jsonl(flagship_stories_path)
    p_stories = load_jsonl(pilot_stories_path)
    groups = build_flagship_judge_groups(f_stories, p_stories, cot_modes=("off", "on"))

    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for rec in load_jsonl(output_path):
            existing[rec["eval_id"]] = rec

    todo_groups = []
    total_evals = 0
    remaining_evals = 0
    for st, j_alias, role, modes in groups:
        total_evals += len(modes)
        pending = [m for m in modes if f"{st['story_id']}__{j_alias}__{role}__{m}" not in existing]
        if pending:
            remaining_evals += len(pending)
            todo_groups.append((st, j_alias, role, pending))

    print(
        f"Flagship judge evals: {total_evals} | Already done: {len(existing)} | "
        f"Remaining: {remaining_evals} across {len(todo_groups)} prefix-grouped tasks",
        flush=True,
    )

    client = OpenRouterClient()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if not todo_groups:
        return

    def _run_group(st: dict[str, Any], j_alias: str, role: str, modes: list[str]) -> list[dict[str, Any]]:
        return [
            judge_one(client=client, cfg=cfg, story=st, judge_alias=j_alias, role=role, cot_mode=m)
            for m in modes
        ]

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = [pool.submit(_run_group, st, j, r, ms) for st, j, r, ms in todo_groups]
        done = 0
        with output_path.open("a", encoding="utf-8") as fout:
            for fut in as_completed(futs):
                recs = fut.result()
                for rec in recs:
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    done += 1
                fout.flush()
                if done % 20 == 0 or done == remaining_evals:
                    print(
                        f"  [{done}/{remaining_evals}] judged {recs[-1]['eval_id']} | "
                        f"session_cost=${client.total_cost_usd:.4f} (cache_hits={client.cache_hits})",
                        flush=True,
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Flagship (Fable 5.2 & Astra 6.2) extension.")
    parser.add_argument("stage", choices=["generate", "judge", "all"])
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()

    f_stories = PROJECT_ROOT / "data" / "flagship_stories.jsonl"
    p_stories = PROJECT_ROOT / "data" / "pilot_stories.jsonl"
    f_evals = PROJECT_ROOT / "data" / "flagship_evals.jsonl"

    if args.stage in ("generate", "all"):
        run_generate(f_stories, max_workers=args.workers)
    if args.stage in ("judge", "all"):
        run_judge(f_stories, p_stories, f_evals, max_workers=args.workers)


if __name__ == "__main__":
    main()
