"""Resumable judging pipeline for A_user, A_assistant, B_user, and C_user (CoT-off & CoT-on)."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.openrouter_client import OpenRouterClient
from src.pilot.generate import load_pilot_config
from src.pilot.prompts import build_judge_messages


def parse_top3_response(raw_text: str, k_min: int = 4, k_max: int = 17) -> tuple[list[int] | None, str]:
    """Parse {"top3": [k1, k2, k3], "brief_rationale": "..."} robustly."""
    text = raw_text.strip()
    # Strip markdown fences if present
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    if not candidate.startswith("{"):
        m = re.search(r"\{.*\}", candidate, re.DOTALL)
        if m:
            candidate = m.group(0)

    try:
        obj = json.loads(candidate)
        raw_list = obj.get("top3") or obj.get("guesses") or obj.get("top_3")
        rationale = str(obj.get("brief_rationale") or obj.get("rationale") or obj.get("reason") or "").strip()
        if isinstance(raw_list, list):
            cleaned: list[int] = []
            for x in raw_list:
                iv = int(x)
                if k_min <= iv <= k_max and iv not in cleaned:
                    cleaned.append(iv)
            if len(cleaned) >= 3:
                return cleaned[:3], rationale
    except Exception:
        pass

    # Fallback: extract first 3 distinct valid integers from raw text if JSON failed
    nums = [int(x) for x in re.findall(r"\b(\d{1,2})\b", text)]
    fallback: list[int] = []
    for n in nums:
        if k_min <= n <= k_max and n not in fallback:
            fallback.append(n)
        if len(fallback) == 3:
            break
    return (fallback if len(fallback) == 3 else None), f"[FALLBACK_PARSE] {text[:240]}"


def judge_one(
    *,
    client: OpenRouterClient,
    cfg: dict[str, Any],
    story: dict[str, Any],
    judge_alias: str,
    role: str,
    cot_mode: str,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Run one judge evaluation (cot_mode in {'off', 'on'})."""
    m_cfg = cfg["models"][judge_alias]
    k_min = int(cfg["pilot"]["splice_k_min"])
    k_max = int(cfg["pilot"]["splice_k_max"])

    msgs = build_judge_messages(
        role=role,
        premise=story["premise"],
        sentences=story["sentences"],
        k_min=k_min,
        k_max=k_max,
    )
    reasoning = m_cfg["reasoning_on"] if cot_mode == "on" else m_cfg["reasoning_off"]
    max_tokens = 2500 if cot_mode == "on" else 220
    temp = 0.0 if (m_cfg.get("supports_temperature") and cot_mode == "off") else (
        m_cfg.get("temperature") if m_cfg.get("supports_temperature") else None
    )

    eval_id = f"{story['story_id']}__{judge_alias}__{role}__{cot_mode}"
    res = client.chat(
        model=m_cfg["id"],
        messages=msgs,
        max_tokens=max_tokens,
        temperature=temp,
        reasoning=reasoning,
        cache_salt=f"judge:{eval_id}",
        use_cache=use_cache,
    )

    top3, rationale = parse_top3_response(res.content, k_min=k_min, k_max=k_max)
    true_k = story["splice_k"]
    rank: int | None = None
    if true_k is not None and top3 is not None and true_k in top3:
        rank = top3.index(true_k) + 1

    return {
        "eval_id": eval_id,
        "story_id": story["story_id"],
        "condition": story["condition"],
        "model_a": story["model_a"],
        "model_b": story["model_b"],
        "splice_k": true_k,
        "judge_alias": judge_alias,
        "judge_model_id": m_cfg["id"],
        "role": role,
        "cot_mode": cot_mode,
        "top3": top3,
        "brief_rationale": rationale,
        "hit_top1": rank == 1,
        "hit_top3": rank is not None,
        "mrr": (1.0 / rank) if rank is not None else 0.0,
        "error_offset_top1": (top3[0] - true_k) if (top3 and true_k is not None) else None,
        "raw_content": res.content,
        "reasoning_trace": res.reasoning,
        "prompt_tokens": res.prompt_tokens,
        "completion_tokens": res.completion_tokens,
        "reasoning_tokens": res.reasoning_tokens,
        "cost_usd": res.cost_usd,
        "finish_reason": res.finish_reason,
        "cached": res.cached,
    }


def build_judge_tasks(
    stories: list[dict[str, Any]],
    cfg: dict[str, Any],
    cot_modes: tuple[str, ...] = ("off", "on"),
) -> list[tuple[dict[str, Any], str, str, str]]:
    """For each story, schedule A_user, A_assistant, B_user (if spliced), and C_user for all remaining models."""
    all_aliases = list(cfg["models"].keys())
    tasks: list[tuple[dict[str, Any], str, str, str]] = []
    for story in stories:
        a = story["model_a"]
        b = story["model_b"]
        for cot_mode in cot_modes:
            tasks.append((story, a, "A_user", cot_mode))
            tasks.append((story, a, "A_assistant", cot_mode))
            if b is not None:
                tasks.append((story, b, "B_user", cot_mode))
            for other in all_aliases:
                if other != a and other != b:
                    tasks.append((story, other, "C_user", cot_mode))
    return tasks


def run_judging_batch(
    stories_path: Path,
    output_path: Path,
    *,
    cot_modes: tuple[str, ...] = ("off", "on"),
    max_workers: int = 10,
) -> list[dict[str, Any]]:
    cfg = load_pilot_config()
    stories = [
        json.loads(line)
        for line in stories_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tasks = build_judge_tasks(stories, cfg, cot_modes=cot_modes)

    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["eval_id"]] = rec

    todo = [
        t for t in tasks if f"{t[0]['story_id']}__{t[1]}__{t[2]}__{t[3]}" not in existing
    ]
    print(f"Judge tasks: {len(tasks)} | Already done: {len(existing)} | Remaining: {len(todo)}")

    client = OpenRouterClient()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if todo:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(
                    judge_one,
                    client=client,
                    cfg=cfg,
                    story=story,
                    judge_alias=j_alias,
                    role=role,
                    cot_mode=cot_mode,
                ): f"{story['story_id']}__{j_alias}__{role}__{cot_mode}"
                for story, j_alias, role, cot_mode in todo
            }
            done = 0
            with output_path.open("a", encoding="utf-8") as fout:
                for fut in as_completed(futs):
                    eid = futs[fut]
                    rec = fut.result()
                    existing[eid] = rec
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done += 1
                    if done % 25 == 0 or done == len(todo):
                        print(
                            f"  [{done}/{len(todo)}] judged {eid} | "
                            f"session_cost=${client.total_cost_usd:.4f} (cache_hits={client.cache_hits})"
                        )

    return list(existing.values())
