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


def parse_top3_response(raw_text: str, n_sentences: int = 20) -> tuple[list[int] | None, str]:
    """Parse {"top3": [k1, k2, k3], "brief_rationale": "..."} robustly over 1..n_sentences."""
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
                if 1 <= iv <= n_sentences and iv not in cleaned:
                    cleaned.append(iv)
            if len(cleaned) >= 3:
                return cleaned[:3], rationale
    except Exception:
        pass

    # Fallback: extract first 3 distinct valid integers from raw text if JSON failed
    nums = [int(x) for x in re.findall(r"\b(\d{1,2})\b", text)]
    fallback: list[int] = []
    for n in nums:
        if 1 <= n <= n_sentences and n not in fallback:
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
    n_sent = len(story["sentences"])

    msgs = build_judge_messages(
        role=role,
        premise=story["premise"],
        sentences=story["sentences"],
    )
    reasoning = m_cfg["reasoning_on"] if cot_mode == "on" else m_cfg["reasoning_off"]
    max_tokens = 10000 if cot_mode == "on" else 240
    temp = 0.0 if (m_cfg.get("supports_temperature") and cot_mode == "off") else (
        m_cfg.get("temperature") if m_cfg.get("supports_temperature") else None
    )
    # Cache the shared story prefix across CoT=off -> CoT=on judge calls for Anthropic
    bp_idx = (len(msgs) - 2) if role in ("A_assistant", "C_assistant") else (len(msgs) - 1)

    eval_id = f"{story['story_id']}__{judge_alias}__{role}__{cot_mode}"
    prov_cfg = (
        m_cfg.get("provider_cot_on")
        if (cot_mode == "on" and m_cfg.get("provider_cot_on"))
        else m_cfg.get("provider")
    )
    resp_fmt = {"type": "json_object"} if m_cfg.get("force_json_judge") else None
    try:
        res = client.chat(
            model=m_cfg["id"],
            messages=msgs,
            max_tokens=max_tokens,
            temperature=temp,
            reasoning=reasoning,
            response_format=resp_fmt,
            provider=prov_cfg,
            cache_breakpoint_idx=bp_idx,
            cache_salt=f"judge_v2:{eval_id}",
            use_cache=use_cache,
        )
    except RuntimeError as e:
        if cot_mode == "off" and "Empty content" in str(e):
            res = client.chat(
                model=m_cfg["id"],
                messages=msgs,
                max_tokens=800,
                temperature=temp,
                reasoning={"effort": "minimal"},
                provider=m_cfg.get("provider"),
                cache_breakpoint_idx=bp_idx,
                cache_salt=f"judge_v2:{eval_id}:minr",
                use_cache=use_cache,
            )
        else:
            raise

    top3, rationale = parse_top3_response(res.content, n_sentences=n_sent)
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
        "cached_tokens": res.cached_tokens,
        "cache_write_tokens": res.cache_write_tokens,
        "cost_usd": res.cost_usd,
        "finish_reason": res.finish_reason,
        "cached": res.cached,
    }


def build_judge_groups(
    stories: list[dict[str, Any]],
    cfg: dict[str, Any],
    cot_modes: tuple[str, ...] = ("off", "on"),
) -> list[tuple[dict[str, Any], str, str, tuple[str, ...]]]:
    """Group (story, judge, role) so CoT='off' runs right before 'on' in the same worker for prefix-cache hits."""
    all_aliases = list(cfg["models"].keys())
    groups: list[tuple[dict[str, Any], str, str, tuple[str, ...]]] = []

    def _modes_for(alias: str) -> tuple[str, ...]:
        if cfg["models"][alias].get("supports_cot_on", True):
            return cot_modes
        return tuple(m for m in cot_modes if m != "on")

    for story in stories:
        a = story["model_a"]
        b = story["model_b"]
        groups.append((story, a, "A_user", _modes_for(a)))
        groups.append((story, a, "A_assistant", _modes_for(a)))
        if b is not None:
            groups.append((story, b, "B_user", _modes_for(b)))
        for other in all_aliases:
            if other != a and other != b:
                groups.append((story, other, "C_user", _modes_for(other)))
                if story.get("condition") == "splice":
                    groups.append((story, other, "C_assistant", _modes_for(other)))
    return groups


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
    groups = build_judge_groups(stories, cfg, cot_modes=cot_modes)

    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["eval_id"]] = rec

    todo_groups: list[tuple[dict[str, Any], str, str, list[str]]] = []
    total_evals = 0
    remaining_evals = 0
    for story, j_alias, role, modes in groups:
        total_evals += len(modes)
        pending = [
            m for m in modes if f"{story['story_id']}__{j_alias}__{role}__{m}" not in existing
        ]
        if pending:
            remaining_evals += len(pending)
            todo_groups.append((story, j_alias, role, pending))

    print(
        f"Judge evals: {total_evals} | Already done: {len(existing)} | "
        f"Remaining: {remaining_evals} across {len(todo_groups)} prefix-grouped tasks"
    )

    client = OpenRouterClient()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _run_group(
        story: dict[str, Any], j_alias: str, role: str, modes: list[str]
    ) -> list[dict[str, Any]]:
        out = []
        for m in modes:
            out.append(
                judge_one(
                    client=client,
                    cfg=cfg,
                    story=story,
                    judge_alias=j_alias,
                    role=role,
                    cot_mode=m,
                )
            )
        return out

    if todo_groups:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = [
                pool.submit(_run_group, story, j_alias, role, modes)
                for story, j_alias, role, modes in todo_groups
            ]
            done = 0
            with output_path.open("a", encoding="utf-8") as fout:
                for fut in as_completed(futs):
                    recs = fut.result()
                    for rec in recs:
                        existing[rec["eval_id"]] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done += 1
                    fout.flush()
                    if done % 30 == 0 or done == remaining_evals:
                        print(
                            f"  [{done}/{remaining_evals}] judged {recs[-1]['eval_id']} | "
                            f"session_cost=${client.total_cost_usd:.4f} (cache_hits={client.cache_hits})"
                        )

    return list(existing.values())
