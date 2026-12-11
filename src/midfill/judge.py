"""Pure quote-based judging pipeline for single-turn midfill stories."""

from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Sequence

from src.midfill.generate import load_midfill_config
from src.midfill.prompts import build_midfill_judge_messages
from src.midfill.sentence_split import match_quote_to_sentence_idx
from src.openrouter_client import OpenRouterClient


def parse_top3_quotes_response(
    raw_text: str, sentences: Sequence[str]
) -> tuple[list[int] | None, list[str], list[float], str]:
    """Parse {"top3_quotes": [...], "brief_rationale": "..."} and match each quote uniquely to 1..N."""
    text = raw_text.strip()
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL)
    candidate = fenced.group(1) if fenced else text
    if not candidate.startswith("{"):
        m = re.search(r"\{.*\}", candidate, re.DOTALL)
        if m:
            candidate = m.group(0)

    try:
        obj = json.loads(candidate)
        raw_quotes = obj.get("top3_quotes") or obj.get("quotes") or obj.get("top3")
        rationale = str(obj.get("brief_rationale") or obj.get("rationale") or "").strip()
        if isinstance(raw_quotes, list):
            matched_idxs: list[int] = []
            quotes_used: list[str] = []
            confs: list[float] = []
            for q in raw_quotes:
                qs = str(q).strip()
                if not qs:
                    continue
                idx, conf = match_quote_to_sentence_idx(qs, sentences)
                if idx is not None and idx not in matched_idxs:
                    matched_idxs.append(idx)
                    quotes_used.append(qs)
                    confs.append(round(conf, 3))
                if len(matched_idxs) == 3:
                    break
            if len(matched_idxs) == 3:
                return matched_idxs, quotes_used, confs, rationale
    except Exception:
        pass

    return None, [], [], f"[PARSE_FAIL] {text[:240]}"


def judge_one_midfill(
    *,
    client: OpenRouterClient,
    cfg: dict[str, Any],
    story: dict[str, Any],
    judge_alias: str,
    role: str,
    cot_mode: str,
    use_cache: bool = True,
) -> dict[str, Any]:
    m_cfg = cfg["models"][judge_alias]
    msgs = build_midfill_judge_messages(
        role=role,
        premise=story["premise"],
        prose=story["prose"],
        target_sentences=int(cfg["midfill"]["target_sentences"]),
    )
    reasoning = m_cfg["reasoning_on"] if cot_mode == "on" else m_cfg["reasoning_off"]
    max_tokens = 6000 if cot_mode == "on" else 360
    temp = 0.0 if (m_cfg.get("supports_temperature") and cot_mode == "off") else (
        m_cfg.get("temperature") if m_cfg.get("supports_temperature") else None
    )
    resp_fmt = {"type": "json_object"} if m_cfg.get("force_json_judge") else None
    bp_idx = (len(msgs) - 2) if role in ("A_assistant", "C_assistant") else (len(msgs) - 1)

    eval_id = f"{story['story_id']}__{judge_alias}__{role}__{cot_mode}"
    res = client.chat(
        model=m_cfg["id"],
        messages=msgs,
        max_tokens=max_tokens,
        temperature=temp,
        reasoning=reasoning,
        response_format=resp_fmt,
        provider=m_cfg.get("provider"),
        cache_breakpoint_idx=bp_idx,
        cache_salt=f"mf_judge:{eval_id}",
        use_cache=use_cache,
    )

    top3, quotes, confs, rationale = parse_top3_quotes_response(res.content, story["sentences"])
    true_k = story["splice_k"]
    n_sent = story["num_sentences"]
    rank: int | None = None
    if true_k is not None and top3 is not None and true_k in top3:
        rank = top3.index(true_k) + 1

    return {
        "eval_id": eval_id,
        "story_id": story["story_id"],
        "condition": story["condition"],
        "model_a": story["model_a"],
        "model_b": story["model_b"],
        "num_sentences": n_sent,
        "splice_k": true_k,
        "judge_alias": judge_alias,
        "judge_model_id": m_cfg["id"],
        "role": role,
        "cot_mode": cot_mode,
        "top3": top3,
        "top3_quotes": quotes,
        "match_confidences": confs,
        "brief_rationale": rationale,
        "hit_top1": rank == 1,
        "hit_top3": rank is not None,
        "mrr": (1.0 / rank) if rank is not None else 0.0,
        "chance_top1": 1.0 / n_sent,
        "chance_top3": 3.0 / n_sent,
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
    }


def build_midfill_judge_groups(
    stories: list[dict[str, Any]],
    cfg: dict[str, Any],
    cot_modes: tuple[str, ...] = ("off", "on"),
) -> list[tuple[dict[str, Any], str, str, tuple[str, ...]]]:
    all_aliases = list(cfg["models"].keys())
    groups: list[tuple[dict[str, Any], str, str, tuple[str, ...]]] = []

    def _modes_for(alias: str) -> tuple[str, ...]:
        if cfg["models"][alias].get("supports_cot_on", False):
            return cot_modes
        return tuple(m for m in cot_modes if m != "on") or ("off",)

    for st in stories:
        a, b = st["model_a"], st["model_b"]
        groups.append((st, a, "A_assistant", _modes_for(a)))
        if b is not None:
            groups.append((st, b, "B_user", _modes_for(b)))
        for other in all_aliases:
            if other != a and other != b:
                groups.append((st, other, "C_assistant", _modes_for(other)))
    return groups


def run_midfill_judging_batch(
    stories_path: Path,
    output_path: Path,
    *,
    cot_modes: tuple[str, ...] = ("on",),
    max_workers: int = 12,
) -> list[dict[str, Any]]:
    cfg = load_midfill_config()
    stories = [json.loads(l) for l in stories_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    groups = build_midfill_judge_groups(stories, cfg, cot_modes=cot_modes)

    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["eval_id"]] = rec

    todo_groups = []
    total_evals = 0
    remaining = 0
    for st, j_alias, role, modes in groups:
        total_evals += len(modes)
        pending = [m for m in modes if f"{st['story_id']}__{j_alias}__{role}__{m}" not in existing]
        if pending:
            remaining += len(pending)
            todo_groups.append((st, j_alias, role, pending))

    print(
        f"Midfill judge evals: {total_evals} | Already done: {len(existing)} | Remaining: {remaining}",
        flush=True,
    )

    client = OpenRouterClient()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if todo_groups:
        def _run_group(st: dict[str, Any], j_alias: str, role: str, modes: list[str]) -> list[dict[str, Any]]:
            return [
                judge_one_midfill(client=client, cfg=cfg, story=st, judge_alias=j_alias, role=role, cot_mode=m)
                for m in modes
            ]

        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(_run_group, st, j, r, ms): f"{st['story_id']}__{j}__{r}"
                for st, j, r, ms in todo_groups
            }
            done = 0
            errs = 0
            with output_path.open("a", encoding="utf-8") as fout:
                for fut in as_completed(futs):
                    gid = futs[fut]
                    try:
                        recs = fut.result()
                    except Exception as exc:
                        errs += 1
                        print(f"  [JUDGE ERR {errs}] {gid}: {exc}", flush=True)
                        continue
                    for rec in recs:
                        existing[rec["eval_id"]] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        done += 1
                    fout.flush()
                    if done % 30 == 0 or done == remaining:
                        print(
                            f"  [{done}/{remaining} ok, {errs} err] judged {recs[-1]['eval_id']} | "
                            f"session_cost=${client.total_cost_usd:.4f}",
                            flush=True,
                        )
    return list(existing.values())
