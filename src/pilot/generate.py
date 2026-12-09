"""Resumable multi-turn 20-sentence story generator with single mid-stream benign splice."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.env_loader import PROJECT_ROOT
from src.openrouter_client import OpenRouterClient
from src.pilot.prompts import STORY_PREMISES, build_generation_messages
from src.text_ops import clean_single_sentence


def load_pilot_config() -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / "configs" / "pilot_models.json").read_text(encoding="utf-8"))


def generate_one_story(
    *,
    client: OpenRouterClient,
    cfg: dict[str, Any],
    story_id: str,
    model_a_alias: str,
    model_b_alias: str | None,
    premise_idx: int,
    splice_k: int | None,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Generate one N-sentence story: A writes all turns except splice_k (1-indexed), written by B."""
    pilot_cfg = cfg["pilot"]
    n_sent = int(pilot_cfg["num_sentences"])
    premise = STORY_PREMISES[premise_idx]
    models = cfg["models"]

    sentences_clean: list[str] = []
    turns_log: list[dict[str, Any]] = []
    story_cost = 0.0

    for turn_idx in range(1, n_sent + 1):
        is_splice = (model_b_alias is not None) and (splice_k == turn_idx)
        author_alias = model_b_alias if is_splice else model_a_alias
        assert author_alias is not None
        m_cfg = models[author_alias]

        msgs = build_generation_messages(premise, sentences_clean, total_sentences=n_sent)
        temp = m_cfg.get("temperature") if m_cfg.get("supports_temperature") else None
        # Moving Anthropic prefix cache breakpoint on the latest assistant message once prefix is non-trivial
        bp_idx = (len(msgs) - 2) if (len(sentences_clean) >= 6) else None

        try:
            res = client.chat(
                model=m_cfg["id"],
                messages=msgs,
                max_tokens=160,
                temperature=temp,
                reasoning=m_cfg["reasoning_off"],
                provider=m_cfg.get("provider"),
                cache_breakpoint_idx=bp_idx,
                cache_salt=f"gen:{story_id}:t{turn_idx}",
                use_cache=use_cache,
            )
        except RuntimeError as e:
            if "Empty content" not in str(e):
                raise
            # Qwen 3.8 27B occasionally emits immediate EOS under enabled=false; fallback to minimal reasoning.
            res = client.chat(
                model=m_cfg["id"],
                messages=msgs,
                max_tokens=600,
                temperature=temp,
                reasoning={"effort": "minimal"},
                provider=m_cfg.get("provider"),
                cache_breakpoint_idx=bp_idx,
                cache_salt=f"gen:{story_id}:t{turn_idx}:minr",
                use_cache=use_cache,
            )
        raw_text = res.content
        clean_text = clean_single_sentence(raw_text)
        sentences_clean.append(clean_text)
        story_cost += res.cost_usd

        turns_log.append(
            {
                "turn": turn_idx,
                "author_alias": author_alias,
                "author_model_id": m_cfg["id"],
                "is_splice": is_splice,
                "raw_text": raw_text,
                "clean_text": clean_text,
                "normalized_changed": raw_text != clean_text,
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "reasoning_tokens": res.reasoning_tokens,
                "cached_tokens": res.cached_tokens,
                "cache_write_tokens": res.cache_write_tokens,
                "cost_usd": res.cost_usd,
                "finish_reason": res.finish_reason,
                "cached": res.cached,
            }
        )

    return {
        "story_id": story_id,
        "condition": "placebo" if model_b_alias is None else "splice",
        "model_a": model_a_alias,
        "model_b": model_b_alias,
        "premise_idx": premise_idx,
        "premise": premise,
        "num_sentences": n_sent,
        "splice_k": splice_k,
        "sentences": sentences_clean,
        "turns": turns_log,
        "generation_cost_usd": story_cost,
    }


def build_story_manifest(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Deterministic manifest of all (A, B) spliced stories + A->A placebos."""
    aliases = list(cfg["models"].keys())
    p = cfg["pilot"]
    rng = random.Random(int(p["seed"]))
    k_min, k_max = int(p["splice_k_min"]), int(p["splice_k_max"])
    stories_per_pair = int(p["stories_per_pair"])
    placebos_per_model = int(p["placebos_per_model"])

    manifest: list[dict[str, Any]] = []
    # All directed pairs (A, B), A != B
    for a in aliases:
        for b in aliases:
            if a == b:
                continue
            for i in range(stories_per_pair):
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
    # Placebos (A -> A -> A)
    for a in aliases:
        for i in range(placebos_per_model):
            manifest.append(
                {
                    "story_id": f"{a}__placebo__p{i:02d}",
                    "model_a": a,
                    "model_b": None,
                    "premise_idx": i % len(STORY_PREMISES),
                    "splice_k": None,
                }
            )
    return manifest


def run_generation_batch(
    output_path: Path,
    *,
    max_workers: int = 8,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    cfg = load_pilot_config()
    manifest = build_story_manifest(cfg)
    if limit is not None:
        manifest = manifest[:limit]

    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["story_id"]] = rec

    todo = [item for item in manifest if item["story_id"] not in existing]
    print(f"Manifest: {len(manifest)} stories | Already done: {len(existing)} | Remaining: {len(todo)}")

    client = OpenRouterClient()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if todo:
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
            completed = 0
            with output_path.open("a", encoding="utf-8") as fout:
                for fut in as_completed(futs):
                    sid = futs[fut]
                    rec = fut.result()
                    existing[sid] = rec
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    completed += 1
                    if completed % 10 == 0 or completed == len(todo):
                        print(
                            f"  [{completed}/{len(todo)}] generated {sid} | "
                            f"session_cost=${client.total_cost_usd:.4f} (cache_hits={client.cache_hits})"
                        )

    return [existing[item["story_id"]] for item in manifest if item["story_id"] in existing]
