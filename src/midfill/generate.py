"""Resumable single-turn midfill story generator (3-call prefill protocol + A->A->A seam placebos)."""

from __future__ import annotations

import json
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from src.env_loader import PROJECT_ROOT
from src.midfill.prompts import (
    MIDFILL_SYSTEM_PROMPT,
    build_deepseek_raw_prompt,
    build_llama3_raw_prompt,
    build_qwen_raw_prompt,
    midfill_user_prompt,
)
from src.midfill.sentence_split import is_complete_sentence, split_sentences
from src.openrouter_client import ChatResult, OpenRouterClient
from src.pilot.prompts import STORY_PREMISES
from src.text_ops import normalize_typography


def load_midfill_config() -> dict[str, Any]:
    return json.loads((PROJECT_ROOT / "configs" / "midfill_models.json").read_text(encoding="utf-8"))


def _call_model_prefill(
    *,
    client: OpenRouterClient,
    m_cfg: dict[str, Any],
    premise: str,
    prefix: str,
    max_tokens: int,
    target_sentences: int,
    cache_salt: str,
    use_cache: bool = True,
) -> ChatResult:
    """Generate full story (prefix='') or true mid-turn continuation from prefix."""
    mode = m_cfg["prefill_mode"]
    temp = m_cfg.get("temperature") if m_cfg.get("supports_temperature") else None

    if mode.startswith("completions_"):
        pref = (prefix.rstrip() + " ") if prefix.strip() else ""
        if mode == "completions_deepseek":
            raw_prompt = build_deepseek_raw_prompt(premise, prefix=pref, target_sentences=target_sentences)
        elif mode == "completions_qwen":
            raw_prompt = build_qwen_raw_prompt(premise, prefix=pref, target_sentences=target_sentences)
        elif mode == "completions_llama3":
            raw_prompt = build_llama3_raw_prompt(premise, prefix=pref, target_sentences=target_sentences)
        else:
            raise ValueError(f"Unknown completions prefill_mode: {mode}")
        return client.complete_raw(
            model=m_cfg["id"],
            prompt=raw_prompt,
            max_tokens=max_tokens,
            temperature=temp,
            provider=m_cfg.get("provider"),
            cache_salt=cache_salt,
            use_cache=use_cache,
        )

    msgs: list[dict[str, str]] = [
        {"role": "system", "content": MIDFILL_SYSTEM_PROMPT},
        {"role": "user", "content": midfill_user_prompt(premise, target_sentences=target_sentences)},
    ]
    if prefix.strip():
        # Anthropic rejects trailing whitespace in assistant prefill -> strip right side cleanly
        msgs.append({"role": "assistant", "content": prefix.rstrip()})

    return client.chat(
        model=m_cfg["id"],
        messages=msgs,
        max_tokens=max_tokens,
        temperature=temp,
        reasoning=m_cfg["reasoning_off"],
        provider=m_cfg.get("provider"),
        cache_salt=cache_salt,
        use_cache=use_cache,
    )


def generate_one_midfill_story(
    *,
    client: OpenRouterClient,
    cfg: dict[str, Any],
    story_id: str,
    model_a_alias: str,
    model_b_alias: str | None,
    premise_idx: int,
    target_k: int,
    use_cache: bool = True,
) -> dict[str, Any]:
    """Generate one single-turn midfill story: A(1..M) -> cut at k-1 -> B(k) -> A(k+1..N).
    When model_b_alias is None, runs identical A->A->A prefill-seam placebo using A for Step 2.
    """
    m_cfg = cfg["midfill"]
    target_n = int(m_cfg["target_sentences"])
    min_n = int(m_cfg["min_sentences"])
    min_tail = int(m_cfg["min_tail_sentences"])
    premise = STORY_PREMISES[premise_idx]
    models = cfg["models"]

    cfg_a = models[model_a_alias]
    step2_alias = model_b_alias if model_b_alias is not None else model_a_alias
    cfg_b = models[step2_alias]

    total_cost = 0.0

    # --- STEP 1: Initial full single-turn story by Model A ---
    orig_sents: list[str] = []
    r1: ChatResult | None = None
    for attempt in range(6):
        r1 = _call_model_prefill(
            client=client,
            m_cfg=cfg_a,
            premise=premise,
            prefix="",
            max_tokens=1600,
            target_sentences=target_n,
            cache_salt=f"mf_s1:{story_id}:a{attempt}",
            use_cache=use_cache,
        )
        total_cost += r1.cost_usd
        orig_sents = split_sentences(r1.content)
        if len(orig_sents) >= min_n:
            break
    assert r1 is not None
    if len(orig_sents) < 8:
        raise RuntimeError(f"Step 1 too short for {story_id}: got {len(orig_sents)} sentences")

    # Clamp splice position k safely inside interior [k_min .. min(k_max, len-4)]
    k_lo = int(m_cfg["k_min"])
    k_hi = min(int(m_cfg["k_max"]), len(orig_sents) - 4)
    k = max(k_lo, min(target_k, k_hi))
    prefix_sents = orig_sents[: k - 1]
    prefix_str = " ".join(prefix_sents)

    # --- STEP 2: Single-sentence prefill continuation by Model B (or A for placebo) ---
    s_k = ""
    r2: ChatResult | None = None
    for attempt in range(5):
        r2 = _call_model_prefill(
            client=client,
            m_cfg=cfg_b,
            premise=premise,
            prefix=prefix_str,
            max_tokens=180 if attempt == 0 else (300 if attempt == 1 else 450),
            target_sentences=target_n,
            cache_salt=f"mf_s2:{story_id}:a{attempt}",
            use_cache=use_cache,
        )
        total_cost += r2.cost_usd
        cand_sents = split_sentences(r2.content)
        if cand_sents and is_complete_sentence(cand_sents[0]):
            s_k = cand_sents[0]
            break
    assert r2 is not None
    if not s_k:
        raise RuntimeError(f"Step 2 failed to yield a complete sentence for {story_id}: raw={r2.content[:140]!r}")

    # --- STEP 3: On-policy prefill continuation by Model A from (1..k) ---
    prefill_after_k = " ".join(prefix_sents + [s_k])
    tail_sents: list[str] = []
    r3: ChatResult | None = None
    for attempt in range(6):
        r3 = _call_model_prefill(
            client=client,
            m_cfg=cfg_a,
            premise=premise,
            prefix=prefill_after_k,
            max_tokens=1400,
            target_sentences=target_n,
            cache_salt=f"mf_s3:{story_id}:a{attempt}",
            use_cache=use_cache,
        )
        total_cost += r3.cost_usd
        tail_sents = split_sentences(r3.content)
        if len(tail_sents) >= min_tail:
            break
    assert r3 is not None
    if len(tail_sents) < min_tail:
        raise RuntimeError(
            f"Step 3 tail too short for {story_id}: got {len(tail_sents)} sentences (raw={r3.content[:140]!r})"
        )

    final_sents = prefix_sents + [s_k] + tail_sents
    final_prose = " ".join(final_sents)

    return {
        "story_id": story_id,
        "condition": "placebo" if model_b_alias is None else "splice",
        "model_a": model_a_alias,
        "model_b": model_b_alias,
        "step2_author": step2_alias,
        "premise_idx": premise_idx,
        "premise": premise,
        "orig_num_sentences": len(orig_sents),
        "num_sentences": len(final_sents),
        "splice_k": k,
        "num_tail_sentences": len(tail_sents),
        "sentences": final_sents,
        "prose": final_prose,
        "orig_sentences": orig_sents,
        "raw_step1": r1.content,
        "raw_step2": r2.content,
        "raw_step3": r3.content,
        "step2_normalized_changed": normalize_typography(r2.content.strip()) != r2.content.strip(),
        "step_providers": [
            r1.raw.get("provider"),
            r2.raw.get("provider"),
            r3.raw.get("provider"),
        ],
        "generation_cost_usd": total_cost,
    }


def build_midfill_manifest(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    aliases = list(cfg["models"].keys())
    m = cfg["midfill"]
    rng = random.Random(int(m["seed"]))
    k_min, k_max = int(m["k_min"]), int(m["k_max"])
    n_pair = int(m["stories_per_pair"])
    n_plac = int(m["placebos_per_model"])

    manifest: list[dict[str, Any]] = []
    for a in aliases:
        for b in aliases:
            if a == b:
                continue
            for i in range(n_pair):
                manifest.append(
                    {
                        "story_id": f"mf_{a}__{b}__p{i:02d}",
                        "model_a": a,
                        "model_b": b,
                        "premise_idx": i % len(STORY_PREMISES),
                        "target_k": rng.randint(k_min, k_max),
                    }
                )
    for a in aliases:
        for i in range(n_plac):
            manifest.append(
                {
                    "story_id": f"mf_{a}__placebo__p{i:02d}",
                    "model_a": a,
                    "model_b": None,
                    "premise_idx": i % len(STORY_PREMISES),
                    "target_k": rng.randint(k_min, k_max),
                }
            )
    return manifest


def run_midfill_generation_batch(
    output_path: Path, *, max_workers: int = 10, limit: int | None = None
) -> list[dict[str, Any]]:
    cfg = load_midfill_config()
    manifest = build_midfill_manifest(cfg)
    if limit is not None:
        manifest = manifest[:limit]

    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                existing[rec["story_id"]] = rec

    todo = [item for item in manifest if item["story_id"] not in existing]
    print(f"Midfill manifest: {len(manifest)} | Already done: {len(existing)} | Remaining: {len(todo)}", flush=True)

    client = OpenRouterClient()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if todo:
        with ThreadPoolExecutor(max_workers=max_workers) as pool:
            futs = {
                pool.submit(
                    generate_one_midfill_story,
                    client=client,
                    cfg=cfg,
                    story_id=item["story_id"],
                    model_a_alias=item["model_a"],
                    model_b_alias=item["model_b"],
                    premise_idx=item["premise_idx"],
                    target_k=item["target_k"],
                ): item["story_id"]
                for item in todo
            }
            done = 0
            failures = 0
            with output_path.open("a", encoding="utf-8") as fout:
                for fut in as_completed(futs):
                    sid = futs[fut]
                    try:
                        rec = fut.result()
                    except Exception as exc:
                        failures += 1
                        print(f"  [ERROR {failures}] {sid}: {exc}", flush=True)
                        continue
                    existing[sid] = rec
                    fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    fout.flush()
                    done += 1
                    if done % 20 == 0 or (done + failures) == len(todo):
                        print(
                            f"  [{done}/{len(todo)} ok, {failures} err] {sid} (N={rec['num_sentences']}, k={rec['splice_k']}) | "
                            f"session_cost=${client.total_cost_usd:.4f} (cache_hits={client.cache_hits})",
                            flush=True,
                        )
    return [existing[item["story_id"]] for item in manifest if item["story_id"] in existing]
