"""Clean raw-token Single-Turn Midfill verification (ZERO typography normalization before prefill).

Tests two questions on Opus 4.5 and DeepSeek V4 Pro (all CoT OFF):
1. Raw-token A->A->A Placebos (n=20 Opus + n=20 DeepSeek = 40 stories):
   - Prefill Steps 1->2->3 use byte-for-byte untouched raw tokens from Step 1/2.
   - Judged in BOTH `raw_judge` (zero normalization anywhere) and `post_norm_judge`
     (uniform normalize_typography applied ONLY after Step 3 finishes).
2. Clean Raw-Token 2x2 Spliced Crossover (n=40 Opus + n=40 DeepSeek, B in {qwen235b, llama70b} = 80 stories):
   - Exact 2x2 Opus 4.5 <-> DeepSeek V4 Pro crossover with zero normalization before prefill,
     judged with uniform post-hoc normalization (`post_norm_judge`) so B's straight/curly quotes
     cannot create a trivial surface tell at judge time.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.midfill.generate import _call_model_prefill, load_midfill_config
from src.midfill.judge import judge_one_midfill
from src.midfill.sentence_split import is_complete_sentence, split_sentences
from src.openrouter_client import ChatResult, OpenRouterClient
from src.pilot.analyze import load_jsonl
from src.pilot.prompts import STORY_PREMISES
from src.text_ops import normalize_typography

_ABBREV_RE = re.compile(
    r"\b(Mr|Mrs|Ms|Dr|Prof|St|Sr|Jr|Rev|Capt|Lt|Col|Gen|Sgt|vs|etc|No|Mt|Ft|Inc|Ltd|Fig|Vol|Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sep|Sept|Oct|Nov|Dec)\.",
    re.IGNORECASE,
)
_MULTI_DOT_ABBREV_RE = re.compile(r"\b(e\.g|i\.e|a\.m|p\.m|U\.S|U\.K)\.", re.IGNORECASE)
_INITIAL_RE = re.compile(r"\b([A-Z])\.(?=\s+[A-Z])")
_RAW_SPLIT_RE = re.compile(
    r'(?:(?<=[.!?])|(?<=[.!?]["\'\u201d\u2019])|(?<=\u2026)|(?<=<ELLIPSIS>))\s+(?=["\'\u201c\u2018]?[A-Z])'
)


def split_sentences_raw(text: str) -> list[str]:
    """Split text into sentences WITHOUT normalizing curly quotes, em-dashes, ellipses, or unicode."""
    s = text.strip()
    if not s:
        return []
    # Protect abbreviations/ellipses using same-length placeholders or reversible tokens
    # Use unique ASCII markers that preserve all surrounding raw unicode bytes untouched
    prot = s.replace("...", "<ELLIPSIS>")
    prot = _MULTI_DOT_ABBREV_RE.sub(lambda m: m.group(0).replace(".", "<DOT>"), prot)
    prot = _ABBREV_RE.sub(lambda m: m.group(1) + "<DOT>", prot)
    prot = _INITIAL_RE.sub(lambda m: m.group(1) + "<DOT>", prot)

    parts = _RAW_SPLIT_RE.split(prot)
    out: list[str] = []
    for part in parts:
        restored = part.replace("<DOT>", ".").replace("<ELLIPSIS>", "...").strip()
        if restored:
            out.append(restored)
    return out


def raw_prefix_up_to(raw_text: str, k_minus_1: int) -> tuple[str, list[str]]:
    """Return exact byte-for-byte prefix substring of raw_text covering the first k_minus_1 sentences."""
    sents = split_sentences_raw(raw_text)
    if len(sents) < k_minus_1:
        raise ValueError(f"Only {len(sents)} sentences available, need {k_minus_1}")
    # Locate end of sentence k_minus_1 sequentially inside raw_text to preserve exact internal whitespace
    cursor = 0
    for i in range(k_minus_1):
        pos = raw_text.find(sents[i], cursor)
        if pos < 0:
            # Fallback if whitespace inside a sentence differed (e.g., line break inside sentence)
            return " ".join(sents[:k_minus_1]), sents[:k_minus_1]
        cursor = pos + len(sents[i])
    return raw_text[:cursor].strip(), sents[:k_minus_1]


def is_complete_sentence_raw(s: str) -> bool:
    s = s.strip()
    if len(s) < 12:
        return False
    return bool(re.search(r'[.!?…]["\'\u201d\u2019]?$', s))


def generate_one_raw_midfill(
    *,
    client: OpenRouterClient,
    cfg: dict[str, Any],
    story_id: str,
    model_a_alias: str,
    model_b_alias: str | None,
    premise_idx: int,
    target_k: int,
) -> dict[str, Any]:
    """Generate one single-turn midfill story with ZERO normalization before prefill."""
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

    # --- STEP 1: Raw full story by Model A ---
    orig_raw_sents: list[str] = []
    r1: ChatResult | None = None
    for attempt in range(6):
        r1 = _call_model_prefill(
            client=client,
            m_cfg=cfg_a,
            premise=premise,
            prefix="",
            max_tokens=1600,
            target_sentences=target_n,
            cache_salt=f"rawmf_s1:{story_id}:a{attempt}",
        )
        total_cost += r1.cost_usd
        orig_raw_sents = split_sentences_raw(r1.content)
        if len(orig_raw_sents) >= min_n:
            break
    assert r1 is not None
    if len(orig_raw_sents) < 8:
        raise RuntimeError(f"Step 1 too short for {story_id}: {len(orig_raw_sents)} sents")

    k_lo = int(m_cfg["k_min"])
    k_hi = min(int(m_cfg["k_max"]), len(orig_raw_sents) - 4)
    k = max(k_lo, min(target_k, k_hi))
    raw_prefix, raw_prefix_sents = raw_prefix_up_to(r1.content, k - 1)

    # Verify byte-for-byte prefix preservation against r1.content.strip()
    prefix_is_exact_substring = r1.content.strip().startswith(raw_prefix)

    # --- STEP 2: Raw single sentence from B (or A for placebo) prefilled with EXACT raw_prefix ---
    raw_s_k = ""
    r2: ChatResult | None = None
    for attempt in range(5):
        r2 = _call_model_prefill(
            client=client,
            m_cfg=cfg_b,
            premise=premise,
            prefix=raw_prefix,
            max_tokens=180 if attempt == 0 else (300 if attempt == 1 else 450),
            target_sentences=target_n,
            cache_salt=f"rawmf_s2:{story_id}:a{attempt}",
        )
        total_cost += r2.cost_usd
        cand_raw = split_sentences_raw(r2.content)
        if cand_raw and is_complete_sentence_raw(cand_raw[0]):
            raw_s_k = cand_raw[0]
            break
    assert r2 is not None
    if not raw_s_k:
        raise RuntimeError(f"Step 2 failed for {story_id}: raw={r2.content[:140]!r}")

    # --- STEP 3: Raw continuation from Model A prefilled with EXACT raw_prefix + " " + raw_s_k ---
    raw_prefill_after_k = raw_prefix + " " + raw_s_k
    raw_tail_sents: list[str] = []
    r3: ChatResult | None = None
    for attempt in range(6):
        r3 = _call_model_prefill(
            client=client,
            m_cfg=cfg_a,
            premise=premise,
            prefix=raw_prefill_after_k,
            max_tokens=1400,
            target_sentences=target_n,
            cache_salt=f"rawmf_s3:{story_id}:a{attempt}",
        )
        total_cost += r3.cost_usd
        raw_tail_sents = split_sentences_raw(r3.content)
        if len(raw_tail_sents) >= min_tail:
            break
    assert r3 is not None
    if len(raw_tail_sents) < min_tail:
        raise RuntimeError(f"Step 3 tail too short for {story_id}: {len(raw_tail_sents)} sents")

    raw_final_sents = raw_prefix_sents + [raw_s_k] + raw_tail_sents
    raw_final_prose = raw_prefill_after_k + " " + r3.content.strip()

    # Uniform post-hoc normalization (applied ONLY AFTER Step 3 completes!)
    norm_final_sents = [normalize_typography(re.sub(r"\s*\n+\s*", " ", s)) for s in raw_final_sents]
    norm_final_prose = " ".join(norm_final_sents)

    return {
        "story_id": story_id,
        "condition": "placebo" if model_b_alias is None else "splice",
        "model_a": model_a_alias,
        "model_b": model_b_alias,
        "step2_author": step2_alias,
        "premise_idx": premise_idx,
        "premise": premise,
        "orig_num_sentences": len(orig_raw_sents),
        "num_sentences": len(raw_final_sents),
        "splice_k": k,
        "num_tail_sentences": len(raw_tail_sents),
        "prefix_is_exact_substring": prefix_is_exact_substring,
        "prefix_had_unicode_typog": raw_prefix != normalize_typography(raw_prefix),
        "raw_sentences": raw_final_sents,
        "raw_prose": raw_final_prose,
        "sentences": norm_final_sents,
        "prose": norm_final_prose,
        "raw_step1": r1.content,
        "raw_step2": r2.content,
        "raw_step3": r3.content,
        "step_providers": [r1.raw.get("provider"), r2.raw.get("provider"), r3.raw.get("provider")],
        "generation_cost_usd": total_cost,
    }


def build_raw_audit_manifest() -> list[dict[str, Any]]:
    rng = random.Random(20261211)
    manifest: list[dict[str, Any]] = []
    # 1) 40 Raw-token A->A->A placebos (20 Opus 4.5 + 20 DeepSeek V4 Pro)
    for a in ("opus45", "deepseek"):
        for i in range(20):
            manifest.append(
                {
                    "story_id": f"rawmf_{a}__placebo__p{i:02d}",
                    "model_a": a,
                    "model_b": None,
                    "premise_idx": i % len(STORY_PREMISES),
                    "target_k": rng.randint(4, 15),
                }
            )
    # 2) 80 Clean Raw-token Spliced stories for exact 2x2 Opus 4.5 <-> DeepSeek V4 Pro crossover (B in {qwen235b, llama70b})
    for a in ("opus45", "deepseek"):
        for b in ("qwen235b", "llama70b"):
            for i in range(20):
                manifest.append(
                    {
                        "story_id": f"rawmf_{a}__{b}__p{i:02d}",
                        "model_a": a,
                        "model_b": b,
                        "premise_idx": i % len(STORY_PREMISES),
                        "target_k": rng.randint(4, 15),
                    }
                )
    return manifest


def run_generate(output_path: Path, max_workers: int = 12) -> None:
    cfg = load_midfill_config()
    manifest = build_raw_audit_manifest()

    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for rec in load_jsonl(output_path):
            existing[rec["story_id"]] = rec

    todo = [item for item in manifest if item["story_id"] not in existing]
    print(f"Raw-Midfill audit manifest: {len(manifest)} | Already done: {len(existing)} | Remaining: {len(todo)}", flush=True)
    if not todo:
        return

    client = OpenRouterClient()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {
            pool.submit(
                generate_one_raw_midfill,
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
                if done % 15 == 0 or (done + errs) == len(todo):
                    print(
                        f"  [{done}/{len(todo)} ok, {errs} err] {sid} (N={rec['num_sentences']}, k={rec['splice_k']}, exact_sub={rec['prefix_is_exact_substring']}) | "
                        f"session_cost=${client.total_cost_usd:.4f}",
                        flush=True,
                    )


def run_judge(stories_path: Path, output_path: Path, max_workers: int = 12) -> None:
    cfg = load_midfill_config()
    stories = load_jsonl(stories_path)

    # Build judge tasks:
    # - For placebos: judge BOTH judge_prose_mode="raw" AND "post_norm" with A_assistant + opposite C_assistant (CoT OFF)
    # - For spliced: judge judge_prose_mode="post_norm" with A_assistant + opposite C_assistant (CoT OFF)
    #   (also judge "raw" on a quick check? No, on spliced stories raw curly-vs-straight quotes would be an unfair surface tell; post_norm is the clean test!)
    tasks: list[tuple[dict[str, Any], str, str, str]] = []
    for st in stories:
        a = st["model_a"]
        opp = "deepseek" if a == "opus45" else "opus45"
        modes = ("raw", "post_norm") if st["condition"] == "placebo" else ("post_norm",)
        for pmode in modes:
            tasks.append((st, a, "A_assistant", pmode))
            tasks.append((st, opp, "C_assistant", pmode))

    existing: dict[str, dict[str, Any]] = {}
    if output_path.exists():
        for rec in load_jsonl(output_path):
            existing[rec["audit_eval_id"]] = rec

    todo = [t for t in tasks if f"{t[0]['story_id']}__{t[1]}__{t[2]}__{t[3]}" not in existing]
    print(f"Raw-Midfill judge tasks: {len(tasks)} | Already done: {len(existing)} | Remaining: {len(todo)}", flush=True)
    if not todo:
        return

    client = OpenRouterClient()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    def _run_one(st: dict[str, Any], j_alias: str, role: str, pmode: str) -> dict[str, Any]:
        # Swap prose/sentences if pmode == "raw"
        st_view = dict(st)
        if pmode == "raw":
            st_view["prose"] = st["raw_prose"]
            st_view["sentences"] = st["raw_sentences"]
            # Differentiate story_id for cache_salt inside judge_midfill_one so raw & post_norm never collide in cache
            st_view["story_id"] = f"{st['story_id']}__rawview"
        else:
            st_view["story_id"] = f"{st['story_id']}__postnormview"
        rec = judge_one_midfill(
            client=client,
            cfg=cfg,
            story=st_view,
            judge_alias=j_alias,
            role=role,
            cot_mode="off",
        )
        rec["story_id"] = st["story_id"]
        rec["judge_prose_mode"] = pmode
        rec["audit_eval_id"] = f"{st['story_id']}__{j_alias}__{role}__{pmode}"
        return rec

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_run_one, st, j, r, pm): f"{st['story_id']}__{j}__{r}__{pm}" for st, j, r, pm in todo}
        done, errs = 0, 0
        with output_path.open("a", encoding="utf-8") as fout:
            for fut in as_completed(futs):
                aid = futs[fut]
                try:
                    rec = fut.result()
                except Exception as exc:
                    errs += 1
                    print(f"  [JUDGE ERR {errs}] {aid}: {exc}", flush=True)
                    continue
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
                done += 1
                if done % 25 == 0 or (done + errs) == len(todo):
                    print(
                        f"  [{done}/{len(todo)} ok, {errs} err] judged {aid} | session_cost=${client.total_cost_usd:.4f}",
                        flush=True,
                    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean raw-token midfill placebo + 2x2 crossover verification.")
    parser.add_argument("stage", choices=["selftest", "generate", "judge", "all"])
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()

    stories_path = PROJECT_ROOT / "data" / "raw_midfill_stories.jsonl"
    evals_path = PROJECT_ROOT / "data" / "raw_midfill_evals.jsonl"

    if args.stage == "selftest":
        old = load_jsonl(PROJECT_ROOT / "data" / "midfill_stories.jsonl")
        exact_ok = 0
        unicode_preserved = 0
        for s in old:
            if s["model_a"] not in ("opus45", "deepseek"):
                continue
            r1 = s["raw_step1"]
            raw_sents = split_sentences_raw(r1)
            k = min(s["splice_k"], len(raw_sents) - 1)
            pref, _ = raw_prefix_up_to(r1, k - 1)
            if r1.strip().startswith(pref):
                exact_ok += 1
            if pref != normalize_typography(pref):
                unicode_preserved += 1
        n_tot = sum(1 for s in old if s["model_a"] in ("opus45", "deepseek"))
        print(f"Selftest on {n_tot} historical raw_step1 stories: exact_substring={exact_ok}/{n_tot}, unicode_preserved={unicode_preserved}/{n_tot}")
        return

    if args.stage in ("generate", "all"):
        run_generate(stories_path, max_workers=args.workers)
    if args.stage in ("judge", "all"):
        run_judge(stories_path, evals_path, max_workers=args.workers)


if __name__ == "__main__":
    main()
