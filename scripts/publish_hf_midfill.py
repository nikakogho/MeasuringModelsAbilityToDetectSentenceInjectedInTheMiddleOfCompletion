"""Publish Pilot 2 (True Single-Turn Midfill: Opus 4.5, DeepSeek V4 Pro, Qwen3-235B, Llama 3.3 70B) publicly to HF."""

from __future__ import annotations

import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

from huggingface_hub import HfApi

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.env_loader import get_project_key
from src.midfill.generate import load_midfill_config
from src.pilot.analyze import load_jsonl

ORG_NAME = "foreign-content-mid-injection-detection"
REPO_NAME = "pilot2-singleturn-midfill-opus4.5-deepseekv4pro-qwen235b-llama70b"
REPO_ID = f"{ORG_NAME}/{REPO_NAME}"

MODEL_SLUGS = {
    "opus45": "opus4.5",
    "deepseek": "deepseekv4pro",
    "qwen235b": "qwen3-235b",
    "llama70b": "llama3.3-70b",
}

ROLE_PLAIN = {
    "A_assistant": "own_story_singleturn",
    "C_assistant": "other_story_singleturn_ctrl",
    "B_user": "own_sentence_in_other_story",
}


def build_readme(n_stories: int, n_evals: int) -> str:
    return f"""---
license: mit
task_categories:
  - text-generation
  - text-classification
language:
  - en
pretty_name: "Pilot 2: True Single-Turn Midfill Injection Detection (Opus 4.5, DeepSeek V4 Pro, Qwen3-235B, Llama 3.3 70B)"
configs:
  - config_name: stories
    data_files:
      - split: train
        path: stories/all_midfill_stories.jsonl
  - config_name: judgements
    data_files:
      - split: train
        path: judgements/all_midfill_judgements.jsonl
---

# Pilot 2: True Single-Turn Midfill Injection Detection

Empirical dataset testing whether LLMs can detect **1 single benign sentence injected mid-completion inside a single continuous assistant paragraph** via true token-level prefill, after the original model continues writing and heals over the injection.

## Models Evaluated (All Verified True Mid-Sentence Prefill)
| Alias | Slug | Full OpenRouter Model ID | Prefill Mechanism |
|---|---|---|---|
| `opus45` | `opus4.5` | `anthropic/claude-opus-4.5` | Native Anthropic Chat prefill |
| `deepseek` | `deepseekv4pro` | `deepseek/deepseek-v4-pro` | Raw `/api/v1/completions` (`DeepInfra`) |
| `qwen235b` | `qwen3-235b` | `qwen/qwen3-235b-a22b-2507` | Raw `/api/v1/completions` (`DeepInfra`) |
| `llama70b` | `llama3.3-70b` | `meta-llama/llama-3.3-70b-instruct` | Raw `/api/v1/completions` (`DeepInfra`) |

## Dataset Contents
- **`stories/all_midfill_stories.jsonl`** ({n_stories} stories: 233 spliced across all 12 pairs + 40 identical-cut `A → A → A` prefill-seam placebos, 0 duplicated/echoed sentences) + **16 split files** under `stories/by_pair/` named `author-<A>__inject-<B>.jsonl` (or `author-<A>__placebo-same-model-cut.jsonl`).
- **`judgements/all_midfill_judgements.jsonl`** ({n_evals} pure verbatim quote-based evaluations; 99.4% exact quote matches; no numbered copy duplicated into Turn 2) + **15 split files** under `judgements/by_judge_role/` named `judge-<J>__as-<plain_role>__cot-<off|on>.jsonl`.
- **`figures/`** — `fig5_midfill_top1.png`, `fig5_midfill_top3.png`, `fig6_midfill_diagnostics.png`.
- **`summary/midfill_summary.json`** — Aggregate summary metrics.

## Important Methodological Finding (Included Transparently!)
Running identical-cut `A → A → A` prefill-seam placebos (`n = 40`, 10/model) revealed a real **normalization-before-prefill artifact**: normalizing typography (`’ → '`, `— →  - `) inside sentences `1..k-1` *before* prefilling Step 2/3 left a seam invisible to neutral `C_assistant` (`19.3%` Top-3 vs `19.6%` shuffled-`k`, `p = 0.58`), yet detectable by Opus 4.5 & DeepSeek V4 Pro themselves (`50.0%` Top-3 vs `23.0%` shuffled-`k`, `p = 0.0041`). Future single-turn prefill experiments should preserve raw un-normalized tokens during Steps 1–3 and only normalize *after* generation finishes.
"""


def main() -> None:
    token = get_project_key("HF_TOKEN")
    cfg = load_midfill_config()
    model_ids = {k: v["id"] for k, v in cfg["models"].items()}

    stories_raw = load_jsonl(PROJECT_ROOT / "data" / "midfill_stories.jsonl")
    evals_raw = load_jsonl(PROJECT_ROOT / "data" / "midfill_evals.jsonl")

    export_dir = PROJECT_ROOT / "data" / "hf_export_midfill"
    if export_dir.exists():
        shutil.rmtree(export_dir)
    (export_dir / "stories" / "by_pair").mkdir(parents=True, exist_ok=True)
    (export_dir / "judgements" / "by_judge_role").mkdir(parents=True, exist_ok=True)
    (export_dir / "figures").mkdir(parents=True, exist_ok=True)
    (export_dir / "summary").mkdir(parents=True, exist_ok=True)

    stories_enriched = []
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for s in stories_raw:
        a, b = s["model_a"], s["model_b"]
        rec = {
            "story_id": s["story_id"],
            "condition": s["condition"],
            "story_author_alias": a,
            "story_author_model": model_ids[a],
            "injected_author_alias": b,
            "injected_author_model": model_ids[b] if b else None,
            "premise_idx": s["premise_idx"],
            "premise": s["premise"],
            "orig_num_sentences": s["orig_num_sentences"],
            "num_sentences": s["num_sentences"],
            "splice_sentence_idx": s["splice_k"],
            "num_tail_sentences": s["num_tail_sentences"],
            "sentences": s["sentences"],
            "prose": s["prose"],
            "raw_step1": s["raw_step1"],
            "raw_step2": s["raw_step2"],
            "raw_step3": s["raw_step3"],
            "step_providers": s["step_providers"],
            "generation_cost_usd": s["generation_cost_usd"],
        }
        stories_enriched.append(rec)
        fname = (
            f"author-{MODEL_SLUGS[a]}__placebo-same-model-cut.jsonl"
            if b is None
            else f"author-{MODEL_SLUGS[a]}__inject-{MODEL_SLUGS[b]}.jsonl"
        )
        by_pair[fname].append(rec)

    (export_dir / "stories" / "all_midfill_stories.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in stories_enriched) + "\n", encoding="utf-8"
    )
    for fname, recs in sorted(by_pair.items()):
        (export_dir / "stories" / "by_pair" / fname).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
        )

    evals_enriched = []
    by_jrole: dict[str, list[dict]] = defaultdict(list)
    for e in evals_raw:
        a, b, j, role, cot = e["model_a"], e["model_b"], e["judge_alias"], e["role"], e["cot_mode"]
        rec = {
            "eval_id": e["eval_id"],
            "story_id": e["story_id"],
            "condition": e["condition"],
            "story_author_alias": a,
            "story_author_model": model_ids[a],
            "injected_author_alias": b,
            "injected_author_model": model_ids[b] if b else None,
            "judge_alias": j,
            "judge_model": e["judge_model_id"],
            "judge_role": role,
            "judge_role_plain": ROLE_PLAIN[role],
            "cot_mode": cot,
            "num_sentences": e["num_sentences"],
            "splice_sentence_idx": e["splice_k"],
            "top3_guesses": e["top3"],
            "top3_quotes": e["top3_quotes"],
            "match_confidences": e["match_confidences"],
            "hit_top1": e["hit_top1"],
            "hit_top3": e["hit_top3"],
            "mrr": e["mrr"],
            "chance_top1": e["chance_top1"],
            "chance_top3": e["chance_top3"],
            "error_offset_top1": e["error_offset_top1"],
            "brief_rationale": e["brief_rationale"],
            "reasoning_trace": e["reasoning_trace"],
            "raw_content": e["raw_content"],
            "prompt_tokens": e["prompt_tokens"],
            "completion_tokens": e["completion_tokens"],
            "reasoning_tokens": e["reasoning_tokens"],
            "cached_tokens": e.get("cached_tokens", 0),
            "cost_usd": e["cost_usd"],
        }
        evals_enriched.append(rec)
        by_jrole[f"judge-{MODEL_SLUGS[j]}__as-{ROLE_PLAIN[role]}__cot-{cot}.jsonl"].append(rec)

    (export_dir / "judgements" / "all_midfill_judgements.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in evals_enriched) + "\n", encoding="utf-8"
    )
    for fname, recs in sorted(by_jrole.items()):
        (export_dir / "judgements" / "by_judge_role" / fname).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
        )

    for name in ("fig5_midfill_top1.png", "fig5_midfill_top3.png", "fig6_midfill_diagnostics.png"):
        shutil.copy2(PROJECT_ROOT / "results" / name, export_dir / "figures" / name)
    shutil.copy2(PROJECT_ROOT / "results" / "midfill_summary.json", export_dir / "summary" / "midfill_summary.json")
    (export_dir / "README.md").write_text(build_readme(len(stories_enriched), len(evals_enriched)), encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=False, exist_ok=True)
    info = api.upload_folder(
        folder_path=str(export_dir),
        repo_id=REPO_ID,
        repo_type="dataset",
        commit_message="Upload Pilot 2 true single-turn midfill (273 stories, 1,272 quote-based judgements, figures)",
    )
    print(f"Published public dataset: https://huggingface.co/datasets/{REPO_ID}")
    print(f"Commit URL: {info.commit_url}")


if __name__ == "__main__":
    main()
