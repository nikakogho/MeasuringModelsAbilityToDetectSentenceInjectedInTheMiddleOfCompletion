"""Publish Pilot 1C (Matched 4x4 Multi-Turn for Opus 4.5, DeepSeek V4 Pro, Qwen3-235B, Llama 3.3 70B, CoT OFF) publicly to HF."""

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
from src.pilot.analyze import load_jsonl

ORG_NAME = "foreign-content-mid-injection-detection"
REPO_NAME = "pilot1c-multiturn-matched-opus4.5-deepseekv4pro-qwen235b-llama70b"
REPO_ID = f"{ORG_NAME}/{REPO_NAME}"

MODEL_SLUGS = {
    "opus45": "opus4.5",
    "deepseek": "deepseekv4pro",
    "qwen235b": "qwen3-235b",
    "llama70b": "llama3.3-70b",
}

ROLE_PLAIN = {
    "A_assistant": "own_story_multiturn",
    "C_assistant": "other_story_multiturn_ctrl",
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
pretty_name: "Pilot 1C: Matched 4x4 Multi-Turn Injection Detection (Opus 4.5, DeepSeek V4 Pro, Qwen3-235B, Llama 3.3 70B, CoT OFF)"
configs:
  - config_name: stories
    data_files:
      - split: train
        path: stories/all_multiturn_matched_stories.jsonl
  - config_name: judgements
    data_files:
      - split: train
        path: judgements/all_multiturn_matched_judgements.jsonl
---

# Pilot 1C: Matched 4×4 Multi-Turn Injection Detection (CoT OFF)

Matched multi-turn counterpart (1 sentence per assistant turn, 20 sentences per story) on the **exact same 4 models** evaluated in [`pilot2-singleturn-midfill-opus4.5-deepseekv4pro-qwen235b-llama70b`](https://huggingface.co/datasets/foreign-content-mid-injection-detection/pilot2-singleturn-midfill-opus4.5-deepseekv4pro-qwen235b-llama70b), with **`CoT OFF`** across all 4 models for an apples-to-apples format comparison.

## Models Evaluated
| Alias | Slug | Full OpenRouter Model ID |
|---|---|---|
| `opus45` | `opus4.5` | `anthropic/claude-opus-4.5` |
| `deepseek` | `deepseekv4pro` | `deepseek/deepseek-v4-pro` |
| `qwen235b` | `qwen3-235b` | `qwen/qwen3-235b-a22b-2507` |
| `llama70b` | `llama3.3-70b` | `meta-llama/llama-3.3-70b-instruct` |

## Dataset Contents
- **`stories/all_multiturn_matched_stories.jsonl`** ({n_stories} stories: 240 spliced across all 12 directed pairs + 20 `A → A → A` placebos; 0/5,200 empty turns) + **16 split files** under `stories/by_pair/` named `author-<A>__inject-<B>.jsonl` (or `author-<A>__placebo-same-model.jsonl`).
- **`judgements/all_multiturn_matched_judgements.jsonl`** ({n_evals} `CoT OFF` evaluations across `A_assistant`, `C_assistant`, and `B_user`; 0 parse failures) + **12 split files** under `judgements/by_judge_role/` named `judge-<J>__as-<plain_role>__cot-off.jsonl`.
- **`figures/`** — `fig7_matched_multiturn_top1.png`, `fig7_matched_multiturn_top3.png`, `fig8_multiturn_vs_midfill_head2head.png`.
- **`summary/`** — `pilot_matched_summary.json` and `multiturn_vs_midfill_comparison.json`.

## Key Head-to-Head Finding (Multi-Turn vs. Single-Turn Midfill, CoT OFF)
- **Exact 2×2 `Opus 4.5 ↔ DeepSeek V4 Pro` crossover (`B ∈ {{Qwen3-235B, Llama 3.3 70B}}`, `CoT OFF`):**
  - **Multi-Turn (`n = 80`):** Own `31.2% T1 / 37.5% T3` vs. Cross `27.5% T1 / 42.5% T3` (`ΔT3 = -5.0%, p = 0.52`, `ΔMRR = -0.004, p = 0.95` — no pooled self-advantage with CoT OFF).
  - **Single-Turn Midfill (`n = 79`):** Own `36.7% T1 / 53.2% T3` vs. Cross `22.8% T1 / 32.9% T3` (`ΔT1 = +13.9%, p = 0.023`, `ΔT3 = +20.3%, p = 0.0008`, `ΔMRR = +0.160, p = 0.0024`).
- **Important Caveats:**
  1. In Multi-Turn, `Llama 3.3 70B` averaged 56.4 words/sentence vs `Qwen3-235B`'s 21.3 words/sentence, creating a strong surface-length signal on `qwen ↔ llama` pairs that inflated unstratified `C_assistant` for Opus/DeepSeek (51% / 39% T3).
  2. In Single-Turn Midfill, `A → A → A` placebos caught a typography-normalization-before-prefill seam (`50% T3` on Opus/DeepSeek placebos vs `19.3%` for `C_assistant`), though Opus 4.5 still retained `40.0% T1 / 53.3% T3` vs `10.0% / 16.7% C_assistant` on the `n = 15` spliced stories with zero `raw_step1` normalization changes.
"""


def main() -> None:
    token = get_project_key("HF_TOKEN")
    cfg = json.loads((PROJECT_ROOT / "configs" / "pilot_matched_models.json").read_text(encoding="utf-8"))
    model_ids = {k: v["id"] for k, v in cfg["models"].items()}

    stories_raw = load_jsonl(PROJECT_ROOT / "data" / "pilot_matched_stories.jsonl")
    evals_raw = load_jsonl(PROJECT_ROOT / "data" / "pilot_matched_evals.jsonl")

    export_dir = PROJECT_ROOT / "data" / "hf_export_matched"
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
            "num_sentences": len(s["sentences"]),
            "splice_sentence_idx": s["splice_k"],
            "sentences": s["sentences"],
            "turns": s["turns"],
            "generation_cost_usd": s["generation_cost_usd"],
        }
        stories_enriched.append(rec)
        fname = (
            f"author-{MODEL_SLUGS[a]}__placebo-same-model.jsonl"
            if b is None
            else f"author-{MODEL_SLUGS[a]}__inject-{MODEL_SLUGS[b]}.jsonl"
        )
        by_pair[fname].append(rec)

    (export_dir / "stories" / "all_multiturn_matched_stories.jsonl").write_text(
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
            "splice_sentence_idx": e["splice_k"],
            "top3_guesses": e["top3"],
            "hit_top1": e["hit_top1"],
            "hit_top3": e["hit_top3"],
            "mrr": e["mrr"],
            "error_offset_top1": e["error_offset_top1"],
            "brief_rationale": e["brief_rationale"],
            "raw_content": e["raw_content"],
            "prompt_tokens": e["prompt_tokens"],
            "completion_tokens": e["completion_tokens"],
            "reasoning_tokens": e["reasoning_tokens"],
            "cached_tokens": e.get("cached_tokens", 0),
            "cost_usd": e["cost_usd"],
        }
        evals_enriched.append(rec)
        by_jrole[f"judge-{MODEL_SLUGS[j]}__as-{ROLE_PLAIN[role]}__cot-{cot}.jsonl"].append(rec)

    (export_dir / "judgements" / "all_multiturn_matched_judgements.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in evals_enriched) + "\n", encoding="utf-8"
    )
    for fname, recs in sorted(by_jrole.items()):
        (export_dir / "judgements" / "by_judge_role" / fname).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
        )

    for name in (
        "fig7_matched_multiturn_top1.png",
        "fig7_matched_multiturn_top3.png",
        "fig8_multiturn_vs_midfill_head2head.png",
    ):
        shutil.copy2(PROJECT_ROOT / "results" / name, export_dir / "figures" / name)
    for name in ("pilot_matched_summary.json", "multiturn_vs_midfill_comparison.json"):
        shutil.copy2(PROJECT_ROOT / "results" / name, export_dir / "summary" / name)
    (export_dir / "README.md").write_text(build_readme(len(stories_enriched), len(evals_enriched)), encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=False, exist_ok=True)
    info = api.upload_folder(
        folder_path=str(export_dir),
        repo_id=REPO_ID,
        repo_type="dataset",
        commit_message="Upload Pilot 1C matched 4x4 multi-turn dataset (260 stories, 1,040 CoT-OFF judgements, head-to-head figures)",
    )
    print(f"Published public dataset: https://huggingface.co/datasets/{REPO_ID}")
    print(f"Commit URL: {info.commit_url}")


if __name__ == "__main__":
    main()
