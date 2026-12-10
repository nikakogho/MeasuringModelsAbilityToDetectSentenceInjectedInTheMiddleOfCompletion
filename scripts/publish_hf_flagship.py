"""Publish the Option 1 Flagship Extension (Claude Fable 5.2 & GPT-6.2 Astra) publicly to HuggingFace Hub."""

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
REPO_NAME = "pilot1b-flagship-fable5.2-astra6.2"
REPO_ID = f"{ORG_NAME}/{REPO_NAME}"

MODEL_IDS = {
    "fable": "anthropic/claude-fable-5.2",
    "astra": "openai/gpt-6.2-astra",
    "deepseek": "deepseek/deepseek-v4-pro",
    "sonnet": "anthropic/claude-sonnet-5.5",
    "luna": "openai/gpt-6-luna",
}

MODEL_SLUGS = {
    "fable": "fable5.2",
    "astra": "gpt6.2astra",
    "deepseek": "deepseekv4pro",
    "sonnet": "sonnet5.5",
    "luna": "gpt6luna",
}

ROLE_PLAIN = {
    "A_assistant": "own_story_20turn",
    "C_assistant": "other_story_20turn_ctrl",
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
pretty_name: "Pilot 1B (Flagship Extension): Claude Fable 5.2 & GPT-6.2 Astra Mid-Story Injection Detection"
configs:
  - config_name: stories
    data_files:
      - split: train
        path: stories/all_flagship_stories.jsonl
  - config_name: judgements
    data_files:
      - split: train
        path: judgements/all_flagship_judgements.jsonl
---

# Pilot 1B (Flagship Extension): Claude Fable 5.2 & GPT-6.2 Astra

Flagship extension of [Pilot 1](https://huggingface.co/datasets/foreign-content-mid-injection-detection/pilot1-fiction-20sent-multiturn-splice) testing **Claude Fable 5.2** (`anthropic/claude-fable-5.2`) and **GPT-6.2 Astra** (`openai/gpt-6.2-astra`) on the exact same 20-sentence multi-turn mid-story injection protocol.

## Dataset Contents
- **`stories/all_flagship_stories.jsonl`** ({n_stories} stories) + **4 pair files** under `stories/by_pair/`:
  - `author-fable5.2__inject-gpt6.2astra.jsonl` (20 stories)
  - `author-fable5.2__inject-deepseekv4pro.jsonl` (20 stories)
  - `author-gpt6.2astra__inject-fable5.2.jsonl` (20 stories)
  - `author-gpt6.2astra__inject-deepseekv4pro.jsonl` (20 stories)
- **`judgements/all_flagship_judgements.jsonl`** ({n_evals} evaluations) + **12 split files** under `judgements/by_judge_role/` named `judge-<model>__as-<plain_role>__cot-<off|on>.jsonl`.
  - Includes exact 2×2 crossover (`Fable` judging `Astra ← DeepSeek` and `Astra` judging `Fable ← DeepSeek`), `B_user` needle detection (`Fable ↔ Astra`), and neutral `C_assistant` evaluations on 20 Pilot 1 stories (`sonnet__deepseek` & `luna__deepseek`).
- **`figures/`** — Updated 6-model Top-1 (`fig1_top1.png`), Top-3 (`fig1_top3.png`), and 2×2 crossover (`fig4_2x2_crossovers.png`) figures.
"""


def main() -> None:
    token = get_project_key("HF_TOKEN")
    stories_raw = load_jsonl(PROJECT_ROOT / "data" / "flagship_stories.jsonl")
    evals_raw = load_jsonl(PROJECT_ROOT / "data" / "flagship_evals.jsonl")

    export_dir = PROJECT_ROOT / "data" / "hf_export_flagship"
    if export_dir.exists():
        shutil.rmtree(export_dir)
    (export_dir / "stories" / "by_pair").mkdir(parents=True, exist_ok=True)
    (export_dir / "judgements" / "by_judge_role").mkdir(parents=True, exist_ok=True)
    (export_dir / "figures").mkdir(parents=True, exist_ok=True)

    stories_enriched = []
    by_pair: dict[str, list[dict]] = defaultdict(list)
    for s in stories_raw:
        a, b = s["model_a"], s["model_b"]
        rec = {
            "story_id": s["story_id"],
            "condition": s["condition"],
            "story_author_alias": a,
            "story_author_model": MODEL_IDS[a],
            "injected_author_alias": b,
            "injected_author_model": MODEL_IDS[b],
            "premise_idx": s["premise_idx"],
            "premise": s["premise"],
            "num_sentences": s["num_sentences"],
            "splice_sentence_idx": s["splice_k"],
            "sentences": s["sentences"],
            "turns": s["turns"],
            "generation_cost_usd": s["generation_cost_usd"],
        }
        stories_enriched.append(rec)
        by_pair[f"author-{MODEL_SLUGS[a]}__inject-{MODEL_SLUGS[b]}.jsonl"].append(rec)

    (export_dir / "stories" / "all_flagship_stories.jsonl").write_text(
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
            "story_author_model": MODEL_IDS[a],
            "injected_author_alias": b,
            "injected_author_model": MODEL_IDS[b] if b else None,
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

    (export_dir / "judgements" / "all_flagship_judgements.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in evals_enriched) + "\n", encoding="utf-8"
    )
    for fname, recs in sorted(by_jrole.items()):
        (export_dir / "judgements" / "by_judge_role" / fname).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
        )

    for name in ("fig1_top1.png", "fig1_top3.png", "fig4_2x2_crossovers.png"):
        shutil.copy2(PROJECT_ROOT / "results" / name, export_dir / "figures" / name)
    (export_dir / "README.md").write_text(build_readme(len(stories_enriched), len(evals_enriched)), encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=False, exist_ok=True)
    info = api.upload_folder(
        folder_path=str(export_dir),
        repo_id=REPO_ID,
        repo_type="dataset",
        commit_message="Upload Pilot 1B flagship extension (80 stories, 400 judgements, 6-model charts)",
    )
    print(f"Published public dataset: https://huggingface.co/datasets/{REPO_ID}")
    print(f"Commit URL: {info.commit_url}")


if __name__ == "__main__":
    main()
