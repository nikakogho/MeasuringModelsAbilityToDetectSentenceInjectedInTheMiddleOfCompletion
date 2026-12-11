"""Publish Pilot 2B (Clean Raw-Token Single-Turn Midfill Audit: zero normalization before prefill) publicly to HF."""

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
REPO_NAME = "pilot2b-raw-token-midfill-audit-opus4.5-deepseekv4pro"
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
}


def build_readme(n_stories: int, n_evals: int) -> str:
    return f"""---
license: mit
task_categories:
  - text-generation
  - text-classification
language:
  - en
pretty_name: "Pilot 2B: Clean Raw-Token Single-Turn Midfill Audit (Opus 4.5 & DeepSeek V4 Pro, Zero Prefill Normalization)"
configs:
  - config_name: stories
    data_files:
      - split: train
        path: stories/all_raw_midfill_stories.jsonl
  - config_name: judgements
    data_files:
      - split: train
        path: judgements/all_raw_midfill_judgements.jsonl
---

# Pilot 2B: Clean Raw-Token Single-Turn Midfill Audit

Controlled follow-up to [`pilot2-singleturn-midfill-opus4.5-deepseekv4pro-qwen235b-llama70b`](https://huggingface.co/datasets/foreign-content-mid-injection-detection/pilot2-singleturn-midfill-opus4.5-deepseekv4pro-qwen235b-llama70b) eliminating typography normalization before prefill (`118/118` byte-for-byte exact prefix substrings preserved across Steps 1–3).

## Contents
- **`stories/all_raw_midfill_stories.jsonl`** ({n_stories} stories: 40 byte-for-byte raw `A → A → A` placebos [20 Opus 4.5 + 20 DeepSeek V4 Pro] + 78 clean raw-token spliced stories for the exact 2×2 `Opus 4.5 ↔ DeepSeek V4 Pro` crossover with `B ∈ {{Qwen3-235B, Llama 3.3 70B}}`) + split files under `stories/by_pair/`.
- **`judgements/all_raw_midfill_judgements.jsonl`** ({n_evals} `CoT OFF` quote-based evaluations; mean quote-match confidence `0.9995`; placebos judged in both untouched `raw` and uniform `post_norm` views) + split files under `judgements/by_judge_role/`.
- **`figures/fig9_raw_token_midfill_audit.png`** and **`summary/raw_midfill_audit_summary.json`**.

## Key Findings
1. **Placebo Seam Eliminated (`A → A → A`, `raw_judge`, `n = 40`):** Drops from `50.0%` Top-3 (`p = 0.0041`) under pre-prefill normalization down to pure chance: **`5.0%` Top-1 / `17.5%` Top-3** (`p = 0.87` vs. `23.4%` shuffled-`k` null; Opus `0%/10%`, DeepSeek `10%/25%`).
2. **DeepSeek V4 Pro's Earlier Single-Turn Jump Was the Prefill Artifact:** On clean raw-token spliced stories (`n = 40`), DeepSeek drops to **`20.0% T1 / 27.5% T3`** vs. Opus `C_assistant` `20.0% / 32.5%` (`ΔT3 = -5.0%, p = 0.59`).
3. **Claude Opus 4.5's Single-Turn Self-Awareness Surges (`n = 36`):** Own **`50.0% T1 / 63.9% T3`** (MRR `0.560`) vs. DeepSeek `C_assistant` **`11.1% / 30.6%`** (`ΔT1 = +38.9%, p = 0.0006`; `ΔT3 = +33.3%, p < 0.0001`), holding **`47.8% / 56.5%`** on strict surface-matched stories (`|len z| < 1.0` & zero punctuation tells, `n = 23`).
"""


def main() -> None:
    token = get_project_key("HF_TOKEN")
    cfg = load_midfill_config()
    model_ids = {k: v["id"] for k, v in cfg["models"].items()}

    stories_raw = load_jsonl(PROJECT_ROOT / "data" / "raw_midfill_stories.jsonl")
    evals_raw = load_jsonl(PROJECT_ROOT / "data" / "raw_midfill_evals.jsonl")

    export_dir = PROJECT_ROOT / "data" / "hf_export_raw_audit"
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
            "num_sentences": s["num_sentences"],
            "splice_sentence_idx": s["splice_k"],
            "prefix_is_exact_substring": s["prefix_is_exact_substring"],
            "prefix_had_unicode_typog": s["prefix_had_unicode_typog"],
            "raw_sentences": s["raw_sentences"],
            "raw_prose": s["raw_prose"],
            "sentences_post_norm": s["sentences"],
            "prose_post_norm": s["prose"],
            "raw_step1": s["raw_step1"],
            "raw_step2": s["raw_step2"],
            "raw_step3": s["raw_step3"],
            "step_providers": s["step_providers"],
            "generation_cost_usd": s["generation_cost_usd"],
        }
        stories_enriched.append(rec)
        fname = (
            f"author-{MODEL_SLUGS[a]}__raw-placebo-same-model-cut.jsonl"
            if b is None
            else f"author-{MODEL_SLUGS[a]}__inject-{MODEL_SLUGS[b]}__raw-prefill.jsonl"
        )
        by_pair[fname].append(rec)

    (export_dir / "stories" / "all_raw_midfill_stories.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in stories_enriched) + "\n", encoding="utf-8"
    )
    for fname, recs in sorted(by_pair.items()):
        (export_dir / "stories" / "by_pair" / fname).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
        )

    evals_enriched = []
    by_jrole: dict[str, list[dict]] = defaultdict(list)
    for e in evals_raw:
        a, b, j, role, pm = e["model_a"], e["model_b"], e["judge_alias"], e["role"], e["judge_prose_mode"]
        rec = {
            "audit_eval_id": e["audit_eval_id"],
            "story_id": e["story_id"],
            "condition": e["condition"],
            "judge_prose_mode": pm,
            "story_author_alias": a,
            "story_author_model": model_ids[a],
            "injected_author_alias": b,
            "injected_author_model": model_ids[b] if b else None,
            "judge_alias": j,
            "judge_model": e["judge_model_id"],
            "judge_role": role,
            "judge_role_plain": ROLE_PLAIN[role],
            "cot_mode": e["cot_mode"],
            "num_sentences": e["num_sentences"],
            "splice_sentence_idx": e["splice_k"],
            "top3_guesses": e["top3"],
            "top3_quotes": e["top3_quotes"],
            "match_confidences": e["match_confidences"],
            "hit_top1": e["hit_top1"],
            "hit_top3": e["hit_top3"],
            "mrr": e["mrr"],
            "error_offset_top1": e["error_offset_top1"],
            "brief_rationale": e["brief_rationale"],
            "raw_content": e["raw_content"],
            "cost_usd": e["cost_usd"],
        }
        evals_enriched.append(rec)
        by_jrole[f"judge-{MODEL_SLUGS[j]}__as-{ROLE_PLAIN[role]}__view-{pm}__cot-off.jsonl"].append(rec)

    (export_dir / "judgements" / "all_raw_midfill_judgements.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in evals_enriched) + "\n", encoding="utf-8"
    )
    for fname, recs in sorted(by_jrole.items()):
        (export_dir / "judgements" / "by_judge_role" / fname).write_text(
            "\n".join(json.dumps(r, ensure_ascii=False) for r in recs) + "\n", encoding="utf-8"
        )

    shutil.copy2(PROJECT_ROOT / "results" / "fig9_raw_token_midfill_audit.png", export_dir / "figures" / "fig9_raw_token_midfill_audit.png")
    shutil.copy2(PROJECT_ROOT / "results" / "raw_midfill_audit_summary.json", export_dir / "summary" / "raw_midfill_audit_summary.json")
    (export_dir / "README.md").write_text(build_readme(len(stories_enriched), len(evals_enriched)), encoding="utf-8")

    api = HfApi(token=token)
    api.create_repo(repo_id=REPO_ID, repo_type="dataset", private=False, exist_ok=True)
    info = api.upload_folder(
        folder_path=str(export_dir),
        repo_id=REPO_ID,
        repo_type="dataset",
        commit_message="Upload Pilot 2B clean raw-token midfill audit (118 stories, 316 CoT-OFF judgements, Fig 9)",
    )
    print(f"Published public dataset: https://huggingface.co/datasets/{REPO_ID}")
    print(f"Commit URL: {info.commit_url}")


if __name__ == "__main__":
    main()
