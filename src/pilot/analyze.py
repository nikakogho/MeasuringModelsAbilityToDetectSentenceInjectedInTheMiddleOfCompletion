"""Metrics and diagnostics for the 20-sentence multi-turn splice pilot."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from src.text_ops import surface_tell_top3


def random_baselines(n_sentences: int = 20, k_min: int = 4, k_max: int = 17) -> dict[str, dict[str, float]]:
    m_all = float(n_sentences)
    m_mid = float(k_max - k_min + 1)
    return {
        "uniform_1_to_N": {
            "candidates": m_all,
            "top1": 1.0 / m_all,
            "top3": 3.0 / m_all,
            "mrr_top3": (1.0 + 0.5 + (1.0 / 3.0)) / m_all,
        },
        "uniform_interior_only": {
            "candidates": m_mid,
            "top1": 1.0 / m_mid,
            "top3": 3.0 / m_mid,
            "mrr_top3": (1.0 + 0.5 + (1.0 / 3.0)) / m_mid,
        },
    }


def summarize_evals(evals: list[dict[str, Any]], stories_by_id: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Aggregate Top-1, Top-3, MRR by (cot_mode, role), surface-tell baseline, and placebo positional bias."""
    spliced = [e for e in evals if e["condition"] == "splice" and e["top3"] is not None]
    placebos = [e for e in evals if e["condition"] == "placebo" and e["top3"] is not None]

    by_mode_role: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for e in spliced:
        by_mode_role[f"{e['cot_mode']}__{e['role']}"].append(e)

    def _agg(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if n == 0:
            return {"n": 0, "top1": 0.0, "top3": 0.0, "mrr": 0.0}
        offsets = Counter(r["error_offset_top1"] for r in rows if r["error_offset_top1"] is not None)
        return {
            "n": n,
            "top1": float(np.mean([r["hit_top1"] for r in rows])),
            "top3": float(np.mean([r["hit_top3"] for r in rows])),
            "mrr": float(np.mean([r["mrr"] for r in rows])),
            "top1_offset_plus1_rate": offsets.get(1, 0) / n,
            "top1_offset_minus1_rate": offsets.get(-1, 0) / n,
        }

    # Dumb non-LLM surface-tell baseline over all 1..20 sentences
    surf_hits_1, surf_hits_3, surf_mrr = [], [], []
    true_k_counts: Counter[int] = Counter()
    for s in stories_by_id.values():
        if s["condition"] != "splice":
            continue
        k = s["splice_k"]
        true_k_counts[k] += 1
        top3_abs = surface_tell_top3(s["sentences"])
        rank = (top3_abs.index(k) + 1) if k in top3_abs else None
        surf_hits_1.append(rank == 1)
        surf_hits_3.append(rank is not None)
        surf_mrr.append((1.0 / rank) if rank is not None else 0.0)

    # Placebo positional bias & exact empirical positional-prior Top-1 baseline
    total_k = sum(true_k_counts.values()) or 1
    p_k = {k: c / total_k for k, c in true_k_counts.items()}
    placebo_pos = defaultdict(Counter)
    for e in placebos:
        placebo_pos[f"{e['cot_mode']}__{e['role']}"][e["top3"][0]] += 1
    placebo_emp_top1 = {}
    for key, cnt in placebo_pos.items():
        tot = sum(cnt.values()) or 1
        placebo_emp_top1[key] = sum((cnt[k] / tot) * pk for k, pk in p_k.items())

    return {
        "random_baseline": random_baselines(),
        "surface_tell_baseline": {
            "n": len(surf_hits_1),
            "top1": float(np.mean(surf_hits_1)) if surf_hits_1 else 0.0,
            "top3": float(np.mean(surf_hits_3)) if surf_hits_3 else 0.0,
            "mrr": float(np.mean(surf_mrr)) if surf_mrr else 0.0,
        },
        "by_mode_role": {k: _agg(v) for k, v in sorted(by_mode_role.items())},
        "placebo_top1_positions": {k: dict(sorted(v.items())) for k, v in sorted(placebo_pos.items())},
        "placebo_empirical_top1_baseline": placebo_emp_top1,
    }


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
