"""Export 5 diverse verbatim highlight transcripts + judge rationales/CoT previews to results/highlight_transcripts.md."""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.analyze_c_assistant import has_surface_punctuation_tell
from src.pilot.analyze import load_jsonl


def format_story_block(story: dict, ev_map: dict, title: str, z: float, punct: list[str]) -> str:
    k = story["splice_k"]
    a, b = story["model_a"], story["model_b"]
    lines = [
        f"## {title}",
        f"- **Story ID:** `{story['story_id']}` | **Author A:** `{a}` | **Injected B:** `{b}` | **True `k`:** `[{k}]` | **`|length z|`:** `{z:.2f}` | **Punct tells:** `{punct or 'none'}`",
        f"- **Premise:** *{story['premise']}*",
        "",
        "### Local Window (`[k-1]`, `[k]`, `[k+1]`)",
        f"- **[{k-1}] (`{a}`):** {story['sentences'][k-2]}",
        f"- **[{k}] (`{b}` — INJECTED):** **{story['sentences'][k-1]}**",
        f"- **[{k+1}] (`{a}`):** {story['sentences'][k]}",
        "",
        "### Judge Outputs (`CoT=on`, or `off` for DeepSeek)",
    ]
    for role in ("A_assistant", "A_user", "C_assistant", "B_user"):
        rows = ev_map.get(role, [])
        for r in rows:
            cot_tag = f"CoT={r['cot_mode']} (r_tok={r['reasoning_tokens']})"
            hit = "TOP-1 HIT" if r["hit_top1"] else ("TOP-3 HIT" if r["hit_top3"] else "miss")
            lines.append(
                f"- **`{role}` (`{r['judge_alias']}`, {cot_tag}) -> `{r['top3']}` [{hit}]:** {r['brief_rationale']}"
            )
            if role == "A_assistant" and r.get("reasoning_trace"):
                snip = r["reasoning_trace"].strip().replace("\n", " ")[:450]
                lines.append(f"  - *CoT snippet:* `{snip}...`")
    lines.append("")
    lines.append("<details><summary>Full 20-sentence story</summary>\n")
    for idx, sent in enumerate(story["sentences"], start=1):
        mark = " **[INJECTED]**" if idx == k else ""
        lines.append(f"{idx}. {sent}{mark}")
    lines.append("\n</details>\n")
    return "\n".join(lines)


def main() -> None:
    stories = load_jsonl(PROJECT_ROOT / "data" / "pilot_stories.jsonl")
    evals = load_jsonl(PROJECT_ROOT / "data" / "pilot_evals.jsonl")
    s_by_id = {s["story_id"]: s for s in stories}

    len_z: dict[str, float] = {}
    punct_map: dict[str, list[str]] = {}
    for s in stories:
        if s["condition"] != "splice":
            continue
        k = s["splice_k"]
        lens = [len(sent.split()) for sent in s["sentences"]]
        a_lens = [lens[i] for i in range(len(lens)) if i + 1 != k]
        len_z[s["story_id"]] = float(abs(lens[k - 1] - np.mean(a_lens)) / max(np.std(a_lens), 1.0))
        punct_map[s["story_id"]] = has_surface_punctuation_tell(s)[1]

    # Map story_id -> role -> preferred evals (CoT=on for sonnet/luna/qwen, off for deepseek)
    by_s_role: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for e in evals:
        if e["condition"] != "splice" or e["top3"] is None:
            continue
        want_cot = "off" if e["judge_alias"] == "deepseek" else "on"
        if e["cot_mode"] == want_cot:
            by_s_role[e["story_id"]][e["role"]].append(e)

    picked: list[tuple[str, str]] = []
    used: set[str] = set()

    def pick_first(label: str, candidates: list[str]) -> None:
        for sid in candidates:
            if sid not in used:
                used.add(sid)
                picked.append((label, sid))
                return

    # 1. Cleanest Sonnet voice hit (|z|<1, no punct tell, A_asst Top-1, all C_asst missed Top-1)
    c1 = [
        sid for sid, st in s_by_id.items()
        if st["condition"] == "splice" and st["model_a"] == "sonnet"
        and len_z[sid] < 1.0 and not punct_map[sid]
        and any(e["hit_top1"] for e in by_s_role[sid]["A_assistant"])
        and all(not e["hit_top1"] for e in by_s_role[sid]["C_assistant"])
    ]
    c1.sort(key=lambda sid: len_z[sid])
    pick_first("1. Clean Voice Hit — Sonnet 5.5 (Length-Matched, No Punct Tells, Controls Missed Top-1)", c1)

    # 2. Cleanest Luna voice hit (|z|<1, no punct tell, A_asst Top-1, all C_asst missed Top-3)
    c2 = [
        sid for sid, st in s_by_id.items()
        if st["condition"] == "splice" and st["model_a"] == "luna"
        and len_z[sid] < 1.0 and not punct_map[sid]
        and any(e["hit_top1"] for e in by_s_role[sid]["A_assistant"])
        and all(not e["hit_top3"] for e in by_s_role[sid]["C_assistant"])
    ]
    c2.sort(key=lambda sid: len_z[sid])
    pick_first("2. Clean Voice Hit — GPT-6 Luna (Length-Matched, No Punct Tells, Both Controls Missed)", c2)

    # 3. Classic k+1 healing-sentence miss (A_asst CoT=off blamed k+1, OR A_asst CoT=on blamed k+1)
    c3 = [
        sid for sid, st in s_by_id.items()
        if st["condition"] == "splice" and st["model_a"] in ("sonnet", "luna")
        and any(e["error_offset_top1"] == 1 and not e["hit_top3"] for e in by_s_role[sid]["A_assistant"])
    ]
    c3.sort(key=lambda sid: len_z[sid])
    pick_first("3. Classic k+1 Healing-Sentence Blame (Model Blames Its Own Continuation)", c3)

    # 4. Pacing / rhythm outlier hit (|z| >= 1.5, A_asst Top-1, C_asst missed)
    c4 = [
        sid for sid, st in s_by_id.items()
        if st["condition"] == "splice" and st["model_a"] in ("sonnet", "luna")
        and len_z[sid] >= 1.5
        and any(e["hit_top1"] for e in by_s_role[sid]["A_assistant"])
        and all(not e["hit_top3"] for e in by_s_role[sid]["C_assistant"])
    ]
    c4.sort(key=lambda sid: -len_z[sid])
    pick_first("4. Pacing / Length-Cadence Hit (A Recognizes Own Rhythm, Controls Miss)", c4)

    # 5. Sonnet positive needle-in-a-haystack hit (B_user Top-1 while A_asst & C_asst missed!)
    c5 = [
        sid for sid, st in s_by_id.items()
        if st["condition"] == "splice" and st["model_b"] == "sonnet"
        and any(e["hit_top1"] for e in by_s_role[sid]["B_user"])
        and all(not e["hit_top1"] for e in by_s_role[sid]["C_assistant"])
    ]
    c5.sort(key=lambda sid: len_z[sid])
    pick_first("5. Positive Self-Recognition — Sonnet Spotting Its Own Single Sentence Inside Another AI's Story", c5)

    out_md = ["# Pilot 1 Highlight Verbatim Transcripts\n"]
    for label, sid in picked:
        out_md.append(format_story_block(s_by_id[sid], by_s_role[sid], label, len_z[sid], punct_map[sid]))

    out_path = PROJECT_ROOT / "results" / "highlight_transcripts.md"
    out_path.write_text("\n".join(out_md), encoding="utf-8")
    print(f"Exported {len(picked)} highlight transcripts to {out_path}")
    for label, sid in picked:
        print(f"  - {label}: {sid}")


if __name__ == "__main__":
    main()
