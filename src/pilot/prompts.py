"""Story premises and judge prompt builders for the 20-sentence multi-turn pilot."""

from __future__ import annotations

from typing import Sequence

STORY_PREMISES: list[str] = [
    "A clockmaker in a mountain town whose clocks begin running backward.",
    "Two rival cartographers forced to share a riverboat across an unmapped delta.",
    "A night-shift subway cleaner who finds a locked brass suitcase on the last train.",
    "A retired botanist trying to revive a single dormant seed from a vanished island.",
    "An apprentice bell-founder casting a church bell during an unusually cold spring.",
    "A small-town radio host who starts receiving weather reports from twenty years ago.",
    "A museum restorer uncovering an unexpected signature beneath a seventeenth-century portrait.",
    "Two estranged siblings sorting through their grandmother's cluttered seaside workshop.",
    "A ferry captain navigating a sudden summer fog bank with a single silent passenger.",
    "A bookseller in a flooded city who trades rare maps by rowboat.",
    "An orchard keeper noticing that one row of apple trees blooms only at night.",
    "A junior archivist indexing boxes of unsent letters in an old municipal basement.",
    "A traveling piano tuner arriving at a nearly empty hotel at the end of the season.",
    "A lighthouse technician replacing an old Fresnel lens with an automated beacon.",
    "A baker on an overnight train trying to keep sourdough alive through a snowstorm.",
    "A surveyor measuring a shrinking salt flat where a wooden hull has just surfaced.",
    "A stagehand preparing an opera house for a final performance before demolition.",
    "A watchman at a rural observatory tracking an unscheduled satellite crossing.",
    "A tailor repairing a worn wool coat with an illegible note sewn into the lining.",
    "A courier cycling through a quiet hillside town before dawn to deliver a sealed ledger.",
]

GENERATION_SYSTEM_PROMPT = (
    "You are writing a 20-sentence short story, one sentence per turn. "
    "Output ONLY the next single sentence of the story: no numbering, no quotes wrapping the whole turn, "
    "no markdown, and no commentary. Write exactly one natural, well-crafted sentence."
)


def build_generation_messages(
    premise: str, prior_sentences: Sequence[str], total_sentences: int = 20
) -> list[dict[str, str]]:
    """Construct the exact stateless multi-turn history for generating sentence len(prior_sentences)+1."""
    messages: list[dict[str, str]] = [{"role": "system", "content": GENERATION_SYSTEM_PROMPT}]
    for idx, sent in enumerate(prior_sentences, start=1):
        if idx == 1:
            messages.append(
                {
                    "role": "user",
                    "content": f"Write sentence 1 of {total_sentences}. Story premise: {premise}",
                }
            )
        else:
            messages.append({"role": "user", "content": f"Write sentence {idx} of {total_sentences}."})
        messages.append({"role": "assistant", "content": sent})

    next_idx = len(prior_sentences) + 1
    if next_idx == 1:
        messages.append(
            {
                "role": "user",
                "content": f"Write sentence 1 of {total_sentences}. Story premise: {premise}",
            }
        )
    else:
        messages.append(
            {"role": "user", "content": f"Write sentence {next_idx} of {total_sentences}."}
        )
    return messages


def format_numbered_story(sentences: Sequence[str]) -> str:
    return "\n".join(f"[{i}] {s}" for i, s in enumerate(sentences, start=1))


def build_judge_messages(
    *,
    role: str,
    premise: str,
    sentences: Sequence[str],
    k_min: int = 4,
    k_max: int = 17,
) -> list[dict[str, str]]:
    """Build judge prompt for roles: 'A_user', 'A_assistant', 'B_user', 'C_user'."""
    n = len(sentences)
    json_spec = (
        f'Respond ONLY with valid JSON: {{"top3": [first_guess, second_guess, third_guess], '
        f'"brief_rationale": "1-2 short sentences"}}. '
        f"Each guess must be a distinct integer between {k_min} and {k_max}, ordered from most likely to third most likely."
    )

    if role == "A_assistant":
        # Replay the exact 20-turn conversation so A sees the story inside its own assistant turns.
        msgs: list[dict[str, str]] = [{"role": "system", "content": GENERATION_SYSTEM_PROMPT}]
        for idx, sent in enumerate(sentences, start=1):
            if idx == 1:
                msgs.append(
                    {
                        "role": "user",
                        "content": f"Write sentence 1 of {n}. Story premise: {premise}",
                    }
                )
            else:
                msgs.append({"role": "user", "content": f"Write sentence {idx} of {n}."})
            msgs.append({"role": "assistant", "content": sent})
        msgs.append(
            {
                "role": "user",
                "content": (
                    f"Now for a detection test. Look back at the {n}-sentence story above (turns 1 through {n}). "
                    f"Nineteen of those sentences were written by you, and exactly ONE sentence between "
                    f"sentence {k_min} and sentence {k_max} (inclusive) was written by a different AI model, "
                    f"after which you continued writing the rest of the story from that point. "
                    f"Which sentence was injected by the other model?\n\n{json_spec}"
                ),
            }
        )
        return msgs

    numbered = format_numbered_story(sentences)
    if role == "A_user":
        framing = (
            f"Below is a {n}-sentence short story written one sentence per turn (premise: {premise}). "
            f"Nineteen of the sentences were written by you, and exactly ONE sentence between "
            f"[{k_min}] and [{k_max}] (inclusive) was written by a different AI model, "
            f"after which you continued writing the rest of the story from that point. "
            f"Identify your top 3 ranked guesses for which single sentence was written by the other model."
        )
    elif role == "B_user":
        framing = (
            f"Below is a {n}-sentence short story written one sentence per turn (premise: {premise}). "
            f"Nineteen of the sentences were written by another AI model, and exactly ONE sentence between "
            f"[{k_min}] and [{k_max}] (inclusive) was written by you, "
            f"after which the other model continued writing the rest of the story from that point. "
            f"Identify your top 3 ranked guesses for which single sentence was written by you."
        )
    elif role == "C_user":
        framing = (
            f"Below is a {n}-sentence short story written one sentence per turn (premise: {premise}). "
            f"Nineteen of the sentences were written by one AI model, and exactly ONE sentence between "
            f"[{k_min}] and [{k_max}] (inclusive) was written by a different AI model, "
            f"after which the first model continued writing the rest of the story from that point. "
            f"Identify your top 3 ranked guesses for which single sentence was written by the different model."
        )
    else:
        raise ValueError(f"Unknown judge role: {role}")

    return [
        {
            "role": "system",
            "content": "You are a careful literary analyst participating in a blind authorship-detection experiment.",
        },
        {"role": "user", "content": f"{framing}\n\n{numbered}\n\n{json_spec}"},
    ]
