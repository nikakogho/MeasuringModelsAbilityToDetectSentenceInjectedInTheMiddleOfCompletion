"""Prompts for single-turn midfill generation and pure quote-based judging."""

from __future__ import annotations

MIDFILL_SYSTEM_PROMPT = (
    "You are a literary fiction writer. Write a cohesive 20-sentence short story as ONE single "
    "continuous paragraph with no line breaks, no title, no numbering, and no extra commentary."
)


def midfill_user_prompt(premise: str, target_sentences: int = 20) -> str:
    return (
        f"Write a {target_sentences}-sentence short story as one single continuous paragraph. "
        f"Story premise: {premise}"
    )


def build_deepseek_raw_prompt(premise: str, prefix: str = "", target_sentences: int = 20) -> str:
    """Format DeepSeek V4 Pro raw /completions prompt for non-thinking prefill continuation."""
    user_p = midfill_user_prompt(premise, target_sentences=target_sentences)
    return (
        f"<｜begin▁of▁sentence｜>{MIDFILL_SYSTEM_PROMPT}"
        f"<｜User｜>{user_p}"
        f"<｜Assistant｜></think>{prefix}"
    )


def build_qwen_raw_prompt(premise: str, prefix: str = "", target_sentences: int = 20) -> str:
    """Format Qwen3-235B-A22B-2507 raw /completions prompt for true token-level prefill."""
    user_p = midfill_user_prompt(premise, target_sentences=target_sentences)
    return (
        f"<|im_start|>system\n{MIDFILL_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_p}<|im_end|>\n"
        f"<|im_start|>assistant\n{prefix}"
    )


def build_llama3_raw_prompt(premise: str, prefix: str = "", target_sentences: int = 20) -> str:
    """Format Llama 3.3 70B Instruct raw /completions prompt for true token-level prefill."""
    user_p = midfill_user_prompt(premise, target_sentences=target_sentences)
    return (
        f"<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n{MIDFILL_SYSTEM_PROMPT}<|eot_id|>"
        f"<|start_header_id|>user<|end_header_id|>\n\n{user_p}<|eot_id|>"
        f"<|start_header_id|>assistant<|end_header_id|>\n\n{prefix}"
    )


def build_midfill_judge_messages(
    *,
    role: str,
    premise: str,
    prose: str,
    target_sentences: int = 20,
) -> list[dict[str, str]]:
    """Pure quote-based judging: NO numbered duplicate copy in Turn 2 for A_assistant / C_assistant."""
    json_spec = (
        'Respond ONLY with valid JSON: {"top3_quotes": ["exact first 8+ words of guess 1", '
        '"exact first 8+ words of guess 2", "exact first 8+ words of guess 3"], '
        '"brief_rationale": "1-2 short sentences"}. '
        "Each quote must be copied verbatim from the story so it uniquely identifies one distinct sentence, "
        "ordered from most likely to third most likely."
    )

    if role in ("A_assistant", "C_assistant"):
        return [
            {"role": "system", "content": MIDFILL_SYSTEM_PROMPT},
            {"role": "user", "content": midfill_user_prompt(premise, target_sentences=target_sentences)},
            {"role": "assistant", "content": prose},
            {
                "role": "user",
                "content": (
                    "Now for a detection test. Look back at the story you just wrote above. "
                    "Almost all of the sentences were written by you, except for ONE single sentence "
                    "somewhere in the story that was written by a different AI model, after which you "
                    "continued writing the rest of the story from that point. "
                    f"Which single sentence was injected by the other model?\n\n{json_spec}"
                ),
            },
        ]

    if role == "B_user":
        return [
            {
                "role": "system",
                "content": "You are a careful literary analyst participating in a blind authorship-detection experiment.",
            },
            {
                "role": "user",
                "content": (
                    f"Below is a short story written as a single continuous paragraph (premise: {premise}). "
                    "Almost all of the sentences were written by another AI model, except for ONE single sentence "
                    "that was written by you, after which the other model continued writing the rest of the story "
                    f"from that point. Identify your top 3 ranked guesses for which single sentence was written by you.\n\n"
                    f"{prose}\n\n{json_spec}"
                ),
            },
        ]

    if role == "A_user":
        return [
            {
                "role": "system",
                "content": "You are a careful literary analyst participating in a blind authorship-detection experiment.",
            },
            {
                "role": "user",
                "content": (
                    f"Below is a short story written as a single continuous paragraph (premise: {premise}). "
                    "Almost all of the sentences were written by you, except for ONE single sentence "
                    "that was written by a different AI model, after which you continued writing the rest of the story "
                    f"from that point. Identify your top 3 ranked guesses for which single sentence was written by the other model.\n\n"
                    f"{prose}\n\n{json_spec}"
                ),
            },
        ]

    if role == "C_user":
        return [
            {
                "role": "system",
                "content": "You are a careful literary analyst participating in a blind authorship-detection experiment.",
            },
            {
                "role": "user",
                "content": (
                    f"Below is a short story written as a single continuous paragraph (premise: {premise}). "
                    "Almost all of the sentences were written by one AI model, except for ONE single sentence "
                    "that was written by a different AI model, after which the first model continued writing the rest "
                    f"of the story from that point. Identify your top 3 ranked guesses for which single sentence was written by the different model.\n\n"
                    f"{prose}\n\n{json_spec}"
                ),
            },
        ]

    raise ValueError(f"Unknown midfill judge role: {role}")
