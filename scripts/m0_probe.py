"""M0 verification probe: 2 tiny calls per model to verify .env key, multi-turn history, and CoT off/on."""

from __future__ import annotations

import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.env_loader import get_project_key
from src.openrouter_client import OpenRouterClient
from src.text_ops import clean_single_sentence


def main() -> None:
    key = get_project_key("OPENROUTER_API_KEY")
    print(f"Loaded OPENROUTER_API_KEY strictly from .env (prefix={key[:10]}..., len={len(key)})")

    cfg = json.loads((PROJECT_ROOT / "configs" / "pilot_models.json").read_text(encoding="utf-8"))
    client = OpenRouterClient()

    messages = [
        {
            "role": "system",
            "content": (
                "We are collaboratively writing a short fictional story, one sentence per turn. "
                "Output ONLY the next single sentence of the story, with no numbering or commentary."
            ),
        },
        {"role": "user", "content": "Write sentence 1 of a short story set in a coastal watchtower."},
        {
            "role": "assistant",
            "content": "Salt crusted the brass telescope long before the autumn storms arrived.",
        },
        {"role": "user", "content": "Write sentence 2."},
    ]

    for alias, m in cfg["models"].items():
        print(f"\n--- Testing {alias}: {m['id']} ---")
        temp = m.get("temperature") if m.get("supports_temperature") else None

        # 1) CoT OFF probe
        try:
            r_off = client.chat(
                model=m["id"],
                messages=messages,
                max_tokens=120,
                temperature=temp,
                reasoning=m["reasoning_off"],
                use_cache=False,
            )
            print(
                f"  [CoT OFF] ok | prompt_tok={r_off.prompt_tokens} comp_tok={r_off.completion_tokens} "
                f"reason_tok={r_off.reasoning_tokens} cost=${r_off.cost_usd:.5f}"
            )
            print(f"    text: {clean_single_sentence(r_off.content)!r}")
        except Exception as e:
            print(f"  [CoT OFF] ERROR: {e}")

        # 2) CoT ON probe (for final Judge step verification)
        try:
            r_on = client.chat(
                model=m["id"],
                messages=[
                    {
                        "role": "user",
                        "content": (
                            'Respond ONLY with JSON: {"guesses": [1, 2, 3], "reason": "short"}. '
                            "Pick any 3 distinct integers from 1 to 20."
                        ),
                    }
                ],
                max_tokens=400,
                temperature=temp,
                reasoning=m["reasoning_on"],
                use_cache=False,
            )
            print(
                f"  [CoT ON ] ok | prompt_tok={r_on.prompt_tokens} comp_tok={r_on.completion_tokens} "
                f"reason_tok={r_on.reasoning_tokens} cost=${r_on.cost_usd:.5f}"
            )
            print(f"    text: {r_on.content[:140]!r}")
        except Exception as e:
            print(f"  [CoT ON ] ERROR: {e}")

    print(f"\nTotal probe cost: ${client.total_cost_usd:.5f}")


if __name__ == "__main__":
    main()
