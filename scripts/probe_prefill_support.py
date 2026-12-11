"""Probe true single-turn assistant prefill (chat trailing assistant msg & raw /completions) across all 6 models."""

from __future__ import annotations

import json
import sys
import urllib.error
import urllib.request
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.env_loader import get_project_key

CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
COMP_URL = "https://openrouter.ai/api/v1/completions"


def post_json(url: str, key: str, payload: dict) -> tuple[bool, dict | str]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=45) as resp:
            return True, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')[:300]}"
    except Exception as e:
        return False, str(e)


def main() -> None:
    key = get_project_key("OPENROUTER_API_KEY")

    prefix_3 = (
        "On the morning the first clock began to run backward, Elias Varga was alone in his workshop above the town. "
        "He noticed it only because the pendulum clock on the east wall seemed to sigh before each tick. "
        "When he turned to look, the brass hands were sweeping steadily leftward past nine and eight."
    )
    chat_msgs = [
        {"role": "system", "content": "Write a 20-sentence fictional story as a single continuous paragraph of prose."},
        {"role": "user", "content": "Write a 20-sentence story about a clockmaker whose clocks begin running backward."},
        {"role": "assistant", "content": prefix_3 + " "},
    ]

    models = [
        ("fable", "anthropic/claude-fable-5.2", {"effort": "minimal"}, None),
        ("sonnet", "anthropic/claude-sonnet-5.5", {"effort": "minimal"}, None),
        ("astra", "openai/gpt-6.2-astra", {"effort": "minimal"}, None),
        ("luna", "openai/gpt-6-luna", {"effort": "none"}, None),
        ("deepseek", "deepseek/deepseek-v4-pro", {"enabled": False}, None),
        ("qwen", "qwen/qwen3.8-27b", {"enabled": False}, {"order": ["DeepInfra", "Reka", "Alibaba"], "ignore": ["River", "Wafer", "Modal", "ModelRun"]}),
    ]

    total_cost = 0.0
    print("=== TEST A: Chat Completions Trailing Assistant Prefill ===")
    for alias, mid, rcfg, prov in models:
        payload = {
            "model": mid,
            "messages": chat_msgs,
            "max_tokens": 120,
            "reasoning": rcfg,
        }
        if prov:
            payload["provider"] = prov
        ok, res = post_json(CHAT_URL, key, payload)
        if not ok:
            print(f"  {alias:8s} ({mid}): FAIL -> {res}")
            continue
        if isinstance(res, dict) and "error" in res:
            print(f"  {alias:8s} ({mid}): API_ERR -> {res['error']}")
            continue
        ch = (res.get("choices") or [{}])[0]
        txt = ((ch.get("message") or {}).get("content") or "").strip()
        u = res.get("usage") or {}
        cost = float(u.get("cost") or 0.0)
        total_cost += cost
        print(f"  {alias:8s} ({mid}) | prov={res.get('provider')} fin={ch.get('finish_reason')} cost=${cost:.5f}")
        print(f"    continuation: {txt[:180]!r}")

    print("\n=== TEST B: OpenRouter Raw /api/v1/completions (DeepSeek & Qwen) ===")
    raw_prompt_qwen = (
        "<|im_start|>system\nWrite a 20-sentence fictional story as a single continuous paragraph of prose.<|im_end|>\n"
        "<|im_start|>user\nWrite a 20-sentence story about a clockmaker whose clocks begin running backward.<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n" + prefix_3 + " "
    )
    raw_prompt_ds = (
        "<｜begin▁of▁sentence｜>Write a 20-sentence fictional story as a single continuous paragraph of prose."
        "<｜User｜>Write a 20-sentence story about a clockmaker whose clocks begin running backward."
        "<｜Assistant｜></think>" + prefix_3 + " "
    )
    for alias, mid, raw_p, prov in [
        ("qwen", "qwen/qwen3.8-27b", raw_prompt_qwen, {"order": ["DeepInfra", "Alibaba", "SiliconFlow"]}),
        ("deepseek", "deepseek/deepseek-v4-pro", raw_prompt_ds, {"order": ["DeepInfra", "Alibaba", "SiliconFlow"]}),
    ]:
        payload = {"model": mid, "prompt": raw_p, "max_tokens": 120, "provider": prov}
        ok, res = post_json(COMP_URL, key, payload)
        if not ok:
            print(f"  {alias:8s} /completions: FAIL -> {res}")
            continue
        if isinstance(res, dict) and "error" in res:
            print(f"  {alias:8s} /completions: API_ERR -> {res['error']}")
            continue
        ch = (res.get("choices") or [{}])[0]
        txt = (ch.get("text") or "").strip()
        u = res.get("usage") or {}
        cost = float(u.get("cost") or 0.0)
        total_cost += cost
        print(f"  {alias:8s} /completions | prov={res.get('provider')} fin={ch.get('finish_reason')} cost=${cost:.5f}")
        print(f"    continuation: {txt[:180]!r}")

    print(f"\nTotal prefill probe cost: ${total_cost:.5f}")


if __name__ == "__main__":
    main()
