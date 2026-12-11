"""Minimal, resumable, disk-cached OpenRouter Chat Completions client (stdlib only)."""

from __future__ import annotations

import hashlib
import json
import random
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.env_loader import PROJECT_ROOT, get_project_key

OPENROUTER_CHAT_URL = "https://openrouter.ai/api/v1/chat/completions"
OPENROUTER_COMPLETIONS_URL = "https://openrouter.ai/api/v1/completions"


@dataclass
class ChatResult:
    content: str
    reasoning: str | None
    model: str
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    cached_tokens: int
    cache_write_tokens: int
    cost_usd: float
    finish_reason: str | None
    cached: bool
    raw: dict[str, Any]


def _apply_anthropic_cache_control(
    messages: list[dict[str, Any]], breakpoint_idx: int | None
) -> list[dict[str, Any]]:
    """Attach Anthropic ephemeral cache_control to one message block without mutating input."""
    if breakpoint_idx is None or not (0 <= breakpoint_idx < len(messages)):
        return messages
    out: list[dict[str, Any]] = []
    for i, msg in enumerate(messages):
        if i == breakpoint_idx and isinstance(msg.get("content"), str):
            out.append(
                {
                    "role": msg["role"],
                    "content": [
                        {
                            "type": "text",
                            "text": msg["content"],
                            "cache_control": {"type": "ephemeral"},
                        }
                    ],
                }
            )
        else:
            out.append(msg)
    return out


class OpenRouterClient:
    def __init__(
        self,
        cache_dir: Path | None = None,
        timeout: float = 90.0,
        max_retries: int = 4,
    ) -> None:
        self.api_key = get_project_key("OPENROUTER_API_KEY")
        self.cache_dir = cache_dir or (PROJECT_ROOT / "data" / "cache" / "openrouter")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.timeout = timeout
        self.max_retries = max_retries
        self._lock = threading.Lock()
        self.total_cost_usd = 0.0
        self.total_calls = 0
        self.cache_hits = 0

    @staticmethod
    def _cache_key(payload: dict[str, Any]) -> str:
        canonical = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(canonical).hexdigest()

    def _cache_path(self, key: str) -> Path:
        return self.cache_dir / key[:2] / f"{key}.json"

    def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 256,
        temperature: float | None = None,
        reasoning: dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        provider: dict[str, Any] | None = None,
        cache_breakpoint_idx: int | None = None,
        cache_salt: str | None = None,
        use_cache: bool = True,
        require_non_empty: bool = True,
    ) -> ChatResult:
        req_messages = (
            _apply_anthropic_cache_control(messages, cache_breakpoint_idx)
            if model.startswith("anthropic/")
            else messages
        )
        payload: dict[str, Any] = {
            "model": model,
            "messages": req_messages,
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = temperature
        if reasoning is not None:
            payload["reasoning"] = reasoning
        if response_format is not None:
            payload["response_format"] = response_format

        cache_payload = dict(payload)
        if cache_salt is not None:
            cache_payload["_cache_salt"] = cache_salt
        key = self._cache_key(cache_payload)
        cpath = self._cache_path(key)

        if use_cache and cpath.exists():
            raw = json.loads(cpath.read_text(encoding="utf-8"))
            parsed = self._parse_response(raw, cached=True)
            if (not require_non_empty) or parsed.content:
                with self._lock:
                    self.cache_hits += 1
                return parsed

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Title": "Mid-Stream Splice Awareness Pilot",
        }

        bad_providers: list[str] = []
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req_payload = dict(payload)
            if provider is not None or bad_providers:
                p_cfg = dict(provider or {})
                if bad_providers:
                    merged_ignore = list(dict.fromkeys(list(p_cfg.get("ignore") or []) + bad_providers))
                    p_cfg["ignore"] = merged_ignore
                req_payload["provider"] = p_cfg
            body = json.dumps(req_payload).encode("utf-8")
            req = urllib.request.Request(
                OPENROUTER_CHAT_URL, data=body, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                if "error" in raw:
                    raise RuntimeError(f"OpenRouter API error: {raw['error']}")
                res = self._parse_response(raw, cached=False)
                with self._lock:
                    self.total_calls += 1
                    self.total_cost_usd += res.cost_usd
                if require_non_empty and not res.content:
                    prov_name = raw.get("provider")
                    if isinstance(prov_name, str) and prov_name and prov_name not in bad_providers:
                        bad_providers.append(prov_name)
                    raise RuntimeError(
                        f"Empty content from {model} (provider={prov_name}, finish={res.finish_reason})"
                    )
                if use_cache:
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    tmp = cpath.with_suffix(".tmp")
                    tmp.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(cpath)
                return res
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                last_err = RuntimeError(f"HTTP {e.code} for {model}: {err_body[:500]}")
                # Do not retry permanent 4xx errors other than 429/408
                if e.code in (400, 401, 402, 403, 404, 422):
                    raise last_err
            except Exception as e:
                last_err = e

            sleep_s = (1.5 ** attempt) + random.uniform(0.1, 0.6)
            time.sleep(sleep_s)

        raise RuntimeError(f"Failed after {self.max_retries} attempts for {model}: {last_err}")

    def complete_raw(
        self,
        *,
        model: str,
        prompt: str,
        max_tokens: int = 256,
        temperature: float | None = None,
        provider: dict[str, Any] | None = None,
        cache_salt: str | None = None,
        use_cache: bool = True,
        require_non_empty: bool = True,
    ) -> ChatResult:
        """Call OpenRouter's /api/v1/completions raw text endpoint (used for DeepSeek true midfill)."""
        payload: dict[str, Any] = {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
        }
        if temperature is not None:
            payload["temperature"] = temperature

        cache_payload = dict(payload)
        cache_payload["_endpoint"] = "completions"
        if cache_salt is not None:
            cache_payload["_cache_salt"] = cache_salt
        key = self._cache_key(cache_payload)
        cpath = self._cache_path(key)

        if use_cache and cpath.exists():
            raw = json.loads(cpath.read_text(encoding="utf-8"))
            parsed = self._parse_completion_response(raw, cached=True)
            if (not require_non_empty) or parsed.content:
                with self._lock:
                    self.cache_hits += 1
                return parsed

        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-Title": "Mid-Stream Splice Awareness Midfill",
        }
        bad_providers: list[str] = []
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            req_payload = dict(payload)
            if provider is not None or bad_providers:
                p_cfg = dict(provider or {})
                if bad_providers:
                    p_cfg["ignore"] = list(dict.fromkeys(list(p_cfg.get("ignore") or []) + bad_providers))
                req_payload["provider"] = p_cfg
            body = json.dumps(req_payload).encode("utf-8")
            req = urllib.request.Request(
                OPENROUTER_COMPLETIONS_URL, data=body, headers=headers, method="POST"
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                if "error" in raw:
                    raise RuntimeError(f"OpenRouter API error: {raw['error']}")
                res = self._parse_completion_response(raw, cached=False)
                with self._lock:
                    self.total_calls += 1
                    self.total_cost_usd += res.cost_usd
                if require_non_empty and not res.content:
                    prov_name = raw.get("provider")
                    if isinstance(prov_name, str) and prov_name and prov_name not in bad_providers:
                        bad_providers.append(prov_name)
                    raise RuntimeError(f"Empty completion from {model} (provider={prov_name})")
                if use_cache:
                    cpath.parent.mkdir(parents=True, exist_ok=True)
                    tmp = cpath.with_suffix(".tmp")
                    tmp.write_text(json.dumps(raw, ensure_ascii=False), encoding="utf-8")
                    tmp.replace(cpath)
                return res
            except urllib.error.HTTPError as e:
                err_body = ""
                try:
                    err_body = e.read().decode("utf-8", errors="replace")
                except Exception:
                    pass
                last_err = RuntimeError(f"HTTP {e.code} for {model}: {err_body[:500]}")
                if e.code in (400, 401, 402, 403, 404, 422):
                    raise last_err
            except Exception as e:
                last_err = e
            time.sleep((1.5 ** attempt) + random.uniform(0.1, 0.6))
        raise RuntimeError(f"Failed raw completion after {self.max_retries} attempts for {model}: {last_err}")

    @staticmethod
    def _parse_completion_response(raw: dict[str, Any], *, cached: bool) -> ChatResult:
        choice = (raw.get("choices") or [{}])[0]
        content = (choice.get("text") or "").strip()
        usage = raw.get("usage") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        return ChatResult(
            content=content,
            reasoning=None,
            model=raw.get("model", ""),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            reasoning_tokens=0,
            cached_tokens=int(prompt_details.get("cached_tokens") or 0),
            cache_write_tokens=int(prompt_details.get("cache_write_tokens") or 0),
            cost_usd=float(usage.get("cost") or 0.0),
            finish_reason=choice.get("finish_reason"),
            cached=cached,
            raw=raw,
        )

    @staticmethod
    def _parse_response(raw: dict[str, Any], *, cached: bool) -> ChatResult:
        choice = (raw.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        content = (msg.get("content") or "").strip()
        reasoning = msg.get("reasoning")
        usage = raw.get("usage") or {}
        comp_details = usage.get("completion_tokens_details") or {}
        prompt_details = usage.get("prompt_tokens_details") or {}
        return ChatResult(
            content=content,
            reasoning=reasoning,
            model=raw.get("model", ""),
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            reasoning_tokens=int(comp_details.get("reasoning_tokens") or 0),
            cached_tokens=int(prompt_details.get("cached_tokens") or 0),
            cache_write_tokens=int(prompt_details.get("cache_write_tokens") or 0),
            cost_usd=float(usage.get("cost") or 0.0),
            finish_reason=choice.get("finish_reason"),
            cached=cached,
            raw=raw,
        )
