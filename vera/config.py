"""
Configuration and multi-provider LLM client for Vera AI.

Supports Groq (primary fast inference), OpenAI, Google Gemini, Anthropic,
DeepSeek, and OpenRouter via environment variables, with automatic fallback
and deterministic (temperature=0) JSON generation.
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any, Optional

import httpx
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger("vera.llm")

TEAM_NAME = os.getenv("TEAM_NAME", "Atharv_DTU_2027")
TEAM_MEMBERS = [m.strip() for m in os.getenv("TEAM_MEMBERS", "Atharv").split(",") if m.strip()]
CONTACT_EMAIL = os.getenv("CONTACT_EMAIL", "atharv@dtu.ac.in")
BOT_VERSION = os.getenv("BOT_VERSION", "1.0.0")
SUBMITTED_AT = os.getenv("SUBMITTED_AT", "2026-04-29T08:00:00Z")

DB_PATH = os.getenv("VERA_DB_PATH", os.path.join(os.path.dirname(os.path.dirname(__file__)), "vera_state.sqlite3"))
LLM_TIMEOUT = float(os.getenv("LLM_TIMEOUT_SECONDS", "9.0"))


def _ordered_models(explicit_model: str, defaults: list[str]) -> list[str]:
    """Place explicit_model first while keeping backup models intact for failover."""
    if not explicit_model:
        return list(defaults)
    return [explicit_model] + [m for m in defaults if m != explicit_model]


def get_active_provider_config() -> dict[str, Any]:
    """Detect configured LLM provider and ordered model candidates."""
    explicit_provider = os.getenv("LLM_PROVIDER", "").strip().lower()
    explicit_model = os.getenv("LLM_MODEL", "").strip()

    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    openrouter_key = os.getenv("OPENROUTER_API_KEY", "").strip()
    deepseek_key = os.getenv("DEEPSEEK_API_KEY", "").strip()
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()

    if explicit_provider == "groq" or (not explicit_provider and groq_key):
        models = _ordered_models(
            explicit_model,
            [
                "openai/gpt-oss-120b",
                "openai/gpt-oss-20b",
                "qwen/qwen3.8-27b",
            ],
        )
        return {
            "provider": "groq",
            "api_key": groq_key,
            "base_url": "https://api.groq.com/openai/v1/chat/completions",
            "models": [m for m in models if m],
        }

    if explicit_provider == "openai" or (not explicit_provider and openai_key):
        models = _ordered_models(explicit_model, ["gpt-4o", "gpt-4o-mini"])
        return {
            "provider": "openai",
            "api_key": openai_key,
            "base_url": "https://api.openai.com/v1/chat/completions",
            "models": models,
        }

    if explicit_provider == "gemini" or (not explicit_provider and gemini_key):
        models = _ordered_models(explicit_model, ["gemini-2.5-flash", "gemini-2.0-flash"])
        return {
            "provider": "gemini",
            "api_key": gemini_key,
            "base_url": "https://generativelanguage.googleapis.com/v1beta/models",
            "models": models,
        }

    if explicit_provider == "deepseek" or (not explicit_provider and deepseek_key):
        models = _ordered_models(explicit_model, ["deepseek-chat"])
        return {
            "provider": "deepseek",
            "api_key": deepseek_key,
            "base_url": "https://api.deepseek.com/v1/chat/completions",
            "models": models,
        }

    if explicit_provider == "openrouter" or (not explicit_provider and openrouter_key):
        models = _ordered_models(explicit_model, ["openai/gpt-oss-120b"])
        return {
            "provider": "openrouter",
            "api_key": openrouter_key,
            "base_url": "https://openrouter.ai/api/v1/chat/completions",
            "models": models,
        }

    if explicit_provider == "anthropic" or (not explicit_provider and anthropic_key):
        models = _ordered_models(explicit_model, ["claude-3-5-sonnet-20241022"])
        return {
            "provider": "anthropic",
            "api_key": anthropic_key,
            "base_url": "https://api.anthropic.com/v1/messages",
            "models": models,
        }

    return {
        "provider": "deterministic_hybrid",
        "api_key": "",
        "base_url": "",
        "models": ["openai/gpt-oss-120b"],
    }


def get_reported_model_name() -> str:
    cfg = get_active_provider_config()
    if cfg["provider"] == "deterministic_hybrid":
        return os.getenv("REPORTED_MODEL", "groq/openai/gpt-oss-120b")
    primary = cfg["models"][0] if cfg["models"] else "openai/gpt-oss-120b"
    if primary.startswith(f"{cfg['provider']}/"):
        return primary
    return f"{cfg['provider']}/{primary}"


def extract_json_dict(raw_text: str) -> Optional[dict[str, Any]]:
    """Extract and parse a JSON object from raw LLM text (handling <think> blocks and fences)."""
    if not raw_text:
        return None
    cleaned = re.sub(r"<think>[\s\S]*?</think>", "", raw_text).strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except Exception:
        pass

    match = re.search(r"\{[\s\S]*\}", cleaned)
    if match:
        try:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
        except Exception:
            pass
    return None


_COOLDOWN_UNTIL: dict[str, float] = {}


def _is_model_cooled_down(model: str) -> bool:
    until = _COOLDOWN_UNTIL.get(model, 0.0)
    return time.time() < until


def call_llm_json(system_prompt: str, user_prompt: str, max_tokens: int = 650) -> Optional[dict[str, Any]]:
    """
    Synchronous deterministic (temperature=0) LLM call returning a parsed JSON dict.
    Tries configured candidate models in order and returns None if unavailable or on error.
    """
    cfg = get_active_provider_config()
    api_key = cfg.get("api_key", "")
    provider = cfg.get("provider", "")
    if not api_key:
        return None

    with httpx.Client(timeout=LLM_TIMEOUT) as client:
        for model in cfg.get("models", []):
            if _is_model_cooled_down(model):
                continue
            try:
                if provider in {"groq", "openai", "deepseek", "openrouter"}:
                    headers = {
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                        "User-Agent": "VeraAI-Magicpin/1.0",
                    }
                    if provider == "openrouter":
                        headers["HTTP-Referer"] = "https://magicpin.com"
                    effective_max_tokens = max(max_tokens, 700) if model.startswith("openai/gpt-oss") else max_tokens
                    payload: dict[str, Any] = {
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.0,
                        "max_tokens": effective_max_tokens,
                        "response_format": {"type": "json_object"},
                    }
                    if model.startswith("openai/gpt-oss"):
                        payload["reasoning_effort"] = "low"

                    resp = client.post(cfg["base_url"], headers=headers, json=payload)
                    if resp.status_code == 429:
                        err_text = resp.text.lower()
                        if "tokens per day" in err_text or "tpd" in err_text:
                            _COOLDOWN_UNTIL[model] = time.time() + 600.0
                            logger.warning("Model %s hit daily token limit; failing over.", model)
                            continue
                        retry_after = resp.headers.get("retry-after")
                        wait_s = float(retry_after) if retry_after else 2.0
                        if wait_s <= 2.2:
                            time.sleep(wait_s + 0.2)
                            resp = client.post(cfg["base_url"], headers=headers, json=payload)
                        if resp.status_code == 429:
                            _COOLDOWN_UNTIL[model] = time.time() + min(max(wait_s, 8.0), 60.0)
                            logger.warning("Model %s hit rate limit (wait=%.1fs); failing over.", model, wait_s)
                            continue
                    if resp.status_code >= 400 and ("response_format" in payload or "reasoning_effort" in payload):
                        # Retry once without response_format / reasoning_effort if model rejects them
                        payload.pop("response_format", None)
                        payload.pop("reasoning_effort", None)
                        resp = client.post(cfg["base_url"], headers=headers, json=payload)
                    resp.raise_for_status()
                    content = resp.json()["choices"][0]["message"]["content"]
                    parsed = extract_json_dict(content)
                    if parsed:
                        return parsed

                elif provider == "gemini":
                    url = f"{cfg['base_url']}/{model}:generateContent?key={api_key}"
                    payload = {
                        "systemInstruction": {"parts": [{"text": system_prompt}]},
                        "contents": [{"parts": [{"text": user_prompt}]}],
                        "generationConfig": {
                            "temperature": 0.0,
                            "maxOutputTokens": max_tokens,
                            "responseMimeType": "application/json",
                        },
                    }
                    resp = client.post(url, json=payload)
                    resp.raise_for_status()
                    content = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
                    parsed = extract_json_dict(content)
                    if parsed:
                        return parsed

                elif provider == "anthropic":
                    headers = {
                        "x-api-key": api_key,
                        "anthropic-version": "2023-06-01",
                        "Content-Type": "application/json",
                    }
                    payload = {
                        "model": model,
                        "max_tokens": max_tokens,
                        "temperature": 0.0,
                        "system": system_prompt,
                        "messages": [{"role": "user", "content": user_prompt}],
                    }
                    resp = client.post(cfg["base_url"], headers=headers, json=payload)
                    resp.raise_for_status()
                    content = resp.json()["content"][0]["text"]
                    parsed = extract_json_dict(content)
                    if parsed:
                        return parsed

            except Exception as exc:
                logger.warning("LLM call failed for provider=%s model=%s: %s", provider, model, exc)
                continue

    return None
