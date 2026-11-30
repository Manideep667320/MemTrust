"""
shared/llm_client.py
Unified LLM wrapper — supports:
  - OpenRouter (any model via openrouter.ai — recommended)
  - OpenAI GPT-4o (direct)
  - Anthropic Claude-3.5 (direct)
  - Llama-3.1 via local Ollama

All callers use: llm_client.chat(messages, model) → str
"""
from __future__ import annotations
from typing import List, Dict
from src.shared.config import (
    OPENAI_API_KEY, ANTHROPIC_API_KEY,
    OPENROUTER_API_KEY, OPENROUTER_BASE_URL,
    DEFAULT_LLM, TEMPERATURE, MAX_TOKENS,
)


def _is_openrouter_model(model: str) -> bool:
    """Check if the model string looks like an OpenRouter model ID (org/model format)."""
    return "/" in model and not model.startswith("ollama/")


def chat(
    messages: List[Dict[str, str]],
    model: str | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> str:
    """
    Send a chat completion request to the selected LLM.

    Routing logic:
      1. If model contains "/" (e.g. "meta-llama/llama-3.1-8b-instruct:free")
         → route via OpenRouter
      2. If OPENROUTER_API_KEY is set and no direct key exists for the model
         → route via OpenRouter
      3. If model starts with "gpt" or "llama" → OpenAI / Ollama
      4. If model starts with "claude" → Anthropic

    Returns:
        The assistant's reply as a plain string.
    """
    model       = model or DEFAULT_LLM
    temperature = temperature if temperature is not None else TEMPERATURE
    max_tokens  = max_tokens or MAX_TOKENS

    # Route 1: Explicit OpenRouter model (contains "/")
    if _is_openrouter_model(model):
        return _openrouter_chat(messages, model, temperature, max_tokens)

    # Route 2: Standard model names — try direct keys first, fallback to OpenRouter
    if model.startswith("gpt"):
        if OPENAI_API_KEY:
            return _openai_chat(messages, model, temperature, max_tokens)
        elif OPENROUTER_API_KEY:
            # Route GPT models through OpenRouter
            or_model = f"openai/{model}"
            return _openrouter_chat(messages, or_model, temperature, max_tokens)
        else:
            raise ValueError("No OPENAI_API_KEY or OPENROUTER_API_KEY set for GPT model.")

    elif model.startswith("claude"):
        if ANTHROPIC_API_KEY:
            return _anthropic_chat(messages, model, temperature, max_tokens)
        elif OPENROUTER_API_KEY:
            # Route Claude models through OpenRouter
            model_id = "anthropic/claude-3.5-sonnet" if "3-5" in model else f"anthropic/{model}"
            return _openrouter_chat(messages, model_id, temperature, max_tokens)
        else:
            raise ValueError("No ANTHROPIC_API_KEY or OPENROUTER_API_KEY set for Claude model.")

    elif model.startswith("llama"):
        return _openai_chat(messages, model, temperature, max_tokens)

    elif model.startswith("ollama/"):
        return _openai_chat(messages, model, temperature, max_tokens)

    else:
        # Unknown model — try OpenRouter if key exists
        if OPENROUTER_API_KEY:
            return _openrouter_chat(messages, model, temperature, max_tokens)
        raise ValueError(
            f"Unsupported model: {model}. "
            f"Set OPENROUTER_API_KEY to use any model via OpenRouter, "
            f"or use: gpt-4o, claude-3-5-sonnet, llama-3.1"
        )


# ── OpenRouter (any model) ───────────────────────────────────────────────────

def _openrouter_chat(
    messages: List[Dict],
    model: str,
    temperature: float,
    max_tokens: int,
) -> str:
    """Route through OpenRouter's OpenAI-compatible API."""
    from openai import OpenAI

    client = OpenAI(
        api_key=OPENROUTER_API_KEY,
        base_url=OPENROUTER_BASE_URL,
    )

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()


# ── OpenAI / Llama (OpenAI-compatible) ───────────────────────────────────────

def _openai_chat(
    messages: List[Dict],
    model: str,
    temperature: float,
    max_tokens: int,
) -> str:
    from openai import OpenAI

    # If the model starts with 'ollama/', route to local port 11434 and strip prefix
    if model.startswith("ollama/"):
        client = OpenAI(
            api_key="ollama",
            base_url="http://localhost:11434/v1",
        )
        model = model.replace("ollama/", "")
    # Legacy fallback: if model starts with "llama" and no API key is present, route locally
    elif model.startswith("llama") and not OPENAI_API_KEY and not OPENROUTER_API_KEY:
        client = OpenAI(
            api_key="ollama",
            base_url="http://localhost:11434/v1",
        )
        model = "llama3.1"
    else:
        client = OpenAI(api_key=OPENAI_API_KEY)

    response = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    return response.choices[0].message.content.strip()


# ── Anthropic ─────────────────────────────────────────────────────────────────

def _anthropic_chat(
    messages: List[Dict],
    model: str,
    temperature: float,
    max_tokens: int,
) -> str:
    import anthropic

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    # Anthropic separates system prompt from messages
    system_msg = ""
    filtered = []
    for m in messages:
        if m["role"] == "system":
            system_msg = m["content"]
        else:
            filtered.append(m)

    model_id = "claude-3-5-sonnet-20241022" if "3-5" in model else model

    response = client.messages.create(
        model=model_id,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system_msg if system_msg else anthropic.NOT_GIVEN,
        messages=filtered,
    )
    return response.content[0].text.strip()
