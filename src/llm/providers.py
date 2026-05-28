"""Unified chat-model factory.

This module centralizes provider selection so agent nodes do not hardcode
Anthropic/OpenAI-compatible branching logic.
"""

from __future__ import annotations

from typing import Any

from src.config import Settings


def validate_llm_settings(settings: Settings) -> str | None:
    """Validate required credentials for the selected provider.

    Returns:
        None when config is valid, otherwise a human-readable error string.
    """
    if settings.llm_provider == "anthropic":
        if not settings.anthropic_api_key:
            return "ANTHROPIC_API_KEY not set for llm_provider=anthropic."
        return None

    if settings.llm_provider == "openai_compatible":
        if not settings.openai_compatible_api_key:
            return (
                "OPENAI_COMPATIBLE_API_KEY not set for "
                "llm_provider=openai_compatible."
            )
        if not settings.openai_compatible_base_url:
            return (
                "OPENAI_COMPATIBLE_BASE_URL not set for "
                "llm_provider=openai_compatible."
            )
        return None

    return f"Unsupported llm_provider: {settings.llm_provider}"


def create_chat_model(settings: Settings, max_tokens: int = 1024, temperature: float = 0) -> Any:
    """Create a chat model for the configured provider.

    Supports:
      - anthropic via langchain_anthropic.ChatAnthropic
      - openai_compatible via langchain_openai.ChatOpenAI (base_url)
    """
    err = validate_llm_settings(settings)
    if err:
        raise ValueError(err)

    if settings.llm_provider == "anthropic":
        from langchain_anthropic import ChatAnthropic

        return ChatAnthropic(
            model=settings.llm_model,
            api_key=settings.anthropic_api_key,
            max_tokens=max_tokens,
            temperature=temperature,
        )

    from langchain_openai import ChatOpenAI

    return ChatOpenAI(
        model=settings.llm_model,
        api_key=settings.openai_compatible_api_key,
        base_url=settings.openai_compatible_base_url,
        max_tokens=max_tokens,
        temperature=temperature,
    )

