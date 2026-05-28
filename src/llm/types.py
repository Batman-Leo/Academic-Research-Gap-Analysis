"""Types and constants for runtime/provider selection."""

from __future__ import annotations

from typing import Literal

RuntimeMode = Literal["direct_api", "cursor_sdk"]
LlmProvider = Literal["anthropic", "openai_compatible"]

