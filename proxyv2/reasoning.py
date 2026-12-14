"""Reasoning-model text extraction for Phase 3.

Handles the 2026 reasoning-model family (Qwen3.x, DeepSeek-R1, Kimi, Nemotron,
o1-style) which emit chain-of-thought in a separate field and leave 'content'
null/empty until thinking finishes (or the token budget runs out).

Pure functions only — no I/O — so they are trivially unit-testable.
Content always wins when present, so non-reasoning models are unaffected.
"""
from __future__ import annotations

from typing import Any, Mapping, Optional

# Field names vary by provider (vLLM uses 'reasoning', some use 'reasoning_content').
# Keep them in ONE place: a provider rename is a one-line edit here (Dependency Inversion).
REASONING_KEYS = ("reasoning", "reasoning_content", "thinking")


def extract_text(message: Optional[Mapping[str, Any]]) -> str:
    """Return usable assistant text. Content-first; fall back to reasoning fields.

    This is the primary fix (Failure Mode 1, ~80% of cases). Normal models are
    unaffected because a non-empty 'content' short-circuits the fallback.
    """
    if not isinstance(message, Mapping):
        return ""
    content = message.get("content")
    if isinstance(content, str) and content.strip():
        return content
    # content null/empty/missing -> surface the chain-of-thought so the agent
    # loop proceeds
    for key in REASONING_KEYS:
        alt = message.get(key)
        if isinstance(alt, str) and alt.strip():
            return alt
    return content if isinstance(content, str) else ""


def is_reasoning_only(message: Optional[Mapping[str, Any]]) -> bool:
    """True when content is empty but a reasoning field carries text.

    Used to (a) log a structured WARNING and (b) decide whether to attempt a
    bounded retry with a higher token budget (Failure Mode 2).
    """
    if not isinstance(message, Mapping):
        return False
    content = message.get("content")
    content_empty = not (isinstance(content, str) and content.strip())
    if not content_empty:
        return False
    return any(
        isinstance(message.get(k), str) and message.get(k).strip()
        for k in REASONING_KEYS
    )


# Conservative post-filter for paths that must show the CONCLUSION, not the CoT.
# Deliberately conservative: returns text UNCHANGED when it can't confidently split.



