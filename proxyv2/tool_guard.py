"""Tool output protection: truncate oversized tool results with spool-to-file.

Prevents a single large tool result from consuming the entire context budget.
Full output is preserved on disk; the model gets a truncated preview + file reference.
"""

import hashlib
import logging
import os
from pathlib import Path

from proxyv2.config import TOOL_OUTPUT_RATIO

logger = logging.getLogger("proxyv2.tool_guard")

# Spool directory for truncated tool outputs
SPOOL_DIR = Path(os.environ.get("CTXGATE_TOOL_SPOOL_DIR", "/tmp/ctxgate-tool-outputs"))


def compute_tool_budget(
    max_input: int,
    total_input_tokens: int,
    num_tool_messages: int,
) -> int:
    """Compute the max tokens allowed per tool result.

    Uses a fixed fraction (2%) of max_input so the budget is STABLE across
    turns.  This prevents vLLM prefix-cache misses: the same tool output is
    always truncated to the same length regardless of how many messages have
    accumulated.

    Parameters total_input_tokens and num_tool_messages are accepted for
    backward-compatible call sites but intentionally unused.
    """
    return int(max_input * TOOL_OUTPUT_RATIO)


def guard_any_oversized(
    messages: list[dict],
    max_input: int,
    total_tokens: int,
    session_key: str,
    tool_budget_base: int | None = None,
) -> tuple[list[dict], bool]:
    """Truncate ANY message whose content alone exceeds the given floor.

    Applies the identical truncate+spool pattern to messages of any role.
    For tool messages, the tighter 2%-of-max_input budget from
    guard_tool_outputs is used. For all other roles, the full max_input
    (typically post_cut_floor) is the per-message ceiling.

    Args:
        messages: The full input message list (pre-cut).
        max_input: Token ceiling per message (pass CONFIG.post_cut_floor).
        total_tokens: Total token count (unused, kept for symmetry).
        session_key: Session identifier for spool directory naming.
        tool_budget_base: Overrides max_input for the tool budget calculation only.
            When provided, compute_tool_budget uses this value instead of max_input.

    Returns:
        A tuple of (messages, changed) where messages is the list with oversized
        messages truncated and spooled, and changed is True if any message was modified.
    """
    session_dir = SPOOL_DIR / session_key
    session_dir.mkdir(parents=True, exist_ok=True)

    tool_base = tool_budget_base if tool_budget_base is not None else max_input

    general_budget_chars = max_input * 4
    tool_budget_chars = compute_tool_budget(tool_base, total_tokens, 1) * 4

    modified = list(messages)
    changed = False
    for i, msg in enumerate(messages):
        content = msg.get("content", "")
        if not isinstance(content, str):
            continue

        is_tool = (
            msg.get("role") == "tool"
            or (msg.get("role") == "user" and msg.get("tool_call_id"))
        )
        budget = tool_budget_chars if is_tool else general_budget_chars

        if len(content) <= budget:
            continue

        estimated_tokens = len(content) // 4
        spool_name = f"{hashlib.md5(content.encode()).hexdigest()[:12]}.txt"
        spool_path = session_dir / spool_name
        spool_path.write_text(content, encoding="utf-8")

        truncated = content[:budget]
        replacement = (
            f"{truncated}\n"
            f"\n[... TRUNCATED: ~{estimated_tokens} tokens total. "
            f"Full output saved to {spool_path}. "
            f"Use read_file with line ranges to access specific sections.]"
        )
        modified[i] = {**msg, "content": replacement}
        changed = True

    return modified, changed
