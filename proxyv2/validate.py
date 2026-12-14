"""OpenAI /v1/chat/completions conformance validation and repair for proxyV2.

This module provides a pure in-memory validation gate that checks whether
a message list meets the structural requirements of the OpenAI chat
completions API, and applies non-destructive repairs where possible.

Design principles:
- Zero I/O, zero network calls — pure in-memory check.
- REPAIR, don't reject: fix formatting/structural issues in-place.
- NEVER removes messages. Only fixes formatting/structural issues.
- All violations are repaired lossily; valid is always True for list input.
- Soft issues (warnings) indicate non-fatal concerns.
- Repairs are idempotent: running repair on valid messages is a no-op.
- Repairs use shallow copies to avoid shared-reference mutation.

Repair strategies (in order):
  1. content is None for non-assistant → set to ""
  2. content is None for assistant WITHOUT tool_calls → set to ""
  3. content is None for assistant WITH tool_calls → OK (valid per spec)
  4. System not first → reorder (move all system messages to front)
  5. Invalid role → coerce to 'user' with [original_role:] prefix
  6. Orphaned tool message → convert to user with [tool_result:] prefix
  7. Tool message missing tool_call_id → set to "unknown_{index}"
  8. tool_calls malformed → fill missing fields with defaults
  9. Empty messages list → synthesize empty-user placeholder
  10. Consecutive same-role → warning only
  11. >500 messages → warning only
  12. Repeated text blocks (>=3x) → dedupe to single occurrence
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from proxyv2.config import MAX_RECOMMENDED_MESSAGES as _CFG_MAX_RECOMMENDED_MESSAGES

# Valid roles per OpenAI chat completions spec
VALID_ROLES: frozenset[str] = frozenset({"system", "user", "assistant", "tool"})

# Threshold above which we warn about message count
MAX_RECOMMENDED_MESSAGES = _CFG_MAX_RECOMMENDED_MESSAGES


@dataclass
class ValidationResult:
    """Outcome of an OpenAI conformance validation + repair pass.

    Attributes:
        valid: True when the message list is (or was repaired to) conformant.
        errors: List of residual issues (should be empty after lossy repair).
        warnings: List of soft issue descriptions (non-fatal concerns).
        repaired_messages: The (possibly repaired) message list. Always the
            same length as the input. Never has messages removed.
        repairs_applied: Description of each repair made (empty if none).
    """

    valid: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    repaired_messages: list[dict] = field(default_factory=list)
    repairs_applied: list[str] = field(default_factory=list)



# Minimum paragraph length (chars) for dedup consideration.
# Shorter segments are too common to be considered accidental repetition.
_DEDUPE_MIN_PARAGRAPH_LEN: int = 40

# Minimum number of consecutive/near-consecutive repeats to trigger dedup.
_DEDUPE_MIN_REPEATS: int = 3


def _dedupe_repeated_blocks(text: str) -> tuple[str, int]:
    """Collapse repeated text blocks (paragraphs/sentences) in *text*.

    Splits *text* into paragraphs (on blank-line boundaries).  If a
    paragraph of at least ``_DEDUPE_MIN_PARAGRAPH_LEN`` characters appears
    ``_DEDUPE_MIN_REPEATS`` or more times in a row (allowing one intervening
    different paragraph), the extra copies are removed and only the first
    occurrence is kept.

    Args:
        text: The raw text content of a single message.

    Returns:
        A tuple ``(deduped_text, num_removed)`` where *num_removed* is the
        number of duplicate paragraphs that were collapsed.  When no
        repetition is detected the original *text* is returned unchanged.
    """
    # Split into paragraphs on one-or-more blank lines.
    paragraphs = re.split(r"\n\s*\n", text.strip())
    # Normalise each paragraph (collapse internal whitespace for comparison).
    normed: list[str] = [re.sub(r"\s+", " ", p.strip()) for p in paragraphs]

    n = len(normed)
    if n < _DEDUPE_MIN_REPEATS:
        return text, 0

    # Mark indices to remove (keep first occurrence of each run).
    to_remove: set[int] = set()
    i = 0
    while i < n:
        para = normed[i]
        if len(para) < _DEDUPE_MIN_PARAGRAPH_LEN:
            i += 1
            continue
        # Count consecutive (near-)repeats starting at i.
        j = i + 1
        count = 1
        while j < n and count < _DEDUPE_MIN_REPEATS + 5:
            if normed[j] == para:
                count += 1
                j += 1
            elif j + 1 < n and normed[j + 1] == para:
                # Allow one intervening different paragraph.
                count += 1
                j += 2
            else:
                break
        if count >= _DEDUPE_MIN_REPEATS:
            # Keep index i, remove everything from i+1 to j-1 (the full span
            # of the run, including any intervening paragraphs).
            for k in range(i + 1, j):
                to_remove.add(k)
            i = j
        else:
            i += 1

    if not to_remove:
        return text, 0

    kept = [p for idx, p in enumerate(paragraphs) if idx not in to_remove]
    return "\n\n".join(kept).strip(), len(to_remove)

def validate_and_repair(messages: list[dict]) -> ValidationResult:
    """Validate messages and apply non-destructive repairs.

    NEVER removes messages. Only fixes formatting/structural issues.
    Returns ValidationResult with .repaired_messages (the fixed list).

    Repair order:
      1. Input type validation (must be list of dicts)
      2. Role validation (fail if invalid role)
      3. Content repairs (None → "")
      4. System reordering (move to front)
      5. Tool chain repairs (orphaned → user, missing id → synthetic)
      6. Tool_calls format repairs (missing fields → defaults)
      7. Warnings (consecutive roles, count)

    Args:
        messages: The list of message dicts to validate and repair.

    Returns:
        A ValidationResult with valid flag, errors, warnings,
        repaired_messages, and repairs_applied.
    """
    errors: list[str] = []
    warnings: list[str] = []
    repairs: list[str] = []

    # --- 0. Input type validation ---
    if not isinstance(messages, list):
        return ValidationResult(
            valid=True,
            errors=[],
            warnings=[f"Input was not a list ({type(messages).__name__}); wrapped as single user message."],
            repaired_messages=[{"role": "user", "content": str(messages)}],
            repairs_applied=["wrapped non-list input"],
        )

    if not messages:
        return ValidationResult(
            valid=True,
            errors=[],
            warnings=["Message list was empty; synthesized empty-user placeholder."],
            repaired_messages=[{"role": "user", "content": ""}],
            repairs_applied=["synthesized empty-user placeholder"],
        )

    # Work on a shallow copy of the list; we'll create new dicts for repairs.
    # This avoids mutating the caller's list.
    result_msgs: list[dict] = [dict(m) if isinstance(m, dict) else m for m in messages]

    # --- 1. Check all elements are dicts ---
    for i, msg in enumerate(result_msgs):
        if not isinstance(msg, dict):
            result_msgs[i] = {"role": "user", "content": str(msg)}
            repairs.append(
                f"Message[{i}]: replaced non-dict ({type(msg).__name__}) with user message."
            )

    # --- 2. Role validation ---
    for i, msg in enumerate(result_msgs):
        role = msg.get("role")
        if role is None:
            msg["role"] = "user"
            repairs.append(f"Message[{i}]: missing 'role' field; set to 'user'.")
        elif role not in VALID_ROLES:
            original = msg.pop("role")
            msg["role"] = "user"
            c = msg.get("content")
            if isinstance(c, str):
                msg["content"] = f"[original_role: {original}] {c}"
            elif isinstance(c, list):
                msg["content"] = [{"type": "text", "text": f"[original_role: {original}]"}] + c
            else:
                msg["content"] = f"[original_role: {original}]"
            repairs.append(
                f"Message[{i}]: invalid role '{original}' coerced to 'user' with prefix."
            )

    # --- 3. Content repairs ---
    for i, msg in enumerate(result_msgs):
        role = msg.get("role")

        # Missing content key entirely
        if "content" not in msg:
            if role == "assistant" and msg.get("tool_calls"):
                # Valid per spec: assistant with tool_calls can have content=None
                msg["content"] = None
                repairs.append(
                    f"Message[{i}]: added missing 'content' key (None) for "
                    f"assistant with tool_calls."
                )
            else:
                msg["content"] = ""
                repairs.append(
                    f"Message[{i}]: set missing 'content' to '' "
                    f"(role={role})."
                )
            continue

        content = msg.get("content", "")

        # content is None
        if content is None:
            if role == "assistant" and msg.get("tool_calls"):
                # Valid per OpenAI spec — no repair needed
                continue
            # For all other cases, repair to empty string
            msg["content"] = ""
            repairs.append(
                f"Message[{i}]: set content from None to '' (role={role})."
            )
            continue

        # content is not str or list
        if not isinstance(content, (str, list)):
            msg["content"] = str(content)
            repairs.append(
                f"Message[{i}]: converted content from "
                f"{type(content).__name__} to str."
            )
            continue

        # content is a list — validate parts
        if isinstance(content, list):
            new_parts: list[dict] = []
            parts_changed = False
            for j, part in enumerate(content):
                if not isinstance(part, dict):
                    # Convert non-dict parts to text parts
                    new_part = {"type": "text", "text": str(part)}
                    new_parts.append(new_part)
                    parts_changed = True
                    repairs.append(
                        f"Message[{i}].content[{j}]: converted non-dict part "
                        f"to text part."
                    )
                    continue
                # Missing "type" field — try to infer
                if "type" not in part:
                    if "text" in part:
                        part["type"] = "text"
                    elif "image_url" in part:
                        part["type"] = "image_url"
                    else:
                        part["type"] = "text"
                    new_parts.append(part)
                    parts_changed = True
                    repairs.append(
                        f"Message[{i}].content[{j}]: inferred missing 'type' "
                        f"as '{part['type']}'."
                    )
                    continue
                new_parts.append(part)
            if parts_changed:
                msg["content"] = new_parts

    # --- 3b. Deduplicate repeated text blocks ---
    # Detects paragraphs/sentences repeated >= 3 times within a single
    # message and collapses them to a single occurrence.
    for i, msg in enumerate(result_msgs):
        content = msg.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        deduped, removed = _dedupe_repeated_blocks(content)
        if removed > 0:
            msg["content"] = deduped
            repairs.append(
                f"Message[{i}]: deduped repeated text blocks "
                f"({removed} duplicate paragraph(s) removed)."
            )

    # --- 4. System reordering ---
    # Move all system messages to the front, preserving their relative order.
    system_msgs = [m for m in result_msgs if m.get("role") == "system"]
    non_system_msgs = [m for m in result_msgs if m.get("role") != "system"]

    if system_msgs:
        first_system_idx = next(
            i for i, m in enumerate(result_msgs) if m.get("role") == "system"
        )
        if first_system_idx != 0:
            result_msgs = system_msgs + non_system_msgs
            repairs.append(
                f"Reordered {len(system_msgs)} system message(s) to front "
                f"(was at index {first_system_idx})."
            )
        # Even if already at front, ensure all system messages are contiguous
        # at the start (in case they're scattered).
        elif any(
            m.get("role") == "system" for m in result_msgs[len(system_msgs):]
        ):
            result_msgs = system_msgs + non_system_msgs
            repairs.append(
                f"Grouped {len(system_msgs)} system messages at front "
                f"(were scattered)."
            )

    # --- 5. Tool chain repairs ---
    # Build a set of all tool_call_ids from assistant messages
    assistant_tool_call_ids: set[str] = set()
    for msg in result_msgs:
        if msg.get("role") == "assistant":
            tool_calls = msg.get("tool_calls")
            if tool_calls and isinstance(tool_calls, list):
                for tc in tool_calls:
                    if isinstance(tc, dict) and tc.get("id"):
                        assistant_tool_call_ids.add(tc["id"])

    for i, msg in enumerate(result_msgs):
        if msg.get("role") != "tool":
            continue

        tool_call_id = msg.get("tool_call_id")

        # Missing tool_call_id → assign synthetic
        if tool_call_id is None or tool_call_id == "":
            tool_call_id = f"unknown_{i}"
            msg["tool_call_id"] = tool_call_id
            repairs.append(
                f"Message[{i}]: set missing tool_call_id to '{tool_call_id}'."
            )

        # Orphaned tool message (no matching assistant tool_call)
        if tool_call_id not in assistant_tool_call_ids:
            # Repair: convert to user message with tool_result prefix
            original_content = msg.get("content", "")
            if not isinstance(original_content, str):
                original_content = str(original_content)
            msg["role"] = "user"
            msg["content"] = f"[tool_result: {tool_call_id}] {original_content}"
            # Remove tool_call_id since it's no longer a tool message
            msg.pop("tool_call_id", None)
            repairs.append(
                f"Message[{i}]: converted orphaned tool message "
                f"(tool_call_id='{tool_call_id}') to user with prefix."
            )

    # --- 6. Tool_calls format repairs ---
    for i, msg in enumerate(result_msgs):
        tool_calls = msg.get("tool_calls")
        if tool_calls is None:
            continue

        # tool_calls should be a list; if it's a dict, wrap it
        if isinstance(tool_calls, dict):
            tool_calls = [tool_calls]
            msg["tool_calls"] = tool_calls
            repairs.append(
                f"Message[{i}]: wrapped single tool_call dict in list."
            )

        if not isinstance(tool_calls, list):
            msg.pop("tool_calls", None)
            if msg.get("content") is None:
                msg["content"] = ""
            repairs.append(
                f"Message[{i}].tool_calls: was {type(tool_calls).__name__}, "
                f"removed. Content set to '' if None."
            )
            continue

        for j, tc in enumerate(tool_calls):
            if not isinstance(tc, dict):
                # Replace non-dict with a minimal valid structure
                tool_calls[j] = {
                    "id": f"tc_{i}_{j}",
                    "type": "function",
                    "function": {"name": "unknown", "arguments": ""},
                }
                repairs.append(
                    f"Message[{i}].tool_calls[{j}]: replaced non-dict with "
                    f"minimal valid tool_call."
                )
                continue

            # Missing id → generate synthetic
            if "id" not in tc or not tc["id"]:
                tc["id"] = f"tc_{i}_{j}"
                repairs.append(
                    f"Message[{i}].tool_calls[{j}]: set missing id to "
                    f"'{tc['id']}'."
                )

            # Missing or wrong type → set to "function"
            if tc.get("type") != "function":
                tc["type"] = "function"
                repairs.append(
                    f"Message[{i}].tool_calls[{j}]: set type to 'function'."
                )

            # Missing function dict → create minimal
            fn = tc.get("function")
            if not isinstance(fn, dict):
                tc["function"] = {"name": "unknown", "arguments": ""}
                repairs.append(
                    f"Message[{i}].tool_calls[{j}]: set missing function to "
                    f"{{'name': 'unknown', 'arguments': ''}}."
                )
            else:
                if "name" not in fn or not fn["name"]:
                    fn["name"] = "unknown"
                    repairs.append(
                        f"Message[{i}].tool_calls[{j}].function: set missing "
                        f"name to 'unknown'."
                    )
                if "arguments" not in fn:
                    fn["arguments"] = ""
                    repairs.append(
                        f"Message[{i}].tool_calls[{j}].function: set missing "
                        f"arguments to ''."
                    )

    # --- 7. Warnings ---
    # Consecutive duplicate roles
    for i in range(1, len(result_msgs)):
        if (
            result_msgs[i].get("role") == result_msgs[i - 1].get("role")
            and result_msgs[i].get("role") is not None
        ):
            role = result_msgs[i].get("role")
            _content = result_msgs[i].get("content")
            if (result_msgs[i].get("role") == "user"
                    and _content is not None
                    and isinstance(_content, str)
                    and "[CONTEXT RESTORATION]" in _content):
                pass  # intentional addendum, skip warning
            else:
                warnings.append(
                    f"Consecutive '{role}' messages at indices {i - 1} and {i}."
                )

    # Message count
    if len(result_msgs) > MAX_RECOMMENDED_MESSAGES:
        warnings.append(
            f"Message count ({len(result_msgs)}) exceeds recommended maximum "
            f"of {MAX_RECOMMENDED_MESSAGES}."
        )

    return ValidationResult(
        valid=len(errors) == 0,
        errors=errors,
        warnings=warnings,
        repaired_messages=result_msgs,
        repairs_applied=repairs,
    )


# ---------------------------------------------------------------------------
# Backward-compatible wrapper
# ---------------------------------------------------------------------------

def validate_openai_conformance(messages: list[dict]) -> ValidationResult:
    """Validate a message list against OpenAI /v1/chat/completions conformance.

    This is a backward-compatible wrapper around validate_and_repair().
    It performs validation AND repair, returning the same ValidationResult
    structure (now with repaired_messages and repairs_applied fields).

    Args:
        messages: The list of message dicts to validate.

    Returns:
        A ValidationResult with valid flag, errors, warnings,
        repaired_messages, and repairs_applied.
    """
    return validate_and_repair(messages)
