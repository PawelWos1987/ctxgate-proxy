"""Phase 3: Response validation + SSE streaming to Goose.

Takes the vLLM response, validates the assistant message for OpenAI
conformance, repairs if possible, and streams the result back to the
client via Server-Sent Events.

The ONLY log in proxyV2 is the ERROR case when all repairs fail.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, AsyncGenerator

from proxyv2.validate import validate_and_repair

from . import reasoning

logger = logging.getLogger("proxyv2")


def validate_response(
    assistant_message: dict,
    session_key: str,
    task_id: str,
    model: str,
    bible_info: dict,
    cut_status: dict,
) -> tuple[dict | None, list[str]]:
    """Validate a single assistant message from vLLM response.

    Wraps the message in a single-message list and runs validate_and_repair().
    If valid (or repairable): return (repaired_message, []).
    If NOT valid after all repairs: log an ERROR and return a minimal valid
    assistant message ({"role": "assistant", "content": ""}) with the error list.

    Args:
        assistant_message: The assistant message dict from vLLM response.
        session_key: Session identifier for logging.
        task_id: Task identifier for logging.
        model: Model name for logging.
        bible_info: Bible status dict for logging.
        cut_status: Cut status dict for logging.

    Returns:
        Tuple of (repaired_message_or_None, list_of_errors).
    """
    messages = [assistant_message]
    result = validate_and_repair(messages)

    if result.valid:
        return (result.repaired_messages[0], [])

    # All 11 repair strategies exhausted — the ONE allowed ERROR log
    content = reasoning.extract_text(assistant_message)
    tool_calls = assistant_message.get("tool_calls", [])
    role = assistant_message.get("role", "unknown")

    logger.error(
        "Phase 3 VALIDATION FAILED - all 11 repair strategies exhausted\n"
        "session_key: %s\n"
        "task_id: %s\n"
        "model: %s\n"
        "message_count: 1\n"
        "content_length: %d\n"
        "content_preview: %s\n"
        "role: %s\n"
        "has_tool_calls: %s\n"
        "tool_calls_count: %d\n"
        "bible_status: %s\n"
        "cut_status: %s\n"
        "validation_errors: %s\n"
        "timestamp: %s",
        session_key,
        task_id,
        model,
        len(content),
        content[:200],
        role,
        bool(tool_calls),
        len(tool_calls) if isinstance(tool_calls, list) else 0,
        bible_info,
        cut_status,
        result.errors,
        time.strftime("%Y-%m-%dT%H:%M:%S%z", time.gmtime()),
    )

    if reasoning.is_reasoning_only(assistant_message):
        logger.warning(
            "reasoning-only response: content empty, reasoning non-empty "
            "(finish_reason=%s). Surfacing reasoning as content; "
            "consider raising max_tokens.",
            assistant_message.get("finish_reason"),
        )
        # Tag for the caller to optionally retry once with a higher budget.
        assistant_message["_needs_budget_retry"] = True

    logger.error(
        "Phase 3 validation returned invalid assistant message; "
        "substituting minimal valid message. session=%s errors=%s",
        session_key, result.errors,
    )
    minimal = {"role": "assistant", "content": ""}
    return (minimal, result.errors)


async def stream_sse_response(
    message: dict,
    model: str,
    usage: dict,
    request_id: str,
) -> AsyncGenerator[str, None]:
    """Generate SSE events in OpenAI-compatible chat.completion.chunk format.

    Yields:
        1. Initial chunk with role
        2. Content chunk(s)
        3. Final chunk with finish_reason and usage
        4. [DONE] terminator

    If the message has tool_calls, they are included in the delta and
    finish_reason is set to "tool_calls".

    Args:
        message: The validated assistant message dict.
        model: Model name for the response.
        usage: Token usage dict with prompt_tokens, completion_tokens, total_tokens.
        request_id: Unique request identifier.

    Yields:
        SSE-formatted strings (data: {...}\n\n).
    """
    ts = int(time.time())
    chunk_id = f"chatcmpl-{request_id}"

    content = reasoning.extract_text(message)
    tool_calls = message.get("tool_calls", [])
    has_tool_calls = bool(tool_calls)

    # Determine finish reason
    if has_tool_calls:
        finish_reason = "tool_calls"
    else:
        finish_reason = "stop"

    # Chunk 1: role
    chunk1: dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": ts,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": ""},
                "finish_reason": None,
            }
        ],
    }
    yield f"data: {json.dumps(chunk1)}\n\n"

    # Chunk 2: content (and tool_calls if present)
    delta: dict[str, Any] = {}
    if content:
        delta["content"] = content
    if has_tool_calls:
        delta["tool_calls"] = tool_calls

    chunk2: dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": ts,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": delta,
                "finish_reason": None,
            }
        ],
    }
    yield f"data: {json.dumps(chunk2)}\n\n"

    # Chunk 3: final with finish_reason and usage
    final_delta: dict[str, Any] = {}
    if has_tool_calls:
        final_delta["tool_calls"] = tool_calls

    chunk3: dict[str, Any] = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": ts,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": final_delta,
                "finish_reason": finish_reason,
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
    }
    yield f"data: {json.dumps(chunk3)}\n\n"

    # Terminator
    yield "data: [DONE]\n\n"


def phase3_handler(
    vllm_response: dict,
    session_key: str,
    task_id: str,
    model: str,
    bible_info: dict,
    cut_status: dict,
    request_id: str,
) -> tuple[AsyncGenerator[str, None] | None, dict | None]:
    """Main Phase 3 entry point.

    Extracts the assistant message from the vLLM response, validates it,
    and returns an SSE generator (if valid) or an error dict (if failed).

    Args:
        vllm_response: The full vLLM response dict (OpenAI format).
        session_key: Session identifier.
        task_id: Task identifier.
        model: Model name.
        bible_info: Bible status dict.
        cut_status: Cut status dict.
        request_id: Unique request identifier.

    Returns:
        Tuple of (sse_generator_or_None, usage_dict_or_error_dict).
        - If valid: (AsyncGenerator, usage_dict)
        - If failed: (None, error_dict)
    """
    # Extract assistant message from vLLM response
    choices = vllm_response.get("choices", [])
    if not choices:
        logger.warning(
            "Phase 3: vLLM response has no choices; synthesizing minimal assistant message. session=%s",
            session_key,
        )
        choices = [{"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}]

    assistant_message = choices[0].get("message", {})
    if not assistant_message:
        logger.warning(
            "Phase 3: vLLM response choice has no message; synthesizing minimal assistant message. session=%s",
            session_key,
        )
        assistant_message = {"role": "assistant", "content": ""}

    # Validate
    validated, errors = validate_response(
        assistant_message, session_key, task_id, model, bible_info, cut_status
    )

    if validated is None:
        # Defense-in-depth: validate_response now always returns a valid message.
        # This branch should be dead code.
        logger.error(
            "Phase 3: validate_response returned None despite repair; substituting minimal message. session=%s",
            session_key,
        )
        validated = {"role": "assistant", "content": ""}

    # Build usage from vLLM response (or defaults)
    usage = vllm_response.get("usage", {})
    if not usage:
        usage = {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        }

    # Create SSE generator
    gen = stream_sse_response(validated, model, usage, request_id)
    return (gen, usage)
