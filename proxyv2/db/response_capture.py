"""Fire-and-forget response-capture instrumentation for proxyv2.

Records the model's response (output) into the proxyv2.response_capture
table. Designed to be non-blocking: the caller spawns this as an asyncio
task AFTER the response has been fully sent to the client. Zero additional
latency on the hot path.

All string fields (content, tool_calls, usage, raw_response) are
sanitized via proxyv2.sanitize.sanitize_structure_for_storage BEFORE
serialization so that NUL bytes and other non-text control characters
that Postgres TEXT/JSONB columns cannot store are removed.

All exceptions are caught internally — this function NEVER raises.
On any failure the error is logged at WARNING level and swallowed.
"""
from __future__ import annotations

import asyncio
import json
import logging
from typing import Optional

from proxyv2.config import RESPONSE_CAPTURE_WRITE_TIMEOUT_S
from proxyv2.sanitize import sanitize_structure_for_storage

logger = logging.getLogger("proxyv2.response_capture")

# Timeout guard: never hang forever if the DB is unreachable.
_WRITE_TIMEOUT_S = RESPONSE_CAPTURE_WRITE_TIMEOUT_S


async def store_response(
    *,
    session_key: str,
    model: str,
    status_code: int,
    finish_reason: Optional[str],
    content: Optional[str],
    tool_calls: Optional[list[dict]],
    usage: Optional[dict],
    output_tokens: int,
    latency_ms: int,
    raw_response: Optional[dict],
    request_id: Optional[int] = None,
) -> None:
    """Insert one row into proxyv2.response_capture.

    Entirely wrapped in try/except — NEVER raises, NEVER blocks the
    request path. On any failure the error is logged at WARNING level.

    All string data is sanitized before serialization to remove NUL
    bytes and other control characters that PostgreSQL TEXT/JSONB
    columns cannot store.

    Parameters mirror the columns of proxyv2.response_capture.
    """
    try:
        from proxyv2.db.pool import get_pool

        pool = get_pool()

        # --- Sanitize all string data BEFORE serialization ---
        # This prevents NUL bytes (and other non-text control chars)
        # from reaching the Postgres INSERT and causing:
        #   "unsupported Unicode escape sequence: \u0000"
        safe_content = sanitize_structure_for_storage(content) if content is not None else None
        safe_tool_calls = sanitize_structure_for_storage(tool_calls) if tool_calls is not None else None
        safe_usage = sanitize_structure_for_storage(usage) if usage is not None else None
        safe_raw_response = sanitize_structure_for_storage(raw_response) if raw_response is not None else None
        safe_finish_reason = sanitize_structure_for_storage(finish_reason) if finish_reason is not None else None
        safe_model = sanitize_structure_for_storage(model) if model else ""
        safe_session_key = sanitize_structure_for_storage(session_key) if session_key else ""

        # Serialize JSON fields safely
        tool_calls_json = json.dumps(safe_tool_calls) if safe_tool_calls is not None else None
        usage_json = json.dumps(safe_usage) if safe_usage is not None else None
        raw_response_json = json.dumps(safe_raw_response) if safe_raw_response is not None else None

        async def _do_insert():
            async with pool.acquire() as conn:
                await conn.execute(
                    """
                    INSERT INTO proxyv2.response_capture
                        (session_key, request_id, model, status_code,
                         finish_reason, content, tool_calls, usage,
                         output_tokens, latency_ms, raw_response)
                    VALUES
                        ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                    """,
                    safe_session_key,
                    request_id,
                    safe_model,
                    status_code,
                    safe_finish_reason,
                    safe_content,
                    tool_calls_json,
                    usage_json,
                    output_tokens,
                    latency_ms,
                    raw_response_json,
                )

        # Timeout guard: if the DB is slow/unreachable, give up after 10s.
        await asyncio.wait_for(_do_insert(), timeout=_WRITE_TIMEOUT_S)
        logger.info(
            "response-capture: row written for %s (model=%s, tokens=%d, latency=%dms)",
            session_key, model, output_tokens, latency_ms,
        )
    except asyncio.TimeoutError:
        logger.warning(
            "response-capture: TIMEOUT after %.0fs for %s (non-fatal)",
            _WRITE_TIMEOUT_S, session_key,
        )
    except Exception as exc:
        logger.warning(
            "response-capture insert failed (non-fatal): %s", exc,
        )
