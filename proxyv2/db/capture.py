"""Fire-and-forget request-capture instrumentation for proxyv2.

Records the full raw /v1/chat/completions request into the existing
proxyv2.request_capture table. Controlled by the REQUEST_CAPTURE config
flag (default OFF). Designed to be non-blocking: the caller spawns this
as an asyncio task and never awaits it on the hot path.

The Authorization header is masked before storage. All other headers are
stored verbatim. The body is stored as-is (already a parsed dict).

All string fields (headers, body) are sanitized via
proxyv2.sanitize.sanitize_structure_for_storage BEFORE serialization
so that NUL bytes and other non-text control characters that Postgres
TEXT/JSONB columns cannot store are removed.
"""
from __future__ import annotations

import json
import logging

from proxyv2.sanitize import sanitize_structure_for_storage

logger = logging.getLogger("proxyv2.capture")


def _mask_headers(headers: dict[str, str]) -> dict[str, str]:
    """Return a copy of *headers* with any Authorization value masked."""
    masked = dict(headers)
    for key in list(masked.keys()):
        if key.lower() == "authorization":
            # Keep only the scheme (e.g. "Bearer"), drop the token.
            val = masked[key]
            scheme = val.split(None, 1)[0] if val else ""
            masked[key] = f"{scheme} ***" if scheme else "***"
    return masked


async def capture_request(
    *,
    session_key: str,
    is_goose: bool,
    method: str,
    path: str,
    model: str,
    user_agent: str,
    msg_count: int,
    msg_tokens: int,
    tools_tokens: int,
    headers: dict[str, str],
    body: dict,
    head_hash: str,
    prefix_fp: str,
) -> None:
    """Insert one row into proxyv2.request_capture.

    Entirely wrapped in try/except — NEVER raises, NEVER blocks the
    request path. On any failure the error is logged at WARNING level.

    All string data (headers, body) is sanitized before serialization
    to remove NUL bytes and other control characters that PostgreSQL
    TEXT/JSONB columns cannot store.
    """
    try:
        from proxyv2.db.pool import get_pool

        # Sanitize all string values in headers and body BEFORE
        # serializing to JSON. This prevents NUL bytes (and other
        # non-text control chars) from reaching the Postgres INSERT.
        safe_headers = sanitize_structure_for_storage(_mask_headers(headers))
        safe_body = sanitize_structure_for_storage(body)

        pool = get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO proxyv2.request_capture
                    (session_key, is_goose, method, path, model,
                     user_agent, msg_count, msg_tokens, tools_tokens,
                     headers, body, head_hash, prefix_fp)
                VALUES
                    ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
                """,
                session_key,
                is_goose,
                method,
                path,
                model,
                user_agent,
                msg_count,
                msg_tokens,
                tools_tokens,
                json.dumps(safe_headers),
                json.dumps(safe_body),
                head_hash,
                prefix_fp,
            )
            logger.info("request-capture: row written for %s", session_key)
    except Exception as exc:
        logger.warning("request-capture insert failed (non-fatal): %s", exc)
