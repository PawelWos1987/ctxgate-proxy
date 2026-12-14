"""Database persistence functions for proxyv2 CurrentState data."""
from __future__ import annotations

import logging

from proxyv2.db.pool import get_pool

logger = logging.getLogger("proxyv2.persist")


# ---------------------------------------------------------------------------
# State-v2 structured current-state persistence (20261122_11)
#
# The ONLY writers/readers of proxyv2.current_state. Both are transactional and
# idempotent (upsert by session_key). Content is the CurrentState serialized to
# a JSON string; state_version is mirrored into a dedicated column for cheap
# ordering/inspection.
# ---------------------------------------------------------------------------
async def store_current_state(session_key: str, state) -> None:
    """Persist a CurrentState (or its dict) to proxyv2.current_state.

    Transactional + idempotent: INSERT ... ON CONFLICT (session_key) DO UPDATE.
    Storing the same state twice does NOT duplicate the row (PK = session_key).

    Args:
        session_key: The session identifier (PK).
        state: A proxyv2.session_state_model.CurrentState instance (uses
            to_dict()) OR a plain JSON-serializable dict.
    """
    import json as _json

    if hasattr(state, "to_dict"):
        payload = state.to_dict()
    else:
        payload = state
    content_json = _json.dumps(payload, ensure_ascii=False)
    try:
        state_version = int(payload.get("state_version", 0))
    except (TypeError, ValueError):
        state_version = 0

    pool = get_pool()
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                """
                INSERT INTO proxyv2.current_state (session_key, content, state_version, updated_at)
                VALUES ($1, $2, $3, now())
                ON CONFLICT (session_key)
                DO UPDATE SET content = $2, state_version = $3, updated_at = now()
                """,
                session_key,
                content_json,
                state_version,
            )
    logger.info(
        "[%s] state-v2: store_current_state OK | version=%d",
        session_key, state_version,
    )


async def load_current_state(session_key: str):
    """Load the CurrentState for a session, or None if no row exists.

    Returns a proxyv2.session_state_model.CurrentState (reconstructed from the
    stored JSONB) or None. A blank/missing row yields None.
    """
    from proxyv2.session_state_model import CurrentState

    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT content, state_version FROM proxyv2.current_state WHERE session_key = $1",
            session_key,
        )
    if row is None:
        return None
    content = row["content"]
    if isinstance(content, str):
        import json as _json
        try:
            content = _json.loads(content)
        except (ValueError, TypeError):
            return None
    if not content:
        return None
    return CurrentState.from_dict(content)
