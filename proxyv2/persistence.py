"""Cross-request session state persistence via PostgreSQL (asyncpg).

Provides a SessionStore class that uses PostgreSQL as L2 storage with an
in-memory L1 cache for speed. All SQL lives in
``proxyv2.db.session_state_repo``; this module is a thin wrapper that
manages the L1 cache and delegates data access to the repo.
"""
from __future__ import annotations

import logging
import os

import asyncpg

from proxyv2.config import DB_POOL_MAX, DB_POOL_MIN
from proxyv2.db import session_state_repo as repo

logger = logging.getLogger(__name__)

# Default DSN (overridable via env)
_DEFAULT_DSN = os.environ.get(
    "CTXPROXY_V2_DB_DSN",
    "postgresql://ctxproxy:ctxproxy@127.0.0.1:5432/ctxproxyv2",
)


class SessionStore:
    """Async session state store with L1 (memory) + L2 (PostgreSQL) caching.

    Usage:
        store = SessionStore()
        await store.init()  # on startup
        state = await store.get("20260219_1")
        await store.set("20260219_1", {"total_cuts": 1, ...})
        await store.save_buffer("20260219_1", {"data_b64": "...", "read_pos": 0})
        row = await store.load_session("20260219_1")
        await store.close()  # on shutdown
    """

    def __init__(self, dsn: str | None = None) -> None:
        self._dsn = dsn or _DEFAULT_DSN
        self._pool: asyncpg.Pool | None = None
        self._cache: dict[str, dict] = {}  # L1 cache

    @property
    def cache(self) -> dict[str, dict]:
        """Public access to the L1 in-memory cache."""
        return self._cache

    async def init(self) -> None:
        """Create the connection pool."""
        self._pool = await asyncpg.create_pool(self._dsn, min_size=DB_POOL_MIN, max_size=DB_POOL_MAX)
        logger.info("SessionStore: connection pool ready")

    async def close(self) -> None:
        """Close the connection pool."""
        if self._pool:
            await self._pool.close()
            self._pool = None
            self._cache.clear()

    async def get(self, session_key: str) -> dict | None:
        """Get session state. Checks L1 cache first, then PostgreSQL."""
        # L1 cache hit
        if session_key in self._cache:
            return self._cache[session_key]

        # L2: PostgreSQL via session_state_repo
        try:
            state = await repo.get_state(session_key)
            if state is None:
                return None
            state = repo.normalize_state(state)
            self._cache[session_key] = state
            return state
        except Exception as e:
            logger.warning("SessionStore.get(%s) failed: %s", session_key, e)
            return None

    async def set(self, session_key: str, state: dict) -> None:
        """Set session state. Updates L1 cache and PostgreSQL."""
        # Update L1 cache
        self._cache[session_key] = state

        # Persist to L2 via session_state_repo
        try:
            await repo.set_state(session_key, state)
        except Exception as e:
            logger.warning("SessionStore.set(%s) failed: %s", session_key, e)

    async def save_buffer(self, session_key: str, buffer_data: dict) -> None:
        """Persist the cut-history buffer data to PostgreSQL.

        Fire-and-forget: designed to be called via asyncio.create_task().
        Never raises — all exceptions are caught and logged.

        Args:
            session_key: The session identifier.
            buffer_data: A JSON-serializable dict representing the buffer state.
                         Typically: {"data_b64": <base64 string>, "read_pos": <int>}
        """
        try:
            await repo.save_buffer(session_key, buffer_data)
        except Exception as e:
            logger.warning("SessionStore.save_buffer(%s) failed: %s", session_key, e)

    async def load_session(self, session_key: str) -> dict | None:
        """Load the full session row including state and buffer_data.

        Used for one-time restore on first request after restart.
        Returns a dict with keys: 'state' (dict) and 'buffer_data' (dict|None).
        Returns None if no row exists for this session_key.
        """
        try:
            row = await repo.load_full(session_key)
            if row is None:
                return None

            state = repo.normalize_state(row["state"])
            buffer_data = row["buffer_data"]

            return {"state": state, "buffer_data": buffer_data}
        except Exception as e:
            logger.warning("SessionStore.load_session(%s) failed: %s", session_key, e)
            return None

    async def delete(self, session_key: str) -> None:
        """Delete session state from both cache and PostgreSQL."""
        self._cache.pop(session_key, None)

        try:
            await repo.delete_session(session_key)
        except Exception as e:
            logger.warning("SessionStore.delete(%s) failed: %s", session_key, e)
