"""Asyncpg connection pool for proxyv2."""
from __future__ import annotations

import asyncio
import logging
import os

import asyncpg

from proxyv2.config import (
    DB_POOL_MAX_RETRIES,
    DB_POOL_RETRY_DELAY_S,
)

logger = logging.getLogger("proxyv2")

_pool: asyncpg.Pool | None = None

MAX_RETRIES = DB_POOL_MAX_RETRIES
RETRY_DELAY_SECONDS = DB_POOL_RETRY_DELAY_S


async def init_pool(dsn: str | None = None, min_size: int = 2, max_size: int = 10) -> asyncpg.Pool:
    """Create and store the global connection pool.

    The DSN is resolved at call time (not import time) so that it picks up
    whatever is in the environment after config.py has loaded .env.

    Retries up to MAX_RETRIES times with RETRY_DELAY_SECONDS backoff
    to handle the race condition where PostgreSQL (in Docker) is not
    yet ready when the proxy service starts.
    """
    global _pool
    if _pool is not None:
        return _pool

    # Resolve DSN at call time — not at module import time
    if dsn is None:
        dsn = os.environ.get("CTXGATE_DB_DSN", "postgresql://ctxproxy:ctxproxy@127.0.0.1:5432/ctxproxyv2")

    last_error: Exception | None = None
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            _pool = await asyncpg.create_pool(dsn, min_size=min_size, max_size=max_size)
            if attempt > 1:
                logger.info("DB pool connected on attempt %d", attempt)
            return _pool
        except Exception as e:
            last_error = e
            if attempt < MAX_RETRIES:
                logger.warning(
                    "DB pool init attempt %d/%d failed: %s — retrying in %ds",
                    attempt, MAX_RETRIES, e, RETRY_DELAY_SECONDS,
                )
                await asyncio.sleep(RETRY_DELAY_SECONDS)
            else:
                logger.error(
                    "DB pool init failed after %d attempts: %s",
                    MAX_RETRIES, e,
                )
                raise

    # Unreachable, but satisfies type checkers
    raise RuntimeError(f"Failed to initialize DB pool after {MAX_RETRIES} attempts: {last_error}")


def get_pool() -> asyncpg.Pool:
    """Return the existing pool. Raises RuntimeError if not initialized."""
    if _pool is None:
        raise RuntimeError("Database pool not initialized. Call init_pool() first.")
    return _pool


async def close_pool() -> None:
    """Close the global pool."""
    global _pool
    if _pool is not None:
        await _pool.close()
        _pool = None
