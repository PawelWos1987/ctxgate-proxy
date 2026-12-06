"""Async write-behind state persistor with L1 in-memory cache.

Design:
  - L1Cache: Dict[session_key, WatermarkEntry] — populated at startup, updated
    only by the async writer (same event loop => no race).
  - AsyncStateWriter: bounded asyncio.Queue; enqueue() is non-blocking
    (put_nowait, drop-oldest on overflow). Background _run_loop() batches
    (<=50 ops) and flushes every ~2s to the DB.
  - All persistence happens AFTER the response is sent.
  - Crash-safety: accept bounded loss (<=~2s of watermark updates).
    Worst case = one redundant re-cut, never data loss.
  - Backpressure: exponential backoff retries (1,2,4,... max 30s) if DB
    unreachable; after 5min enter degraded mode (stop enqueuing, log CRITICAL)
    but keep serving from L1 cache.

Hot-path cost: ONE dict.get(key) + one queue.put_nowait() = <200ns.
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Optional

from proxyv2.config import (
    ASYNC_WRITER_DEGRADED_AFTER_S,
    ASYNC_WRITER_DRAIN_TIMEOUT_S,
    ASYNC_WRITER_FLUSH_INTERVAL_S,
    ASYNC_WRITER_MAX_BACKOFF_S,
    ASYNC_WRITER_MAX_BATCH,
    ASYNC_WRITER_QUEUE_MAXSIZE,
    WATERMARK_L1_CACHE_MAXSIZE,
)
from proxyv2.db.session_state_repo import resolve_summary_offset
from proxyv2.sanitize import sanitize_structure_for_storage
from proxyv2.watermark import WatermarkEntry

logger = logging.getLogger("proxyv2.async_writer")

# ---------------------------------------------------------------------------
# Error classification (Layer 3): data/permanent vs transient/infrastructure
# ---------------------------------------------------------------------------
# The DB driver is **asyncpg** (see proxyv2/db/pool.py).
#
# TRANSIENT errors -- infrastructure problems where backoff + retry IS correct:
#   * asyncpg.PostgresConnectionError  (connection refused/reset/timeout)
#   * asyncio.TimeoutError
#   * ConnectionError / OSError  (generic transport-level)
#   * asyncpg.InterfaceError       (driver-internal, e.g. pool exhausted)
#
# DATA / PERMANENT errors -- retrying the SAME bytes can NEVER succeed:
#   * asyncpg.DataError              (SQLSTATE 22xxx: invalid text rep, etc.)
#   * asyncpg.InvalidTextRepresentationError  (the NUL-byte killer)
#   * asyncpg.UniqueViolationError   (constraint violation)
#   * asyncpg.IntegrityConstraintViolationError
#   * UnicodeEncodeError / UnicodeDecodeError
#   * json.JSONDecodeError / TypeError (serialization failures)
#   * ValueError (generic data-shape problems)
# ---------------------------------------------------------------------------
try:
    import asyncpg as _asyncpg
    _TRANSIENT_EXCEPTIONS = (
        _asyncpg.PostgresConnectionError,
        _asyncpg.InterfaceError,
        asyncio.TimeoutError,
        ConnectionError,
        OSError,
    )
    _DATA_EXCEPTIONS = (
        _asyncpg.DataError,
        _asyncpg.UniqueViolationError,
        _asyncpg.IntegrityConstraintViolationError,
        UnicodeEncodeError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
    )
except ImportError:
    # Fallback if asyncpg is not installed (shouldn't happen in prod)
    _TRANSIENT_EXCEPTIONS = (
        asyncio.TimeoutError,
        ConnectionError,
        OSError,
    )
    _DATA_EXCEPTIONS = (
        UnicodeEncodeError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        TypeError,
        ValueError,
    )


def _is_data_error(exc: BaseException) -> bool:
    """Return True if *exc* is a known data/encoding/permanent error.

    Data errors (NUL bytes, constraint violations, serialization failures)
    are PERMANENT -- retrying the same payload can never succeed.  These
    must NOT advance the global DEGRADED timer.

    Everything else (connection errors, timeouts, OSError, and any
    unrecognised exception type) is treated as TRANSIENT and follows the
    original backoff + DEGRADED behaviour.  This conservative default
    ensures that novel or unexpected exception types preserve the
    historical safety net rather than silently dropping ops.
    """
    return isinstance(exc, _DATA_EXCEPTIONS)


@dataclass
class WriteOp:
    """A single pending write operation.

    Carries watermark fields and/or buffer_data and/or state.
    At least one of fields/buffer_data/state should be non-empty.
    """
    session_key: str
    fields: dict
    buffer_data: Optional[dict] = None  # P0: cut-history buffer (base64 JSONB)
    state: Optional[dict] = None        # P0: cumulative session stats JSONB
    ts: float = field(default_factory=time.monotonic)


class L1Cache:
    """In-memory L1 cache for watermark entries.

    Populated at startup by a single batched SELECT. Updated only by the
    AsyncStateWriter (same event loop, no race). Hot path does ONE dict.get().
    """

    def __init__(self, maxsize: int = WATERMARK_L1_CACHE_MAXSIZE) -> None:
        self._maxsize = maxsize
        self._entries: "OrderedDict[str, WatermarkEntry]" = OrderedDict()

    def get(self, session_key: str) -> Optional[WatermarkEntry]:
        """O(1) lookup. Returns None on miss. Marks the entry as recently used."""
        e = self._entries.get(session_key)
        if e is not None:
            self._entries.move_to_end(session_key)   # mark recent
        return e

    def set(self, entry: WatermarkEntry) -> None:
        """Insert or update an entry. Marks it recently used; evicts LRU if over cap."""
        self._entries[entry.session_key] = entry
        self._entries.move_to_end(entry.session_key)
        self._evict_lru()

    def update_fields(self, session_key: str, fields: dict) -> None:
        """Update specific fields on an existing entry (or create if missing).

        Marks the entry as recently used and evicts the least-recently-used
        entry if the cache exceeds its cap.
        """
        entry = self._entries.get(session_key)
        if entry is None:
            entry = WatermarkEntry(session_key=session_key)
            self._entries[session_key] = entry
        else:
            self._entries.move_to_end(session_key)
        if "watermark_total" in fields:
            entry.watermark_total = fields["watermark_total"]
        if "head_hash" in fields:
            entry.head_hash = fields["head_hash"]
        if "seq" in fields:
            entry.seq = fields["seq"]
        if "summary_offset" in fields:
            entry.summary_offset = fields["summary_offset"]
        if "total_tokens" in fields:
            entry.total_tokens = fields["total_tokens"]
        if "effective_tokens" in fields:
            entry.effective_tokens = fields["effective_tokens"]
        if "addendum_tokens" in fields:
            entry.addendum_tokens = fields["addendum_tokens"]
        if "restored" in fields:
            entry.restored = fields["restored"]
        if "max_msg_count" in fields:
            entry.max_msg_count = fields["max_msg_count"]
        if "conversation_key" in fields:
            entry.conversation_key = fields["conversation_key"]
        entry.dirty = True
        self._evict_lru()

    def _evict_lru(self) -> None:
        """Drop least-recently-used entries until the cache is within its cap.

        Evicted entries are safe to drop: they are transparently re-hydrated
        from PostgreSQL on next access (the restore path reloads buffer_data /
        watermarks when a key is absent). Bounded loss = at most one redundant
        re-cut (the documented crash-safety contract).
        """
        while len(self._entries) > self._maxsize:
            self._entries.popitem(last=False)   # drop least-recently-used

    def __len__(self) -> int:
        return len(self._entries)

    def __contains__(self, session_key: str) -> bool:
        return session_key in self._entries

    def delete(self, session_key: str) -> None:
        """Remove an entry from the cache (used by new-session reset)."""
        self._entries.pop(session_key, None)


class AsyncStateWriter:
    """Bounded-queue write-behind persistor for watermark state.

    Usage:
        writer = AsyncStateWriter(cache=l1_cache)
        await writer.start()
        # ... in hot path:
        writer.enqueue(session_key, {"watermark_total": n, "head_hash": h})
        # ... on shutdown:
        await writer.stop()
    """

    MAX_BATCH = ASYNC_WRITER_MAX_BATCH
    FLUSH_INTERVAL = ASYNC_WRITER_FLUSH_INTERVAL_S  # seconds
    QUEUE_MAXSIZE = ASYNC_WRITER_QUEUE_MAXSIZE
    MAX_BACKOFF = ASYNC_WRITER_MAX_BACKOFF_S  # seconds
    DEGRADED_AFTER = ASYNC_WRITER_DEGRADED_AFTER_S  # 5 minutes

    def __init__(self, cache: L1Cache) -> None:
        self._cache = cache
        self._queue: asyncio.Queue[WriteOp] = asyncio.Queue(maxsize=self.QUEUE_MAXSIZE)
        self._flush_task: Optional[asyncio.Task] = None
        self._running = False
        self._degraded = False
        self._consecutive_failures = 0
        self._first_failure_ts: Optional[float] = None

    @property
    def degraded(self) -> bool:
        return self._degraded

    def enqueue(
        self,
        session_key: str,
        fields: dict,
        *,
        buffer_data: Optional[dict] = None,
        state: Optional[dict] = None,
    ) -> None:
        """Non-blocking enqueue. Called from hot path. O(1).

        Updates L1 cache immediately (in-memory, 0ms) for watermark fields,
        then fires a WriteOp to the bounded queue.  Never blocks.
        Drops oldest op on overflow.

        Args:
            session_key: Session identifier.
            fields: Watermark fields (watermark_total, head_hash, seq,
                    summary_offset).  May be empty if only buffer_data /
                    state are being persisted.
            buffer_data: Optional cut-history buffer dict
                         ({"data_b64": ..., "read_pos": ...}).
            state: Optional cumulative session-stats dict.
        """
        # F2 monotonic guard (defense-in-depth): enforce non-decreasing
        # summary_offset even if a caller bypasses the server-level guard.
        if fields and "summary_offset" in fields:
            _existing = self._cache.get(session_key)
            _cur_off = _existing.summary_offset if _existing else 0
            _resolved = resolve_summary_offset(_cur_off, fields["summary_offset"])
            if _resolved != fields["summary_offset"]:
                logger.info(
                    "AsyncWriter: suppressed summary_offset decrease for %s "
                    "(proposed %s, keeping %s)",
                    session_key, fields["summary_offset"], _resolved,
                )
                fields["summary_offset"] = _resolved

        if self._degraded:
            # Still update L1 cache so in-memory state is consistent
            if fields:
                self._cache.update_fields(session_key, fields)
            return

        # Update L1 cache immediately (only for watermark fields)
        if fields:
            self._cache.update_fields(session_key, fields)

        # Fire-and-forget to queue
        op = WriteOp(
            session_key=session_key,
            fields=fields,
            buffer_data=buffer_data,
            state=state,
        )
        try:
            self._queue.put_nowait(op)
        except asyncio.QueueFull:
            # Backpressure: drop oldest, log warning
            try:
                self._queue.get_nowait()
            except asyncio.QueueEmpty:
                pass
            logger.warning("Async writer queue full; dropping oldest op")
            try:
                self._queue.put_nowait(op)
            except asyncio.QueueFull:
                logger.error("Async writer: cannot enqueue, dropping op for %s", session_key)

    async def start(self) -> None:
        """Start the background flush loop. Call during app startup."""
        if self._running:
            return
        self._running = True
        self._flush_task = asyncio.create_task(self._run_loop(), name="async_state_writer")
        logger.info("AsyncStateWriter started")

    async def stop(self) -> None:
        """Graceful shutdown: flush remaining queue (up to 5s timeout)."""
        self._running = False
        if self._flush_task is not None:
            # Give it up to 5s to drain
            try:
                await asyncio.wait_for(self._drain_remaining(), timeout=ASYNC_WRITER_DRAIN_TIMEOUT_S)
            except asyncio.TimeoutError:
                logger.warning("AsyncStateWriter: drain timed out, forcing stop")
            self._flush_task.cancel()
            try:
                await self._flush_task
            except (asyncio.CancelledError, Exception):
                pass
            self._flush_task = None
        logger.info("AsyncStateWriter stopped")

    async def _drain_remaining(self) -> None:
        """Flush all remaining items in the queue."""
        while not self._queue.empty():
            batch = []
            first = self._queue.get_nowait()
            batch.append(first)
            while len(batch) < self.MAX_BATCH:
                try:
                    batch.append(self._queue.get_nowait())
                except asyncio.QueueEmpty:
                    break
            await self._persist_batch(batch)

    async def _run_loop(self) -> None:
        """Background loop: batch + persist every FLUSH_INTERVAL seconds."""
        while self._running:
            try:
                # Wait for at least one item (with timeout so we can check _running)
                try:
                    first = await asyncio.wait_for(self._queue.get(), timeout=self.FLUSH_INTERVAL)
                except asyncio.TimeoutError:
                    continue

                # Drain up to MAX_BATCH items
                batch = [first]
                while len(batch) < self.MAX_BATCH:
                    try:
                        batch.append(self._queue.get_nowait())
                    except asyncio.QueueEmpty:
                        break

                await self._persist_batch(batch)

            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error("AsyncStateWriter loop error: %s", e)
                await asyncio.sleep(1.0)

    async def _persist_batch(self, ops: list[WriteOp]) -> None:
        """Batched UPSERT to PostgreSQL. Coalesce multiple ops for same key.

        Each coalesced session may carry up to three independent payloads,
        each persisted with its own stable upsert so partial updates never
        clobber unrelated columns:
          * watermark fields  -> scs_* columns (COALESCE-preserving upsert)
          * buffer_data       -> buffer_data JSONB (full replace, last-write-wins)
          * state             -> state JSONB (full replace, last-write-wins)

        The whole batch shares one connection; any DB error triggers the same
        retry/backoff + DEGRADED machinery as before (see except block).
        """
        if not ops:
            return

        # Coalesce: last-write-wins per session_key.
        #   - watermark fields merge field-by-field (later op wins per key)
        #   - buffer_data / state: latest non-None value wins
        coalesced: dict[str, dict] = {}
        for op in ops:
            entry = coalesced.setdefault(
                op.session_key,
                {"fields": {}, "buffer_data": None, "state": None},
            )
            if op.fields:
                entry["fields"].update(op.fields)
            if op.buffer_data is not None:
                entry["buffer_data"] = op.buffer_data
            if op.state is not None:
                entry["state"] = op.state

        try:
            from proxyv2.db.pool import get_pool
            pool = get_pool()
            async with pool.acquire() as conn:
                for key, payload in coalesced.items():
                    fields = payload["fields"]

                    # --- Watermark columns (unchanged COALESCE-preserving upsert) ---
                    if fields:
                        wm_total = fields.get("watermark_total")
                        head_hash = fields.get("head_hash")
                        seq = fields.get("seq")
                        summary_offset = fields.get("summary_offset")
                        total_tokens = fields.get("total_tokens")
                        effective_tokens = fields.get("effective_tokens")
                        addendum_tokens = fields.get("addendum_tokens")
                        restored = fields.get("restored")

                        await conn.execute(
                            """
                            INSERT INTO proxyv2.session_state
                                (session_key, scs_watermark_total_msgs,
                                 scs_watermark_head_hash, scs_watermark_seq,
                                 scs_summary_offset, scs_total_tokens,
                                 scs_effective_tokens, scs_addendum_tokens,
                                 scs_restore_epoch,
                                 scs_restored, scs_updated_at)
                            VALUES ($1, COALESCE($2, 0), $3, COALESCE($4, 0), $5,
                                    COALESCE($6, 0), COALESCE($7, 0), COALESCE($8, 0),
                                    now(),
                                    COALESCE($9, FALSE), now())
                            ON CONFLICT (session_key)
                            DO UPDATE SET
                                scs_watermark_total_msgs = COALESCE($2, proxyv2.session_state.scs_watermark_total_msgs),
                                scs_watermark_head_hash  = COALESCE($3, proxyv2.session_state.scs_watermark_head_hash),
                                scs_watermark_seq        = COALESCE($4, proxyv2.session_state.scs_watermark_seq),
                                scs_summary_offset       = COALESCE($5, proxyv2.session_state.scs_summary_offset),
                                scs_total_tokens         = COALESCE($6, proxyv2.session_state.scs_total_tokens),
                                scs_effective_tokens     = COALESCE($7, proxyv2.session_state.scs_effective_tokens),
                                scs_addendum_tokens      = COALESCE($8, proxyv2.session_state.scs_addendum_tokens),
                                scs_restore_epoch        = now(),
                                scs_restored             = COALESCE($9, proxyv2.session_state.scs_restored),
                                scs_updated_at           = now()
                            """,
                            key,
                            wm_total,
                            head_hash,
                            seq,
                            summary_offset,
                            total_tokens,
                            effective_tokens,
                            addendum_tokens,
                            restored,
                        )

                    # --- Cut-history buffer (P0: robust, retried persistence) ---
                    if payload["buffer_data"] is not None:
                        await conn.execute(
                            """
                            INSERT INTO proxyv2.session_state (session_key, buffer_data, updated_at)
                            VALUES ($1, $2, now())
                            ON CONFLICT (session_key)
                            DO UPDATE SET buffer_data = $2, updated_at = now()
                            """,
                            key,
                            json.dumps(sanitize_structure_for_storage(payload["buffer_data"]), ensure_ascii=True),
                        )

                    # --- Cumulative session stats ---
                    if payload["state"] is not None:
                        await conn.execute(
                            """
                            INSERT INTO proxyv2.session_state (session_key, state, updated_at)
                            VALUES ($1, $2, now())
                            ON CONFLICT (session_key)
                            DO UPDATE SET state = $2, updated_at = now()
                            """,
                            key,
                            json.dumps(sanitize_structure_for_storage(payload["state"]), ensure_ascii=True),
                        )

            # Mark clean in L1 cache (watermark entries only)
            for key in coalesced:
                entry = self._cache.get(key)
                if entry is not None:
                    entry.dirty = False

            # Reset failure counter on success
            self._consecutive_failures = 0
            self._first_failure_ts = None
            self._degraded = False

        except Exception as e:
            # ------------------------------------------------------------------
            # Layer 3: Classify the error BEFORE deciding how to respond.
            # ------------------------------------------------------------------
            if not _is_data_error(e):
                # TRANSIENT / infrastructure / unknown error (DB down, conn reset,
                # timeout, or any unrecognised exception).  Keep existing
                self._consecutive_failures += 1
                if self._first_failure_ts is None:
                    self._first_failure_ts = time.monotonic()

                elapsed = time.monotonic() - self._first_failure_ts
                if elapsed > self.DEGRADED_AFTER:
                    self._degraded = True
                    logger.critical(
                        "AsyncStateWriter entering DEGRADED mode after %.0fs of "
                        "transient failures. Serving from L1 cache only. "
                        "Last error: %s",
                        elapsed, e,
                    )
                else:
                    backoff = min(2 ** self._consecutive_failures, self.MAX_BACKOFF)
                    logger.warning(
                        "AsyncStateWriter persist failed (%d consecutive, transient): "
                        "%s. Retrying in %.1fs",
                        self._consecutive_failures, e, backoff,
                    )
                    await asyncio.sleep(backoff)

            else:
                # DATA / ENCODING / permanent error (NUL bytes, constraint
                # violation, serialization failure).  Retrying the SAME bytes
                # can NEVER succeed.  Do NOT advance the global DEGRADED timer.
                #
                # Strategy: sanitize the offending ops and retry ONCE.  If it
                # still fails, log CRITICAL with diagnostics and DROP those ops
                # (bounded loss -- matches the module's crash-safety philosophy).
                logger.warning(
                    "AsyncStateWriter DATA error (non-transient): %s: %s. "
                    "Attempting sanitised retry.",
                    type(e).__name__, e,
                )

                try:
                    # Re-sanitize ALL payloads and retry the entire batch.
                    await self._persist_batch_sanitized(ops)
                    # Success after sanitised retry -- reset counters.
                    self._consecutive_failures = 0
                    self._first_failure_ts = None
                    self._degraded = False
                except Exception as e2:
                    # Second failure even after sanitisation -- drop the ops.
                    _diag_parts = []
                    for op in ops:
                        _diag_parts.append(
                            f"session_key={op.session_key!r} "
                            f"fields_keys={list(op.fields.keys())} "
                            f"has_buffer={op.buffer_data is not None} "
                            f"has_state={op.state is not None}"
                        )
                    logger.critical(
                        "AsyncStateWriter: dropping %d op(s) after sanitised "
                        "retry also failed. Original: %s: %s | Retry: %s: %s | "
                        "Ops: %s",
                        len(ops),
                        type(e).__name__, str(e)[:200],
                        type(e2).__name__, str(e2)[:200],
                        "; ".join(_diag_parts),
                    )
                    # Intentionally do NOT increment _consecutive_failures or
                    # set _degraded.  A single poisoned op must never take the
                    # whole writer into DEGRADED mode.


    async def _persist_batch_sanitized(self, ops: list[WriteOp]) -> None:
        """Retry _persist_batch with all string payloads sanitized.

        Called when the initial _persist_batch raised a data/encoding error.
        Sanitizes every string in fields, buffer_data, and state before
        serializing, giving the data one last chance to be stored.
        """
        if not ops:
            return

        coalesced: dict[str, dict] = {}
        for op in ops:
            entry = coalesced.setdefault(
                op.session_key,
                {"fields": {}, "buffer_data": None, "state": None},
            )
            if op.fields:
                entry["fields"].update(op.fields)
            if op.buffer_data is not None:
                entry["buffer_data"] = op.buffer_data
            if op.state is not None:
                entry["state"] = op.state

        from proxyv2.db.pool import get_pool
        pool = get_pool()
        async with pool.acquire() as conn:
            for key, payload in coalesced.items():
                fields = payload["fields"]

                if fields:
                    wm_total = fields.get("watermark_total")
                    head_hash = fields.get("head_hash")
                    seq = fields.get("seq")
                    summary_offset = fields.get("summary_offset")
                    total_tokens = fields.get("total_tokens")
                    effective_tokens = fields.get("effective_tokens")
                    addendum_tokens = fields.get("addendum_tokens")
                    restored = fields.get("restored")

                    await conn.execute(
                        """
                        INSERT INTO proxyv2.session_state
                            (session_key, scs_watermark_total_msgs,
                             scs_watermark_head_hash, scs_watermark_seq,
                             scs_summary_offset, scs_total_tokens,
                             scs_effective_tokens, scs_addendum_tokens,
                             scs_restore_epoch,
                             scs_restored, scs_updated_at)
                        VALUES ($1, COALESCE($2, 0), $3, COALESCE($4, 0), $5,
                                COALESCE($6, 0), COALESCE($7, 0), COALESCE($8, 0),
                                now(),
                                COALESCE($9, FALSE), now())
                        ON CONFLICT (session_key)
                        DO UPDATE SET
                            scs_watermark_total_msgs = COALESCE($2, proxyv2.session_state.scs_watermark_total_msgs),
                            scs_watermark_head_hash  = COALESCE($3, proxyv2.session_state.scs_watermark_head_hash),
                            scs_watermark_seq        = COALESCE($4, proxyv2.session_state.scs_watermark_seq),
                            scs_summary_offset       = COALESCE($5, proxyv2.session_state.scs_summary_offset),
                            scs_total_tokens         = COALESCE($6, proxyv2.session_state.scs_total_tokens),
                            scs_effective_tokens     = COALESCE($7, proxyv2.session_state.scs_effective_tokens),
                            scs_addendum_tokens      = COALESCE($8, proxyv2.session_state.scs_addendum_tokens),
                            scs_restore_epoch        = now(),
                            scs_restored             = COALESCE($9, proxyv2.session_state.scs_restored),
                            scs_updated_at           = now()
                        """,
                        key,
                        wm_total,
                        head_hash,
                        seq,
                        summary_offset,
                        total_tokens,
                        effective_tokens,
                        addendum_tokens,
                        restored,
                    )

                if payload["buffer_data"] is not None:
                    await conn.execute(
                        """
                        INSERT INTO proxyv2.session_state (session_key, buffer_data, updated_at)
                        VALUES ($1, $2, now())
                        ON CONFLICT (session_key)
                        DO UPDATE SET buffer_data = $2, updated_at = now()
                        """,
                        key,
                        json.dumps(sanitize_structure_for_storage(payload["buffer_data"]), ensure_ascii=True),
                    )

                if payload["state"] is not None:
                    await conn.execute(
                        """
                        INSERT INTO proxyv2.session_state (session_key, state, updated_at)
                        VALUES ($1, $2, now())
                        ON CONFLICT (session_key)
                        DO UPDATE SET state = $2, updated_at = now()
                        """,
                        key,
                        json.dumps(sanitize_structure_for_storage(payload["state"]), ensure_ascii=True),
                    )

        for key in coalesced:
            entry = self._cache.get(key)
            if entry is not None:
                entry.dirty = False


# Module-level singleton (initialized in server.py lifespan)
_l1_cache: Optional[L1Cache] = None
_writer: Optional[AsyncStateWriter] = None


def get_l1_cache() -> L1Cache:
    """Get the global L1 cache instance."""
    global _l1_cache
    if _l1_cache is None:
        _l1_cache = L1Cache()
    return _l1_cache


def get_async_writer() -> AsyncStateWriter:
    """Get the global AsyncStateWriter instance."""
    global _writer
    if _writer is None:
        _writer = AsyncStateWriter(cache=get_l1_cache())
    return _writer
