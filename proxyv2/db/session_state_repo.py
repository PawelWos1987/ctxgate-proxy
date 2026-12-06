"""Unified data-access module for proxyv2.session_state.

All SQL for the session_state table lives here. No other .py file
should contain SQL that touches proxyv2.session_state.

Replaces:
  - proxyv2/persistence.py (SessionStore SQL)
  - proxyv2/db/cut_state.py (legacy shim)
  - proxyv2/db/persist.py (cut_state watermark SQL)

Column layout (all in one table, 1 row per session_key):
  session_key        TEXT PRIMARY KEY
  state              JSONB NOT NULL DEFAULT '{}'
  buffer_data        JSONB DEFAULT NULL
  updated_at         TIMESTAMPTZ NOT NULL DEFAULT now()
  scs_last_cut_offset     INTEGER DEFAULT 0
  scs_last_cut_tokens     INTEGER DEFAULT 0
  scs_summary_offset      INTEGER DEFAULT 0
  scs_updated_at          TIMESTAMPTZ
  cs_kept_ids             JSONB
  cs_cut_tokens           INTEGER
  cs_created_at           TIMESTAMPTZ
  co_dropped_ids          JSONB DEFAULT '[]'
  co_last_cut_token_count INTEGER DEFAULT 0
  co_last_cut_msg_count   INTEGER DEFAULT 0
  co_updated_at           TIMESTAMPTZ
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Optional

from proxyv2.config import (
    CUT_STATE_CACHE_MAX,
    CUT_STATE_CACHE_TTL_S,
    L1_WATERMARK_PRELOAD_HOURS,
    VSC_PREFIX,
)
from proxyv2.db.pool import get_pool

logger = logging.getLogger("proxyv2.session_state_repo")

def is_vsc_key(session_key: str) -> bool:
    """PRIMARY activation gate (single source of truth = config.VSC_PREFIX).

    True iff the key is in the VSC population. Goose Desktop keys are
    YYYYMMDD_NN (never VSC_), so they are structurally excluded from the
    subagent-scope pipeline.
    """
    return session_key.startswith(VSC_PREFIX)

# ---------------------------------------------------------------------------
# L3: Defensive guard for the 6 subagent-scope columns.
#
# The scope columns (scope_kind, parent_session_key, scope_last_n,
# active_scope_key, scope_runsubagent_total) are added by a DDL migration that
# the app pool user (ctxproxy) CANNOT run (no DDL rights on the proxyv2 schema,
# which is owned by superuser postgres). If that migration has not been applied
# out-of-band, the columns are ABSENT and any query referencing them raises
# asyncpg.exceptions.UndefinedColumnError -> a 500 on the chat-completion path.
#
# This guard detects the absence ONCE (proactive information_schema probe, with
# a reactive UndefinedColumnError backstop) and caches it module-level. When
# absent:
#   - save_scope_state() degrades to a no-op (writer)
#   - load_watermark()/load_all_watermarks() query WITHOUT the scope columns and
#     return None for the scope fields (readers)
# so a schema/code gap can NEVER 500 a request. When the columns ARE present,
# behavior is identical to before.
# ---------------------------------------------------------------------------

#: The 6 scope-routing columns that may be absent pre-migration.
_SCOPE_COLUMNS = (
    "scope_kind",
    "parent_session_key",
    "scope_last_n",
    "active_scope_key",
    "scope_runsubagent_total",
    "scope_opening_anchor",       # ADDED (Revision 2, B1)
)

# None = unknown (probe on first use); True/False = cached result.
_SCOPE_COLS_PRESENT: Optional[bool] = None
_scope_cols_warned = False


def _is_undefined_column(exc: BaseException) -> bool:
    """True if exc is an asyncpg UndefinedColumnError (SQLSTATE 42703)."""
    if type(exc).__name__ == "UndefinedColumnError":
        return True
    return getattr(exc, "sqlstate", None) == "42703"


def _mark_scope_columns_absent(context: str) -> None:
    """Reactive backstop: cache 'absent' and emit a single WARNING."""
    global _SCOPE_COLS_PRESENT, _scope_cols_warned
    _SCOPE_COLS_PRESENT = False
    if not _scope_cols_warned:
        _scope_cols_warned = True
        logger.warning(
            "[scope] scope columns ABSENT from proxyv2.session_state (%s). "
            "Scope persistence degraded to a no-op and readers return None for "
            "scope fields. Apply the scope migration as superuser "
            "(docker exec postgres psql -U postgres -d ctxproxyv2 ...) to restore "
            "scope tracking.",
            context,
        )


async def _scope_columns_present() -> bool:
    """Detect (once, cached) whether the 6 scope columns exist.

    Proactive: query information_schema.columns (always available, independent
    of the table's own columns). The reactive backstop lives in the
    writers/readers via _mark_scope_columns_absent(). The result is cached
    module-level so the probe runs at most once per process.
    """
    global _SCOPE_COLS_PRESENT, _scope_cols_warned
    if _SCOPE_COLS_PRESENT is not None:
        return _SCOPE_COLS_PRESENT
    try:
        pool = get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                """
                SELECT column_name
                FROM information_schema.columns
                WHERE table_schema = 'proxyv2'
                  AND table_name = 'session_state'
                """
            )
        present = {r["column_name"] for r in rows}
        _SCOPE_COLS_PRESENT = all(c in present for c in _SCOPE_COLUMNS)
    except Exception as e:
        # Probe failed (pool down, etc.): assume present to preserve existing
        # behavior; the reactive backstop will flip us if a real
        # UndefinedColumnError occurs later.
        logger.debug("[scope] scope-column probe failed (assuming present): %s", e)
        _SCOPE_COLS_PRESENT = True
    if not _SCOPE_COLS_PRESENT:
        _scope_cols_warned = True
        logger.warning(
            "[scope] scope columns ABSENT from proxyv2.session_state "
            "(expected: %s). Scope persistence degraded to a no-op; readers "
            "return None for scope fields. Apply the scope migration as "
            "superuser to restore scope tracking.",
            ", ".join(_SCOPE_COLUMNS),
        )
    return _SCOPE_COLS_PRESENT


# ---------------------------------------------------------------------------
# Monotonic summary_offset guard (F2)
# ---------------------------------------------------------------------------

#: The ONLY reasons that permit a DECREASE of the persisted summary_offset.
#: Any other proposed value below the current one is suppressed (max applied).
ALLOWED_RESET_REASONS = frozenset({
    "initialize",            # stored is None (brand-new session, watermark.py:94)
    "new_session",           # genuinely new conversation in a reused key
    "cold_restore_epoch_bump",  # process restart with fresh epoch (repo ~:390)
    "hard_truncate_clamp",   # native HARD_TRUNCATE clamp (watermark.py:139)
    "client_refresh",        # VSC client refresh = conversation boundary (server.py PHASE-0 KEEP)
})


def resolve_summary_offset(
    cur: int,
    proposed: int,
    *,
    allow_reset_reason: str | None = None,
) -> int:
    """Centralized monotonic guard for summary_offset.

    The persisted summary_offset is NON-DECREASING across a session's
    lifetime EXCEPT on explicitly-controlled resets listed in
    ALLOWED_RESET_REASONS.

    Args:
        cur: The currently persisted (authoritative) offset.
        proposed: The value the caller wants to write.
        allow_reset_reason: If set AND in ALLOWED_RESET_REASONS, the
            proposed value is accepted unconditionally (even if lower).
            Otherwise max(cur, proposed) is returned.

    Returns:
        The resolved offset to persist.
    """
    if allow_reset_reason in ALLOWED_RESET_REASONS:
        return proposed
    # Defensive None-handling (FINAL-GATE): a brand-new session may carry a
    # not-yet-set offset. A None 'proposed' means 'no offset to advance' ->
    # keep current; a None 'cur' means 'nothing persisted yet' -> treat as 0.
    # This preserves the non-decreasing invariant without raising on max(None,int).
    _cur = 0 if cur is None else cur
    if proposed is None:
        return _cur
    return max(_cur, proposed)


import time as _time
from collections import OrderedDict

_CUT_STATE_CACHE: "OrderedDict[str, tuple[float, CutState | None]]" = OrderedDict()
_CUT_STATE_CACHE_MAX = CUT_STATE_CACHE_MAX
_CUT_STATE_CACHE_TTL = CUT_STATE_CACHE_TTL_S  # 5 minutes


def _invalidate_cut_state_cache(session_key: str) -> None:
    """Remove a session's cut state from the in-memory cache."""
    _CUT_STATE_CACHE.pop(session_key, None)


def _cache_put(session_key: str, state: "CutState | None") -> None:
    """Insert into LRU cache, evicting oldest beyond max size."""
    _CUT_STATE_CACHE[session_key] = (_time.monotonic(), state)
    while len(_CUT_STATE_CACHE) > _CUT_STATE_CACHE_MAX:
        _CUT_STATE_CACHE.popitem(last=False)


# ---------------------------------------------------------------------------
# Data classes
# ---------------------------------------------------------------------------

@dataclass
class CutState:
    """Per-session cut state (unified into session_state)."""
    session_key: str
    last_cut_offset: int = 0
    last_cut_tokens: int = 0
    summary_offset: int = 0
    updated_at: Optional[str] = None


# Canonical shape of the `state` JSONB column. Every key that downstream
# code (server._update_session_state, enrich.build_state_card, ...) reads must
# be present and well-typed. After the 4->1 table consolidation the `state`
# column keeps DEFAULT '{}', and the unified upsert paths (save_cut_state,
# update_cut_state_after_cut) create rows WITHOUT touching
# `state` -- so a freshly-created row can legitimately carry an empty/partial
# state. normalize_state() guarantees a complete dict at the data-access
# boundary so callers can rely on the full shape.
_STATE_DEFAULTS: dict = {
    "total_cuts": 0,
    "total_tokens_seen": 0,
    "last_total_tokens_in": 0,
    "last_cut_ts": None,
    "messages_original": 0,
    "prefix_fp": None,  # P2: last prefix-cache fingerprint (SHA-256 hex)
    # Canonical current-context snapshot (root-cause fix 20261031_42):
    #   last_input_tokens = TRUE input-token count from the last completed
    #                       exchange's vLLM usage (NOT an accumulated sum).
    #   last_messages     = the EXACT message array as sent to vLLM (self-
    #                       consistent: tool msgs paired with their assistant
    #                       tool_calls), so RESTORE is a faithful inverse.
    #   last_sent_ts      = ISO timestamp of the last save.
    "last_input_tokens": 0,
    "last_messages": [],
    "last_sent_ts": None,
    # Durable TODO list (20261120_21): the agent's task list, persisted in the
    # same JSONB column so it survives context compaction. Default empty list so
    # the key is always present and well-typed (a list of {id, text, status}).
    "todo_list": [],
}


def normalize_state(state) -> dict:
    """Fill missing canonical keys with defaults and coerce types.

    Accepts a dict (or JSON string), returns a complete dict with all 5
    canonical keys present and well-typed. Extra keys are preserved.
    Non-dict input yields a fresh default dict.
    """
    if state is None:
        return dict(_STATE_DEFAULTS)
    if isinstance(state, str):
        try:
            state = json.loads(state)
        except (json.JSONDecodeError, TypeError):
            return dict(_STATE_DEFAULTS)
    if not isinstance(state, dict):
        return dict(_STATE_DEFAULTS)

    result = dict(state)
    for key, default in _STATE_DEFAULTS.items():
        if key not in result or result[key] is None:
            result[key] = default
    for key in ("total_cuts", "total_tokens_seen", "last_total_tokens_in", "messages_original", "last_input_tokens"):
        try:
            result[key] = int(result[key])
        except (ValueError, TypeError):
            result[key] = _STATE_DEFAULTS[key]
    if result["last_cut_ts"] is not None and not isinstance(result["last_cut_ts"], str):
        result["last_cut_ts"] = str(result["last_cut_ts"])
    # Canonical snapshot: last_messages must be a list (of dicts). Coerce
    # safely so a corrupt/legacy row degrades to an empty snapshot rather
    # than crashing restore.
    if not isinstance(result.get("last_messages"), list):
        result["last_messages"] = []
    return result

# ---------------------------------------------------------------------------
# Core session state (was persistence.py SessionStore)
# ---------------------------------------------------------------------------

async def get_state(session_key: str) -> dict | None:
    """Get the session state JSONB. Returns None if not found."""
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            "SELECT state FROM proxyv2.session_state WHERE session_key = $1",
            session_key,
        )
    if row is None:
        return None
    state = row["state"]
    if isinstance(state, str):
        try:
            state = json.loads(state)
        except (json.JSONDecodeError, TypeError):
            pass
    return normalize_state(state)


async def set_state(session_key: str, state: dict) -> None:
    """Upsert the session state JSONB."""
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO proxyv2.session_state (session_key, state, updated_at)
            VALUES ($1, $2, now())
            ON CONFLICT (session_key)
            DO UPDATE SET state = $2, updated_at = now()
            """,
            session_key,
            json.dumps(state),
        )


async def save_buffer(session_key: str, buffer_data: dict) -> None:
    """Upsert the cut-history buffer data."""
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            """
            INSERT INTO proxyv2.session_state (session_key, buffer_data, updated_at)
            VALUES ($1, $2, now())
            ON CONFLICT (session_key)
            DO UPDATE SET buffer_data = $2, updated_at = now()
            """,
            session_key,
            json.dumps(buffer_data),
        )


async def load_full(session_key: str) -> dict | None:
    """Load the full session row including state and buffer_data."""
    pool = get_pool()
    async with pool.acquire() as conn:
        row = await conn.fetchrow(
            """
            SELECT session_key, state, buffer_data, updated_at
            FROM proxyv2.session_state
            WHERE session_key = $1
            """,
            session_key,
        )
    if row is None:
        return None
    result = {
        "session_key": row["session_key"],
        "state": row["state"],
        "buffer_data": row["buffer_data"],
        "updated_at": str(row["updated_at"]) if row["updated_at"] else None,
    }
    # asyncpg returns JSONB as dict already, but handle string case
    for key in ("state", "buffer_data"):
        if isinstance(result[key], str):
            try:
                result[key] = json.loads(result[key])
            except (json.JSONDecodeError, TypeError):
                pass
    # Guarantee a complete, well-typed state dict at the boundary. Must run
    # AFTER the string->dict decode so a string-encoded state is decoded first.
    result["state"] = normalize_state(result["state"])
    return result


# ---------------------------------------------------------------------------
# Cut state (unified into session_state)
# ---------------------------------------------------------------------------

async def load_cut_state(session_key: str) -> Optional[CutState]:
    """Load the cut state for a session. Checks in-memory cache first."""
    cached = _CUT_STATE_CACHE.get(session_key)
    if cached is not None:
        ts, state = cached
        if _time.monotonic() - ts < _CUT_STATE_CACHE_TTL:
            return state
        _CUT_STATE_CACHE.pop(session_key, None)

    # --- Cache miss: query DB ---
    try:
        pool = get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                """
                SELECT session_key, scs_last_cut_offset, scs_last_cut_tokens,
                       scs_summary_offset, scs_updated_at
                FROM proxyv2.session_state
                WHERE session_key = $1
                """,
                session_key,
            )
    except Exception as e:
        logger.warning("Failed to load cut state for %s: %s", session_key, e)
        return None

    if row is None:
        _cache_put(session_key, None)
        return None

    state = CutState(
        session_key=row["session_key"],
        last_cut_offset=row["scs_last_cut_offset"] or 0,
        last_cut_tokens=row["scs_last_cut_tokens"] or 0,
        summary_offset=row["scs_summary_offset"] or 0,
        updated_at=str(row["scs_updated_at"]) if row["scs_updated_at"] else None,
    )
    _cache_put(session_key, state)
    return state


async def save_cut_state(state: CutState) -> None:
    """Persist the cut state for a session (UPSERT into session_state)."""
    try:
        pool = get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO proxyv2.session_state
                    (session_key, scs_last_cut_offset, scs_last_cut_tokens,
                     scs_summary_offset, scs_updated_at)
                VALUES ($1, $2, $3, $4, now())
                ON CONFLICT (session_key)
                DO UPDATE SET
                    scs_last_cut_offset = $2,
                    scs_last_cut_tokens = $3,
                    scs_summary_offset = $4,
                    scs_updated_at = now()
                """,
                state.session_key,
                state.last_cut_offset,
                state.last_cut_tokens,
                state.summary_offset,
            )
            logger.info(
                "Cut state saved: session=%s offset=%d tokens=%d",
                state.session_key, state.last_cut_offset, state.last_cut_tokens,
            )
            _invalidate_cut_state_cache(state.session_key)
    except Exception as e:
        logger.warning("Failed to save cut state for %s: %s", state.session_key, e)


async def update_cut_state_after_cut(
    session_key: str,
    cut_offset: int,
    cut_tokens: int,
    summary_offset: int,
) -> None:
    """Update cut state after a cut operation (partial update)."""
    try:
        pool = get_pool()
        async with pool.acquire() as conn:
            await conn.execute(
                """
                INSERT INTO proxyv2.session_state
                    (session_key, scs_last_cut_offset, scs_last_cut_tokens,
                     scs_summary_offset, scs_updated_at)
                VALUES ($1, $2, $3, $4, now())
                ON CONFLICT (session_key)
                DO UPDATE SET
                    scs_last_cut_offset = $2,
                    scs_last_cut_tokens = $3,
                    scs_summary_offset = $4,
                    scs_updated_at = now()
                """,
                session_key,
                cut_offset,
                cut_tokens,
                summary_offset,
            )
            _invalidate_cut_state_cache(session_key)
    except Exception as e:
        logger.warning("Failed to update cut state after cut for %s: %s", session_key, e)


async def delete_session(session_key: str) -> None:
    """Delete a session row entirely.

    Args:
        session_key: The session identifier to delete.
    """
    pool = get_pool()
    async with pool.acquire() as conn:
        await conn.execute(
            "DELETE FROM proxyv2.session_state WHERE session_key = $1",
            session_key,
        )
        await conn.commit()
    _invalidate_cut_state_cache(session_key)


# ---------------------------------------------------------------------------
# Watermark functions (session-restore support)
# ---------------------------------------------------------------------------

async def load_watermark(session_key: str) -> Optional[dict]:
    """Load the watermark columns for a session.

    Returns a dict with keys: watermark_total, head_hash, seq, summary_offset,
    restore_epoch (+ 6 scope fields when the columns are present). Returns None
    if no row exists.

    L3: resilient to the scope columns being ABSENT (pre-migration) — in that
    case the scope fields are returned as None and no 500 is raised.
    """
    _present = await _scope_columns_present()
    _row_has_scope = _present
    scope_select = (
        ", scope_kind, parent_session_key, scope_last_n,"
        " active_scope_key, scope_runsubagent_total, scope_opening_anchor"
        if _present else ""
    )
    try:
        pool = get_pool()
        async with pool.acquire() as conn:
            row = await conn.fetchrow(
                f"""
                SELECT scs_watermark_total_msgs, scs_watermark_head_hash,
                       scs_watermark_seq, scs_summary_offset, scs_restore_epoch,
                       scs_total_tokens, scs_effective_tokens, scs_restored,
                       scs_addendum_tokens{scope_select}
                FROM proxyv2.session_state
                WHERE session_key = $1
                """,
                session_key,
            )
    except Exception as e:
        if _is_undefined_column(e):
            _mark_scope_columns_absent("load_watermark")
            _row_has_scope = False
            try:
                pool = get_pool()
                async with pool.acquire() as conn:
                    row = await conn.fetchrow(
                        """
                        SELECT scs_watermark_total_msgs, scs_watermark_head_hash,
                               scs_watermark_seq, scs_summary_offset, scs_restore_epoch,
                               scs_total_tokens, scs_effective_tokens, scs_restored,
                               scs_addendum_tokens
                        FROM proxyv2.session_state
                        WHERE session_key = $1
                        """,
                        session_key,
                    )
            except Exception as e2:
                logger.warning("Failed to load watermark for %s: %s", session_key, e2)
                return None
        else:
            logger.warning("Failed to load watermark for %s: %s", session_key, e)
            return None

    if row is None:
        return None

    return {
        "watermark_total": row["scs_watermark_total_msgs"] or 0,
        "head_hash": row["scs_watermark_head_hash"],
        "seq": row["scs_watermark_seq"] or 0,
        "summary_offset": row["scs_summary_offset"] or 0,
        "total_tokens": row["scs_total_tokens"] or 0,
        "effective_tokens": row["scs_effective_tokens"] or 0,
        "addendum_tokens": row["scs_addendum_tokens"] or 0,
        "restore_epoch": str(row["scs_restore_epoch"]) if row["scs_restore_epoch"] else None,
        "restored": bool(row["scs_restored"]) if row["scs_restored"] is not None else False,
        # v8 reader-extension: 6 scope columns, NULL-safe. When the columns are
        # absent (pre-migration) these are None.
        "scope_kind":            row["scope_kind"] if _row_has_scope else None,
        "parent_session_key":    row["parent_session_key"] if _row_has_scope else None,
        "scope_last_n":          row["scope_last_n"] if _row_has_scope else None,
        "active_scope_key":      row["active_scope_key"] if _row_has_scope else None,
        "scope_runsubagent_total": row["scope_runsubagent_total"] if _row_has_scope else None,
        "scope_opening_anchor":  row["scope_opening_anchor"] if _row_has_scope else None,
    }


async def load_all_watermarks() -> list[dict]:
    """Batched load of recent watermark rows (for startup L1 cache preload).

    Only rows whose recency timestamp (COALESCE(scs_updated_at, updated_at))
    falls within the last L1_WATERMARK_PRELOAD_HOURS hours are loaded.
    Older rows are excluded from the preload; they can still be fetched
    lazily via load_watermark() if a client reconnects.

    Returns a list of dicts, one per session, each with keys:
    session_key, watermark_total, head_hash, seq, summary_offset (+ 6 scope
    fields when the columns are present).

    L3: resilient to the scope columns being ABSENT (pre-migration) — in that
    case the scope fields are returned as None and no 500 is raised.
    """
    _present = await _scope_columns_present()
    _row_has_scope = _present
    scope_select = (
        ", scope_kind, parent_session_key, scope_last_n,"
        " active_scope_key, scope_runsubagent_total, scope_opening_anchor"
        if _present else ""
    )
    scope_where = " OR scope_kind IS NOT NULL" if _present else ""
    _recency_clause = (
        "AND COALESCE(scs_updated_at, updated_at) >= NOW() - make_interval(hours => $1)"
    )
    try:
        pool = get_pool()
        async with pool.acquire() as conn:
            rows = await conn.fetch(
                f"""
                SELECT session_key, scs_watermark_total_msgs,
                       scs_watermark_head_hash, scs_watermark_seq,
                       scs_summary_offset, scs_total_tokens,
                       scs_effective_tokens, scs_restored,
                       scs_addendum_tokens{scope_select}
                FROM proxyv2.session_state
                WHERE (scs_watermark_total_msgs > 0
                   OR scs_summary_offset > 0{scope_where})
                   {_recency_clause}
                """,
                L1_WATERMARK_PRELOAD_HOURS,
            )
    except Exception as e:
        if _is_undefined_column(e):
            _mark_scope_columns_absent("load_all_watermarks")
            _row_has_scope = False
            try:
                pool = get_pool()
                async with pool.acquire() as conn:
                    rows = await conn.fetch(
                        """
                        SELECT session_key, scs_watermark_total_msgs,
                               scs_watermark_head_hash, scs_watermark_seq,
                               scs_summary_offset, scs_total_tokens,
                               scs_effective_tokens, scs_restored,
                               scs_addendum_tokens
                        FROM proxyv2.session_state
                        WHERE (scs_watermark_total_msgs > 0
                           OR scs_summary_offset > 0)
                           AND COALESCE(scs_updated_at, updated_at)
                               >= NOW() - make_interval(hours => $1)
                        """,
                        L1_WATERMARK_PRELOAD_HOURS,
                    )
            except Exception as e2:
                logger.warning("Failed to load all watermarks: %s", e2)
                return []
        else:
            logger.warning("Failed to load all watermarks: %s", e)
            return []

    result = []
    for row in rows:
        result.append({
            "session_key": row["session_key"],
            "watermark_total": row["scs_watermark_total_msgs"] or 0,
            "head_hash": row["scs_watermark_head_hash"],
            "seq": row["scs_watermark_seq"] or 0,
            "summary_offset": row["scs_summary_offset"] or 0,
            "total_tokens": row["scs_total_tokens"] or 0,
            "effective_tokens": row["scs_effective_tokens"] or 0,
            "addendum_tokens": row["scs_addendum_tokens"] or 0,
            "restored": bool(row["scs_restored"]) if row["scs_restored"] is not None else False,
            # v8 reader-extension: 6 scope columns, NULL-safe. When the columns
            # are absent (pre-migration) these are None.
            "scope_kind":            row["scope_kind"] if _row_has_scope else None,
            "parent_session_key":    row["parent_session_key"] if _row_has_scope else None,
            "scope_last_n":          row["scope_last_n"] if _row_has_scope else None,
            "active_scope_key":      row["active_scope_key"] if _row_has_scope else None,
            "scope_runsubagent_total": row["scope_runsubagent_total"] if _row_has_scope else None,
            "scope_opening_anchor":  row["scope_opening_anchor"] if _row_has_scope else None,
        })
    return result


# ---------------------------------------------------------------------------
# Subagent scope isolation — single-writer for the 6 scope-routing columns.
# VSC_-guarded: the scope columns are written ONLY for VSC keys. A goose
# (non-VSC) key is a no-op here (its scope columns stay NULL/default).
# ---------------------------------------------------------------------------

async def save_scope_state(
    session_key: str,
    *,
    scope_kind: Optional[str] = None,
    parent_session_key: Optional[str] = None,
    scope_last_n: Optional[int] = None,
    active_scope_key: Optional[str] = None,
    scope_runsubagent_total: Optional[int] = None,
    scope_opening_anchor: Optional[str] = None,
) -> None:
    """Persist one scope row's routing fields. COALESCE-preserving.

    VSC_-guarded — the scope columns are written ONLY for VSC keys.
    A goose (non-VSC) key is a no-op here (its scope columns stay NULL/default).
    """
    if not is_vsc_key(session_key):
        return                       # never write scope cols for goose
    # L3: no-op if the scope columns are absent (schema/code gap) — a single
    # WARNING is emitted by the probe; a missing column must never 500 a request.
    if not await _scope_columns_present():
        return
    try:
        pool = get_pool()
    except RuntimeError:
        logger.warning('[scope] save_scope_state: pool not initialized, skipping persist for %s', session_key[:20])
        return
    try:
        async with pool.acquire() as conn:
            await conn.execute("""
                INSERT INTO proxyv2.session_state
                    (session_key, scope_kind, parent_session_key, scope_last_n,
                     active_scope_key, scope_runsubagent_total, scope_opening_anchor,
                     scs_updated_at)
                VALUES ($1, $2, $3, $4, $5, $6, $7, now())
                ON CONFLICT (session_key) DO UPDATE SET
                    scope_kind              = COALESCE($2, proxyv2.session_state.scope_kind),
                    parent_session_key      = COALESCE($3, proxyv2.session_state.parent_session_key),
                    scope_last_n            = COALESCE($4, proxyv2.session_state.scope_last_n),
                    active_scope_key        = COALESCE($5, proxyv2.session_state.active_scope_key),
                    scope_runsubagent_total = COALESCE($6, proxyv2.session_state.scope_runsubagent_total),
                    scope_opening_anchor    = COALESCE($7, proxyv2.session_state.scope_opening_anchor),
                    scs_updated_at          = now()
            """, session_key, scope_kind, parent_session_key, scope_last_n,
                 active_scope_key, scope_runsubagent_total, scope_opening_anchor)
    except Exception as e:
        # Reactive backstop: if the columns turned out to be absent (probe
        # missed it), cache that and swallow — never propagate as a 500.
        if _is_undefined_column(e):
            _mark_scope_columns_absent("save_scope_state")
            return
        raise
