"""proxyv2 live server.

A minimal FastAPI/uvicorn server exposing an OpenAI-compatible
POST /v1/chat/completions (and GET /v1/models) on port 9299.

Pipeline per request:
    1. Parse the OpenAI chat-completions body.
    2. Build the Phase-0 Bible (build_bible) -- gigatoken token counts,
       rolling-hash tail fingerprint, chunkedbuffer cut-history.
    3. If total tokens > THRESHOLD (the config.THRESHOLD constant), run the
       Phase-1 precise cut (agent-message-trim) so the result lands at-or-under
       the post-cut floor (int(MAX_INPUT * POST_CUT_FLOOR_RATIO)).
    4. Validate the post-cut (or no-cut) message list for OpenAI conformance
       and apply non-destructive repairs.
    5. If validation fails (unrepairable), STOP and return HTTP 422.
    6. Phase 2: Enrich messages, prepare vLLM body.
    7. Phase 3: Validate vLLM response, repair if needed, stream via SSE.

Token counting ONLY via gigatoken. Cut ONLY via agent-message-trim.
Cut history ONLY via chunkedbuffer.
Validation NEVER removes messages — it repairs or fails.
"""
from __future__ import annotations

import asyncio
import base64
import dataclasses
import hashlib
import json
import logging
import os
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone

import httpx
import json_repair
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from proxyv2 import conversation_registry as _convreg
from proxyv2 import message_classifier as mc
from proxyv2.addendum_layout import find_addendum_index, find_addendum_insert_index, LAST_USER_FRAME_PREFIX, LAST_USER_FRAME_SUFFIX
from proxyv2.async_writer import get_async_writer, get_l1_cache
from proxyv2.bible import build_bible, _per_message_token_count
from proxyv2.cache import SummaryCache
from proxyv2.config import (
    BOOST_MAX_CAP,
    BUDGET_FIT_RATIO,
    CLIENT_COMPACT_DETECT,
    CONFIG,
    CONV_CONTINUITY_ENABLED,
    CONV_CONTINUITY_FP_WINDOW,
    CONV_CONTINUITY_MAX_CONVS,
    CONV_CONTINUITY_MIN_SHARED,
    CONV_CONTINUITY_TTL_S,
    DEDUP_MSG_TOL,
    DEDUP_WINDOW_S,
    DEFAULT_PROVIDER_JSON,
    ETL_MAX_OUTPUT,
    EVICTION_INTERVAL_S,
    FALLBACK_MAX_ATTEMPTS,
    GIGATOKEN_MODEL,
    GOOSE_UA_PATTERN,
    GUEST_NEW_CONV_DETECT,
    GUEST_TOL_RATIO,
    KEEPALIVE_INTERVAL_S,
    L1_WATERMARK_PRELOAD_HOURS,
    LOOP_BREAK_PRESENCE_PENALTY,
    LOOP_BREAKER_ENABLED,
    MAX_CONTEXT,
    MAX_LOOP_BREAK_NUDGES,
    MAX_OUTPUT,
    MAX_PREMATURE_STOP_NUDGES,
    MAX_RESIDENT_SESSIONS,
    POST_CUT_FLOOR_FORMULA,
    PROXYV2_GIT_REPOS,
    RAW_CAPTURE_CAP_BYTES,
    REQUEST_CAPTURE,
    SAFETY_MARGIN,
    SESSION_TTL_S,
    STATE_CARD_MAX_TOKENS,
    SUBAGENT_COMPACT_TOL,
    SUBAGENT_FORK_MAX_START,
    SUBAGENT_GROW_BAND,
    SUBAGENT_ISOLATION_ENABLED,
    SUBAGENT_MAX_CHILDREN,
    TODO_PERSIST_ENABLED,
    TOOL_CALL_KEEP_NEWEST,
    TOOL_CALL_PRUNE_ENABLED,
    TRUNCATION_DETECT_RATIO,
    VLLM_MAX_RETRIES,
    VLLM_MODEL,
    VLLM_STREAM_KEEPALIVE_INTERVAL_S,
    VLLM_STREAM_TIMEOUT_S,
    VSC_CONTINUATION_ENABLED,
    VSC_CONTINUATION_FP_WINDOW,
    VSC_CONTINUATION_MIN_SHARED,
    VSC_MIN_STREAK,
    VSC_PREFIX,
)
from proxyv2.config import STALL_WARMUP_S as _CFG_STALL_WARMUP_S
from proxyv2.cut import (
    _append_record,
    _extract_protected_canonical,
    _protected_indices,
    _read_last_tail_record,
    begin_request_scope,
    end_request_scope,
    precise_cut,
    tool_call_prune,
)
from proxyv2.db import apply_migrations, close_pool, init_pool

try:
    from proxyv2.db import capture as _req_capture
except ImportError:
    _req_capture = None

try:
    from proxyv2.db import response_capture as _resp_capture
except ImportError:
    _resp_capture = None

from proxyv2.db.session_state_repo import (
    get_state,
    load_all_watermarks,
    load_cut_state,
    load_watermark,
    normalize_state,
    resolve_summary_offset,
    save_scope_state,
    update_cut_state_after_cut,
)
from proxyv2.enrich import build_state_card, prepare_for_vllm
from proxyv2.live_state import gather_live_state
from proxyv2.loop_breaker import LoopDetector, LoopState, _is_evaluable, compute_result_sig
from proxyv2.message_structure import (
    ENV_MARKERS,
    _boilerplate_depth,
    first_non_boilerplate_role,
    normalize_system_prompt,
    redact_system_uuids,
)
from proxyv2.persistence import SessionStore
from proxyv2.phase3 import validate_response
from proxyv2.phase3_resend import (
    CORRECTIVE_MAX_ATTEMPTS,
    LOOP_BREAK_NUDGES,
    NUDGE_LOOP_BREAK,
    NUDGE_PREMATURE_STOP,
    NUDGE_RESUME_LOOP,
    NUDGE_STUCK_NO_TODO,
    THINKING_ONLY_NUDGE,
    DELooP_CHECK_EVERY_S,
    DELooP_ENABLED,
    _compute_degeneracy_from_tokens,
    _extract_reasoning_tokens,
    _has_intent_marker,
    _is_reasoning_delta,
    apply_repetition_detection,
    build_continuation_request,
    build_loop_break_nudge,
    classify_cut_segment,
    degeneracy_score,
    extract_partial_reasoning,
    extract_partial_text,
    extract_partial_tool_calls,
    is_degenerate_reasoning,
    is_empty_terminal_stream,
    is_nonactionable_terminal_stream,
    is_premature_stop,
    is_thinking_only_stream,
    is_unhealthy_terminal_stream,
    needs_continuation,
    normalize_system_order,
    parse_last_chunk,
    should_abort_reasoning,
    should_abort_stream,
)
from proxyv2.rolling_hash import RollingHash, message_sha256
from proxyv2.sanitize import sanitize_structure_for_storage, sanitize_text_for_storage
from proxyv2.summarize import CutSummary
from proxyv2.todo_store import (
    extract_todo_list,
    persist_todo_list,
    render_todo_list,
    restore_todo_list,
)
from proxyv2.vsc_collapse import collapse_repeated_assistant
from proxyv2.tok.exact import (
    async_exact_count_messages,
    async_exact_count_string,
    exact_count_messages,
    exact_count_string,  # noqa: F401 (test_exact_count_string_resolution requires it in module scope)
)
from proxyv2.tool_guard import guard_any_oversized
from proxyv2.validate import validate_and_repair
from proxyv2.watermark import RestoreAction, RestoreDecision, WatermarkEntry, compute_head_hash, restore_decision
from proxyv2.worker import SummarizationWorker


class _SessionLocks:
    """Per-session asyncio locks for serializing state mutations.

    A dict of asyncio.Lock keyed by session_key. A short-lived meta-lock
    guards the lock-dict itself (held only to create/fetch a Lock - no I/O
    inside it). TTL eviction prevents unbounded growth of the dict.
    """
    def __init__(self):
        self._locks: dict[str, asyncio.Lock] = {}
        self._meta = asyncio.Lock()
        self._last_access: dict[str, float] = {}

    async def acquire(self, key: str) -> asyncio.Lock:
        async with self._meta:
            lk = self._locks.get(key)
            if lk is None:
                lk = asyncio.Lock()
                self._locks[key] = lk
            self._last_access[key] = time.monotonic()
        await lk.acquire()
        return lk

    def release(self, key: str, lk: asyncio.Lock) -> None:
        lk.release()

    async def drop(self, key: str) -> None:
        async with self._meta:
            self._locks.pop(key, None)
            self._last_access.pop(key, None)

    def evict_idle(self, max_age: float = SESSION_TTL_S) -> int:
        """Drop locks idle longer than max_age seconds. Returns count dropped."""
        now = time.monotonic()
        dropped = 0
        for k in list(self._last_access.keys()):
            if now - self._last_access[k] > max_age:
                lk = self._locks.get(k)
                if lk is not None and not lk.locked():
                    del self._locks[k]
                    del self._last_access[k]
                    dropped += 1
        return dropped


# ---------------------------------------------------------------------------
# G8: Bound the unbounded per-session in-memory stores.
#
# _session_buffers / _summaries / _session_state / _seen_this_process grew
# without limit (one entry per distinct session, never evicted) -> unbounded
# memory growth -> eventual OOM. We track a monotonic last-access timestamp per
# session and, on the existing 60s cadence, drop entries idle > _SESSION_TTL_S
# and cap the resident count at _MAX_RESIDENT_SESSIONS. Active (recently
# touched) sessions are NEVER evicted; evicted entries are transparently
# re-hydrated from PostgreSQL on next access.
# ---------------------------------------------------------------------------
_SESSION_TTL_S = SESSION_TTL_S
_MAX_RESIDENT_SESSIONS = MAX_RESIDENT_SESSIONS

# BOOST_MAX_CAP is now defined in proxyv2.config (shared with phase3_resend.py)

# ---------------------------------------------------------------------------
# Prefix-stability observability (20261112_1) — LOG-ONLY, additive.
#
# These constants tune four diagnostic guards that add visibility into WHY a
# 0% prefix-cache event happened (eviction vs compaction vs drift) and alert
# if the prefix invariant is ever violated. None of them alter request/response
# bodies, HTTP status, or data flow.
# ---------------------------------------------------------------------------
_PREFIX_CHECK_INTERVAL = 5          # run the full prefix self-check every Nth request
_ZERO_CACHE_GAP_THRESHOLD = 60.0    # seconds of idle considered "evicted"
_ZERO_CACHE_DROP_RATIO = 0.5        # >50% prompt drop => legitimate compaction
_WATERMARK_MISMATCH_TOLERANCE = 2   # max message-count delta before a warning


def _evict_idle_session_stores() -> int:
    """Drop idle entries from the per-session in-memory stores.

    Removes entries from _session_buffers / _summaries / _session_state /
    _seen_this_process whose last access is older than _SESSION_TTL_S, prunes
    the _session_last_access tracker to matching keys, and caps the resident
    session count at _MAX_RESIDENT_SESSIONS (dropping the oldest first).
    Mirrors _SessionLocks.evict_idle. Returns the total number of store slots
    dropped.
    """
    global _session_last_access
    now = time.monotonic()
    dropped = 0
    for store in (_session_buffers, _summaries, _session_state):
        for k in list(store.keys()):
            last = _session_last_access.get(k, 0.0)
            if now - last > _SESSION_TTL_S:
                store.pop(k, None)
                dropped += 1
    for k in list(_seen_this_process):
        if now - _session_last_access.get(k, 0.0) > _SESSION_TTL_S:
            _seen_this_process.discard(k)
            dropped += 1
    # Evict expired interaction-id correlations (short-lived, 60s TTL).
    for k in list(_interaction_key_map):
        _, ts = _interaction_key_map[k]
        if now - ts > _INTERACTION_TTL_S:
            del _interaction_key_map[k]
            dropped += 1
    # 20261122_43: drop VSC continuation keys whose interaction correlation
    # has expired (or vanished) so GUEST_NEW_CONV_DETECT resumes applying.
    for k in list(_vsc_continuation_keys):
        entry = _interaction_key_map.get(k)
        if entry is None or (now - entry[1]) > _INTERACTION_TTL_S:
            _vsc_continuation_keys.discard(k)
            dropped += 1
    # Prune the tracker to only keys still within TTL.
    _session_last_access = {
        k: t for k, t in _session_last_access.items() if now - t <= _SESSION_TTL_S
    }
    # Cap resident sessions (drop the oldest beyond the cap).
    keys = sorted(_session_last_access, key=lambda k: _session_last_access[k])
    while len(keys) > _MAX_RESIDENT_SESSIONS:
        old = keys.pop(0)
        _session_buffers.pop(old, None)
        _summaries.pop(old, None)
        _session_state.pop(old, None)
        _seen_this_process.discard(old)
        _session_last_access.pop(old, None)
        dropped += 1
    return dropped


_script_dir = os.path.dirname(os.path.abspath(__file__))

logger = logging.getLogger("proxyv2.server")

# Finish-reason values that indicate the model hit its token budget.
# vLLM/OpenAI use "length"; some providers use "model_length"; "error"
# is treated as truncation-equivalent (consistent with mistral.py).
TRUNCATION_FINISH_REASONS = frozenset({"length", "model_length"})

# ---------------------------------------------------------------------------
# Fix 6: Structured pipeline logging (JSON-lines to proxyv2.log)
# ---------------------------------------------------------------------------
_LOG_FILE = os.path.join(_script_dir, "proxyv2.log")


def _setup_structured_logging() -> None:
    """Attach handlers for structured logging and stdout capture.

    - proxyv2.struct: FileHandler writing JSON-lines to proxyv2.log
    - proxyv2 (parent): StreamHandler to stdout (captured by systemd into proxy.log)
    """
    # Structured JSON-lines logger
    handler = logging.FileHandler(_LOG_FILE, mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(message)s"))
    struct_logger = logging.getLogger("proxyv2.struct")
    struct_logger.addHandler(handler)
    struct_logger.setLevel(logging.INFO)
    struct_logger.propagate = False

    # Parent "proxyv2" logger: StreamHandler to stdout (systemd captures to proxy.log)
    parent_logger = logging.getLogger("proxyv2")
    parent_logger.setLevel(logging.INFO)
    if not any(isinstance(h, logging.StreamHandler) for h in parent_logger.handlers):
        stream_handler = logging.StreamHandler()
        stream_handler.setFormatter(logging.Formatter("%(asctime)s [%(name)s] %(levelname)s: %(message)s"))
        parent_logger.addHandler(stream_handler)


def _log_structured(entry: dict) -> None:
    """Write a single JSON-line entry to the structured log."""
    struct_logger = logging.getLogger("proxyv2.struct")
    struct_logger.info(json.dumps(entry, ensure_ascii=False))


def _emit_phase12_terminal(
    session_key: str,
    summary,
    cut_tokens: int,
    elapsed_ms: int,
) -> str:
    """Emit the FINAL PHASE 1.2 log line and return its normalized tag.

    This is the single source of truth for the terminal PHASE 1.2 line so the
    degraded-vs-success decision is testable in isolation (no full request
    handler required).

    - NOT degraded -> INFO  "PHASE 1.2: summarization complete | ..."
      (Mistral produced the state card; a genuine success.)
    - DEGRADED    -> ERROR "PHASE 1.2: ADDENDUM_GENERATION_FAILED | ..."
      (Mistral was unavailable / invalid key / 4xx and all self-heal was
      exhausted, so the new Addendum/summary parts were filled by the LOCAL
      FALLBACK and were NOT generated by Mistral. This MUST be the last
      PHASE 1.2 line and must NOT read like a success.)

    Returns the terminal tag: "ADDENDUM_GENERATION_FAILED" when degraded,
    else "summarization complete".
    """
    _state_writes = summary.success_count if summary else 0
    _is_degraded = bool(summary and getattr(summary, "degraded", False))
    # State descriptor for the terminal line. The authoritative state is the
    # CurrentState stored via store_current_state().
    _state_desc = (
        "state=COMPLETE"
        if (summary is not None and summary.success_count > 0)
        else f"state_card={_state_writes}/1" + (" (local-fallback)" if _is_degraded else "")
    )
    if _is_degraded:
        _http_status = getattr(summary, "http_status", None)
        # 20261125_65: reason + operator_action now reflect the ACTUAL failure
        # class (failure_type) instead of assuming a bad API key. A validation
        # failure (state repaired/invalid) is NOT a Mistral-connectivity problem,
        # so it must not read as one.
        _failure_type = getattr(summary, "failure_type", "") or ""
        _reason, _operator_action = {
            "lm_unavailable": ("mistral_unavailable", "check_Mistral_connectivity"),
            "parse_failed": ("mistral_invalid_output", "inspect_Mistral_response_format"),
            "validation_failed": ("state_validation_failed", "review_work_item_evidence"),
        }.get(_failure_type, ("unknown", "inspect_logs"))
        # all_self_heal_exhausted only applies to lm_unavailable (the only case
        # where HTTP self-heal / 402 backoff is in play). Omitted otherwise.
        _self_heal = " | all_self_heal_exhausted" if _failure_type == "lm_unavailable" else ""
        logger.error(
            "[%s] PHASE 1.2: ADDENDUM_GENERATION_FAILED | "
            "reason=%s | failure_type=%s | http_status=%s%s | "
            "using_local_fallback | new_addendum_parts=NOT_generated | "
            "cut_tokens=%d | %s | elapsed_ms=%d | "
            "operator_action=%s",
            session_key,
            _reason,
            _failure_type or "unknown",
            _http_status if _http_status is not None else "n/a",
            _self_heal,
            cut_tokens,
            _state_desc,
            elapsed_ms,
            _operator_action,
        )
        return "ADDENDUM_GENERATION_FAILED"
    logger.info(
        "[%s] PHASE 1.2: summarization complete | cut_tokens=%d | mistral_in=%d | mistral_out=%d | %s | elapsed_ms=%d",
        session_key, cut_tokens,
        summary.input_tokens if summary else 0,
        summary.output_tokens if summary else 0,
        _state_desc, elapsed_ms,
    )
    return "summarization complete"



def _compute_prefix_fingerprint(messages: list[dict], prefix_len: int) -> str:
    """Compute a deterministic SHA-256 fingerprint over the stable prefix of a message list.

    The 'stable prefix' is the leading portion of the outgoing message list that
    is expected to be byte-identical across consecutive turns (enabling the LLM
    provider's prefix cache to hit).

    Args:
        messages: The final outgoing message list (post-validation, post-enrichment).
        prefix_len: Number of leading messages to include in the fingerprint.
            - No-cut with addendum: index_of_addendum + 1
            - No-cut without addendum (fresh): len(messages)
            - Cut turn: len(kept_messages)

    Returns:
        Hex-encoded SHA-256 digest (64 chars). Empty string if messages is empty.
    """
    if not messages or prefix_len <= 0:
        return ""
    # Clamp to actual length (defensive)
    k = min(prefix_len, len(messages))
    payload = json.dumps(messages[:k], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Prefix-stability observability helpers (20261112_1) — LOG-ONLY.
#
# These are purely diagnostic. They read the outgoing vLLM body / response and
# emit log lines; they never mutate the body, the response, or the data flow.
# Every caller wraps them in try/except so an observability fault can never
# crash a request.
# ---------------------------------------------------------------------------

def _compute_prefix_stability_hash(messages: list, tools: list) -> str:
    """Stable SHA-256 over the cacheable prefix region of an outgoing body.

    The prefix region is the FIRST 3 messages (system + seed + addendum/first-reply)
    plus the tools array. These are the messages that define the vLLM block-cache
    boundary. Hashing only this fixed-size prefix avoids false positives from
    normal conversation growth (appending messages at the end). A legitimate
    divergence (system prompt corruption, seed drift, addendum repositioning on
    a cut, Phase-3 early-message mutation) will change one of these 3 messages
    and trigger the CRITICAL alert.
    """
    prefix_msgs = list(messages[:3]) if len(messages) >= 3 else list(messages)
    payload = json.dumps({"messages": prefix_msgs, "tools": tools or []},
                         sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _verify_prefix_stability(messages: list, tools: list, session_key: str,
                             prior_prefix_hash) -> dict:
    """Compare the current prefix hash against the previously stored one.

    Returns a dict with keys: stable (bool), hash (str), diverged_at (int or
    None). diverged_at is the first message index that differs (diagnostics).
    """
    new_hash = _compute_prefix_stability_hash(messages, tools)
    if prior_prefix_hash is None:
        # First observation for this session: nothing to compare against.
        return {"stable": True, "hash": new_hash, "diverged_at": None}
    if new_hash == prior_prefix_hash:
        return {"stable": True, "hash": new_hash, "diverged_at": None}
    # The divergence is in the first 3 messages (system/seed/addendum) or tools.
    # Report the last index of the prefix region as the suspect boundary.
    diverged_at = min(2, len(messages) - 1) if len(messages) > 1 else None
    return {"stable": False, "hash": new_hash, "diverged_at": diverged_at}


def _run_prefix_stability_check(vllm_body: dict, session_key: str) -> None:
    """Gated, fault-tolerant prefix-stability self-check at the vLLM egress.

    Runs only on every _PREFIX_CHECK_INTERVAL-th request for a session. On a
    detected divergence it logs CRITICAL; on a stable prefix it logs DEBUG.
    The new hash is stored in the per-session state for the next comparison.
    Never raises: any internal fault is swallowed (logged at WARNING).
    """
    try:
        if not session_key:
            return
        st = _session_state.get(session_key)
        if st is None:
            st = {}
            _session_state[session_key] = st
        # Gate: count every request, act only every Nth.
        cnt = st.get("_prefix_check_cnt", 0) + 1
        st["_prefix_check_cnt"] = cnt
        if cnt % _PREFIX_CHECK_INTERVAL != 0:
            return
        result = _verify_prefix_stability(
            vllm_body.get("messages") or [],
            vllm_body.get("tools") or [],
            session_key,
            st.get("prefix_stability_hash"),
        )
        st["prefix_stability_hash"] = result["hash"]
        if result["stable"]:
            logger.debug(
                "PREFIX-STABLE: session=%s hash=%s...", session_key, result["hash"][:16]
            )
        else:
            # Divergence in the first 3 messages (system/seed/state-card) is
            # EXPECTED after a cut or state-card update — the prefix region
            # legitimately changes. Log at INFO so it doesn't alarm.
            # Divergence beyond the prefix region (msg > 2) is a REAL problem.
            _div = result["diverged_at"]
            if _div is not None and _div > 2:
                logger.critical(
                    "PREFIX-INSTABILITY: session=%s diverged_at_msg=%s new_hash=%s... (UNEXPECTED: beyond prefix region)",
                    session_key, _div, result["hash"][:16],
                )
            else:
                logger.info(
                    "PREFIX-INSTABILITY: session=%s diverged_at_msg=%s new_hash=%s... (expected: prefix region changed)",
                    session_key, _div, result["hash"][:16],
                )
    except Exception as e:
        logger.warning("prefix-stability self-check failed (ignored): %s", e)


def _classify_zero_cache(prompt_tokens: int, prior_prompt_tokens,
                         idle_gap_seconds, session_key: str) -> str:
    """Observational label for a 0%-cache event: COMPACTED vs EVICTED vs DRIFT_SUSPECT.

    PURELY OBSERVATIONAL — this label is used ONLY for log lines. It does NOT
    trigger any corrective action, resend, compaction, or stream modification.
    The proxy does not receive cached_tokens from vLLM, so it infers a *label*
    from the prompt-token delta and the inter-request idle gap:
      - prompt dropped > _ZERO_CACHE_DROP_RATIO vs prior  -> "COMPACTED"
        NOTE: COMPACTED is restricted to sessions whose id starts with "VSC_".
        Other sessions (e.g. numeric ids like "20261115_5") can show the same
        token-drop signature when parallel sessions keep the GPU busy and a
        slow response stretches the idle gap — labelling those as COMPACTED
        would be a false positive, so they fall through to EVICTED / DRIFT_SUSPECT.
      - idle gap > _ZERO_CACHE_GAP_THRESHOLD seconds      -> "EVICTED"
      - otherwise                                          -> "DRIFT_SUSPECT"

    IMPORTANT: These labels are UNCONFIRMED ASSUMPTIONS about vLLM's internal
    cache state. vLLM may simply be processing slowly (long prefill, GPU
    contention) without having evicted anything. The label is logged for
    operator visibility only. No corrective action is taken based on it.
    """
    if prior_prompt_tokens is not None and prior_prompt_tokens > 0:
        if prompt_tokens < prior_prompt_tokens * _ZERO_CACHE_DROP_RATIO:
            if session_key.startswith("VSC_"):
                return "COMPACTED"
    if idle_gap_seconds is not None and idle_gap_seconds > _ZERO_CACHE_GAP_THRESHOLD:
        return "EVICTED"
    return "DRIFT_SUSPECT"


def _record_and_classify_zero_cache(prompt_tokens, session_key: str) -> None:
    """Record the per-request idle gap and, on a 0%-cache event, log an observational label.

    A 0%-cache event is inferred as a prompt-token drop of more than half vs
    the previous request (the proxy has no direct cached_tokens signal).
    Logs INFO for likely-benign causes, WARNING for a suspected content drift.
    
    PURELY OBSERVATIONAL: This function only writes log lines. It does NOT
    trigger any corrective action (no resend, no compact, no eviction handling,
    no stream modification). The classification labels (EVICTED, COMPACTED,
    DRIFT_SUSPECT) are unconfirmed assumptions about vLLM's internal cache
    state — vLLM may simply be processing slowly. Never raises: any internal
    fault is swallowed.
    """
    try:
        if not session_key:
            return
        now = time.monotonic()
        prev_ts = _session_last_access.get(session_key)
        gap = (now - prev_ts) if prev_ts is not None else None
        st = _session_state.get(session_key)
        if st is None:
            st = {}
            _session_state[session_key] = st
        prior_pt = st.get("last_prompt_tokens")
        _session_last_access[session_key] = now
        pt = int(prompt_tokens or 0)
        st["last_prompt_tokens"] = pt
        if prior_pt is not None and prior_pt > 0 and pt < prior_pt * _ZERO_CACHE_DROP_RATIO:
            cls = _classify_zero_cache(pt, prior_pt, gap, session_key)
            gap_str = ("%.1f" % gap) if gap is not None else "n/a"
            if cls == "DRIFT_SUSPECT":
                logger.warning(
                    "CACHE-CLASSIFY: session=%s class=%s prompt=%d prior_prompt=%s gap=%ss",
                    session_key, cls, pt, prior_pt, gap_str,
                )
            else:
                logger.info(
                    "CACHE-CLASSIFY: session=%s class=%s prompt=%d prior_prompt=%s gap=%ss",
                    session_key, cls, pt, prior_pt, gap_str,
                )
    except Exception as e:
        logger.warning("zero-cache classifier failed (ignored): %s", e)


def _check_watermark_mismatch(wm_entry, messages: list, session_key: str) -> None:
    """Guard: warn when the restored watermark message-count diverges from the
    actual incoming message count in a way that indicates a real problem.
    LOG-ONLY - the restored values are never modified and no re-sync is
    triggered. Never raises: any internal fault is swallowed.

    Skipped cases (not real mismatches):
      - restored == 0: fresh session / first request (INITIALIZE, not a mismatch)
      - negative delta (actual < restored): client-side compaction. The
        restore_decision() function handles this via HARD_TRUNCATE. Warning
        here would fire on every subagent turn where the client trims history.

    Warned cases (real problems):
      - positive delta > tolerance: client sent MORE messages than the
        watermark expects. This means the watermark wasn't updated after a
        prior request, risking summary-offset misalignment.
      - negative delta > 50% of restored: extreme shrinkage that may indicate
        a client bug (not normal compaction).
    """
    try:
        if wm_entry is None or not session_key:
            return
        restored = getattr(wm_entry, "watermark_total", 0)
        if restored == 0:
            return  # Fresh session / INITIALIZE — nothing to compare
        actual = len(messages)
        delta = actual - restored
        if delta > _WATERMARK_MISMATCH_TOLERANCE:
            # Client sent more messages than expected — watermark stale
            logger.warning(
                "WATERMARK-MISMATCH: session=%s restored=%d actual=%d delta=+%d",
                session_key, restored, actual, delta,
            )
        elif delta < 0 and restored > 0 and actual < restored * 0.5:
            # Extreme shrinkage (>50%) — possible client bug, not normal compaction
            logger.warning(
                "WATERMARK-MISMATCH: session=%s restored=%d actual=%d delta=%d (extreme shrink)",
                session_key, restored, actual, delta,
            )
    except Exception as e:
        logger.warning("watermark-mismatch guard failed (ignored): %s", e)



def _cut_obs(cut_result, total_before: int, *, tail_match: bool | None = None, protected_count: int = 0, content_truncated: int = 0) -> dict:
    """P1-2: Build cut observability fields for structured log entries.

    Returns an empty dict when no cut happened, or a dict with:
      cut_tokens_before, cut_tokens_after, cut_messages_removed,
      cut_strategy, protected_prefix_intact, tail_match,
      protected_count, content_truncated
    """
    if not (cut_result and cut_result.cut):
        return {}
    prot_intact = cut_result.details.get("protected_prefix_intact")
    return {
        "cut_tokens_before": total_before,
        "cut_tokens_after": cut_result.tokens,
        "cut_messages_removed": cut_result.num_removed,
        "cut_strategy": "drop_middle",
        "protected_prefix_intact": prot_intact,
        "protected_survived": cut_result.details.get("protected_survived"),
        "tail_match": tail_match,
        "protected_count": protected_count,
        "content_truncated": content_truncated,
    }


# ---------------------------------------------------------------------------
# Buffer serialization helpers (for JSONB persistence)
# ---------------------------------------------------------------------------

def _serialize_buffer(buffer) -> dict:
    """Serialize a chunkedbuffer.Buffer to a JSON-serializable dict."""
    from proxyv2.vendor.chunkedbuffer import Buffer
    if not isinstance(buffer, Buffer):
        return {"data_b64": "", "read_pos": 0}
    return {
        "data_b64": base64.b64encode(buffer._data).decode("ascii"),
        "read_pos": buffer._read_pos,
    }


def _deserialize_buffer(data: dict | None):
    """Deserialize a dict back into a chunkedbuffer.Buffer."""
    from proxyv2.vendor.chunkedbuffer import Buffer
    if data is None:
        return Buffer()
    try:
        raw = base64.b64decode(data.get("data_b64", ""))
        return Buffer(_data=raw, _read_pos=data.get("read_pos", 0))
    except Exception:
        return Buffer()


# NOTE: The former bare fire-and-forget helper _persist_session_async()
# (asyncio.create_task + SessionStore.save_buffer/set) has been removed.
# buffer_data and cumulative state are now persisted through the robust
# AsyncStateWriter (bounded queue + retry/backoff + DEGRADED mode), which
# is enqueued non-blocking from _update_session_state().  See P0
# hardening: a transient DB failure can no longer silently lose the
# cut-history addendum.


async def _update_session_state(
    session_key: str,
    total_tokens_in: int,
    messages_in: int,
    cut_happened: bool,
    final_messages: list[dict] | None = None,
    sent_input_tokens: int | None = None,
) -> None:
    """P2-2: Update per-session cumulative state tracker.

    Also persists the CANONICAL current-context snapshot (root-cause fix
    20261031_42): the exact message array sent to vLLM plus its true
    input-token count. This lets a post-restart RESTORE reconstruct the
    true current context faithfully — no offset subtraction, no
    orphaned-tool repair, no budget-fit slash.
    """
    state = _session_state.get(session_key)
    if state is None:
        # Lazy restore: one-time DB read on first request after restart
        restored = False
        if _session_store is not None:
            try:
                db_row = await _session_store.load_session(session_key)
                if db_row is not None:
                    state = db_row["state"]
                    _session_state[session_key] = state
                    # Restore buffer from DB
                    buf_data = db_row.get("buffer_data")
                    if buf_data is not None:
                        existing = _session_buffers.get(session_key)
                        if existing is None or len(existing._data) == 0:
                            _session_buffers[session_key] = _deserialize_buffer(buf_data)
                    restored = True
            except Exception as e:
                logger.debug("Session restore from DB failed for %s: %s", session_key, e)
        
        if not restored:
            state = {
                "total_cuts": 0,
                "total_tokens_seen": 0,
                "last_total_tokens_in": 0,
                "last_cut_ts": None,
                "messages_original": messages_in,
            }
            _session_state[session_key] = state

    # Normalize at the boundary: guarantee every canonical key is present and
    # well-typed before we accumulate. This makes the function robust to a
    # migrated/empty state row (state='{}') produced by the unified repo's
    # cut/watermark upsert paths, which leave the `state` JSONB at its '{}'
    # default. Rebind the L1 cache to the normalized dict.
    state = normalize_state(state)
    _session_state[session_key] = state

    # Track only NEW tokens (delta) — goose resends full history each turn,
    # so total_tokens_in grows quadratically. We store the previous full-input
    # size and add only the difference. Defensive .get() guards accumulation
    # even if a key were ever absent.
    prev_in = state.get("last_total_tokens_in", 0)
    delta = total_tokens_in - prev_in
    if delta > 0:
        state["total_tokens_seen"] = state.get("total_tokens_seen", 0) + delta
    state["last_total_tokens_in"] = total_tokens_in
    if cut_happened:
        state["total_cuts"] = state.get("total_cuts", 0) + 1
        state["last_cut_ts"] = datetime.now(timezone.utc).isoformat()
    # Track original message count (first request sets it)
    if state.get("messages_original", 0) == 0:
        state["messages_original"] = messages_in

    # Persist the CANONICAL current-context snapshot (root-cause fix
    # 20261031_42). last_messages = the EXACT array sent to vLLM (self-
    # consistent: tool msgs paired with their assistant tool_calls);
    # last_input_tokens = the TRUE input-token count of that window.
    # Storing the real window (not an accumulated offset) is what makes
    # RESTORE a faithful inverse of SAVE.
    if final_messages is not None:
        # Defensive: the trailing TODO is appended at dispatch (Change 2) into a
        # SEPARATE list, so final_messages should never contain it. If a regression
        # ever puts a <todo-list> message at the end, strip it so the snapshot stays
        # clean and the TODO is not duplicated on the next no-cut turn.
        final_messages = strip_trailing_todo(final_messages)
        state["last_messages"] = final_messages
    if sent_input_tokens is not None:
        state["last_input_tokens"] = int(sent_input_tokens)
    state["last_sent_ts"] = datetime.now(timezone.utc).isoformat()

    # Persist to L2 (PostgreSQL) via the robust AsyncStateWriter.
    #
    # P0 hardening: buffer_data (the cut-history addendum) and cumulative
    # state now flow through the same bounded-queue, retry/backoff,
    # DEGRADED-mode path as the watermark fields.  enqueue() is
    # non-blocking (put_nowait) so the hot path stays at 0ms — no
    # asyncio.create_task, no untracked fire-and-forget task that could
    # silently lose the addendum on a transient DB failure.
    if _session_store is not None:
        buf = _session_buffers.get(session_key)
        try:
            _aw = get_async_writer()
            _aw.enqueue(
                session_key,
                {},  # watermark fields handled elsewhere; none here
                buffer_data=sanitize_structure_for_storage(_serialize_buffer(buf)),
                state=sanitize_structure_for_storage(state),
            )
        except Exception as e:
            # Enqueue must never raise into the request path.
            logger.debug("Async writer enqueue failed for %s: %s", session_key, e)


async def _commit_and_release(
    session_key: str,
    lk: asyncio.Lock,
    total_tokens_in: int,
    messages_in: int,
    cut_happened: bool,
    final_messages: list[dict] | None,
    sent_input_tokens: int,
) -> None:
    """F1 bounded-hold: commit the canonical session snapshot AND release the
    per-session lock in one atomic step.

    Called at the earliest point where the snapshot is immutable (after
    PHASE 2 enrichment + normalize_system_order + budget-fit, BEFORE the
    vLLM call). This bounds the lock hold to pipeline time only — the long
    generation tail (SSE streaming) runs UNLOCKED, so a racing same-session
    request (B) cannot read A's unsettled state.

    The caller MUST set the ``_released`` flag after this call so the outer
    ``finally`` safety-net does not double-release (which would raise
    ``RuntimeError`` on an already-released ``asyncio.Lock``).
    """
    await _update_session_state(
        session_key, total_tokens_in,
        messages_in, cut_happened,
        final_messages=final_messages,
        sent_input_tokens=sent_input_tokens,
    )
    _session_locks.release(session_key, lk)


# Setup structured logging at module import time
_setup_structured_logging()

# ---------------------------------------------------------------------------
# Fix 5: API-key auth middleware
# ---------------------------------------------------------------------------
_API_KEY = os.environ.get("CTXPROXY_V2_API_KEY", "")


def _check_auth(request: Request) -> bool:
    """Check Authorization header if CTXPROXY_V2_API_KEY is set.

    If the env var is empty/unset, all requests are allowed (backward compat).
    """
    if not _API_KEY:
        return True
    auth_header = request.headers.get("Authorization", "")
    if auth_header == f"Bearer {_API_KEY}":
        return True
    return False


def _empty_completion_response(stream: bool):
    METRICS.inc("ctxgate_synthesized_200_total")
    if stream:
        async def _gen():
            chunk = {
                "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": VLLM_MODEL,
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                             "finish_reason": "stop"}],
            }
            yield _sse_event(f"data: {json.dumps(chunk)}")
            yield _sse_done()
        return StreamingResponse(_gen(), media_type="text/event-stream")
    return JSONResponse(
        status_code=200,
        content={
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": VLLM_MODEL,
            "choices": [{"index": 0,
                         "message": {"role": "assistant", "content": ""},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        },
    )


async def _evict_idle_session_locks() -> None:
    """Background task: periodically drop idle per-session locks and stores."""
    while True:
        await asyncio.sleep(EVICTION_INTERVAL_S)
        try:
            _session_locks.evict_idle(max_age=SESSION_TTL_S)
            _evict_idle_session_stores()
            METRICS.set_gauge("ctxgate_l1_cache_size", len(get_l1_cache()))
            METRICS.set_gauge("ctxgate_resident_sessions", len(_session_last_access))
            try:
                METRICS.set_gauge("ctxgate_writer_queue_depth", get_async_writer()._queue.qsize())
            except Exception:
                pass
        except Exception as e:
            logger.debug("Session eviction failed: %s", e)

@asynccontextmanager
async def _lifespan(app: FastAPI):
    """FastAPI lifespan: start/stop worker, init DB pool, preload tokenizer."""
    logger.info("proxyV2 is starting")
    # P1-1: Pre-load the gigatoken tokenizer to avoid 10-15x latency on first request
    try:
        from proxyv2.tok.gt_core import _get_tokenizer
        _get_tokenizer(GIGATOKEN_MODEL)
        logger.info("gigatoken warmed up: %s", GIGATOKEN_MODEL)
    except Exception as e:
        logger.warning("Tokenizer preload failed (will load on first use): %s", e)

    # Initialize database pool
    try:
        await init_pool()
        logger.info("DB pool connected")
    except Exception as e:
        logger.warning("DB pool init failed (continuing without persistence): %s", e)

    # Apply migrations.
    #
    # Layered design (see proxyv2/db/migrations.py):
    #   * Layer A probe-first: a fully-provisioned production schema (owned by
    #     superuser postgres; app pool user ctxproxy is DML-only) is detected
    #     via a catalog READ and the DDL loop is SKIPPED -> one quiet INFO.
    #   * Layer B: on a fresh DB the per-statement loop classifies 42501
    #     (insufficient_privilege) as EXPECTED_PERMISSION (benign here), not an
    #     error; only genuinely unexpected failures are REAL.
    #   * Layer C (here): emit exactly ONE tiered line based on the result.
    # Startup never crashes on a per-statement DDL failure.
    try:
        _mig = await apply_migrations()
        if _mig.skipped and _mig.reason == "already_provisioned":
            # Common production path: schema already provisioned. Quiet INFO.
            logger.info(
                "DB schema already provisioned; skipping DDL migrations "
                "(DML-only app user)"
            )
        elif _mig.skipped and _mig.reason == "schema_absent_cannot_bootstrap":
            # Fresh/empty DB that the DML-only app user CANNOT bootstrap
            # (CREATE SCHEMA needs superuser). ONE clear, actionable warning —
            # no per-statement flood.
            logger.warning(
                "DB schema 'proxyv2' is ABSENT and the app user (ctxproxy, "
                "DML-only) cannot create it. Run the migrations out-of-band "
                "as superuser: docker exec postgres psql -U postgres -d "
                "ctxproxyv2 -f <migrations.sql>, then restart."
            )
        elif _mig.had_errors:
            # REAL failures: genuinely unexpected (undefined object/column,
            # syntax, connection loss...). DDL on proxyv2 requires a superuser;
            # the app pool (ctxproxy) cannot run it, so these must be fixed
            # out-of-band.
            logger.warning(
                "DB migrations: %d real failure(s). DDL on the proxyv2 schema "
                "requires a superuser; run out-of-band: "
                "docker exec postgres psql -U postgres -d ctxproxyv2 -f "
                "<migrations>. Detail: %s",
                len(_mig.failed), _mig.summary(),
            )
        else:
            # No real failures: everything applied, or only permission/no-op
            # no-ops (expected for the DML-only user on a fresh DB).
            logger.info("DB migrations checked: %s", _mig.summary())
    except Exception as e:
        # Pool not ready / unexpected infra error: log loudly, do not crash boot.
        logger.warning(
            "DB migrations could not run (pool/infra issue, NOT a benign "
            "'already exists'): %s: %s", type(e).__name__, e,
        )

    # Preload L1 watermark cache from DB (one-time boot cost, ~50ms for 200 rows)
    try:
        _l1 = get_l1_cache()
        _all_wm = await load_all_watermarks()
        for _wm_row in _all_wm:
            _l1.set(WatermarkEntry(
                session_key=_wm_row["session_key"],
                watermark_total=_wm_row["watermark_total"],
                head_hash=_wm_row["head_hash"],
                seq=_wm_row["seq"],
                summary_offset=_wm_row["summary_offset"],
                total_tokens=_wm_row.get("total_tokens", 0),
                effective_tokens=_wm_row.get("effective_tokens", 0),
                addendum_tokens=_wm_row.get("addendum_tokens", 0),
                restored=_wm_row.get("restored", False),
                max_msg_count=_wm_row.get("max_msg_count", 0),
            ))

        # ---- C8: rebuild scope trees from DB (VSC_-rows ONLY) ----
        # hydrate_scope_trees filters to VSC_ rows with scope_kind IS NOT NULL,
        # rebuilds _scope_trees/_active_scope, and derives _pending_forks from
        # persisted columns (restart-safe, G2).
        _hyd = hydrate_scope_trees(_all_wm)
        logger.info("L1 watermark cache preloaded: %d sessions (%d VSC scopes, %d pending forks) [window=%dh]",
                    len(_l1), _hyd["scopes"], _hyd["pending_forks"], L1_WATERMARK_PRELOAD_HOURS)
    except Exception as e:
        logger.warning("L1 watermark cache preload failed (continuing without): %s", e)

    # Start async state writer (write-behind, off hot path)
    try:
        _aw = get_async_writer()
        await _aw.start()
    except Exception as e:
        logger.warning("AsyncStateWriter start failed: %s", e)

    # FIX 5: Initialize session persistence (L2 - PostgreSQL)
    global _session_store
    try:
        _session_store = SessionStore()
        await _session_store.init()
        logger.info("SessionStore initialized (PostgreSQL L2)")
    except Exception as e:
        logger.warning("SessionStore init failed (using in-memory only): %s", e)
        _session_store = None

    await _summarization_worker.start()
    asyncio.create_task(_evict_idle_session_locks())

    # Initialize vLLM admission control semaphore
    global _vllm_semaphore
    _vllm_semaphore = asyncio.Semaphore(VLLM_MAX_CONCURRENT)
    logger.info("vLLM admission control: max_concurrent=%d", VLLM_MAX_CONCURRENT)
    asyncio.create_task(_reap_vllm_leases())

    yield
    # Stop async state writer (flush remaining queue, up to 5s)
    try:
        _aw = get_async_writer()
        await _aw.stop()
    except Exception as e:
        logger.warning("AsyncStateWriter stop failed: %s", e)

    await _summarization_worker.stop()
    if _session_store is not None:
        await _session_store.close()
    await close_pool()

app = FastAPI(title="proxyv2-live", version="1.1", lifespan=_lifespan)

# Per-session cut-history buffers (chunkedbuffer) carried across requests so
# the cut stays idempotent (never re-cut recorded history).
_session_buffers: dict[str, object] = {}
_summaries: dict[str, CutSummary] = {}
_session_state: dict[str, dict] = {}
_session_last_access: dict[str, float] = {}
_session_locks = _SessionLocks()

# Short-lived map correlating x-interaction-id → session_key for stateless
# guest clients (e.g., VS Code Copilot Chat). Multiple requests in the same
# user turn (title-gen + main-chat) share one session key. Entries expire
# after _INTERACTION_TTL_S seconds.
_INTERACTION_TTL_S = 60.0
_interaction_key_map: dict[str, tuple[str, float]] = {}

# VSC_ continuation detector (20261122_43): session_keys that were matched
# as a client-trimmed CONTINUATION of an existing conversation (new iid,
# same conversation). GUEST_NEW_CONV_DETECT must NOT reset these (the
# aggressive client trim looks like a 'new conversation' to the legacy
# count-collapse detector, but it is the SAME conversation). Entries are
# dropped when their _interaction_key_map correlation expires (TTL).
_vsc_continuation_keys: set[str] = set()

# ---------------------------------------------------------------------------
# Subagent scope isolation (VSC_-gated) — in-memory caches (C3/C4/C5/C8).
#
# These are DISPOSABLE caches rebuilt from the DB at boot (C8, VSC-filtered).
# Goose (non-VSC) keys NEVER appear in any of these structures.
# ---------------------------------------------------------------------------
_scope_trees: dict[str, dict[str, dict]] = {}      # root -> {key: {kind,parent,last_n}}
_active_scope: dict[str, str] = {}                 # root -> active scope key
_pending_forks: dict[str, int] = {}                # root -> unconsumed runSubagent count
# Opening-anchor identity map (Revision 2, B1). Hot-path source of truth for the
# first-message-stable opening anchor of each VSC root; the DB column
# (scope_opening_anchor) is the durable mirror. Populated at bootstrap and
# rehydrated from the raw watermark rows by hydrate_scope_trees at boot.
_scope_anchors: dict[str, str] = {}               # root -> opening-anchor hash


def is_vsc_key(session_key: str) -> bool:
    '''PRIMARY activation gate. True iff the key is in the VSC population.

    Goose Desktop keys are YYYYMMDD_NN (never VSC_), so they are structurally
    excluded from the new pipeline. Single source of truth = config.VSC_PREFIX.
    '''
    return session_key.startswith(VSC_PREFIX)


def _is_goose_key(session_key: str) -> bool:
    '''True iff the key is a Goose Desktop session key (YYYYMMDD_NN).

    R2: used to de-gate the durable TODO list for Goose sessions (previously
    VSC_-only). The pattern is strict: 8 digits, underscore, 1+ digits.
    '''
    import re as _re
    return bool(_re.fullmatch(r"\d{8}_\d+", session_key))


def _capture_last_user(
    removed: list[dict],
    kept: list[dict],
    original: list[dict],
) -> str | None:
    """SIMPLE MODEL (20261126_28 d11): capture the human the cut removed, at cut time.

    Both lists are concrete at PHASE 1 (cut.py:523/589/710-716). A removed human
    becomes the persisted last_user when a human was removed (human_in_cut) AND
    no NON-SEED human survives the cut. The seed (user_1st) is always protected
    and stays in `kept`, so "a human remains" means a human OTHER than the seed.

    Edge (a) seed guard: the removed human IS the seed (the only human removed,
    its text == user_1st) -> do NOT capture it (re-injecting the seed would
    duplicate user_1st = the original bug) -> ABSENT.
    Edge (b): multiple humans removed -> the LAST by position (mc.last_human).
    Edge (c): the dropped last human is identical (same text) to the last human
    that survives in kept -> skip (would duplicate a message already in kept).
    Edge (d): no human removed -> None.
    """
    _rh = mc.last_human(mc.classify_all(removed))
    if _rh is None:
        return None  # edge (d): no human removed
    _seed = mc.first_human(mc.classify_all(original))
    # edge (a): the removed human IS the seed (only human removed == user_1st)
    _lfh = mc.first_human(mc.classify_all(removed))
    if (
        _lfh is not None
        and _rh.idx == _lfh.idx
        and _seed is not None
        and _rh.text == _seed.text
    ):
        return None
    # edge (c): the dropped last human is IDENTICAL (same text) to the last human
    # that survives in kept -> re-injecting would duplicate a message already in
    # kept, so skip. This is the only unsafe case; all other cuts capture _rh.text.
    _kh = mc.last_human(mc.classify_all(kept))
    if _kh is not None and _rh.text == _kh.text:
        return None
    return _rh.text


def _reinject_last_user(final_messages: list[dict], last_user: str | None) -> list[dict]:
    """Re-inject the persisted last_user right AFTER the state card (index =
    state_card_index + 1), FRAMED with LAST_USER_FRAME_PREFIX so vLLM can tell
    it is the restored last user from the compacted window (not a fresh turn).

    Edge (g): if there is NO state card, do NOT inject (nothing to anchor to).
    Pure: returns a new list; does not mutate the input.

    Idempotent: if the framed last_user is ALREADY present anywhere in
    final_messages, do NOT insert a second copy (stable across no-cut turns ->
    the vLLM prefix cache stays byte-identical). If only the RAW (unframed)
    last_user is present (it survived the cut, protected at its original
    index), it is removed and replaced by the framed copy at card_i+1.

    The frame prefix is a FIXED string (no timestamp/counter), so the framed
    content is deterministic and the prefix-cache invariant holds.
    """
    if not last_user:
        return final_messages
    # Idempotent frame: never double-prefix an already-framed value.
    # R8: the suffix is a PURE APPEND after the raw user text — the prefix
    # (LAST_USER_FRAME_PREFIX + raw text) is byte-identical to the pre-R8
    # format, so the vLLM prefix-cache invariant holds. The suffix is only
    # added if not already present (idempotent across no-cut replays).
    _framed = (
        last_user
        if last_user.startswith(LAST_USER_FRAME_PREFIX)
        else LAST_USER_FRAME_PREFIX + last_user
    )
    frame = (
        _framed
        if _framed.endswith(LAST_USER_FRAME_SUFFIX)
        else _framed + LAST_USER_FRAME_SUFFIX
    )
    # Case 1: framed last_user already present anywhere -> no-op.
    for m in final_messages:
        if m.get("role") == "user" and m.get("content") == frame:
            return final_messages
    # Edge (g): no state card -> do not inject (leave the list unchanged).
    if find_addendum_index(final_messages) is None:
        return final_messages
    # Remove any raw (unframed) last_user so we don't leave a duplicate,
    # then insert the framed copy right after the state card.
    result = [
        m for m in final_messages
        if not (m.get("role") == "user" and m.get("content") == last_user)
    ]
    card_i = find_addendum_index(result)
    if card_i is None:
        return result
    result.insert(card_i + 1, {"role": "user", "content": frame})
    return result


async def _log_protected_prefix(
    session_key: str,
    final_messages: list[dict],
    cut_result,
    is_vsc: bool,
    original_messages: list[dict] | None = None,
    last_user_cut: str | None = None,
) -> None:
    """PHASE 2 diagnostic: print the first 200 chars of each PROTECTED part of the
    outgoing message list, taken DIRECTLY from the real message content (never from
    _v2_state / CurrentState / session-state dicts / caches). Proves the protected
    data is physically present in the list that becomes the vLLM body, so the
    prefix-cache stays stable.

    Parts (extracted from final_messages content):
      system     = first system/developer message
      user_env   = leading env-boilerplate user msg (VSC only; n/a for Goose)
      user_1st   = first non-boilerplate user message (the seed/task)
      state_card = the [CONTEXT RESTORATION] addendum message
      last_user_cut = the persisted last_user: the human the MOST RECENT CUT
        removed (none surviving) — captured at cut time, stored in the tail
        record, re-injected after the state card (passed in as `last_user_cut`),
        NOT recomputed from the current payload. ABSENT when no qualifying cut
        has happened yet.
      last_user_real = the CURRENT real last human in the vLLM payload we sent
        (ground truth, recomputed each turn).

    Non-fatal: any internal error is swallowed (logging must never break the
    request path). The message list is NOT mutated.
    """
    try:
        def _text(content) -> str:
            """Flatten message content (str OR list-of-parts) to a plain string."""
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = []
                for p in content:
                    if isinstance(p, dict) and p.get("type") == "text":
                        parts.append(p.get("text") or "")
                return "".join(parts)
            return ""

        def _snippet(idx) -> str:
            if idx is None or idx < 0 or idx >= len(final_messages):
                return "ABSENT"
            t = _text(final_messages[idx].get("content"))
            return t[:200] if t else "ABSENT"

        def _clean(idx) -> str:
            """_snippet + all newline/CR markers stripped (20261127_31)."""
            if idx is None or idx < 0 or idx >= len(final_messages):
                return "ABSENT"
            t = _text(final_messages[idx].get("content"))
            t = t.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
            return t[:200] if t else "ABSENT"

        n = len(final_messages)

        # system: first system/developer message.
        sys_idx = next(
            (i for i, m in enumerate(final_messages)
             if m.get("role") in ("system", "developer")),
            None,
        )

        # user_env (VSC only): a leading env-boilerplate user message, detected
        # the same way boilerplate_depth() does (leading user msg within the
        # first 2 messages carrying an ENV_MARKER).
        env_idx = None
        if is_vsc:
            for i, m in enumerate(final_messages[:2]):
                if m.get("role") == "user" and any(
                    mk in _text(m.get("content")).lower() for mk in ENV_MARKERS
                ):
                    env_idx = i
                    break

        # user_1st: first genuine HUMAN message (classifier-based, not positional).
        cls = mc.classify_all(final_messages)
        u1 = mc.first_human(cls)

        # state_card: the [CONTEXT RESTORATION] addendum.
        card_idx = find_addendum_index(final_messages)

        # user_1st: the first genuine human (the conversation seed).
        user_1st_field = (
            mc.snippet(u1) if u1 else "ABSENT (no human msg in last_messages)"
        )

        # last_user_cut: the persisted last_user (the human the most recent cut
        # removed, none surviving) - captured at cut time, NOT recomputed from
        # the current payload.
        if last_user_cut is not None:
            last_user_cut_field = last_user_cut[:200] if last_user_cut else "ABSENT"
        else:
            last_user_cut_field = "ABSENT (no cut yet / no last user)"

        # last_user_real: the CURRENT real last human in the vLLM payload we
        # actually sent (final_messages) — ground truth, recomputed each turn.
        lu_real = mc.last_human(cls)   # cls = classify_all(final_messages), already computed above
        last_user_real_field = (
            mc.snippet(lu_real) if lu_real else "ABSENT"
        )

        env_field = _snippet(env_idx) if is_vsc else "n/a"

        # 20261127_31: six position-aligned lines (one per protected part),
        # each carrying a 5-digit gigatoken size of the FULL part text
        # (newline/CR markers stripped). A tokenizer failure for one part
        # yields size 0 for that part only; all 6 lines are always emitted.
        _parts = (
            ("system", sys_idx),
            ("user_env", env_idx if is_vsc else None),
            ("user_1st", u1.idx if u1 else None),
            ("state_card", card_idx),
            ("last_user_cut", None),
            ("last_user_real", lu_real.idx if lu_real else None),
        )
        for _i, (_label, _idx) in enumerate(_parts, 1):
            if _label == "last_user_cut":
                _full = last_user_cut if last_user_cut else ""
                _snip = (
                    _full.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")[:200]
                    if _full else ("ABSENT" if last_user_cut is not None else "ABSENT (no cut yet / no last user)")
                )
            elif _label == "user_env" and not is_vsc:
                _full = ""
                _snip = "n/a"
            else:
                _full = _text(final_messages[_idx].get("content")) if _idx is not None else ""
                _snip = _clean(_idx)
            _full = _full.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")
            try:
                _size = await async_exact_count_string(_full, GIGATOKEN_MODEL) if _full else 0
            except Exception:
                _size = 0
            logger.info(
                f"[{session_key}] PHASE 2 PROTECTED-PREFIX {_i}/6 | size={_size:05d} | {_label:>14} = {_snip}"
            )
    except Exception as _e:
        logger.debug(
            "[%s] PHASE 2 PROTECTED-PREFIX log failed (non-fatal): %s",
            session_key, _e,
        )


def build_todo_trailing_message(todo_list) -> dict | None:
    """Build the trailing <todo-list> user message for vLLM dispatch (20261120_21-todoend).

    Pure helper: given the durable TODO list (from session_state), returns a
    single user-role message dict carrying the rendered TODO list, or None when
    the list is empty/absent. The message is appended as the LAST message at
    vLLM dispatch so (a) it is always visible/salient, (b) it is current every
    turn (from the persistent store updated in PHASE 0), and (c) changing it
    busts only its own trailing KV blocks, NOT the conversation prefix.

    Returns None for empty/None input so the caller can fall back to the
    unmodified message list.
    """
    if not todo_list:
        return None
    rendered = render_todo_list(todo_list)
    if not rendered or not rendered.strip():
        return None
    return {
        "role": "user",
        "content": (
            "<todo-list>\n"
            + rendered
            + "\n</todo-list>\n"
            "TODO status. Mark completed tasks [x] in your "
            "response and proceed to the next incomplete task. "
            "Do not re-read files you have already read."
        ),
    }


def strip_trailing_todo(messages: list) -> list:
    """Defensive snapshot guard (20261120_21-todoend).

    If the LAST message in the list is a <todo-list> user message (which should
    never happen because the trailing TODO is built into a SEPARATE list at
    dispatch and never mutates final_messages), strip it so it cannot leak
    into the canonical snapshot and be duplicated on the next no-cut turn.

    Returns the (possibly shortened) list. A no-op when the last message is
    not a <todo-list> message.
    """
    if (
        messages
        and isinstance(messages[-1], dict)
        and str(messages[-1].get("content", "")).lstrip().startswith("<todo-list>")
    ):
        return messages[:-1]
    return messages


def should_fire_loop_break_nudge(
    session_key: str,
    has_tool_calls: bool,
    loop_status: dict | None,
    nudge_count: int,
    max_nudges: int,
) -> bool:
    """Pure gate for the tool-carrying loop-break nudge (20261120_21-loopfix).

    Fires only when: VSC_ key + tool-carrying turn + streak>=3 (from prior
    turns, i.e. loop_status["suspected_premature_stop"]) + under the nudge
    budget. Mutually exclusive with is_premature_stop (which requires NO
    tool_calls) -> the two guardrails can never both fire on the same turn.

    Pure function (no I/O) so the gate logic is unit-testable without a live
    stream.
    """
    if not is_vsc_key(session_key):
        return False
    if not has_tool_calls:
        return False
    if nudge_count >= max_nudges:
        return False
    return bool(loop_status and loop_status.get("suspected_premature_stop"))


def _loop_break_budget_reset(
    _lb_state: dict,
    _lb_post: dict,
    min_streak: int,
    _lb_det: "LoopDetector | None" = None,
) -> bool:
    """20261127_81 (loop-scoped nudge budget): reset the session-scoped loop-break
    nudge counter and terminal flag when the loop has BROKEN.

    Pure helper (no I/O, no side effects beyond the passed-in dict) so it can be
    unit-tested in isolation (tests/test_loop_break_loop_scoped.py).

    The nudge counter ("nudge 1/3, 2/3, 3/3") and the terminal flag must have the
    SAME lifetime as the loop episode they escalate for. When the guardrail's own
    non-mutating status() says there is no active loop (streak < min_streak, i.e.
    not suspected_premature_stop), reset the counter to 0 and clear the terminal
    flag so a NEW, unrelated loop later gets a fresh L1->L2->L3 ladder instead of
    inheriting an old, drained budget. Industry circuit-breaker "reset-on-recovery"
    pattern.

    Args:
        _lb_state: the session's _session_state dict (mutated in place).
        _lb_post: the result of LoopDetector.status() (non-mutating read).
        min_streak: the detector's min_streak (for the log line; not used in the
            reset criterion — status() already applies it).

    Returns:
        True if a reset was performed (counter/flag were non-zero and the loop is
        broken), False otherwise. The caller uses this to emit the log line.
    """
    if _lb_post.get("suspected_premature_stop"):
        return False  # loop still active: keep the budget intact
    if (
        _lb_state.get("loop_break_nudge_count")
        or _lb_state.get("loop_break_terminal")
    ):
        _lb_state["loop_break_nudge_count"] = 0
        _lb_state["loop_break_terminal"] = False
        # 20261128_12 (loopfix): reset the state machine to IDLE so the
        # persisted state matches the cleared flags.
        if _lb_det is not None:
            _lb_det.reset_to_idle()
            _lb_state["loop_detector"] = _lb_det.to_dict()
        return True
    return False


def _record_loop_break_turn(
    session_key: str,
    all_lines: list[str],
    _session_state: dict,
    is_goose: bool = False,
    result_sig: str | None = None,
) -> None:
    """Record the just-completed tool-carrying turn into the session LoopDetector.

    20261125_33d: called at each nudge re-send point (premature-stop / loop-break
    nudge / loop-break terminal) so the response that TRIGGERED the nudge is fed
    back into the detector BEFORE the guardrail re-evaluates on the next stream
    iteration. Previously record_turn ran only AFTER the stream loop exited, so a
    nudge re-send's fresh response was never recorded: status() kept returning the
    same frozen streak and the loop-break guardrail re-fired on unchanged state
    (the production "streak=3, nudge 1/3 -> 2/3" symptom). Recording here lets the
    streak advance (loop still ongoing) or reset (the nudge broke it) on the next
    evaluation. Only tool-carrying turns are recorded — a terminal stop turn (no
    tool calls) must NOT reset the streak. Failure-safe (never breaks the request
    path).
    """
    if not (LOOP_BREAKER_ENABLED and (is_vsc_key(session_key) or is_goose)):
        return
    try:
        tcs = extract_partial_tool_calls(all_lines)
        if not tcs:
            return
        # 20261125_47 (L4): completeness gate — skip recording when the
        # stream was truncated mid-args (arguments not valid JSON, or
        # wrapper code empty). Prevents partial tool calls from
        # corrupting the loop detector's streak state.
        if not _is_evaluable(tcs):
            return
        st = _session_state.get(session_key)
        if st is None:
            st = {}
            _session_state[session_key] = st
        det = LoopDetector.from_dict(st.get("loop_detector"))
        # RPIC (20261128_8): VSC min_streak raised 2 -> 3 (VSC_MIN_STREAK).
        # The workhorse floor (4) + polling exemption already protect
        # legitimate terminal-output polling; the aggressive 2 caused
        # false positives (session VSC_20261128_13819f00-a6d).
        if is_vsc_key(session_key):
            det.min_streak = VSC_MIN_STREAK
        # RPIC (20261128_8): feed the real tool-RESULT signature so the
        # detector can see a progressing (changing) monitored output as
        # progress, not a loop. None/"" = no result signal (unchanged).
        det.record_turn(tcs, text=extract_partial_text(all_lines), result_sig=result_sig)
        st["loop_detector"] = det.to_dict()
    except Exception as _e:
        logger.debug(
            "[%s] PHASE 3: loop-breaker nudge record_turn error (non-fatal): %s",
            session_key, _e,
        )


def _conversation_root(key: str) -> str:
    import re
    prev = None
    while prev != key:
        prev = key
        key = re.sub(r"__s\d+$", "", key)
    return key


def _next_ordinal(producer: str, tree: dict) -> int:
    return 1 + max(
        (int(k.rsplit("__s", 1)[1]) for k in tree if k.startswith(producer + "__s")),
        default=0,
    )


def _log_scope_event(root: str, key: str, evt: str, n: int) -> None:
    pending = _pending_forks.get(root, 0)
    logger.info("[subagent] conv=%s evt=%s key=%s n=%d pending=%d",
                root[-12:], evt, key, n, pending)


def _is_scoped_request(session_key: str) -> bool:
    if not is_vsc_key(session_key):
        return False                       # goose is never scoped
    if "__s" in session_key:
        return True
    root = _conversation_root(session_key)
    return root in _scope_trees and session_key in _scope_trees.get(root, {})


def resolve_scope(conversation_key, n, messages, scope_tree, active_key, *, force_fork=False):
    """C3 — the 3-branch FORK / REROUTE / CONTINUE router. Decides only;
    C4 publishes the result to _interaction_key_map. Only ever called from the
    VSC_-gated C4 prologue, so it is inherently VSC-only.
    G4: REROUTE fallback is labeled; FORK producer is active_key (documented).
    force_fork: when True (Copilot subagent structural detection), bypass
    the _pending_forks > 0 gate so a structurally-detected subagent (same
    x-interaction-id, different opening anchor) is forked even without a
    prior runSubagent tool call. Backward-compatible: Goose still relies
    on the pending > 0 path."""
    pending = _pending_forks.get(conversation_key, 0)

    # ---- R2 GUARD: a title-gen side-channel NEVER forks and NEVER advances
    # ---- scope_last_n. Route it to the active scope as a no-op passthrough.
    if _is_title_gen_request(messages):
        return active_key, "titlegen"

    # 1) FORK — producer is the CURRENT ACTIVE scope (active_key).
    #    G4: NOT "oldest pending producer"; in this dataset active is always
    #    the producer, so the two coincide. The code (active_key) is the truth.
    #    force_fork (Copilot subagent): bypass the pending > 0 gate.
    if (force_fork or pending > 0) and n <= SUBAGENT_FORK_MAX_START:
        producer = active_key
        ordinal = _next_ordinal(producer, scope_tree)
        if ordinal > SUBAGENT_MAX_CHILDREN:
            return active_key, "cap"
        child = f"{producer}__s{ordinal}"
        kind = "main" if scope_tree[producer]["kind"] == "root" else "leaf"
        scope_tree[child] = {"kind": kind, "parent": producer, "last_n": n}
        if pending > 0:
            _pending_forks[conversation_key] = pending - 1
        return child, "fork"

    active = scope_tree[active_key]
    # 2) REROUTE to a larger scope (resuming a parent).
    #    G4: if NO scope satisfies last_n <= n+GROW_BAND, best stays
    #    active_key (the labeled fallback) — effectively a continue.
    if n > active["last_n"] + SUBAGENT_GROW_BAND:
        best = max((k for k, s in scope_tree.items()
                    if s["last_n"] <= n + SUBAGENT_GROW_BAND),
                   key=lambda k: scope_tree[k]["last_n"], default=active_key)
        scope_tree[best]["last_n"] = n
        return best, "reroute"
    # 3) CONTINUE active (growth / small-var / self-compaction).
    if n >= active["last_n"] - SUBAGENT_COMPACT_TOL:
        active["last_n"] = n
        return active_key, "cont"
    # G5: cont-anomaly — n < last_n - COMPACT_TOL. A SAFE no-op-continue
    # (never wipes, never forks). Exercised by a dedicated unit test (U11).
    active["last_n"] = n
    return active_key, "cont-anomaly"


def _find_root_by_anchor(anchor: str) -> str | None:
    """Return the scope-tree ROOT whose stored opening-anchor equals `anchor`.

    Scans TODAY's VSC roots only (bounded; today's active conversations).
    Returns None if no root matches (=> genuinely new conversation).
    Empty anchor returns None (caller handles the fall-through to legacy
    Steps 3/4).
    """
    if not anchor:
        return None
    import datetime
    today = datetime.date.today().strftime("%Y%m%d")
    for root in list(_scope_anchors):
        if root.startswith(f"VSC_{today}") and _scope_anchors[root] == anchor:
            return root
    return None


def _is_system_generated_prompt(messages: list[dict]) -> bool:
    """Return True if the first user message is a SYSTEM-GENERATED prompt
    (subagent task, environment nudge, etc.) rather than organic user input.

    Copilot 0.74.0 sends the SAME x-interaction-id for ALL chats in the
    workspace. The only way to distinguish a subagent/nudge from a brand-new
    chat is the message CONTENT:
      - Subagent:   starts with <current_datetime> + task instructions
      - Nudge:      starts with <system_reminder> + environment info
      - New chat:   starts with the user's organic request

    A system-generated prompt => parent-aware subagent branch applies.
    Organic user content => GENUINELY NEW bootstrap (new chat).
    """
    for m in messages:
        if m.get("role") != "user":
            continue
        text = _message_text(m.get("content", "")).strip()
        if not text:
            continue
        # First non-empty user message is the discriminator.
        # ONLY <current_datetime> indicates a genuine subagent task.
        # <system_reminder> is BOILERPLATE (injected into every chat) and
        # is handled by _boilerplate_depth, NOT by this function.
        lowered = text.lower()
        if lowered.startswith("<current_datetime>"):
            return True
        # NOT a subagent prompt -> organic user content or boilerplate.
        return False
    return False


def _find_parent_root_by_iid(
    interaction_id: str,
    candidate: str,
    messages: list[dict],
) -> str | None:
    """Find the parent root for a subagent request via interaction-id correlation.

    Subagents share the same x-interaction-id as their parent conversation,
    but have a DIFFERENT opening anchor (their own task prompt). This means
    _find_root_by_anchor returns None for them, triggering the destructive
    "GENUINELY NEW" bootstrap path that overwrites _scope_trees[root] and
    destroys all previously-forked children.

    This function recovers the parent root using two strategies:
      Path 1: _interaction_key_map[iid] -> the key mapped for this iid
              (within TTL). Strip any __sN suffix to get the root.
      Path 2: _conversation_root(candidate) -- if that root exists in
              _scope_trees AND has pending forks or existing children,
              it is the parent.

    Returns the parent root key, or None if no correlation is found.
    VSC_-gated: returns None for non-VSC candidates.
    """
    if not is_vsc_key(candidate):
        return None

    # Path 1: interaction-id correlation (hot path, same-turn)
    entry = _interaction_key_map.get(interaction_id)
    if entry is not None:
        now = time.monotonic()
        if (now - entry[1]) <= _INTERACTION_TTL_S:
            parent = _conversation_root(entry[0])
            if parent in _scope_trees:
                return parent

    # Path 2: candidate-root fallback (cross-turn, post-restart)
    # The candidate is VSC_{date}_{iid[:12]}. Its root is itself (no __sN).
    # If that root exists in _scope_trees with pending forks or children,
    # it is the parent of this subagent.
    cand_root = _conversation_root(candidate)
    if cand_root in _scope_trees:
        tree = _scope_trees[cand_root]
        has_children = len(tree) > 1
        has_pending = _pending_forks.get(cand_root, 0) > 0
        if has_children or has_pending:
            return cand_root

    return None


def _confirm_seam(incoming_msgs: list[dict], root: str) -> bool:
    """Secondary confirmation guard (Revision 3, NEW-2; UNIDIRECTIONAL Rev 4, N1).

    Called ONLY after _find_root_by_anchor has matched `root` on the opening
    anchor (so the FIRST non-boilerplate message is already known to be shared).
    Its job: confirm the incoming turn is a genuine CONTINUATION of `root`'s
    conversation, not a distinct conversation that merely shares the first
    message (the collision class B2 must reject).

    Acceptance rule (UNIDIRECTIONAL prefix-containment, ported from the
    hardened seam at server.py:3343-3374):
      Let S = the stored snapshot's non-boilerplate body
              (_session_state[root]['last_messages'], leading boilerplate
              stripped via _boilerplate_depth), and
          I = the incoming non-boilerplate body (same stripping).

      ACCEPT (True)  iff S is a LEADING PREFIX of I — i.e. the stored/older
                      body extends into the incoming/newer body (a true
                      continuation). Equivalently: len(I) >= len(S) AND the
                      shared leading run equals len(S).
      REJECT (False) (a) when I is a STRICT PREFIX of S (a brand-new SHORT
                      body that is a leading prefix of an existing LONGER body
                      = a NEW conversation, not a continuation — Rev 4, N1),
                      or (b) when the bodies DIVERGE at some position (a
                      collision: two conversations that share the opening but
                      then differ).

    Why unidirectional: the 1-to-2 transition (the dominant first-turn shape)
    has a shared run of exactly 1; prefix-containment accepts it because the
    stored 1-message body is a true leading prefix of the 2+-message incoming
    body. A genuine multi-turn continuation is also a prefix extension. A
    collision is never a prefix extension, so it is rejected at the first
    point of divergence. Accepting when I is a prefix of S would let a new
    short conversation transiently adopt a longer one's key, so we do NOT.
    """
    stored = (_session_state.get(root) or {}).get("last_messages") or []
    bp_s = _boilerplate_depth(stored)
    bp_i = _boilerplate_depth(incoming_msgs)
    I = [message_sha256(m) for m in incoming_msgs[bp_i:]]
    if not I:
        return False
    if not stored:
        # No stored snapshot yet (first turn not persisted). The anchor match
        # alone is the confirmation; accept.
        return True

    # SESSION-RECOVERY FAST PATH: when BOTH the stored and the incoming body
    # are assistant-front (the first non-boilerplate message is an assistant,
    # not a user task), the conversation is in a VSC session-recovery
    # scenario. Copilot regenerates the assistant's opening on every recovery
    # AND re-compacts the history (the incoming body can be SHORTER than the
    # stored one — len(I) < len(S)), so the unidirectional prefix check below
    # would falsely REJECT every recovery continuation, rotating the key.
    # The opening anchor (the NORMALIZED system prompt, after the
    # session-recovery fallback in _opening_anchor) already matched in
    # _find_root_by_anchor, which is cryptographically sufficient to confirm
    # identity. Accept.
    if (
        first_non_boilerplate_role(stored) == "assistant"
        and first_non_boilerplate_role(incoming_msgs) == "assistant"
    ):
        return True

    # POST-CUT FAST PATH: if the stored body contains an addendum, a cut has
    # happened. The stored body is [head + ADDENDUM + tail] — a SUBSEQUENCE of
    # the incoming body, NOT a prefix (the middle messages were dropped). The
    # prefix check below would falsely REJECT every post-cut continuation,
    # causing a spurious key rotation. The opening anchor (SHA-256 of the
    # first non-boilerplate message) already matched in _find_root_by_anchor,
    # which is cryptographically sufficient to confirm identity. Accept.
    if find_addendum_index(stored) is not None:
        return True

    # PRE-CUT PATH (original logic): S must be a leading prefix of I.
    S = [message_sha256(m) for m in stored[bp_s:]]
    if not S:
        return True
    # UNIDIRECTIONAL (Rev 4, N1): accept ONLY when the stored/older body S is
    # a leading prefix of the incoming/newer body I. Reject when I is a strict
    # prefix of S (a new short conversation, not a continuation).
    if len(I) < len(S):
        return False
    # S must be a leading prefix of I (zip stops at len(S); all must match).
    if len(I) >= len(S) and all(a == b for a, b in zip(S, I)):
        return True

    # SUFFIX-OVERLAP FALLBACK (20261120_12): a cut/compaction can remove
    # messages from the MIDDLE of the stored body, so the stored body is no
    # longer a clean leading prefix of the incoming body (the prefix check
    # above fails) even though the conversation is a genuine continuation.
    # The TAIL of the stored body (the most recent messages) is still present
    # as a contiguous block somewhere in the incoming body. If the last N
    # stored messages (N = min(5, len(S)), requiring >= 3) match a contiguous
    # block of the incoming body, accept as a continuation. This is a
    # FALLBACK only: the prefix check and the fast paths above are tried first.
    if len(S) >= 3:
        n = min(5, len(S))
        tail = S[-n:]
        for i in range(len(I) - n + 1):
            if all(tail[j] == I[i + j] for j in range(n)):
                logger.info(
                    "_confirm_seam: suffix-overlap fallback accepted "
                    "(last %d msgs matched at position %d)", n, i
                )
                return True
    return False


async def _find_vsc_continuation(
    messages: list[dict],
    candidate: str,
    today: str,
) -> str | None:
    """VSC_ continuation detector (20261122_43).

    A Copilot Chat client that starts a NEW x-interaction-id but CONTINUES
    the SAME conversation resends its client-trimmed history (the 'autopilot'
    case). The opening anchor is unchanged, but the legacy head_hash seam can
    miss when the trim is aggressive, so today the proxy mints a brand-new
    key and resets the lifecycle. This detector finds the existing session
    by NON-TRIVIAL fingerprint overlap and returns its key so the SAME key +
    lifecycle (watermark, cuts, ledger, summaries) are kept.

    Gated: no-op (returns None) unless VSC_CONTINUATION_ENABLED and there are
    messages. VSC_-only: callers gate on is_vsc_key(candidate) + interaction_id.
    Goose Desktop never reaches _resolve_guest_session_key, so this is
    structurally unreachable for goose (plan §5).

    Candidate sources (in-memory first, DB fallback for restart safety):
      1. _session_state entries whose key starts VSC_{today}, is NOT a __s
         subagent, and whose stored first message hash == the incoming first
         message hash (same conversation opening).
      2. _scope_anchors roots (same filters); last_messages loaded via
         get_state(root) when not already in _session_state.

    Returns the candidate with the MAX non-trivial fingerprint overlap that
    meets VSC_CONTINUATION_MIN_SHARED, else None.
    """
    if not VSC_CONTINUATION_ENABLED or not messages:
        return None
    # Safety net: a system-generated prompt is a SUBAGENT, not a continuation
    # of the parent conversation (plan §3.7). Never absorb one here.
    if _is_system_generated_prompt(messages):
        return None
    inc_sys = message_sha256(messages[0])
    # Incoming non-trivial fingerprints (sliding tail of VSC_CONTINUATION_FP_WINDOW).
    _inc_all, inc_nontriv = _convreg.fingerprint_set(
        messages, VSC_CONTINUATION_FP_WINDOW
    )
    if not inc_nontriv:
        return None
    best_key: str | None = None
    best_shared = 0
    # Build the candidate list: (key, stored_last_messages | None).
    cands: list[tuple[str, list[dict] | None]] = []
    for k, st in _session_state.items():
        if not k.startswith(f"VSC_{today}"):
            continue
        if "__s" in k:
            continue  # subagent scope, never a continuation target
        lm = st.get("last_messages") if isinstance(st, dict) else None
        if not lm:
            continue
        if message_sha256(lm[0]) != inc_sys:
            continue  # different conversation opening
        cands.append((k, lm))
    # DB fallback for roots not already in memory (restart safety).
    for root in list(_scope_anchors):
        if not root.startswith(f"VSC_{today}"):
            continue
        if "__s" in root:
            continue
        if any(k == root for k, _ in cands):
            continue  # already covered by the in-memory pass
        st = _session_state.get(root)
        lm = st.get("last_messages") if isinstance(st, dict) else None
        if not lm:
            try:
                state = await get_state(root)
            except Exception:
                state = None
            lm = state.get("last_messages") if isinstance(state, dict) else None
        if not lm:
            continue
        if message_sha256(lm[0]) != inc_sys:
            continue
        cands.append((root, lm))
    for k, lm in cands:
        # window=0 -> fingerprint ALL stored messages (full overlap search).
        _st_all, st_nontriv = _convreg.fingerprint_set(lm, 0)
        shared = len(inc_nontriv & st_nontriv)
        if shared >= VSC_CONTINUATION_MIN_SHARED and shared > best_shared:
            best_key = k
            best_shared = shared
    if best_key is not None:
        logger.info(
            "[vsc-continuation] %s: matched existing %s (shared=%d non-triv)",
            candidate, best_key, best_shared,
        )
    return best_key


def _is_high_confidence_anchor(anchor: str, messages: list[dict]) -> bool:
    """True if `anchor` is a valid, non-degenerate opening anchor (non-empty).

    With OPENING_ANCHOR_DEPTH = 1 the anchor is the hash of the FIRST
    non-boilerplate message, which is stable for the life of the conversation.
    Persisting (refreshing) it is therefore idempotent — recomputing yields the
    same value — and safe whenever a real first message exists (anchor != "").
    The stored value only CHANGES if the opening itself is rewritten (the rare
    compaction case, Q2), in which case re-binding the same root to the new
    opening is exactly the desired behaviour (key stays stable, one round
    misses). Used to gate the conditional anchor refresh (B2).
    """
    return bool(anchor)


def observe_runsubagent(session_key: str, tool_calls) -> None:
    """C2 — Record a runSubagent tool call for the conversation.

    In addition to bumping the in-memory pending-forks cache, this INCREMENTS
    the PERSISTED per-root scope_runsubagent_total counter via the C7
    single-writer. That persisted total is what makes pending_forks
    recomputable after a realistic process restart (G2). VSC_-guarded."""
    if not SUBAGENT_ISOLATION_ENABLED:
        return
    if not is_vsc_key(session_key) or not tool_calls:   # VSC_ gate
        return
    root = _conversation_root(session_key)
    for tc in tool_calls:
        if (tc.get("function") or {}).get("name") == "runSubagent":
            # in-memory pending-forks cache (consumed by C3 this turn)
            _pending_forks[root] = _pending_forks.get(root, 0) + 1
            # G2: persist the CUMULATIVE runSubagent total for this root.
            _persist_runsubagent_total(root)
            logger.info("[subagent] %s: +1 pending fork (total=%d)",
                        root[:12], _pending_forks[root])


def _persist_runsubagent_total(root: str) -> None:
    """G2: atomically increment the persisted scope_runsubagent_total on the
    root row. Uses a SQL-side increment (no read-then-write race) and is
    VSC_-guarded (a goose root is a no-op)."""
    if not is_vsc_key(root):
        return
    try:
        from proxyv2.db.pool import get_pool
        pool = get_pool()
    except Exception:
        return
    try:
        import asyncio
        async def _do():
            async with pool.acquire() as conn:
                await conn.execute(
                    "INSERT INTO proxyv2.session_state "
                    "(session_key, scope_runsubagent_total, scs_updated_at) "
                    "VALUES ($1, 1, now()) "
                    "ON CONFLICT (session_key) DO UPDATE SET "
                    "scope_runsubagent_total = COALESCE(proxyv2.session_state.scope_runsubagent_total, 0) + 1, "
                    "scs_updated_at = now()",
                    root,
                )
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(_do())
        except RuntimeError:
            asyncio.run(_do())
    except Exception as e:
        logger.warning("[subagent] persist runsubagent total failed for %s: %s", root[:12], e)


def hydrate_scope_trees(all_wm_rows: list[dict]) -> dict:
    """C8 — rebuild in-memory scope trees from persisted watermark rows.

    Called at boot (startup) and by the realistic-restart test. Filters to
    VSC_-rows with scope_kind IS NOT NULL, rebuilds _scope_trees /
    _active_scope, and DERIVES _pending_forks purely from persisted columns:

        pending_forks[root] = max(0, scope_runsubagent_total[root]
                                   - non_root_scope_count[root])

    This is what makes the 4th fork fire after a realistic process restart
    (G2). Goose (non-VSC) rows are NEVER hydrated.

    Returns a summary dict: {"scopes": N, "roots": N, "pending_forks": N}.
    """
    # Reset in-memory state (idempotent — safe to call repeatedly).
    _scope_trees.clear()
    _active_scope.clear()
    _pending_forks.clear()
    _scope_anchors.clear()

    all_wm_by_key = {row["session_key"]: row for row in all_wm_rows}
    for row in all_wm_rows:
        if not is_vsc_key(row["session_key"]):
            continue                      # goose rows NEVER hydrated
        if not row.get("scope_kind"):
            continue                      # AND scope_kind IS NOT NULL
        root = _conversation_root(row["session_key"])
        tree = _scope_trees.setdefault(root, {})
        tree[row["session_key"]] = {
            "kind":   row["scope_kind"],
            "parent": row.get("parent_session_key"),
            "last_n": row.get("scope_last_n") or 0,
        }
        if row.get("active_scope_key"):
            _active_scope[root] = row["active_scope_key"]
        # Revision 2 (B1): rehydrate the root's opening anchor from the RAW row
        # dict (NOT a WatermarkEntry — the L1-preload WatermarkEntry objects do
        # not carry the anchor field; the raw rows do). Only the root scope row
        # carries scope_opening_anchor, so this binds root -> anchor.
        if row.get("scope_opening_anchor"):
            _scope_anchors[root] = row["scope_opening_anchor"]

    # G2: pending_forks derived PURELY from persisted state (restart-safe).
    for root, tree in _scope_trees.items():
        non_root = sum(1 for s in tree.values() if s["kind"] != "root")
        rs_total = all_wm_by_key.get(root, {}).get("scope_runsubagent_total") or 0
        _pending_forks[root] = max(0, rs_total - non_root)

    return {
        "scopes": sum(len(t) for t in _scope_trees.values()),
        "roots": len(_scope_trees),
        "pending_forks": sum(_pending_forks.values()),
    }

_session_store: SessionStore | None = None
_summarization_worker = SummarizationWorker()
_summary_cache = SummaryCache()


def _parse_client_capabilities(caps_raw: str, user_agent: str = "") -> dict[str, bool]:
    """Parse the optional X-Client-Capabilities header into a capability dict.

    Backward-compat: if *caps_raw* is empty (header absent), the defaults
    match today's implicit behaviour exactly:
      keepalive=True, streaming=True, dedup_aware=False, idempotent_retry=False

    A client that sends the header explicitly opts in/out of each capability.

    Goose UA override: if *user_agent* contains GOOSE_UA_PATTERN
    (case-insensitive substring match), keepalive is forced to False.
    The goose Rust SSE parser cannot handle ': keepalive' comment frames
    (a WHATWG spec violation in the parser), so we suppress them entirely
    for goose clients regardless of the X-Client-Capabilities header.
    """
    caps = set(c.strip().lower() for c in caps_raw.split(",") if c.strip())
    # Goose UA override: suppress keepalives for the goose agent.
    # The goose Rust SSE parser misinterprets ': keepalive' comment lines
    # as stream errors, breaking the agent's response handling.
    _is_goose_ua = bool(GOOSE_UA_PATTERN) and (GOOSE_UA_PATTERN.lower() in user_agent.lower())
    return {
        "keepalive": (not _is_goose_ua) and (("keepalive" in caps) or (not caps_raw)),
        "dedup_aware": "dedup-aware" in caps,
        "streaming": ("streaming" in caps) or (not caps_raw),
        "idempotent_retry": "idempotent-retry" in caps,
    }


# ---------------------------------------------------------------------------
# F7: Client-managed compaction detection
# ---------------------------------------------------------------------------
# Some clients (notably the VS Code "Copilot agent") manage their OWN context
# window. When *they* decide their context is full, they append an Anthropic-
# style auto-compact instruction as the LAST user message, e.g.:
#
#   "First, in <analysis> tags ... do your analysis."
#   "...Output your summary wrapped in <summary> and </summary> tags.
#    Do NOT call any tools. Your ONLY task right now is to produce a
#    comprehensive summary of the conversation so far."
#
# If our proxy independently ALSO fires PHASE 1 cut + PHASE 1.2 Mistral
# summarization + addendum injection on that same oversized request, the model
# sees TWO competing summarization signals and obeys the client's final explicit
# instruction -> emits a <summary> -> STOPS. The agent is stuck.
#
# _detect_client_compact() recognises such prompts so the handler can DEFER to
# the client (skip our own cut for that request) and let the compact complete.
#
# Detection rule (20261112_33 — strong-evidence discriminator):
#
# A genuine ACTIVE compact instruction tells the model to *produce* a summary
# NOW and *stop* (no tools). A context-restoration continuation message —
# injected by the client AFTER it has already compacted — merely *reports*
# that history was summarized and re-states prior user messages, and it embeds
# the restored <summary>...</summary> payload from that PRIOR compaction.
#
# Matching ANY single signature (including a bare <summary>/<analysis> tag)
# therefore produced false positives: a restoration message carrying a prior
# <summary> block tripped the detector even though no active compact was
# requested. The fix splits the signatures into two tiers and requires STRONG
# evidence:
#
#   * _COMPACT_STRONG_PHRASES — distinctive multi-word phrases that appear in
#     a genuine active compact instruction. Presence of ANY one is SUFFICIENT.
#   * _COMPACT_AMBIGUOUS_TAGS — bare <summary>/<analysis> tags. These ALONE are
#     NOT sufficient (a restoration payload contains them). They are retained
#     only so the _COMPACT_SIGNATURES union below stays complete for external
#     cross-checks (phase3_resend must avoid every substring in it).
#
# We still do NOT match the bare words "summary"/"analysis" alone, so ordinary
# coding turns ("add a test", "fix the bug in foo.py", "summarize the docs
# briefly") never trip the detector.
_COMPACT_STRONG_PHRASES: tuple[str, ...] = (
    "produce a comprehensive summary",
    "wrapped in <summary>",
    "do not call any tools",
    "your only task",
    "comprehensive summary of the conversation",
)

# Bare tags: ambiguous on their own (a restored <summary> payload contains
# them). Never sufficient to trigger by themselves.
_COMPACT_AMBIGUOUS_TAGS: tuple[str, ...] = (
    "<summary>",
    "</summary>",
    "<analysis>",
    "</analysis>",
)

# Union of the full compact template. Kept for external cross-checks.
_COMPACT_SIGNATURES: tuple[str, ...] = _COMPACT_STRONG_PHRASES + _COMPACT_AMBIGUOUS_TAGS

# Negative guard: the exact first line of a Copilot context-restoration
# continuation message. A message beginning with this preamble is a *report*
# that history was summarized (not an active compact instruction) and must
# never trigger, even if it embeds a prior <summary> payload.
_COMPACT_RESTORATION_PREAMBLE = "some of the conversation history has been summarized"


def _message_text(content) -> str:
    """Normalize a message ``content`` (str OR list-of-parts) to one string.

    Handles OpenAI multimodal content: a list of parts where each part may be
    ``{"type": "text", "text": ...}`` (or a bare string). Non-text parts are
    ignored. A plain string is returned as-is.
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict):
                t = p.get("text")
                if isinstance(t, str):
                    parts.append(t)
        return " ".join(parts)
    return ""


def _detect_client_compact(messages: list[dict]) -> bool:
    """Return True if the request's trailing user message(s) look like a
    CLIENT-MANAGED compaction prompt (e.g. VS Code Copilot agent's auto-compact).

    Such prompts instruct the model to emit <analysis>/<summary> tags and stop,
    which conflicts with our own PHASE 1 cut+summarize. When detected, the proxy
    defers to the client and skips its own cut for that request.

    Discrimination rule (20261112_33): a message is classified as a client
    compact ONLY when it carries at least one _COMPACT_STRONG_PHRASE (a
    distinctive multi-word phrase from a genuine active compact instruction).
    Bare <summary>/<analysis> tags alone are AMBIGUOUS — a context-restoration
    continuation message (injected after a prior compaction) embeds the restored
    <summary> payload and would otherwise be a false positive — so they never
    trigger on their own. As a further defence, a message that BEGINS with the
    restoration preamble is rejected outright.

    Scans the last user-role message (and, defensively, the one before it).
    Case-insensitive. Pure / synchronous (no I/O) so it is trivially
    unit-testable.
    """
    if not messages:
        return False

    # Collect the indices of user-role messages, newest-first.
    user_indices = [i for i, m in enumerate(messages) if m.get("role") == "user"]
    if not user_indices:
        return False

    # Check the last user message and (defensively) the one before it.
    candidates = user_indices[-2:][::-1]  # [last, second-to-last]
    for idx in candidates:
        text = _message_text(messages[idx].get("content", "")).lower()
        if not text:
            continue
        # Negative guard: a context-restoration continuation message merely
        # reports that history was summarized and re-states prior user messages;
        # it is not an active compact instruction, so never trigger on it.
        if text.lstrip().startswith(_COMPACT_RESTORATION_PREAMBLE):
            continue
        # Positive rule: require STRONG evidence of an active compact
        # instruction. Bare tags alone are insufficient.
        if any(sig.lower() in text for sig in _COMPACT_STRONG_PHRASES):
            return True
    return False


def _is_post_client_compact(messages: list[dict], prev_wm_total: int) -> bool:
    """20261121_36 (Fix 1a): pure post-client-compact detector.

    Returns True iff the incoming message list shows the two signatures of a
    CLIENT-side context compaction (VSC / Copilot agent):
      1. shrinkage: len(messages) < prev_wm_total * 0.7 (only when
         prev_wm_total > 0), and
      2. the LAST user message contains the compact-restoration preamble
         ("some of the conversation history has been summarized").

    Pure / synchronous (no I/O) so it is unit-testable in-memory. The caller
    is responsible for the is_vsc_key() gate (goose-desktop keys are
    structurally excluded and never reach this predicate in the hot path).
    """
    if prev_wm_total <= 0:
        return False
    if len(messages) >= prev_wm_total * 0.7:
        return False
    for m in reversed(messages):
        if m.get("role") == "user":
            return _COMPACT_RESTORATION_PREAMBLE in _message_text(m.get("content"))
    return False


# The one-shot hint injected into a freshly client-compacted VSC session
# (Fix 1b). USER role (not system): consistent with the context-restoration
# addendum pattern, safe under normalize_system_order() and
# validate_and_repair().
POST_COMPACT_HINT_TEXT = (
    "Context was just compacted by the client. Your current state is preserved "
    "in the summary above. Do NOT re-read STATE.json, MISSION.md, or memory "
    "files. Continue with your next action from the TODO list."
)


def _post_compact_hint_message() -> dict:
    """20261121_36 (Fix 1b): the one-shot post-compact hint as a user message."""
    return {"role": "user", "content": POST_COMPACT_HINT_TEXT}


# ---------------------------------------------------------------------------
# F5: In-flight request registry for near-duplicate coalescing
# ---------------------------------------------------------------------------
_inflight: dict[str, tuple[float, int, str, str]] = {}
# session_key -> (monotonic_timestamp, msg_count, head_hash_short, last_user_msg_hash)


def _evict_stale_inflight() -> None:
    """Lazy-evict _inflight entries older than DEDUP_WINDOW_S * 2."""
    cutoff = time.monotonic() - DEDUP_WINDOW_S * 2
    stale = [k for k, v in _inflight.items() if v[0] < cutoff]
    for k in stale:
        del _inflight[k]


def _compute_head_hash(messages: list[dict], msg_count: int) -> str:
    """SHA-256 of the stable conversation prefix, truncated to 16 hex chars.

    Uses a fixed-size window (first min(n, 50) messages) so that
    near-duplicates differing by ≤ DEDUP_MSG_TOL messages produce the
    SAME hash.  The first 50 messages capture the system prompt + early
    conversation, which is the most stable portion of any session.
    """
    n_prefix = max(1, min(msg_count, 50))
    payload = json.dumps(messages[:n_prefix], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Stable conversation identity (continuity registry) — STABLE CONVERSATION fix.
#
# Thin server-side shims over proxyv2.conversation_registry. The registry is a
# pure, deterministic, thread-safe LRU/TTL store that maps a server-minted
# conversation_key to a sliding-window set of content fingerprints, so a
# stateless no-id client (Copilot Desktop agent bridge) resolves to ONE stable
# key across all its turns instead of a fresh VSC_<date>_<N> per message.
#
# GATING: this machinery is consulted ONLY when (a) CONV_CONTINUITY_ENABLED is
# true AND (b) the request is the no-id Copilot agent class (see
# _is_no_id_copilot_agent). Goose Desktop (agent-session-id present) and the
# official extension (x-interaction-id present) NEVER reach it. With the flag
# OFF the entire path is bypassed and behavior is byte-identical to today.
# ---------------------------------------------------------------------------

def _normalize_content(content) -> str:
    """Normalize message content (trim/collapse ws, strip volatile wrappers)."""
    return _convreg.normalize_content(content)


def _message_fingerprint(messages: list[dict]) -> tuple[set[str], set[str]]:
    """Return ``(fp_all, fp_nontriv)`` for the last FP_WINDOW messages."""
    return _convreg.fingerprint_set(messages, CONV_CONTINUITY_FP_WINDOW)


def _is_no_id_copilot_agent(request: "Request") -> bool:
    """True iff the request is the BROKEN no-id Copilot Desktop agent class.

    Deterministic, header-based predicate (no User-Agent dependence for
    correctness; UA is a positive confirmation only):
      - NOT Goose Desktop        -> ``agent-session-id`` must be absent
      - NOT official extension   -> ``x-interaction-id`` must be absent
      - IS the OpenAI/JS bridge  -> User-Agent contains 'openai/js'

    Goose Desktop and the official extension are excluded by construction, so
    the continuity registry can never perturb their paths.
    """
    if request.headers.get("agent-session-id") is not None:
        return False  # Goose Desktop — uses its own stable id
    if request.headers.get("x-interaction-id") is not None:
        return False  # Official VS Code Copilot extension — has a stable id
    ua = (request.headers.get("User-Agent") or "").lower()
    return "openai/js" in ua


#: Process-wide registry singleton. Built lazily so importing server.py carries
#: zero cost when the feature is disabled.
_CONV_REGISTRY: "_convreg.ConversationRegistry | None" = None


def _get_conv_registry() -> "_convreg.ConversationRegistry":
    """Lazily construct (and cache) the process-wide conversation registry."""
    global _CONV_REGISTRY
    if _CONV_REGISTRY is None:
        _CONV_REGISTRY = _convreg.ConversationRegistry(
            ttl_s=CONV_CONTINUITY_TTL_S,
            min_shared=CONV_CONTINUITY_MIN_SHARED,
            fp_window=CONV_CONTINUITY_FP_WINDOW,
            max_convs=CONV_CONTINUITY_MAX_CONVS,
        )
    return _CONV_REGISTRY


def _compute_last_user_hash(messages: list[dict]) -> str:
    """SHA-256 of the last user-role message content, truncated to 16 hex chars."""
    last_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            content = m.get("content", "")
            if isinstance(content, list):
                # multimodal: join non-empty text parts
                content = " ".join(
                    p["text"] for p in content
                    if isinstance(p, dict) and p.get("text")
                )
            last_user = content
            break
    return hashlib.sha256(last_user.encode("utf-8")).hexdigest()[:16]


def _is_duplicate(
    session_key: str,
    msg_count: int,
    head_hash: str,
    last_user_hash: str,
) -> bool:
    """Return True if this request is a near-duplicate of an in-flight request."""
    _evict_stale_inflight()
    entry = _inflight.get(session_key)
    if entry is None:
        return False
    ts, prev_count, prev_head, prev_last_user = entry
    if time.monotonic() - ts > DEDUP_WINDOW_S:
        return False  # stale
    if abs(msg_count - prev_count) > DEDUP_MSG_TOL:
        return False  # too different in size
    if head_hash != prev_head:
        return False  # different conversation prefix
    if last_user_hash != prev_last_user:
        return False  # NEW user message -> NOT a duplicate
    return True


class _Metrics:
    """Tiny thread-safe metrics registry for operator-facing observability.
    Counters are monotonically increasing; gauges reflect current state.
    """
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[str, int] = {}
        self._gauges: dict[str, float] = {}
        self._t0 = time.monotonic()

    def inc(self, name: str, n: int = 1) -> None:
        with self._lock:
            self._counters[name] = self._counters.get(name, 0) + n

    def set_gauge(self, name: str, v: float) -> None:
        with self._lock:
            self._gauges[name] = v

    def snapshot(self) -> tuple[dict[str, int], dict[str, float], float]:
        with self._lock:
            return dict(self._counters), dict(self._gauges), time.monotonic() - self._t0


METRICS = _Metrics()
# Smart restart detection: tracks which sessions have been seen in THIS process.
# O(1) set lookup on the hot path; zero DB reads.  After the first request for
# a session in this process, the entry is added here and all subsequent rounds
# are treated as steady-state (APPEND) rather than RESTORE.
_seen_this_process: set[str] = set()



async def _generate_session_key() -> str:
    """Generate a unique session key (YYYYMMDD_N) that survives proxy restarts.

    Uses the MAX of:
      - in-memory _session_buffers count (fast path, same process)
      - DB query for the highest existing N for today (survives restarts)

    This ensures that after a restart, the counter continues from where it
    left off rather than resetting to 1.
    """
    import datetime
    today = datetime.date.today().strftime("%Y%m%d")

    # Fast path: count in-memory keys (same-process continuity)
    mem_n = len([k for k in _session_buffers if k.startswith(today) or k.startswith(f"VSC_{today}")])

    # DB path: find the highest N already persisted today (survives restarts)
    db_n = 0
    try:
        from proxyv2.db import get_pool
        pool = get_pool()
        if pool is not None:
            rows = await pool.fetch(
                "SELECT session_key FROM proxyv2.session_state WHERE session_key LIKE $1 OR session_key LIKE $2",
                f"{today}_%", f"VSC_{today}_%",
            )
            for row in rows:
                key = row["session_key"]
                # Extract the numeric suffix
                suffix = key.rsplit("_", 1)[-1]
                try:
                    n_val = int(suffix)
                    if n_val > db_n:
                        db_n = n_val
                except ValueError:
                    pass
    except Exception:
        pass  # DB unavailable — fall back to in-memory count only

    n = max(mem_n, db_n) + 1
    return f"{today}_{n}"



async def _resolve_guest_session_key(
    interaction_id: str | None,
    messages: list[dict],
    user_agent: str = "",
) -> str:
    """Resolve a stable session key for stateless guest clients (VS Code Copilot Chat).

    Key format: VSC_{YYYYMMDD}_{first-12-chars-of-x-interaction-id}

    Resolution strategy (in priority order):
      1. Same-turn correlation: if interaction_id is in the map (TTL), reuse mapped key.
      2. Direct hit: if the derived key already exists as a session, use it.
      3. Content match: scan existing VSC_ sessions for a head_hash match (continuation
         with a new interaction-id from a subsequent turn).
      4. New conversation: mint the derived key.

    Falls back to the DB-seeded counter when no x-interaction-id header is present.

    STABLE CONVERSATION IDENTITY (gated): when CONV_CONTINUITY_ENABLED is true AND
    the client is the no-id Copilot Desktop agent bridge (User-Agent 'OpenAI/JS'),
    the no-id fallback resolves via the continuity registry (message-overlap
    matching) so one real conversation maps to ONE stable conversation_key.
    With the flag OFF (the default) this branch is byte-identical to the legacy
    counter fallback.

    Args:
        interaction_id: Value of the x-interaction-id header (or None).
        messages: The incoming message list (for head_hash computation).
        user_agent: The request User-Agent (used only for agent-class gating).

    Returns:
        The resolved session key string.
    """
    import datetime
    today = datetime.date.today().strftime("%Y%m%d")

    # --- Fallback: no interaction-id ---
    if not interaction_id:
        # GATED stable-conversation path: only the no-id Copilot agent bridge,
        # and only when the feature flag is ON. Goose Desktop never reaches this
        # function (it has agent-session-id); the official extension always has
        # an interaction-id, so it never enters this branch either.
        if CONV_CONTINUITY_ENABLED and "openai/js" in (user_agent or "").lower():
            return _get_conv_registry().resolve(None, messages, user_agent)
        base = await _generate_session_key()
        return f"VSC_{base}"

    # ============================================================
    # v6/v7 PRIMARY GATE: derive the candidate key, then check the VSC_ prefix.
    # A non-VSC (goose) key FALLS THROUGH to the legacy path UNCHANGED.
    # ============================================================
    candidate = f"VSC_{today}_{interaction_id[:12]}"
    if not is_vsc_key(candidate):
        pass  # Not a VSC key -> fall through to the legacy Step 1-4 below.

    # ============================================================
    # C4 — SUBAGENT SCOPE ROUTER  (VSC_-gated, runs FIRST, with BOOTSTRAP)
    # ============================================================
    if is_vsc_key(candidate) and SUBAGENT_ISOLATION_ENABLED and interaction_id:
        now = time.monotonic()
        incoming_anchor = _opening_anchor(messages)

        if _is_title_gen_request(messages):
            # Title-gen: never mints, never advances. Reuse same-turn key if fresh.
            _known = _interaction_key_map.get(interaction_id)
            if _known is not None and (now - _known[1]) <= _INTERACTION_TTL_S:
                return _known[0]
            # else: fall through to legacy Steps 1-4 (title-gen handled there)

        elif not incoming_anchor:
            # EMPTY ANCHOR (MINOR #4): all-boilerplate or empty body.
            # Do NOT force a bootstrap. Fall through to legacy Steps 3/4.
            pass  # fall through

        else:
            # ADOPT-ON-MATCH: resolve the root by CONTENT (the first-message-
            # stable opening anchor), NOT by the volatile per-turn iid. This is
            # what makes the key STABLE across consecutive user messages.
            root = _find_root_by_anchor(incoming_anchor)
            if root is None:
                # PARENT-AWARE: before bootstrapping a new root, check if this
                # is a subagent request that should be forked under an existing
                # root. Subagents have a different opening anchor (their own
                # task prompt), so _find_root_by_anchor returns None, but they
                # share the x-interaction-id with their parent.
                parent_root = _find_parent_root_by_iid(
                    interaction_id, candidate, messages,
                )
                if parent_root is not None:
                    # CONTENT DISCRIMINATOR: Copilot 0.74.0 sends the SAME
                    # x-interaction-id for ALL chats in the workspace. A brand-
                    # new chat (organic user request) also has an unmatched
                    # anchor + matching iid, so _find_parent_root_by_iid
                    # returns the existing root. We must NOT fork a new chat
                    # under the previous chat's tree.
                    #
                    # GATE (Stage 2): route to the parent-aware FORK branch when
                    # the request is a subagent/nudge by ANY of three signals:
                    #   (1) system-generated prompt (<current_datetime>-prefixed), OR
                    #   (2) a pending fork is armed for this parent root
                    #       (observe_runsubagent saw a runSubagent tool call), OR
                    #   (3) the parent root already has children (a continuation of
                    #       an existing child must NOT be re-bootstrapped).
                    # Only a request that is NONE of these — a genuinely new organic
                    # chat — falls through to the GENUINELY NEW bootstrap below.
                    # (Option B: pending-fork count is a client-format-independent
                    # signal; we use OR, never AND, so a non-<current_datetime>
                    # subagent with an armed fork is still forked.)
                    _is_sub = _is_system_generated_prompt(messages)
                    _has_pending = _pending_forks.get(parent_root, 0) > 0
                    _has_children = len(_scope_trees.get(parent_root, {})) > 1
                    if (not _is_sub) and (not _has_pending) and (not _has_children):
                        pass  # genuinely new organic chat -> fall through to bootstrap below
                    else:
                        # Genuine subagent/nudge: run the C3 scope router.
                        ptree = _scope_trees[parent_root]
                        active = _active_scope.get(parent_root, parent_root)
                        # force_fork only on the FIRST subagent request
                        # (active is still the root). Once a child is active,
                        # normal CONTINUE logic applies.
                        key, evt = resolve_scope(
                            parent_root, len(messages), messages, ptree,
                            active,
                            force_fork=(active == parent_root),
                        )
                        _active_scope[parent_root] = key
                        await save_scope_state(
                            key,
                            scope_kind=ptree[key]["kind"],
                            parent_session_key=ptree[key]["parent"],
                            scope_last_n=ptree[key]["last_n"],
                        )
                        await save_scope_state(parent_root, active_scope_key=key)
                        _interaction_key_map[interaction_id] = (key, now)
                        _log_scope_event(parent_root, key, evt, len(messages))
                        return key

                # VSC CONTINUATION DETECTOR (20261122_43): before bootstrapping
                # a new root, check if this is a client-trimmed CONTINUATION of
                # an existing VSC_ session (same conversation, new iid). Gated by
                # VSC_CONTINUATION_ENABLED; no-op for goose (structurally here).
                _cont = await _find_vsc_continuation(messages, candidate, today)
                if _cont is not None:
                    _interaction_key_map[interaction_id] = (_cont, now)
                    _vsc_continuation_keys.add(_cont)
                    _scope_anchors[_cont] = _opening_anchor(messages)
                    logger.info(
                        "[guest-key] %s: VSC continuation -> %s (overlap, new iid)",
                        interaction_id[:12], _cont,
                    )
                    return _cont

                # GENUINELY NEW conversation: the ONLY bootstrap/mint path.
                # (Non-destructive guard: never overwrite an existing tree
                # that has children.)
                root = _conversation_root(candidate)
                if root in _scope_trees and len(_scope_trees[root]) > 1:
                    # Tree already has children — do NOT destroy them.
                    # Mint a unique key to avoid collision.
                    root = f"{root}__{uuid.uuid4().hex[:8]}"
                _scope_trees[root] = {root: {"kind": "root", "parent": None,
                                             "last_n": len(messages)}}
                _active_scope[root] = root
                _scope_anchors[root] = incoming_anchor
                await save_scope_state(
                    root, scope_kind="root", parent_session_key=None,
                    scope_last_n=len(messages), active_scope_key=root,
                    scope_opening_anchor=incoming_anchor,
                )
                _interaction_key_map[interaction_id] = (root, now)
                _log_scope_event(root, root, "first", len(messages))
                return root

            # ANCHOR MATCHED — apply the secondary confirmation guard (B2 fix;
            # rule pinned in Revision 3, NEW-2; UNIDIRECTIONAL in Rev 4, N1).
            tree = _scope_trees[root]
            if not _confirm_seam(messages, root):
                # Anchor matched but secondary guard failed → treat as NEW.
                # The two non-boilerplate bodies are NOT prefix-related (they
                # share the first message but then DIVERGE — a collision, not a
                # continuation), so we must NOT merge them onto one key.
                root = _conversation_root(candidate)
                # Non-destructive guard: never overwrite a tree that already
                # has children (prevents destroying forked subagents).
                if root in _scope_trees and len(_scope_trees[root]) > 1:
                    root = f"{root}__{uuid.uuid4().hex[:8]}"
                _scope_trees[root] = {root: {"kind": "root", "parent": None,
                                             "last_n": len(messages)}}
                _active_scope[root] = root
                _scope_anchors[root] = incoming_anchor
                await save_scope_state(
                    root, scope_kind="root", parent_session_key=None,
                    scope_last_n=len(messages), active_scope_key=root,
                    scope_opening_anchor=incoming_anchor,
                )
                _interaction_key_map[interaction_id] = (root, now)
                _log_scope_event(root, root, "first", len(messages))
                return root

            # CONFIRMED: run the C3 scope router on THAT (content-resolved) root.
            # Conditional anchor refresh (B2 fix; idempotent in Revision 3):
            # the first-message-stable anchor is identical on every turn, so this
            # persists the same value (it only changes if the opening is
            # rewritten, Q2). Gated on a valid non-empty anchor.
            if _is_high_confidence_anchor(incoming_anchor, messages):
                _scope_anchors[root] = incoming_anchor
                await save_scope_state(root, scope_opening_anchor=incoming_anchor)
            key, evt = resolve_scope(
                root, len(messages), messages, tree,
                _active_scope.get(root, root),
            )
            # NOTE (B3): the FORK branch (resolve_scope) is gated on
            # n <= SUBAGENT_FORK_MAX_START (8). For n > 8, the child CONTINUEs
            # on the parent key — pre-existing FORK-gate behaviour, not a
            # regression. This adoption path only fixes WHICH root the router
            # operates on; it does not override the FORK gate.
            _active_scope[root] = key
            # Persist the resolved scope row (esp. a freshly-forked child) so it
            # is recognized as scoped and survives a restart. COALESCE-preserving
            # + VSC_-guarded (no-op for goose). Never clobbers an existing
            # child's state.
            await save_scope_state(
                key,
                scope_kind=tree[key]["kind"],
                parent_session_key=tree[key]["parent"],
                scope_last_n=tree[key]["last_n"],
            )
            await save_scope_state(root, active_scope_key=key)
            _interaction_key_map[interaction_id] = (key, now)
            _log_scope_event(root, key, evt, len(messages))
            # Restored observability (layer c): a greppable signal that this
            # turn was RECONCILED to an existing conversation (the
            # anti-regression canary) vs. bootstrapped (evt="first" above).
            logger.info(
                "[guest-key] %s: scope-adopt root=%s key=%s evt=%s (stable-identity)",
                interaction_id[:12], root[-12:], key, evt,
            )
            return key

    # --- Step 1: Same-turn correlation (title-gen + main-chat share iid) ---
    now = time.monotonic()
    entry = _interaction_key_map.get(interaction_id)
    if entry is not None:
        mapped_key, ts = entry
        if now - ts <= _INTERACTION_TTL_S:
            logger.debug(
                "[guest-key] %s: same-turn reuse → %s",
                interaction_id[:12], mapped_key,
            )
            return mapped_key
        # Expired — fall through

    # --- Step 2: Derive candidate key from interaction-id ---
    candidate = f"VSC_{today}_{interaction_id[:12]}"

    # Direct hit: this exact key already exists as an active session
    if candidate in _session_buffers:
        _interaction_key_map[interaction_id] = (candidate, now)
        logger.debug("[guest-key] %s: direct hit → %s", interaction_id[:12], candidate)
        return candidate

    # Also check L1 watermark cache (session may be evicted from buffers but watermark persists)
    wm_direct = _get_stored_watermark(candidate)
    if wm_direct is not None:
        _interaction_key_map[interaction_id] = (candidate, now)
        logger.debug("[guest-key] %s: watermark hit → %s", interaction_id[:12], candidate)
        return candidate

    # --- Step 3 (REVISED): match on the STABLE opening anchor ---
    # A "Continue" that appends messages keeps the SAME first non-boilerplate
    # message, so matching on the growth-invariant, cut-protected opening
    # anchor (not the volatile last-10 tail) reuses the original key and keeps
    # per-key state (loop_detector, todo_list, state, cut_history)
    # from being orphaned. The genuine-extension seam guard (_confirm_seam)
    # prevents merging two unrelated conversations that merely open identically.
    # If the incoming has no opening anchor (all-boilerplate), fall through to
    # the legacy compute_head_hash Step-3 below, then Step-4 (no forced
    # bootstrap).
    if not _is_title_gen_request(messages):
        incoming_anchor = _opening_anchor(messages)
        if incoming_anchor:
            # Scan today's VSC_ roots that carry a stored opening anchor
            # (_scope_anchors is the durable mirror of scope_opening_anchor).
            for root, stored_anchor in list(_scope_anchors.items()):
                if not root.startswith(f"VSC_{today}"):
                    continue
                if stored_anchor != incoming_anchor:
                    continue
                # Seam guard: only reuse if the incoming is a genuine
                # extension of the stored snapshot (prevents merging two
                # unrelated conversations that open identically). Reuses the
                # existing no-cut seam logic; failure-safe (reject on error).
                try:
                    _seam_ok = _confirm_seam(messages, root)
                except Exception:
                    _seam_ok = False
                if _seam_ok:
                    _interaction_key_map[interaction_id] = (root, now)
                    logger.info(
                        "[guest-key] %s: stable-anchor continuation → %s (new iid, same opening)",
                        interaction_id[:12], root,
                    )
                    return root
                # else: fall through to the legacy head_hash Step-3 below.

        # Legacy fallback: original compute_head_hash Step-3 (kept as-is).
        try:
            incoming_head = compute_head_hash(messages)
        except Exception:
            incoming_head = ""

        if incoming_head:
            # Scan today's VSC_ sessions for a matching head_hash
            vsc_keys = [
                k for k in _session_buffers
                if k.startswith(f"VSC_{today}")
            ]
            # Also include keys from L1 cache that may not be in buffers
            try:
                _l1 = get_l1_cache()
                for k in list(_l1.keys()):
                    if k.startswith(f"VSC_{today}") and k not in vsc_keys:
                        vsc_keys.append(k)
            except Exception:
                pass

            for existing_key in vsc_keys:
                wm = _get_stored_watermark(existing_key)
                if wm is not None and wm.head_hash == incoming_head:
                    _interaction_key_map[interaction_id] = (existing_key, now)
                    logger.info(
                        "[guest-key] %s: continuation match → %s (new iid, same content)",
                        interaction_id[:12], existing_key,
                    )
                    return existing_key

    # VSC CONTINUATION DETECTOR (20261122_43) — legacy Step-3 fallback.
    # Covers SUBAGENT_ISOLATION_ENABLED=False (the C4 router above is skipped).
    # Gated: VSC_-only + id-present + flag ON. No-op for goose.
    if VSC_CONTINUATION_ENABLED and is_vsc_key(candidate) and interaction_id:
        _cont = await _find_vsc_continuation(messages, candidate, today)
        if _cont is not None:
            _interaction_key_map[interaction_id] = (_cont, now)
            _vsc_continuation_keys.add(_cont)
            _scope_anchors[_cont] = _opening_anchor(messages)
            logger.info(
                "[guest-key] %s: VSC continuation (legacy) -> %s",
                interaction_id[:12], _cont,
            )
            return _cont

    # --- Step 4: Genuinely new conversation — mint the derived key ---
    _interaction_key_map[interaction_id] = (candidate, now)
    logger.info(
        "[guest-key] %s: NEW conversation → %s (msgs=%d)",
        interaction_id[:12], candidate, len(messages),
    )
    return candidate


async def _resolve_session_key(
    request: "Request",
    body: dict,
    messages: list[dict],
) -> tuple[str, bool]:
    """Resolve the session key for a /v1/chat/completions request.

    Priority (GOLD-STANDARD Goose Desktop path is byte-for-byte preserved):
      1. agent-session-id header (Goose) -> key taken VERBATIM from the header.
      2. X-Session-ID header, then body session_key, then a generated key.
      3. Non-Goose guests (no agent-session-id) -> _resolve_guest_session_key
         (x-interaction-id based VSC_ minting/continuation).

    Returns (session_key, is_goose). This is the SINGLE source of truth for
    key resolution; the Goose path is provably independent of the VSC_
    _resolve_guest_session_key logic (which only runs when is_goose is False).
    """
    _is_goose = request.headers.get("agent-session-id") is not None
    session_key = (
        request.headers.get("agent-session-id")
        or request.headers.get("X-Session-ID")
        or body.get("session_key")
        or await _generate_session_key()
    )
    if not _is_goose:
        _interaction_id = request.headers.get("x-interaction-id")
        session_key = await _resolve_guest_session_key(
            _interaction_id,
            messages,
            user_agent=request.headers.get("User-Agent", ""),
        )
    elif not session_key.startswith("VSC_"):
        # Non-goose, non-VSC (edge case: X-Session-ID header without prefix)
        pass  # Keep as-is (goose uses agent-session-id directly)
    return session_key, _is_goose

def _is_title_gen_request(messages: list[dict]) -> bool:
    """Detect GitHub Copilot Chat's title-generation side-channel requests.

    These are 2-message requests (system + user) with NO tools, where the
    system prompt contains 'ultra-compact titles'. They are NOT main-chat
    requests and should be excluded from new-conversation detection.
    """
    if len(messages) > 2:
        return False
    sys_msg = next((m for m in messages if m.get("role") == "system"), None)
    if sys_msg is None:
        return False
    return "ultra-compact titles" in sys_msg.get("content", "")


def _detect_new_conversation(
    session_key: str,
    messages: list[dict],
    tol_ratio: float = 0.05,
) -> bool:
    """Detect whether an incoming request is a BRAND-NEW conversation
    reusing an existing session key (i.e., the user opened a new chat window).

    Only called for guest (non-goose) sessions. Uses two signals:
    1. COUNT COLLAPSE: incoming msg count is significantly below the stored max
    2. IDENTITY MISMATCH: head_hash of incoming differs from stored head_hash

    Both must be true. Title-gen requests are excluded.

    Returns True if this is a new conversation (should mint a new key).
    """
    if not session_key.startswith("VSC_"):
        return False
    if _is_title_gen_request(messages):
        return False

    # Load the stored watermark for this session key
    wm = _get_stored_watermark(session_key)
    if wm is None:
        return False  # First request for this key — not a "new conversation"

    n = len(messages)
    max_prev = wm.max_msg_count
    if max_prev <= 0:
        return False

    # Adaptive tolerance: percentage of previous max, minimum 1
    tol = max(1, int(max_prev * tol_ratio))

    # Signal 1: COUNT COLLAPSE
    if n >= max_prev - tol:
        return False  # Normal growth or small variation — continuation

    # Signal 2: IDENTITY MISMATCH
    current_head = compute_head_hash(messages)
    if current_head == wm.head_hash:
        return False  # Same content prefix — likely retry or continuation

    return True  # NEW CONVERSATION detected


def _get_stored_watermark(session_key: str) -> WatermarkEntry | None:
    """Read the watermark entry from the in-memory L1 cache."""
    try:
        _l1 = get_l1_cache()
        return _l1.get(session_key)
    except Exception:
        return None


def _trigger_new_session_reset(old_key: str) -> None:
    """Clear the stored state for a session key that's being abandoned
    because the user started a new conversation.

    This activates the previously-dead 'new_session' reset reason.
    """
    try:
        # Remove from L1 watermark cache
        _l1 = get_l1_cache()
        _l1.delete(old_key)
        # Remove from in-memory session buffers
        _session_buffers.pop(old_key, None)
        # Log for observability
        logger.info("[reset] new_session: cleared state for %s", old_key)
    except Exception as e:
        logger.warning("[reset] new_session cleanup failed for %s: %s", old_key, e)


def _get_buffer(session_key: str):
    """Get the cut-history buffer for a session.

    If the buffer is not in memory (e.g., a caller that bypassed the
    chat_completions restore block), an empty buffer is created here as a
    fallback. The chat_completions handler restores the buffer from
    PostgreSQL before Phase 0 (see the "Restore the cut-history buffer"
    block), so in normal operation the returned buffer already holds the
    recovered tail record.
    """
    from proxyv2.vendor.chunkedbuffer import Buffer
    if session_key not in _session_buffers:
        _session_buffers[session_key] = Buffer()
    return _session_buffers[session_key]


# ---------------------------------------------------------------------------
# Fix 1: vLLM forwarding helper
# ---------------------------------------------------------------------------
_VLLM_URL = os.environ.get("CTXGATE_VLLM_URL", "http://127.0.0.1:29000/v1")


# --- Progress-aware stall watchdog configuration ---
def _env_float(name: str, default: float) -> float:
    """Read a float env var, falling back to default on parse error."""
    try:
        return float(os.environ.get(name, str(default)))
    except (ValueError, TypeError):
        return default


def _env_int(name: str, default: int) -> int:
    """Read an int env var, falling back to default on parse error."""
    try:
        return int(os.environ.get(name, str(default)))
    except (ValueError, TypeError):
        return default


STALL_IDLE_S = _env_float("CTXGATE_STALL_IDLE_S", 45.0)
STALL_MIN_TPS = _env_float("CTXGATE_STALL_MIN_TPS", 2.0)
STALL_RATE_WINDOW_S = _env_float("CTXGATE_STALL_RATE_WINDOW_S", 20.0)
STALL_HARD_CAP_S = _env_float("CTXGATE_STALL_HARD_CAP_S", 900.0)
STALL_MIN_ELAPSED_S = _env_float("CTXGATE_STALL_MIN_ELAPSED_S", 90.0)
STALL_WARMUP_S = _CFG_STALL_WARMUP_S  # fixed warmup before rate-floor kicks in
STALL_PROGRESS_MIN_S = _env_float("CTXGATE_STALL_PROGRESS_MIN_S", 120.0)
STALL_PROGRESS_FLOOR_TPS = _env_float("CTXGATE_STALL_PROGRESS_FLOOR_TPS", 0.5)
# --- Prefill-aware stall watchdog (Layer A) -------------------------------
# On slow hardware, vLLM's time-to-first-token (TTFT / "prefill") can exceed
# 90s while the model is legitimately computing its first token. During
# prefill vLLM emits NO tokens (and often no keepalive), so the old watchdog
# mistook a slow prefill for a dead stream and killed the session at exactly
# 90s. STALL_PREFILL_GRACE_S is the generous ceiling for the prefill phase:
# while no first token has arrived, ONLY the absolute hard cap (and this
# grace) apply -- the idle / low_rate / degenerate_dribble checks (meaningless
# at 0 tokens) are suspended. Once the first token lands, the normal
# generation-phase checks resume unchanged.
STALL_PREFILL_GRACE_S = _env_float("CTXGATE_STALL_PREFILL_GRACE_S", 300.0)
# --- Keepalive / ping recognition (Layer B) -------------------------------
# Recognize SSE keepalive/comment (": ...") and empty/whitespace lines as
# liveness signals that RESET the idle timer without counting as token
# progress. This lets an external keepalive (desktop-client ping, vLLM pings)
# hold the session alive. Default ON; set CTXGATE_KEEPALIVE_PINGS=0 to disable
# (revert to treating all silence as idle, the pre-fix behavior).
KEEPALIVE_PINGS_ENABLED = _env_int("CTXGATE_KEEPALIVE_PINGS", 1) == 1

# vLLM admission control: limit concurrent vLLM calls to match --max-num-seqs
VLLM_MAX_CONCURRENT = _env_int("CTXGATE_VLLM_MAX_CONCURRENT", 1)
_vllm_semaphore: asyncio.Semaphore | None = None  # initialized in _lifespan


class _VllmSlotLease:
    """Guaranteed-release lease on the single vLLM slot.

    Invariant: once acquire() has taken the slot, release() is ALWAYS called
    exactly once — on normal completion, exception, OR cancellation. This makes
    a permanent wedge impossible even under task teardown.
    """

    def __init__(self, sem: "asyncio.Semaphore"):
        self._sem = sem
        self._held = False          # True only after the slot is actually taken
        self._acquired_at = 0.0     # monotonic timestamp for the reaper

    @property
    def held(self) -> bool:
        return self._held

    async def acquire(self) -> None:
        """Take the slot. Cancellation-safe: _held is set synchronously
        immediately after acquire returns, closing the acquire->record gap
        that caused the original P1 leak."""
        await self._sem.acquire()
        self._held = True
        self._acquired_at = time.monotonic()
        _register_vllm_lease(self)

    def release(self) -> None:
        """Idempotent, synchronous release. Safe to call multiple times."""
        if self._held:
            self._held = False
            self._sem.release()
            _deregister_vllm_lease(self)


# --- Lease registry for the reaper backstop ---
_vllm_lease_registry: dict[int, tuple["_VllmSlotLease", float]] = {}


def _register_vllm_lease(lease: "_VllmSlotLease") -> None:
    _vllm_lease_registry[id(lease)] = (lease, time.monotonic())
    METRICS.inc("ctxgate_lease_acquired_total")


def _deregister_vllm_lease(lease: "_VllmSlotLease") -> None:
    _vllm_lease_registry.pop(id(lease), None)


def _reap_vllm_leases_once(now: float | None = None) -> int:
    """Single reaper pass: force-release any lease held longer than STALL_HARD_CAP_S.

    Returns the number of leases reaped. Extracted from the background loop so
    it can be unit-tested deterministically. Only acts on extreme outliers
    (>900s); a legitimately-in-use lease under the cap is never touched.
    """
    if now is None:
        now = time.monotonic()
    reaped = 0
    for lid, (lease, _acquired_at) in list(_vllm_lease_registry.items()):
        if lease.held and (now - lease._acquired_at) > STALL_HARD_CAP_S:
            logger.critical(
                "vLLM slot lease reaped after >%.0fs — possible leak (lease_id=%d)",
                STALL_HARD_CAP_S, lid,
            )
            lease.release()
            _vllm_lease_registry.pop(lid, None)
            reaped += 1
            METRICS.inc("ctxgate_lease_reclaims_total")
    return reaped


async def _reap_vllm_leases() -> None:
    """Background reaper: periodically force-release stalled slot leases.

    Belt-and-suspenders backstop: even an unforeseen leak cannot wedge the
    proxy past the hard cap. Runs every 30s; only acts on extreme outliers.
    """
    while True:
        await asyncio.sleep(30)
        try:
            _reap_vllm_leases_once()
        except Exception as e:
            logger.debug("vLLM lease reaper pass failed: %s", e)


def _stall_check(
    t_now: float,
    t_start: float,
    t_last: float,
    est_tokens: int,
    tokens_at_window_start: int,
    t_window_start: float,
    in_prefill: bool = False,
) -> str | None:
    """Pure decision function: return stall reason string or None.

    Checks (in priority order):
      0. prefill (in_prefill=True): while NO first token has arrived, enforce
         ONLY the absolute hard cap and the prefill grace. The idle /
         low_rate / degenerate_dribble checks are suspended -- they are
         meaningless at 0 tokens and are exactly what caused the false 90s
         kill on slow hardware.
      1. hard_cap:           total wall-clock elapsed > STALL_HARD_CAP_S
      2. degenerate_dribble: rolling rate < STALL_PROGRESS_FLOOR_TPS after
                             STALL_PROGRESS_MIN_S (catches alive-but-stagnant streams)
      3. idle:               time since last non-empty line > STALL_IDLE_S
      4. low_rate:           rolling token rate < STALL_MIN_TPS over STALL_RATE_WINDOW_S
                             (only evaluated after STALL_WARMUP_S)

    All times are time.monotonic() values.
    """
    # 0a. PREFILL phase (no first token yet): vLLM is computing its first
    #     token and emits no data. A legitimately-slow prefill (e.g. ~90s
    #     TTFT on slow hardware) must NOT be mistaken for a dead stream.
    #     Honor ONLY the absolute hard cap as a true safety net, then the
    #     generous prefill grace. Skip idle / low_rate / degenerate_dribble.
    if in_prefill:
        if t_now - t_start > STALL_HARD_CAP_S:
            return "hard_cap"
        if t_now - t_start < STALL_PREFILL_GRACE_S:
            return None
        # Past the prefill grace with still no first token: the stream is dead.
        return "prefill_timeout"
    # 0b. GENERATION phase (first token seen): minimum elapsed floor. No
    #     stall can be declared before this many seconds have passed.
    #     Prevents false positives on legitimately-slow large-context
    #     generation (e.g. 46K-token inputs).
    if t_now - t_start < STALL_MIN_ELAPSED_S:
        return None
    # 1. Hard cap (absolute wall-clock)
    if t_now - t_start > STALL_HARD_CAP_S:
        return "hard_cap"
    # 2. Degenerate dribble: alive but making no real progress.
    #    Lower floor (0.5 vs 2.0) + longer min elapsed (120s vs 90s)
    #    so it only fires on truly-stagnant long streams (G3).
    if t_now - t_start > STALL_PROGRESS_MIN_S:
        window_elapsed = t_now - t_window_start
        if window_elapsed >= STALL_RATE_WINDOW_S:
            prog_rate = (est_tokens - tokens_at_window_start) / window_elapsed
            if prog_rate < STALL_PROGRESS_FLOOR_TPS:
                return "degenerate_dribble"
    # 3. Idle (no data for too long)
    if t_now - t_last > STALL_IDLE_S:
        return "idle"
    # 4. Rate floor (continuous dribble detection, after warmup)
    if t_now - t_start > STALL_WARMUP_S:
        window_elapsed = t_now - t_window_start
        if window_elapsed >= STALL_RATE_WINDOW_S:
            rate = (est_tokens - tokens_at_window_start) / window_elapsed
            if rate < STALL_MIN_TPS:
                return "low_rate"
    return None


def _phase3_preserve_history(decision, wm_entry):
    """Phase 3 = ZERO history truncation. Never.

    The vLLM backend uses a KV PREFIX CACHE. Any reduction of the HISTORICAL
    message list invalidates the cache and destroys the hit rate.

    GUARANTEE: This function forces SOFT_TRUNCATE / HARD_TRUNCATE decisions
    to KEEP with effective_summary_offset=0. This ensures:
      - precise_cut() receives summary_offset=0 → keeps ALL messages.
      - The no-cut window builder receives offset=0 → no seed-replay trimming.
      - Watermark persistence records offset=0 → future restores start from
        full history (self-consistent).

    The ONLY allowed mutation in Phase 3 is removing a broken CURRENT-round
    assistant message (handled separately by the continuation/fallback
    builders — never here).

    Pure function: returns a (possibly new) RestoreDecision. Non-truncate
    actions pass through unchanged.
    """
    if decision.action in (RestoreAction.SOFT_TRUNCATE, RestoreAction.HARD_TRUNCATE):
        return RestoreDecision(
            action=RestoreAction.KEEP,
            effective_summary_offset=0,
            force_recut=False,
        )
    return decision


def _sanitize_vllm_messages(messages: list | None) -> list[dict]:
    """Guarantee a non-empty, OpenAI-spec-valid messages list for vLLM.

    vLLM's HuggingFace chat template rejects any conversation with zero
    messages (HTTP 400). This pure helper is the last line of defense:
    no matter which upstream code path built the body, the messages array
    that reaches vLLM is always valid.

    Rules enforced (per OpenAI Chat Completion spec):
      - Valid roles: developer, system, user, assistant, tool, function
      - Entries without a valid role or that are not dicts are dropped
      - Roles requiring content (developer, system, user, tool) get a
        placeholder if content is missing/None/empty
      - tool messages must have tool_call_id (dropped if absent)
      - assistant messages are kept as-is (content OR tool_calls)
      - The returned list is NEVER empty

    Pure and deterministic (no I/O except an optional logger call).
    """
    _VALID_ROLES = frozenset({"developer", "system", "user", "assistant", "tool", "function"})
    _CONTENT_REQUIRED_ROLES = frozenset({"developer", "system", "user", "tool"})

    # Last-resort fallback: single minimal valid user message
    def _fallback() -> list[dict]:
        logger.warning(
            "[vllm-sanitize] EMPTY/DEGENERATE messages list detected -- "
            "substituting minimal user message. Original was: %r",
            messages,
        )
        return [{"role": "user", "content": "Please continue."}]

    if messages is None or len(messages) == 0:
        return _fallback()

    sanitized: list[dict] = []
    for msg in messages:
        # Must be a dict
        if not isinstance(msg, dict):
            continue
        role = msg.get("role")
        # Must have a valid role
        if role not in _VALID_ROLES:
            continue

        entry = dict(msg)  # shallow copy to avoid mutating caller's dict

        if role in _CONTENT_REQUIRED_ROLES:
            # Ensure content is present and non-None
            if entry.get("content") is None or entry["content"] == "":
                entry["content"] = ""
            # tool messages additionally require tool_call_id
            if role == "tool" and not entry.get("tool_call_id"):
                # A tool message without tool_call_id is structurally invalid
                continue

        # assistant / function: keep as-is (content or tool_calls)

        sanitized.append(entry)

    if not sanitized:
        return _fallback()

    return sanitized

def _sanitize_sse_line(line: str) -> str:
    """Sanitize content/reasoning fields in an SSE data line.

    """
    if not line.startswith("data:"):
        return line
    payload = line[5:].strip()
    if payload == "[DONE]":
        return line
    try:
        obj = json.loads(payload)
    except (json.JSONDecodeError, TypeError):
        return line
    modified = False
    choices = obj.get("choices")
    if isinstance(choices, list):
        for choice in choices:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta")
            if not isinstance(delta, dict):
                continue
            for key in ("content", "reasoning_content", "thinking", "reasoning"):
                val = delta.get(key)
                if isinstance(val, str) and val != sanitize_text_for_storage(val):
                    delta[key] = sanitize_text_for_storage(val)
                    modified = True
    if not modified:
        return line
    return "data: " + json.dumps(obj, ensure_ascii=True)



# --- Canonical SSE encoders ---

def _sse_event(data: str) -> str:
    """Canonical SSE data-event frame. The ONLY place that adds the \\n\\n terminator."""
    return data + "\n\n"

def _sse_comment(text: str) -> str:
    """Canonical SSE comment frame (keepalive/liveness)."""
    return ": " + text + "\n\n"

def _sse_done() -> str:
    """The terminal [DONE] sentinel frame."""
    return "data: [DONE]\n\n"

def _graceful_terminal_chunk(content: str = "") -> str:
    """Well-formed terminal chat.completion.chunk with finish_reason=stop."""
    payload = {"id": f"chatcmpl-{uuid.uuid4().hex[:24]}", "object": "chat.completion.chunk", "created": int(time.time()), "model": VLLM_MODEL, "choices": [{"index": 0, "delta": {"role": "assistant", "content": content}, "finish_reason": "stop"}]}
    return _sse_event("data: " + json.dumps(payload))

FAULT_SENTINEL_PREFIX = ": __ctxgate_fault__:"


async def _buffered_vllm_stream(body: dict, session_key: str) -> tuple[list[str], dict, str | None]:
    """Call vLLM in streaming mode but buffer ALL lines into memory.

    Returns:
        (lines, usage, finish_reason) where:
          - lines: list of raw SSE lines (without trailing newlines)
          - usage: parsed usage dict (empty dict if none)
          - finish_reason: final finish_reason string or None

    On error (non-200 after retries, or TransportError), returns
    ([], {}, None) so the caller can emit an error SSE.

    Includes a progress-aware stall watchdog (idle + rate-floor + hard-cap)
    to prevent indefinite hangs from degenerate upstream streams.
    """
    body["messages"] = _sanitize_vllm_messages(body.get("messages"))
    # RPIC: redact the per-session VSCODE_TARGET_SESSION_LOG UUID from system
    # prompts (idempotent, no-op for Goose) so same-workspace sessions share a
    # stable index 0 and can hit the GLOBAL vLLM prefix cache.
    body["messages"] = redact_system_uuids(body["messages"])
    assert _vllm_semaphore is not None, "Semaphore not initialized"
    _lease = _VllmSlotLease(_vllm_semaphore)
    await _lease.acquire()
    try:
        url = _VLLM_URL.rstrip("/") + "/chat/completions"
        _max_retries = VLLM_MAX_RETRIES
        stream_usage: dict = {}
        stream_finish_reason: str | None = None
        all_lines: list[str] = []

        for _attempt in range(_max_retries):
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(VLLM_STREAM_TIMEOUT_S)) as client:
                    async with client.stream("POST", url, json=body) as resp:
                        if resp.status_code != 200:
                            error_body = await resp.aread()
                            if _attempt < _max_retries - 1:
                                logger.warning(
                                    "[%s] vLLM HTTP %d (attempt %d/%d) - retrying",
                                    session_key, resp.status_code, _attempt + 1, _max_retries,
                                )
                                await asyncio.sleep(0.5 * (_attempt + 1))
                                continue
                            logger.error(
                                "[%s] PHASE 3: status=ERROR | vLLM returned HTTP %d | body=%s",
                                session_key, resp.status_code,
                                error_body.decode()[:500],
                            )
                            _log_structured({
                                "ts": datetime.now(timezone.utc).isoformat(),
                                "session_key": session_key,
                                "model": VLLM_MODEL,
                                "status": resp.status_code,
                                "error": f"vLLM HTTP {resp.status_code}",
                                "error_body": error_body.decode()[:500],
                            })
                            return ([], {}, None)

                        # --- Stall watchdog state ---
                        t_start = time.monotonic()
                        t_last = t_start
                        est_tokens = 0
                        t_window_start = t_start
                        tokens_at_window_start = 0
                        t_first_token = None  # set when first non-empty content line arrives

                        aiter = resp.aiter_lines()
                        while True:
                            try:
                                # Read the next line from vLLM. We do NOT wrap this
                                # in a timeout wrapper because that CANCELS the
                                # underlying task on timeout, which sends a
                                # CancelledError into the async generator and
                                # permanently kills the stream. Instead we rely on:
                                #   1. httpx's own read timeout (VLLM_STREAM_TIMEOUT_S)
                                #      to catch truly dead connections.
                                #   2. The _stall_check() call after each line to
                                #      detect slow-but-alive streams (observational).
                                line = await anext(aiter)
                            except StopAsyncIteration:
                                break  # stream ended normally
                            except httpx.ReadTimeout:
                                # httpx's read timeout fired: the upstream connection
                                # is dead. Log it and break out of the read loop.
                                elapsed = time.monotonic() - t_start
                                logger.warning(
                                    "[%s] PHASE 3: STALL detected | reason=read_timeout | elapsed=%.1fs | tokens~%d",
                                    session_key, elapsed, est_tokens,
                                )
                                METRICS.inc("ctxgate_stall_events_total")
                                break
                            except httpx.StreamError as e:
                                # Defensive safety net: if the stream is ever re-entered
                                # after consumption (StreamConsumed) or any other httpx
                                # stream-state error occurs, break out cleanly instead of
                                # crashing. The caller handles the short line list.
                                logger.error(
                                    "[%s] PHASE 3: upstream stream error: %s: %s",
                                    session_key, type(e).__name__, e,
                                    )
                                METRICS.inc("ctxgate_stall_events_total")
                                break

                            t_now = time.monotonic()

                            # Layer B: keepalive/ping recognition. SSE comment
                            # (": ...") and empty/whitespace lines are LIVENESS
                            # signals: they reset the idle timer (t_last) WITHOUT
                            # counting as token progress. They are NOT appended to
                            # all_lines and do NOT increment est_tokens. This lets
                            # an external keepalive (desktop-client ping, vLLM pings)
                            # hold the session alive.
                            if line.startswith(":") or not line.strip():
                                if KEEPALIVE_PINGS_ENABLED:
                                    t_last = t_now
                                continue

                            t_last = t_now
                            if t_first_token is None:
                                t_first_token = t_now  # first non-empty content line
                            all_lines.append(_sanitize_sse_line(line))

                            # Estimate tokens from content length
                            est_tokens += max(1, len(line) // 4)

                            # Parse usage / finish_reason
                            if line.startswith("data: ") and line[6:] != "[DONE]":
                                try:
                                    chunk = json.loads(line[6:])
                                    if "usage" in chunk and chunk["usage"]:
                                        stream_usage = chunk["usage"]
                                        if "completion_tokens" in chunk["usage"]:
                                            est_tokens = chunk["usage"]["completion_tokens"]
                                    if (
                                        chunk.get("choices")
                                        and chunk["choices"][0].get("finish_reason")
                                    ):
                                        stream_finish_reason = chunk["choices"][0]["finish_reason"]
                                except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                                    pass

                            # Check stall conditions (rate + hard_cap + degenerate_dribble)
                            reason = _stall_check(t_now, t_start, t_last, est_tokens, tokens_at_window_start, t_window_start, in_prefill=(t_first_token is None))
                            if reason:
                                elapsed = t_now - t_start
                                idle_s = t_now - t_last
                                logger.warning(
                                    "[%s] PHASE 3: STALL detected | reason=%s | elapsed=%.1fs | tokens~%d | idle=%.1fs",
                                    session_key, reason, elapsed, est_tokens, idle_s,
                                )
                                METRICS.inc("ctxgate_stall_events_total")
                                # Log only — do NOT break. Continue reading the stream.
                                continue

                            # Advance rate window
                            if t_now - t_window_start >= STALL_RATE_WINDOW_S:
                                t_window_start = t_now
                                tokens_at_window_start = est_tokens

                break  # success (or stall — both exit the retry loop)
            except httpx.TransportError as e:
                if _attempt < _max_retries - 1:
                    _wait = 0.5 * (_attempt + 1)
                    logger.warning(
                        "[%s] vLLM connect failed (attempt %d/%d): %s - retrying in %.1fs",
                        session_key, _attempt + 1, _max_retries, e, _wait,
                    )
                    await asyncio.sleep(_wait)
                else:
                    logger.error(
                        "[%s] vLLM connect failed after %d attempts: %s",
                        session_key, _max_retries, e,
                    )
                    _log_structured({
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "session_key": session_key,
                        "model": VLLM_MODEL,
                        "status": "connect_error",
                        "error": str(e),
                    })
                    return ([], {}, None)

        return (all_lines, stream_usage, stream_finish_reason)
    finally:
        _lease.release()

async def _collect_vllm_stream(body: dict, session_key: str) -> dict:
    """Call vLLM in streaming mode, buffer all chunks, return a dict.

    This is the client callable for phase3_resend() in the streaming path.

    Returns a dict shaped like:
        {"choices": [{"finish_reason": fr}], "usage": usage, "_chunks": [line, ...]}

    The "_chunks" key holds the raw SSE lines (without trailing newlines)
    so the caller can yield them to the client after the Phase 3 decision.
    """
    _lines, _usage, _fr = await _buffered_vllm_stream(body, session_key)
    return {
        "choices": [{"finish_reason": _fr}] if _fr else [],
        "usage": _usage if _usage else {},
        "_chunks": _lines,
    }

async def _vllm_stream_lines(body: dict, session_key: str):
    """Stream chat completions from vLLM as an async generator of SSE lines.

    Yields raw SSE lines (without trailing newlines) as they arrive.
    Handles retries on connection errors.
    On HTTP error, yields a single error line and stops.
    Includes a progress-aware stall watchdog (idle + rate-floor + hard-cap).
    On stall, logs the event and continues streaming (purely observational).
    """
    body["messages"] = _sanitize_vllm_messages(body.get("messages"))
    # --- Admission control: acquire slot lease with keepalive ---
    assert _vllm_semaphore is not None, "Semaphore not initialized (lifespan not ran?)"
    _lease = _VllmSlotLease(_vllm_semaphore)
    _acq_task: asyncio.Task | None = None

    try:
        async def _acquire_sem():
            await _lease.acquire()

        _acq_task = asyncio.create_task(_acquire_sem())
        # Yield to event loop so the task can acquire a free semaphore immediately
        await asyncio.sleep(0)
        while not _lease.held:
            await asyncio.sleep(15.0)
            yield ": keepalive"

        # --- Streaming body ---
        url = _VLLM_URL.rstrip("/") + "/chat/completions"
        for attempt in range(3):
            try:
                async with httpx.AsyncClient(timeout=httpx.Timeout(VLLM_STREAM_TIMEOUT_S)) as client:
                    async with client.stream("POST", url, json=body) as resp:
                        if resp.status_code != 200:
                            error_body = await resp.aread()
                            err_msg = f"vLLM HTTP {resp.status_code}"
                            logger.error("[%s] PHASE 3: %s | body=%s", session_key, err_msg, error_body.decode()[:300])
                            yield FAULT_SENTINEL_PREFIX + "http:" + err_msg
                            return

                        # --- Stall watchdog state ---
                        t_start = time.monotonic()
                        t_last = t_start
                        est_tokens = 0
                        t_window_start = t_start
                        tokens_at_window_start = 0
                        t_first_token = None  # set when first non-empty content line arrives
                        all_lines: list[str] = []

                        aiter = resp.aiter_lines()
                        while True:
                            try:
                                # Read the next line from vLLM. We do NOT wrap this
                                # in a timeout wrapper because that CANCELS the
                                # underlying task on timeout, which sends a
                                # CancelledError into the async generator and
                                # permanently kills the stream. Instead we rely on:
                                #   1. httpx's own read timeout (VLLM_STREAM_TIMEOUT_S)
                                #      to catch truly dead connections.
                                #   2. The _stall_check() call after each line to
                                #      detect slow-but-alive streams (observational).
                                line = await anext(aiter)
                            except StopAsyncIteration:
                                return  # stream ended normally
                            except httpx.ReadTimeout:
                                # httpx's read timeout fired: the upstream connection
                                # is dead. Log it and end the stream cleanly.
                                elapsed = time.monotonic() - t_start
                                logger.warning(
                                    "[%s] PHASE 3: STALL detected | reason=read_timeout | elapsed=%.1fs | tokens~%d",
                                    session_key, elapsed, est_tokens,
                                )
                                METRICS.inc("ctxgate_stall_events_total")
                                yield FAULT_SENTINEL_PREFIX + "stall:read_timeout"
                                return
                            except httpx.StreamError as e:
                                # Defensive safety net: if the stream is ever re-entered
                                # after consumption (StreamConsumed) or any other httpx
                                # stream-state error occurs, convert to the same clean
                                # terminal path instead of crashing the ASGI app.
                                logger.error(
                                    "[%s] PHASE 3: upstream stream error: %s: %s",
                                    session_key, type(e).__name__, e,
                                    )
                                METRICS.inc("ctxgate_stall_events_total")
                                yield FAULT_SENTINEL_PREFIX + "stall:stream_error"
                                return

                            t_now = time.monotonic()

                            # Layer B: keepalive/ping recognition. SSE comment
                            # (": ...") and empty/whitespace lines are LIVENESS
                            # signals: they reset the idle timer (t_last) WITHOUT
                            # counting as token progress. They are NOT appended to
                            # all_lines and do NOT increment est_tokens. This lets
                            # an external keepalive (desktop-client ping, vLLM pings)
                            # hold the session alive.
                            if line.startswith(":") or not line.strip():
                                if KEEPALIVE_PINGS_ENABLED:
                                    t_last = t_now
                                continue

                            t_last = t_now
                            if t_first_token is None:
                                t_first_token = t_now  # first non-empty content line
                            est_tokens += max(1, len(line) // 4)

                            # Parse usage for accurate token count
                            if line.startswith("data: ") and line[6:] != "[DONE]":
                                try:
                                    chunk = json.loads(line[6:])
                                    if "usage" in chunk and chunk["usage"] and "completion_tokens" in chunk["usage"]:
                                        est_tokens = chunk["usage"]["completion_tokens"]
                                except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                                    pass

                            _san = _sanitize_sse_line(line)
                            all_lines.append(_san)
                            yield _san

                            # Check stall conditions (rate + hard_cap + degenerate_dribble)
                            reason = _stall_check(t_now, t_start, t_last, est_tokens, tokens_at_window_start, t_window_start, in_prefill=(t_first_token is None))
                            if reason:
                                elapsed = t_now - t_start
                                idle_s = t_now - t_last
                                logger.warning(
                                    "[%s] PHASE 3: STALL detected | reason=%s | elapsed=%.1fs | tokens~%d | idle=%.1fs",
                                    session_key, reason, elapsed, est_tokens, idle_s,
                                )
                                METRICS.inc("ctxgate_stall_events_total")
                                # Log only — do NOT terminate. Continue reading the stream.
                                continue

                            # Advance rate window
                            if t_now - t_window_start >= STALL_RATE_WINDOW_S:
                                t_window_start = t_now
                                tokens_at_window_start = est_tokens

                return  # success, stream complete
            except httpx.TransportError as e:
                if attempt < 2:
                    wait = 0.5 * (attempt + 1)
                    logger.warning("[%s] vLLM connect failed (attempt %d/3): %s - retrying", session_key, attempt + 1, e)
                    await asyncio.sleep(wait)
                else:
                    logger.error("[%s] vLLM connect failed after 3 attempts: %s", session_key, e)
                    yield FAULT_SENTINEL_PREFIX + "conn_failed"
                    return

    finally:
        if _acq_task is not None and not _acq_task.done():
            _acq_task.cancel()
        _lease.release()
async def _vllm_stream_lines_keepalive(
    body: dict,
    session_key: str,
    interval: float = VLLM_STREAM_KEEPALIVE_INTERVAL_S,
):
    """Async generator like :func:`_vllm_stream_lines` that keeps the
    downstream client alive during the initial time-to-first-token (TTFT)
    gap.

    When the proxy re-sends a request to vLLM (e.g. the thinking-only
    action-nudge resend), the client has already received the previous
    stream's terminal chunk and is now sitting idle waiting for more data.
    A large-context re-send can take 10-30+ seconds before the first token
    arrives. During that silence the goose client's read timeout expires,
    it disconnects, and the StreamingResponse generator is cancelled --
    killing the session with no [DONE] and no final status log.

    To prevent this, we bridge the upstream stream through an asyncio.Queue
    and, while no real token has arrived yet, emit an SSE *comment* frame
    (``: keepalive``) every ``interval`` seconds. Comment frames are ignored
    by spec-compliant SSE parsers but keep the HTTP connection open.

    Yields raw SSE lines (no trailing newline), same contract as
    :func:`_vllm_stream_lines`. Keepalive frames start with ``":"`` so the
    caller can distinguish them from real ``data:`` frames.
    """
    body["messages"] = _sanitize_vllm_messages(body.get("messages"))
    q: asyncio.Queue = asyncio.Queue()

    async def _producer() -> None:
        try:
            async for line in _vllm_stream_lines(body, session_key):
                await q.put(line)
        finally:
            await q.put(None)  # sentinel: upstream finished

    producer_task = asyncio.create_task(_producer())
    got_first = False
    try:
        while True:
            try:
                item = await asyncio.wait_for(q.get(), timeout=interval)
            except asyncio.TimeoutError:
                if not got_first:
                    # Still in the TTFT gap -- keep the client warm.
                    yield ": keepalive"
                continue
            if item is None:
                break
            got_first = True
            yield item
    finally:
        if not producer_task.done():
            producer_task.cancel()
            try:
                await producer_task
            except (asyncio.CancelledError, Exception):
                pass


async def _pre_stream_keepalive(q: "asyncio.Queue", interval: float) -> "asyncio.AsyncGenerator[str, None]":
    """F3: bridge a background pipeline result onto the SSE wire with
    pre-stream keepalives.

    While the heavy pipeline (PHASE 1.2 summarization, etc.) runs in a
    background task, this generator keeps the downstream client alive by
    emitting an SSE *comment* frame (': keepalive') on a timer. Comment
    frames are ignored by spec-compliant SSE parsers (WHATWG EventStream)
    but keep the HTTP connection open, eliminating the pre-stream TTFB gap
    that made short-timeout clients (VS Code autopilot) time out and retry.

    Once the queue delivers the real result, keepalives stop and the real
    frames are piped through UNCHANGED (byte-identical to the pre-F3 stream).

    Yields raw SSE frames WITH trailing newline (wire format), matching
    _stream_sse()'s 'line + \n' contract.
    """
    if interval > 0:
        while True:
            try:
                item = await asyncio.wait_for(q.get(), timeout=interval)
            except asyncio.TimeoutError:
                yield _sse_comment("keepalive")
                continue
            break
    else:
        item = await q.get()
    kind, payload = item
    if kind == "stream":
        # Pipe the real vLLM SSE frames through unchanged.
        # The outer streaming loop (body_iterator) already applies _sse_event()
        # to each bare line from _vllm_stream_lines. We must NOT re-frame here.
        async for frame in payload.body_iterator:
            yield frame
    elif kind == "err":
        # Terminal error frame (reuses the existing data:{error} convention)
        # followed by the standard [DONE] sentinel.
        yield _graceful_terminal_chunk(str(payload)[:200])
        yield _sse_done()
    else:
        # Defensive: a JSON payload on a streaming request (should not happen;
        # _call_vllm(stream=True) always returns a StreamingResponse).
        yield _sse_event(f"data: {json.dumps(payload)}")
        yield _sse_done()


async def _call_vllm(body: dict, stream: bool, session_key: str = "", final_tokens: int = 0, t_phase0: float = 0, is_goose: bool = False) -> tuple[dict | None, StreamingResponse | None]:
    """Call vLLM and return either a parsed JSON response (non-stream)
    or a StreamingResponse for SSE passthrough (stream).

    Includes automatic retry (up to 3 attempts with linear backoff) on
    httpx.ConnectError / httpx.ConnectTimeout so transient vLLM blips
    do not surface as hard failures.

    Returns:
        (parsed_json_dict, None) for non-stream
        (None, StreamingResponse) for stream
        (None, None) on error — caller should return 502.
    """
    # RPIC: redact the per-session VSCODE_TARGET_SESSION_LOG UUID from system
    # prompts so same-workspace VSC sessions share a stable index 0 and can
    # hit the GLOBAL vLLM prefix cache. Idempotent; no-op for Goose (no
    # UUIDs). Covers all _call_vllm paths (stream + no-stream fallback +
    # phase3_resend continuations).
    body["messages"] = redact_system_uuids(body.get("messages") or [])

    url = _VLLM_URL.rstrip("/") + "/chat/completions"
    _max_retries = VLLM_MAX_RETRIES

    if stream:
        # For streaming, we use httpx.AsyncClient.stream() and pipe SSE through
        async def _stream_sse():
            """True streaming: yield tokens in real-time. Check last chunk for continuation.

            AUDIT MANDATE (20261115_14): The proxy is a PURE FORWARDER.
            It forwards requests to vLLM and streams responses back to the
            client. It observes and logs anomalies (degeneracy, stalls,
            unhealthy terminals, cache-state changes) but NEVER takes
            corrective action based on unconfirmed assumptions about
            vLLM's internal state.

            - Degeneracy detection: LOG-ONLY. The stream is not aborted,
              no corrective resend is attempted, no deltas are suppressed.
            - Stalls: LOG-ONLY. The stream ends gracefully.
            - Unhealthy/empty terminal streams: LOG-ONLY. No recovery
              ladder, no flow-preserving fallback.
            - Truncation (finish_reason="length"): continuation is still
              performed - this is a CONFIRMED signal from vLLM, not an
              assumption.
            - Genuine connection errors (HTTP 5xx, ConnectionRefused):
              handled gracefully (log + end stream). No corrective resend.
            """
            t_vllm_start = time.monotonic()
            all_lines: list[str] = []
            current_body = body  # may be replaced by continuation
            original_body = {**body}  # shallow copy: decouple from shared mutable dict (prevents empty-messages bug)
            # temperature/thinking/top_p/penalties intentionally NOT forwarded to vLLM (spec-decode stability)
            # Note: disable_thinking and ignore_eos are client-controlled passthrough (not stripped)
            original_body.pop("temperature", None)
            original_body.pop("enable_thinking", None)
            original_body.pop("thinking", None)
            original_body.pop("reasoning_effort", None)
            original_body.pop("thinking_budget", None)
            original_body.pop("top_p", None)
            # 20261123_55 (Layer 3): TERMINAL TEXT-ONLY ENFORCEMENT. When the
            # loop-break session budget was exhausted in a prior turn-batch, the
            # session flag "loop_break_terminal" is set. On the NEXT request for
            # that session we structurally break the loop: strip the "tools"
            # array from the request body so the model CANNOT emit any tool
            # call, and inject a forced final-answer-only directive as the last
            # user message. This is what makes the 1/2 -> 2/2 cycle impossible:
            # the model is physically unable to re-issue the repeating tool.
            _lb_term_state = _session_state.get(session_key)
            if (
                LOOP_BREAKER_ENABLED
                and is_vsc_key(session_key)
                and _lb_term_state
                and _lb_term_state.get("loop_break_terminal")
            ):
                original_body.pop("tools", None)
                original_body.pop("tool_choice", None)
                _term_msgs = list(original_body.get("messages") or [])
                _term_msgs.append({
                    "role": "user",
                    "content": (
                        "FINAL ANSWER ONLY. You have been looping on repeated "
                        "tool calls. Do NOT call any tool. Produce your final "
                        "answer now, in text, based on the information you "
                        "already have, and stop."
                    ),
                })
                original_body["messages"] = _term_msgs
                logger.warning(
                    "[%s] PHASE 3: LOOP-BREAK TERMINAL ACTIVE - tools stripped, "
                    "forcing text-only final answer",
                    session_key,
                )
                # 20261127_81 (one-shot terminal): consume the terminal flag AND
                # reset the nudge counter so this is a ONE-REQUEST "half-open"
                # probe, not a permanent tool-strip. If the flag stayed True, tools
                # would be stripped on every subsequent request, the model could
                # never emit a tool-carrying turn, and the loop-scoped reset
                # (post-loop) could never fire -> permanent deadlock. Resetting here
                # restores tools next request with a FRESH nudge budget.
                _lb_term_state["loop_break_terminal"] = False
                _lb_term_state["loop_break_nudge_count"] = 0
            continuation_count = 0
            last_deloop_check = time.monotonic()
            deloop_attempts = 0
            _nudge_count = 0  # premature-stop guardrail nudge counter (max MAX_PREMATURE_STOP_NUDGES)
            # 20261123_55 (Layer 3): loop-break nudge counter is SESSION-SCOPED.
            # It persists across turn-batches in _session_state (key
            # "loop_break_nudge_count") so the escalating ladder (L1 -> L2 -> L3)
            # can escalate and the decisive terminal action can fire, instead of
            # resetting to 0 every batch and re-firing the same weak nudge
            # 1/2 -> 2/2 forever. Budget: MAX_LOOP_BREAK_NUDGES (default 3).
            _lb_state_init = _session_state.get(session_key)
            _loop_nudge_count = int(
                (_lb_state_init or {}).get("loop_break_nudge_count", 0)
            )
            _fault_triggered = False
            t_sem_acquired: float | None = None
            t_first_token: float | None = None
            t_ttft_anchor: float | None = None
            _sse_frames: list[str] = []
            _MAX_CONTINUATIONS = CORRECTIVE_MAX_ATTEMPTS + 2  # bound the loop

            while True:
                # Stream in real-time
                _deloop_triggered = False
                _reasoning_suppressed = False
                _stall_terminated = False
                if t_ttft_anchor is None:
                    t_ttft_anchor = time.monotonic()
                async for line in _vllm_stream_lines_keepalive(current_body, session_key):
                    if line.startswith(FAULT_SENTINEL_PREFIX):
                        _fr = line[len(FAULT_SENTINEL_PREFIX):]
                        if _fr.startswith("stall:"):
                            logger.warning(
                                "[%s] PHASE 3: inner fault: %s - logged, no corrective action",
                                session_key, _fr,
                            )
                            _stall_terminated = True
                            break
                        # [OBSERVATIONAL ONLY] Confirmed fault from vLLM (HTTP error,
                        # connection failure, etc.). Legacy: this triggered the
                        # corrective-resend ladder (modified body + re-send).
                        # That was an assumption-based intervention: the proxy
                        # guessed that a modified request would succeed where the
                        # original failed. We now log the confirmed fault, stop
                        # consuming the stream, and deliver whatever content was
                        # received. No corrective resend.
                        logger.error("[%s] PHASE 3: inner fault: %s - logged, no corrective action", session_key, _fr)
                        _fault_triggered = True
                        break
                    # TTFT-gap keepalive: the keepalive wrapper emits ": keepalive" SSE
                    # comment frames while vLLM has accepted the request but is still
                    # queued/prefilling (the TTFT gap). Relay them verbatim so the
                    # client connection stays alive; spec-compliant SSE parsers ignore
                    # comment frames. Mirrors the recovery/resend handling and keeps
                    # all_lines clean (no keepalive pollution of degeneracy checks).
                    if line.startswith(":"):
                        _ka = _sse_comment(line[2:])
                        _sse_frames.append(_ka)
                        yield _ka
                        continue
                    # Skip vLLM's [DONE] sentinel — the outer loop emits its own
                    # canonical _sse_done() at the end. Prevents double [DONE].
                    if line.strip() == "data: [DONE]":
                        continue
                    _san = _sanitize_sse_line(line)
                    all_lines.append(_san)
                    _frame = _sse_event(_san)
                    _sse_frames.append(_frame)

                    # [OBSERVATIONAL ONLY] Reasoning degeneration detected mid-stream.
                    # Legacy: this used to suppress (drop) reasoning deltas from the
                    # client stream. Removed because it was an assumption-based
                    # intervention: the proxy guessed vLLM was producing degenerate
                    # reasoning and modified the stream by dropping tokens. vLLM may
                    # simply be thinking slowly. We log the observation and let all
                    # deltas flow through unchanged.
                    if _reasoning_suppressed and _is_reasoning_delta(_san):
                        logger.debug(
                            "[%s] PHASE 3: degenerate reasoning delta observed "
                            "(suppression disabled — forwarding as-is)",
                            session_key,
                        )
                        # Fall through: yield the frame normally (no suppression).

                    yield _frame
                    # Track semaphore acquisition and first token for honest metrics
                    if t_sem_acquired is None and not line.startswith(":"):
                        t_sem_acquired = time.monotonic()
                    if t_first_token is None and line.startswith("data:"):
                        t_first_token = time.monotonic()

                    # --- Live degeneracy check (cadence-gated, zero overhead on healthy streams) ---
                    # [OBSERVATIONAL ONLY] Live degeneracy check.
                    # Legacy: this used to (a) abort the stream and trigger the
                    # corrective-resend ladder, and (b) suppress reasoning deltas.
                    # Both were assumption-based interventions: the proxy guessed
                    # vLLM was producing degenerate output and modified the
                    # pipeline accordingly. vLLM may simply be generating slowly
                    # or in a style the heuristic misidentifies as degenerate.
                    # We now log the observation and let ALL deltas flow through.
                    if DELooP_ENABLED and time.monotonic() - last_deloop_check >= DELooP_CHECK_EVERY_S:
                        last_deloop_check = time.monotonic()
                        if should_abort_stream(all_lines):
                            _dscore = degeneracy_score(all_lines)
                            logger.warning(
                                "[%s] PHASE 3: DEGENERACY observed | score=%.2f "
                                "(log-only, no corrective action - stream continues)",
                                session_key, _dscore,
                            )
                        if should_abort_reasoning(all_lines):
                            _rz_score = _compute_degeneracy_from_tokens(_extract_reasoning_tokens(all_lines))
                            logger.warning(
                                "[%s] PHASE 3: DEGENERATE REASONING observed in live stream | "
                                "score=%.2f (log-only, no suppression - deltas forwarded as-is)",
                                session_key, _rz_score,
                            )

                # Stall: log only, no corrective action — end the stream gracefully
                if _stall_terminated:
                    break

                # [OBSERVATIONAL ONLY] Legacy DELoop corrective-resend ladder.
                # This entire block used to: (1) build escalating corrective
                # retries with modified request bodies, (2) re-send them to
                # vLLM, (3) synthesize best-effort completions, and (4) emit
                # flow-preserving fallback frames. All of these were
                # assumption-based interventions: the proxy assumed vLLM was
                # producing degenerate output and tried to "fix" it by
                # modifying the request. Per the audit mandate, this is now
                # log-only. The stream ends with whatever content was
                # received; no corrective resend is attempted.
                if _deloop_triggered:
                    logger.warning(
                        "[%s] PHASE 3: DELoop triggered (log-only) - "
                        "corrective-resend ladder DISABLED. Stream ends with "
                        "received content. No resend, no synthesis, no "
                        "flow-preserving fallback.",
                        session_key,
                    )
                    break

                # Check the last chunk with robust truncation detection
                last_chunk = parse_last_chunk(all_lines)

                # Extract completion_tokens from the stream for the
                # token-count cross-check (catches boosted-cap case where
                # finish_reason is missing but tokens hit the cap).
                _seg_usage: dict = {}
                for _ln in reversed(all_lines):
                    _st = _ln.strip()
                    if _st.startswith("data:") and _st[5:].strip() != "[DONE]":
                        try:
                            _d = json.loads(_st[6:])
                            if _d.get("usage"):
                                _seg_usage = _d["usage"]
                                break
                        except Exception:
                            pass
                _comp_toks = _seg_usage.get("completion_tokens")
                _eff_max_tok = int(current_body.get("max_tokens", MAX_OUTPUT))

                reason = needs_continuation(
                    last_chunk,
                    completion_tokens=_comp_toks,
                    max_tokens=_eff_max_tok,
                    stream_ended=True,
                )

                if reason is None:
                    # --- Post-completion reasoning quality check (safety net) ---
                    # [OBSERVATIONAL ONLY] Post-completion reasoning quality check.
                    if is_degenerate_reasoning(all_lines):
                        _rz_score = _compute_degeneracy_from_tokens(_extract_reasoning_tokens(all_lines))
                        logger.warning(
                            "[%s] PHASE 3: DEGENERATE REASONING (post-completion) | score=%.2f | "
                            "tool_calls preserved (log-only, no intervention)",
                            session_key, _rz_score,
                        )

                    # --- PREMATURE-STOP GUARDRAIL (20261120_21) ---
                    # Reactive nudge for the confirmed degenerate terminal shape:
                    # finish_reason="stop" + NO tool_calls + the LoopBreaker has
                    # flagged this session as repetitive (streak >= 3). The model
                    # narrated intent ("I'll take concrete action...") but called
                    # no tool, so the agent harness treats it as "done" and the
                    # session dies with TODOs open. We re-enter the loop with an
                    # explicit action nudge so the agent continues instead of
                    # terminating. NARROW BY DESIGN: never fires for a genuine
                    # short final answer in a healthy session (no repetition
                    # history -> suspected_premature_stop is False).
                    # Bounded: max MAX_PREMATURE_STOP_NUDGES nudges per turn-batch,
                    # then we break and deliver what we have (no infinite nudge loop).
                    # VSC_-gated + failure-safe (a detector error never breaks the
                    # request path).
                    if (
                        LOOP_BREAKER_ENABLED
                        and (is_vsc_key(session_key) or is_goose)  # 20261123_41: Goose sessions also need loop protection
                        and _nudge_count < MAX_PREMATURE_STOP_NUDGES
                    ):
                        try:
                            _lb_state = _session_state.get(session_key)
                            _lb_det = LoopDetector.from_dict(
                                _lb_state.get("loop_detector") if _lb_state else None
                            )
                            # RPIC (20261128_8): VSC min_streak raised 2 -> 3
                            # (VSC_MIN_STREAK, single source of truth in
                            # config.py). Aligned with DEFAULT_MIN_STREAK=3;
                            # the workhorse floor (4) + polling exemption
                            # protect legitimate terminal-output polling.
                            if is_vsc_key(session_key):
                                _lb_det.min_streak = VSC_MIN_STREAK
                            # Read the CURRENT loop status WITHOUT recording a new
                            # turn: recording an empty terminal turn here would
                            # reset the streak. status() reflects the repetitive
                            # tool-call history established by prior turns.
                            _lb_status = _lb_det.status()
                            # Mode-2 signals (single premature stop): open TODOs
                            # + narrated-next-action intent marker. Failure-safe.
                            _has_open_todos = False
                            try:
                                _todos = restore_todo_list(_lb_state) if _lb_state else None
                                _has_open_todos = bool(_todos) and any(
                                    t.get("status") != "completed" for t in _todos
                                )
                            except Exception:
                                _has_open_todos = False
                            _has_intent = _has_intent_marker(extract_partial_text(all_lines))
                            # RPIC (20261128_8): compute recently_tool_called from
                            # the LoopDetector history — if any of the last 3
                            # recorded turns carried tool calls, the agent was
                            # actively working (not "stopping prematurely").
                            # Failure-safe: any error defaults to False.
                            _recently_tool_called = False
                            try:
                                _hist = getattr(_lb_det, "_history", None) or []
                                _recently_tool_called = any(
                                    bool(fp.pairs) for fp in _hist[-3:]
                                )
                            except Exception:
                                _recently_tool_called = False
                            logger.debug(
                                "[%s] PHASE 3: premature-stop eval | has_open_todos=%s has_intent=%s streak=%d recently_tool_called=%s",
                                session_key, _has_open_todos, _has_intent, _lb_status.get("streak", 0), _recently_tool_called,
                            )
                            if is_premature_stop(
                                all_lines, _lb_status,
                                has_open_todos=_has_open_todos,
                                has_intent_marker=_has_intent,
                                recently_tool_called=_recently_tool_called,
                            ):
                                _nudge_count += 1
                                METRICS.inc("ctxgate_premature_stop_nudge_total")
                                logger.warning(
                                    "[%s] PHASE 3: PREMATURE-STOP GUARDRAIL fired "
                                    "(nudge %d/%d) - repetitive streak=%d, "
                                    "re-sending with action nudge",
                                    session_key, _nudge_count,
                                    MAX_PREMATURE_STOP_NUDGES,
                                    _lb_status.get("streak", 0),
                                )
                                _nudge_partial = extract_partial_text(all_lines)
                                current_body = build_continuation_request(
                                    original_body,
                                    _nudge_partial,
                                    segment="content",
                                    nudge_prompt=NUDGE_PREMATURE_STOP,
                                    input_tokens=final_tokens if final_tokens else None,
                                )
                                # 20261125_33d: record the response that triggered
                                # this nudge into the LoopDetector (it is a complete,
                                # terminal turn) and reset all_lines so the re-send
                                # streams a FRESH response that is not merged with the
                                # nudged one. This is what lets the streak advance or
                                # reset on the next guardrail evaluation instead of
                                # staying frozen.
                                # RPIC (20261128_8): feed the real tool-RESULT signature (the RESULTS of
                                # the previous turn's tool calls, present in this request body) so a
                                # progressing monitored output is seen as progress, not a loop.
                                _lb_result_sig = None
                                try:
                                    _lb_result_sig = compute_result_sig(body.get('messages', []))
                                except Exception:
                                    _lb_result_sig = None
                                _record_loop_break_turn(session_key, all_lines, _session_state, is_goose, result_sig=_lb_result_sig)
                                all_lines = []
                                # Loop back: stream the nudge continuation in real-time.
                                continue
                        except Exception as _nudge_e:
                            logger.debug(
                                "[%s] PHASE 3: premature-stop guardrail error "
                                "(non-fatal): %s",
                                session_key, _nudge_e,
                            )

                    # --- LOOP-BREAK GUARDRAIL (tool-carrying repetitive loop) ---
                    # 20261123_55: STRENGTHENED. Layered fix for the endless
                    # 1/2 -> 2/2 re-fire cycle observed in production (Qwen3.8-27B):
                    #   LAYER 1: the detector surfaces the ACTUAL repeated tool +
                    #            arg fingerprint (repeated_tool / repeated_args).
                    #   LAYER 2: escalating SPECIFIC nudge ladder (L1 -> L2 -> L3)
                    #            with the repeated tool/args interpolated in.
                    #   LAYER 3: the nudge counter is SESSION-SCOPED (persists in
                    #            _session_state across turn-batches) so it never
                    #            resets; on budget exhaustion a DECISIVE terminal
                    #            action fires: forced final-answer-only directive + a
                    #            session flag (loop_break_terminal) that constrains
                    #            the next model response to text-only.
                    #   LAYER 4: the re-send carries presence_penalty=1.5 (Qwen3.8
                    #            instruct mode, per the official model card) to
                    #            suppress token-level repetition. repetition_penalty
                    #            stays 1.0; reasoning_effort is NOT lowered.
                    # Mutually exclusive with the Mode-2 premature-stop guardrail
                    # above: that one fires only when there are NO tool_calls, this
                    # one fires only when there ARE tool_calls. VSC_-gated, bounded
                    # by MAX_LOOP_BREAK_NUDGES (session-scoped), failure-safe.
                    if (
                        LOOP_BREAKER_ENABLED
                        and (is_vsc_key(session_key) or is_goose)  # 20261123_41: Goose sessions also need loop protection
                        # 20261125_33d: the outer gate must use the SAME session-scoped
                        # budget as the inner nudge branch (MAX_LOOP_BREAK_NUDGES). It
                        # previously used MAX_PREMATURE_STOP_NUDGES (=2), which capped the
                        # session counter at 2 and made the LAYER-3 terminal action
                        # (reachable only at count >= 3) UNREACHABLE — the guardrail could
                        # nudge forever but never break the loop structurally.
                        and _loop_nudge_count <= MAX_LOOP_BREAK_NUDGES
                    ):
                        try:
                            _lb_tcs_now = extract_partial_tool_calls(all_lines)
                            if _lb_tcs_now:  # tool-carrying turn only
                                _lb_state2 = _session_state.get(session_key)
                                if _lb_state2 is None:
                                    _lb_state2 = {}
                                    _session_state[session_key] = _lb_state2
                                _lb_det2 = LoopDetector.from_dict(
                                    _lb_state2.get("loop_detector")
                                )
                                # RPIC (20261128_8): VSC sensitivity
                                # (min_streak=VSC_MIN_STREAK=3, was 2).
                                if is_vsc_key(session_key):
                                    _lb_det2.min_streak = VSC_MIN_STREAK
                                # Read the CURRENT loop status WITHOUT recording a
                                # new turn (recording here would double-count; the
                                # record_turn branch below handles persistence).
                                _lb_status2 = _lb_det2.status()
                                # 20261128_12 (loopfix): gate on the explicit
                                # state machine. Old persisted dicts lack the
                                # key -> fall back to "streak" (suspected
                                # implies streak >= min_streak).
                                _loop_state2 = str(
                                    _lb_status2.get("loop_state")
                                    or LoopState.STREAK.value
                                )
                                if (
                                    _lb_status2.get("suspected_premature_stop")
                                    and _loop_state2
                                    in (LoopState.STREAK.value, LoopState.NUDGED.value, LoopState.ESCALATED.value)
                                ):
                                    _streak2 = int(_lb_status2.get("streak", 0))
                                    # LAYER 1: the actual repeated tool + args.
                                    _rep_tool2 = str(_lb_status2.get("repeated_tool", ""))
                                    _rep_args2 = str(_lb_status2.get("repeated_args", ""))
                                    if _loop_nudge_count < MAX_LOOP_BREAK_NUDGES:
                                        # --- Escalating nudge (L1/L2/L3) ---
                                        _loop_nudge_count += 1
                                        _lb_state2["loop_break_nudge_count"] = _loop_nudge_count
                                        METRICS.inc("ctxgate_loop_break_nudge_total")
                                        # LAYER 2: pick the ladder rung by the
                                        # SESSION-SCOPED count (1-based -> 0-based idx).
                                        _nudge_level2 = _loop_nudge_count - 1
                                        # 20261121_36b (Layer 4): context-aware nudge
                                        # selection. Resume/target loops keep their
                                        # specialized nudges (with the rendered TODO
                                        # list when one exists); plain tool-call
                                        # repetition gets the interpolated ladder rung.
                                        _nudge_prompt2 = build_loop_break_nudge(
                                            _nudge_level2, _rep_tool2, _rep_args2, _streak2
                                        )
                                        # 20261128_12 (loopfix): polling-specific
                                        # rung when the repeated tool is a
                                        # polling tool (the real stuck shape:
                                        # re-polling the same terminal).
                                        if _rep_tool2 == "get_terminal_output":
                                            _nudge_prompt2 = build_loop_break_nudge(
                                                len(LOOP_BREAK_NUDGES) - 1,
                                                _rep_tool2, _rep_args2, _streak2,
                                            )
                                        try:
                                            _is_resume2 = bool(_lb_status2.get("resume_loop", False))
                                            _is_target2 = bool(_lb_status2.get("target_loop", False))
                                            _todo_items2 = _lb_state2.get("todo_list") or []
                                            if _is_resume2 or _is_target2:
                                                if _todo_items2:
                                                    if _is_resume2:
                                                        _nudge_prompt2 = NUDGE_RESUME_LOOP
                                                    else:
                                                        _nudge_prompt2 = NUDGE_LOOP_BREAK
                                                    _nudge_prompt2 = (
                                                        _nudge_prompt2
                                                        + "\n\n" + render_todo_list(_todo_items2)
                                                    )
                                                else:
                                                    _nudge_prompt2 = NUDGE_STUCK_NO_TODO
                                        except Exception:
                                            pass
                                        logger.warning(
                                            "[%s] PHASE 3: LOOP-BREAK GUARDRAIL fired "
                                            "(nudge %d/%d) - streak=%d, repeated_tool=%s, "
                                            "re-sending with anti-repetition nudge L%d",
                                            session_key, _loop_nudge_count,
                                            MAX_LOOP_BREAK_NUDGES, _streak2, _rep_tool2,
                                            _nudge_level2 + 1,
                                        )
                                        _nudge_partial2 = extract_partial_text(all_lines)
                                        current_body = build_continuation_request(
                                            original_body,
                                            _nudge_partial2,
                                            segment="tool_calls",
                                            nudge_prompt=_nudge_prompt2,
                                            input_tokens=final_tokens if final_tokens else None,
                                        )
                                        # LAYER 4: Qwen3.8-27B instruct-mode sampling
                                        # lever for THIS re-send only (model card:
                                        # presence_penalty 0-2 reduces endless
                                        # repetition). Applied after _strip_temp_thinking
                                        # inside build_continuation_request, so it
                                        # survives to vLLM. repetition_penalty stays
                                        # 1.0; reasoning_effort is NOT lowered.
                                        current_body["presence_penalty"] = LOOP_BREAK_PRESENCE_PENALTY
                                        current_body["repetition_penalty"] = 1.0
                                        # 20261125_33d: record the tool-carrying turn
                                        # that triggered this nudge into the detector
                                        # and reset all_lines so the re-send is a FRESH
                                        # response. This is the root-cause fix for the
                                        # frozen-streak re-fire: the next guardrail
                                        # evaluation now sees the streak advanced (loop
                                        # continues) or reset (nudge broke it) instead of
                                        # the same frozen value.
                                        # RPIC (20261128_8): feed the real tool-RESULT signature (the RESULTS of
                                        # the previous turn's tool calls, present in this request body) so a
                                        # progressing monitored output is seen as progress, not a loop.
                                        _lb_result_sig = None
                                        try:
                                            _lb_result_sig = compute_result_sig(body.get('messages', []))
                                        except Exception:
                                            _lb_result_sig = None
                                        _record_loop_break_turn(session_key, all_lines, _session_state, is_goose, result_sig=_lb_result_sig)
                                        # 20261128_12 (loopfix): advance the state
                                        # machine (L1 -> NUDGED, L2+ -> ESCALATED)
                                        # and persist. Reload the detector first:
                                        # _record_loop_break_turn just re-persisted
                                        # a FRESH instance (with the recorded
                                        # turn); advancing the stale _lb_det2
                                        # would overwrite it.
                                        _lb_det2 = LoopDetector.from_dict(_lb_state2.get("loop_detector"))
                                        _lb_det2.advance_state(_nudge_level2)
                                        _lb_state2["loop_detector"] = _lb_det2.to_dict()
                                        all_lines = []
                                        # Loop back: stream the nudge continuation in real-time.
                                        continue
                                    # --- LAYER 3: DECISIVE TERMINAL ACTION ---
                                    # Session budget exhausted: stop nudging and
                                    # break the loop structurally. Inject a forced
                                    # final-answer-only directive AND set a session
                                    # flag that constrains the next model response
                                    # to text-only (applied at request entry).
                                    if not _lb_state2.get("loop_break_terminal"):
                                        # 20261128_12 (loopfix): mark the loop
                                        # BROKEN before setting the terminal flag.
                                        _lb_det2.mark_broken()
                                        _lb_state2["loop_detector"] = _lb_det2.to_dict()
                                        _lb_state2["loop_break_terminal"] = True
                                        METRICS.inc("ctxgate_loop_break_terminal_total")
                                        logger.warning(
                                            "[%s] PHASE 3: LOOP-BREAK TERMINAL - session budget "
                                            "(%d) exhausted after streak=%d repeated_tool=%s; "
                                            "forcing final-answer-only mode",
                                            session_key, MAX_LOOP_BREAK_NUDGES,
                                            _streak2, _rep_tool2,
                                        )
                                        _nudge_partial3 = extract_partial_text(all_lines)
                                        _terminal_nudge = build_loop_break_nudge(
                                            len(LOOP_BREAK_NUDGES) - 1, _rep_tool2, _rep_args2, _streak2
                                        )
                                        current_body = build_continuation_request(
                                            original_body,
                                            _nudge_partial3,
                                            segment="tool_calls",
                                            nudge_prompt=_terminal_nudge,
                                            input_tokens=final_tokens if final_tokens else None,
                                        )
                                        # LAYER 4 also applies to the terminal re-send.
                                        current_body["presence_penalty"] = LOOP_BREAK_PRESENCE_PENALTY
                                        current_body["repetition_penalty"] = 1.0
                                        # 20261125_33d: record the triggering turn and
                                        # reset all_lines for the terminal re-send (same
                                        # root-cause fix as the nudge re-send above).
                                        # RPIC (20261128_8): feed the real tool-RESULT signature (the RESULTS of
                                        # the previous turn's tool calls, present in this request body) so a
                                        # progressing monitored output is seen as progress, not a loop.
                                        _lb_result_sig = None
                                        try:
                                            _lb_result_sig = compute_result_sig(body.get('messages', []))
                                        except Exception:
                                            _lb_result_sig = None
                                        _record_loop_break_turn(session_key, all_lines, _session_state, is_goose, result_sig=_lb_result_sig)
                                        all_lines = []
                                        continue
                                    # Terminal already fired this session: deliver
                                    # the turn as-is (no further nudges).
                        except Exception as _loop_nudge_e:
                            logger.debug(
                                "[%s] PHASE 3: loop-break guardrail error "
                                "(non-fatal): %s",
                                session_key, _loop_nudge_e,
                            )

                    # Unhealthy-terminal guard: the model finished normally
                    # (stop) but produced NO valid agent-turn completion --
                    # either thinking-only (reasoning, no content, no tool
                    # calls) or a degenerate repetition loop in the visible
                    # content. Without intervention the goose agent receives
                    # zero actionable output and the session dies silently.
                    #
                    # HARD INVARIANT: We must NEVER emit a terminal
                    # finish_reason or top-level error for these cases.
                    # Instead we run an escalating recovery ladder and, if
                    # exhausted, emit a FLOW-PRESERVING fallback that keeps
                    # the agent moving.
                    # Unhealthy/empty terminal stream detection.
                    #
                    # "thinking-only" (model produced reasoning but no content and no
                    # tool calls) now triggers a CORRECTIVE RESEND using the same
                    # pattern as the LENGTH continuation: extract the partials, build
                    # a continuation request (reason="stop", segment="thinking") and
                    # loop back to stream it in real-time. Bounded by
                    # _MAX_CONTINUATIONS; at the limit the stream is delivered as-is.
                    #
                    # All other unhealthy kinds (non-actionable-terminal,
                    # degenerate-repetitive) remain LOG-ONLY per the audit mandate:
                    # no corrective resend, no flow-preserving fallback. The stream
                    # ends with whatever content was received.
                    if (
                        is_unhealthy_terminal_stream(all_lines)
                        or is_empty_terminal_stream(all_lines)
                        or is_nonactionable_terminal_stream(all_lines, completion_tokens=_comp_toks)
                    ):
                        _exhaust_kind = (
                            "thinking-only"
                            if is_thinking_only_stream(all_lines)
                            else "non-actionable-terminal"
                            if is_nonactionable_terminal_stream(all_lines, completion_tokens=_comp_toks)
                            else "degenerate-repetitive"
                        )
                        if _exhaust_kind == "thinking-only":
                            # Corrective resend: the model finished with a stop after
                            # producing ONLY reasoning - no content, no tool calls.
                            # Same pattern as the LENGTH continuation below.
                            if continuation_count >= _MAX_CONTINUATIONS:
                                logger.warning(
                                    "[%s] PHASE 3: thinking-only terminal stream but "
                                    "continuation limit reached (%d) - delivering "
                                    "as-is",
                                    session_key, _MAX_CONTINUATIONS,
                                )
                                break
                            _cut_seg = classify_cut_segment(all_lines)
                            partial = extract_partial_text(all_lines)
                            partial_rz = extract_partial_reasoning(all_lines)
                            partial_tcs = extract_partial_tool_calls(all_lines)
                            continuation_count += 1
                            current_body = build_continuation_request(
                                original_body, partial,
                                segment="thinking",
                                partial_reasoning=partial_rz,
                                partial_tool_calls=partial_tcs or None,
                                input_tokens=final_tokens if final_tokens else None,
                                reason="stop",
                            )
                            logger.info(
                                "[%s] PHASE 3: thinking-only terminal stream - "
                                "corrective resend %d (reason=stop, segment=thinking, "
                                "partial_chars=%d, comp_tokens=%s, max_tokens=%d)",
                                session_key, continuation_count,
                                len(partial), _comp_toks,
                                current_body.get("max_tokens", _eff_max_tok),
                            )
                            # Loop back: stream the continuation in real-time
                            continue
                        logger.warning(
                            "[%s] PHASE 3: UNHEALTHY TERMINAL STREAM observed "
                            "(kind=%s) - recovery ladder DISABLED. No corrective "
                            "resend, no flow-preserving fallback. Stream ends with "
                            "received content.",
                            session_key, _exhaust_kind,
                        )
                        break  # other unhealthy kind - log-only, deliver as-is
                    break  # healthy — done (or unhealthy handled above)

                # Bounded continuation: prevent infinite loop on pathological cases
                if continuation_count >= _MAX_CONTINUATIONS:
                    logger.warning(
                        "[%s] PHASE 3: continuation limit reached (%d) - "
                        "delivering best available output",
                        session_key, _MAX_CONTINUATIONS,
                    )
                    break

                # Determine which segment was cut (thinking vs content vs tool_calls)
                _cut_seg = classify_cut_segment(all_lines)
                partial = extract_partial_text(all_lines)
                partial_rz = extract_partial_reasoning(all_lines)
                partial_tcs = extract_partial_tool_calls(all_lines)

                # Degenerate guard: if a TRUNCATION stream produced NO usable
                # partial content, skip dead continuation. Only fires for a
                # truncation reason ("length"); the empty-STOP case (reason=None)
                # never reaches here (it breaks in the reason-is-None block above)
                # and must NOT be skipped here.
                if (
                    reason == "length"
                    and not (partial and partial.strip())
                    and not (partial_rz and partial_rz.strip())
                    and not partial_tcs
                ):
                    logger.warning(
                        "[%s] PHASE 3: truncation detected (reason=%s) but NO "
                        "usable partial content (segment=%s, partial_chars=0) - "
                        "skipping dead continuation, delivering partial as-is",
                        session_key, reason, _cut_seg,
                    )
                    break

                continuation_count += 1
                current_body = build_continuation_request(
                    original_body, partial,
                    segment=_cut_seg,
                    partial_reasoning=partial_rz,
                    partial_tool_calls=partial_tcs or None,
                    input_tokens=final_tokens if final_tokens else None,
                    reason=reason,
                )
                logger.info(
                    "[%s] PHASE 3: continuation %d (reason=%s, segment=%s, "
                    "partial_chars=%d, comp_tokens=%s, max_tokens=%d)",
                    session_key, continuation_count, reason, _cut_seg,
                    len(partial), _comp_toks, current_body.get("max_tokens", _eff_max_tok),
                )
                # Loop back: stream the continuation in real-time

            # Final metrics
            t_vllm_end = time.monotonic()
            gen_time = t_vllm_end - t_vllm_start
            # Separate queue wait from actual vLLM time
            queue_wait = (t_sem_acquired - t_vllm_start) if t_sem_acquired else 0.0
            actual_gen_time = gen_time - queue_wait if t_sem_acquired else gen_time
            actual_ttft = (t_first_token - t_ttft_anchor) if (t_first_token and t_ttft_anchor) else gen_time
            # Extract usage from last chunk that has it
            stream_usage = {}
            for line in reversed(all_lines):
                stripped = line.strip()
                if stripped.startswith("data:") and stripped[5:].strip() != "[DONE]":
                    try:
                        d = json.loads(stripped[6:])
                        if d.get("usage"):
                            stream_usage = d["usage"]
                            break
                    except Exception:
                        pass
            out_tokens = stream_usage.get("completion_tokens", 0)
            # [20261112_1] Real-time 0% cache classifier (stream path, LOG-ONLY).
            try:
                _record_and_classify_zero_cache(stream_usage.get("prompt_tokens", 0), session_key)
            except Exception:
                pass
            speed = out_tokens / actual_gen_time if actual_gen_time > 0 else 0.0
            latency_ms = int((t_vllm_end - t_phase0) * 1000) if t_phase0 else 0

            yield _sse_done()

            status = "ok" if continuation_count == 0 else f"continued_{continuation_count}"
            if deloop_attempts > 0:
                status += f"_deloop_{deloop_attempts}"
            logger.info(
                "[%s] PHASE 3: status=%s | continuations=%d | deloop=%d | out_tokens=%d | queue_wait=%.1fs | ttft=%.2fs | speed=%.1ft/s | latency=%dms",
                session_key, status, continuation_count, deloop_attempts, out_tokens,
                queue_wait, actual_ttft, speed, latency_ms,
            )

            # C2: arm the pending-fork counter (streaming path). VSC_-guarded +
            # flag-guarded internally; no-op for goose / no runSubagent call.
            try:
                observe_runsubagent(session_key, extract_partial_tool_calls(all_lines))
            except Exception as _obs_e:
                logger.warning("[subagent] observe_runsubagent failed (stream): %s", _obs_e)

            # --- Loop Breaker: record this turn's tool calls (20261120_21) ---
            # Proactive detection of repetitive tool-call sequences. VSC_-gated
            # + flag-gated. Failure-safe: a detector error never breaks the
            # request path. The detector state is persisted in _session_state
            # (survives proxy restarts via AsyncStateWriter).
            if LOOP_BREAKER_ENABLED and (is_vsc_key(session_key) or is_goose):  # 20261123_41: Goose sessions also need loop protection
                try:
                    _lb_tcs = extract_partial_tool_calls(all_lines)
                    # Only record turns that actually carry tool calls. A
                    # terminal stop turn (no tool calls) is NOT a tool-call
                    # turn and must NOT reset the streak: recording an empty
                    # fingerprint would break the repetition chain that the
                    # next request's guardrail relies on.
                    # 20261125_47 (L4): completeness gate — _is_evaluable()
                    # is False when the stream was truncated mid-args
                    # (arguments not valid JSON, or wrapper code empty),
                    # so a partial tool call is NOT recorded (no append,
                    # no reset) and the detector's streak state is preserved.
                    if _lb_tcs and _is_evaluable(_lb_tcs):
                        _lb_state = _session_state.get(session_key)
                        if _lb_state is None:
                            _lb_state = {}
                            _session_state[session_key] = _lb_state
                        _lb_det = LoopDetector.from_dict(_lb_state.get("loop_detector"))
                        # RPIC (20261128_8): VSC sensitivity
                        # (min_streak=VSC_MIN_STREAK=3, was 2).
                        if is_vsc_key(session_key):
                            _lb_det.min_streak = VSC_MIN_STREAK
                        # 20261121_36b (Layer 1): wire the turn's visible text
                        # into record_turn so the resume_loop content
                        # fingerprint is computed in production. Previously
                        # the text arg was never passed (dead code): the
                        # stuck-loop family matcher (Layer 2) could never fire.
                        # extract_partial_text is already imported (line 158)
                        # and all_lines is in scope (defined above).
                        # RPIC (20261128_8): feed the real tool-RESULT
                        # signature (the RESULTS of the previous turn's
                        # tool calls, present in this request body) so a
                        # progressing monitored output is seen as progress,
                        # not a loop. Failure-safe: any error -> None.
                        _lb_result_sig = None
                        try:
                            _lb_result_sig = compute_result_sig(body.get('messages', []))
                        except Exception:
                            _lb_result_sig = None
                        _lb_status = _lb_det.record_turn(
                            _lb_tcs, text=extract_partial_text(all_lines),
                            result_sig=_lb_result_sig
                        )
                        _lb_state["loop_detector"] = _lb_det.to_dict()
                        # 20261127_81 (loop-scoped nudge budget): the nudge counter
                        # and terminal flag must have the SAME lifetime as the loop
                        # episode they escalate for. When the loop has BROKEN (the
                        # guardrail's own non-mutating status() says no active loop,
                        # i.e. streak < min_streak), reset the session-scoped nudge
                        # counter and clear the terminal flag so a NEW, unrelated
                        # loop later gets a fresh L1->L2->L3 ladder instead of
                        # inheriting an old, drained budget. Industry circuit-breaker
                        # "reset-on-recovery" pattern. Extracted as the pure helper
                        # _loop_break_budget_reset() so it is unit-testable in
                        # isolation (tests/test_loop_break_loop_scoped.py).
                        _lb_post = _lb_det.status()
                        if _loop_break_budget_reset(_lb_state, _lb_post, _lb_det.min_streak, _lb_det):
                            logger.info(
                                "[%s] PHASE 3: loop-break budget reset "
                                "(loop broken, streak=%d < min_streak=%d)",
                                session_key,
                                int(_lb_post.get("streak", 0)),
                                _lb_det.min_streak,
                            )
                        if _lb_status["suspected_premature_stop"]:
                            _log_structured({
                                "event": "premature_stop_suspected",
                                "session_key": session_key,
                                "streak": _lb_status["streak"],
                                "repetitive_tool": _lb_det.most_common_tool(),
                            })
                            METRICS.inc("ctxgate_premature_stop_suspected_total")
                            logger.warning(
                                "[%s] PHASE 3: PREMATURE-STOP SUSPECTED | streak=%d | "
                                "repetitive_tool=%s",
                                session_key, _lb_status["streak"],
                                _lb_det.most_common_tool(),
                            )
                except Exception as _lb_e:
                    logger.debug(
                        "[%s] PHASE 3: loop-breaker record_turn error "
                        "(non-fatal): %s",
                        session_key, _lb_e,
                    )

            # Fire-and-forget response capture (zero additional latency).
            # Spawns a background task AFTER the response is fully sent.
            if _resp_capture is not None:
                try:
                    _rc_content = extract_partial_text(all_lines)
                    _rc_tcs = extract_partial_tool_calls(all_lines)
                    _rc_fr: str | None = None
                    _last_chunk = parse_last_chunk(all_lines)
                    if _last_chunk:
                        _choices = _last_chunk.get("choices") or []
                        if _choices:
                            _rc_fr = _choices[0].get("finish_reason")
                    # Accumulate SSE frames into raw_response (capped at 256 KB)
                    _RAW_CAP_BYTES = RAW_CAPTURE_CAP_BYTES
                    _raw_text = "".join(_sse_frames)
                    if len(_raw_text.encode("utf-8")) > _RAW_CAP_BYTES:
                        _raw_text = _raw_text[:_RAW_CAP_BYTES] + "\n... [TRUNCATED]"
                    _rc_raw = {"frames": _sse_frames, "raw_sse": _raw_text} if _sse_frames else None
                    asyncio.create_task(
                        _resp_capture.store_response(
                            session_key=session_key,
                            model=body.get("model", ""),
                            status_code=200,
                            finish_reason=_rc_fr,
                            content=_rc_content,
                            tool_calls=_rc_tcs,
                            usage=stream_usage if stream_usage else None,
                            output_tokens=out_tokens,
                            latency_ms=latency_ms,
                            raw_response=_rc_raw,
                        )
                    )
                except Exception as _rc_e:
                    logger.warning("response-capture spawn failed (stream): %s", _rc_e)

        return (None, StreamingResponse(_stream_sse(), media_type="text/event-stream"))
    else:
        body["messages"] = _sanitize_vllm_messages(body.get("messages"))
        assert _vllm_semaphore is not None, "Semaphore not initialized"
        _lease = _VllmSlotLease(_vllm_semaphore)
        await _lease.acquire()
        try:
            for _attempt in range(_max_retries):
                try:
                    async with httpx.AsyncClient(timeout=httpx.Timeout(VLLM_STREAM_TIMEOUT_S)) as client:
                        resp = await client.post(url, json=body)
                        if resp.status_code != 200:
                            if _attempt < _max_retries - 1:
                                logger.warning(
                                    "[%s] vLLM HTTP %d (attempt %d/%d) - retrying",
                                    session_key, resp.status_code, _attempt + 1, _max_retries,
                                )
                                await asyncio.sleep(0.5 * (_attempt + 1))
                                continue
                            return (None, None)
                        return (resp.json(), None)
                except httpx.TransportError as e:
                    if _attempt < _max_retries - 1:
                        _wait = 0.5 * (_attempt + 1)
                        logger.warning(
                            "[%s] vLLM connect failed (attempt %d/%d): %s — retrying in %.1fs",
                            session_key, _attempt + 1, _max_retries, e, _wait,
                        )
                        await asyncio.sleep(_wait)
                    else:
                        logger.error(
                            "[%s] vLLM connect failed after %d attempts: %s",
                            session_key, _max_retries, e,
                        )
                        return (None, None)
        finally:
            _lease.release()


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Section 4.3b: Unified Phase-3 Fallback Pipeline
# ---------------------------------------------------------------------------

def _is_broken_output(
    finish_reason: str | None,
    content,
    reasoning_content: str | None = None,
    completion_tokens: int | None = None,
    max_tokens: int | None = None,
) -> bool:
    """Detect whether a POST-VLLM output is broken and needs fallback resend.

    Returns True when ANY of the following conditions hold:
      - finish_reason is a truncation reason ("length", "model_length")
      - finish_reason is missing/empty AND completion_tokens >= 95% of
        max_tokens (catches the boosted-cap case where the numeric cap
        changed but the finish_reason signal is absent)
      - content is empty/None but reasoning exists (reasoning-only response)
      - content is a structured list with no text blocks (thinking-only)
    """
    if finish_reason in TRUNCATION_FINISH_REASONS:
        return True
    # Token-count cross-check: missing/empty finish_reason + tokens near cap
    if (finish_reason is None or finish_reason == "") and \
       completion_tokens is not None and max_tokens is not None and \
       max_tokens > 0 and \
       completion_tokens >= int(max_tokens * TRUNCATION_DETECT_RATIO):
        return True
    if isinstance(content, str) and not content.strip() and reasoning_content:
        return True
    if content is None and reasoning_content:
        return True
    if isinstance(content, list) and len(content) > 0:
        has_text_block = any(
            isinstance(c, dict) and c.get("type") == "text"
            for c in content
        )
        if not has_text_block:
            return True
    return False


def _build_fallback_messages(
    messages: list[dict],
    max_output: int,
) -> list[dict]:
    """Build the message list for a fallback resend.

    Steps:
      1. Remove the latest (most recent) assistant message (the broken one).
      2. Append a budget-clarifying user message stating the hard token limit.

    This preserves the conversation prefix intact and maintains valid
    role alternation.
    """
    cleaned = list(messages)
    if cleaned and cleaned[-1].get("role") == "assistant":
        cleaned.pop()
    cleaned.append({
        "role": "user",
        "content": (
            f"IMPORTANT BUDGET CONSTRAINT: You have a HARD limit of {max_output} tokens "
            f"for your response. You MUST NOT exceed this limit. "
            f"Produce a complete, self-contained answer that fits entirely within {max_output} tokens. "
            f"Do not truncate. If your answer would be too long, make it more concise while remaining complete."
        ),
    })
    return normalize_system_order(cleaned)


def _context_aware_output_ceiling(input_tokens: int) -> int:
    """The maximum output budget that keeps input+output within MAX_CONTEXT.

    Single source of truth for BOTH the reasoning-budget escalation (D10)
    and the budget-relief max_tokens raise (D11). The input-aware bound
    DOMINATES: we never let output grow so large that input+output exceeds
    the context window, and we always reserve at least SAFETY_MARGIN.
    """
    return max(0, MAX_CONTEXT - input_tokens - SAFETY_MARGIN)


def _escalate_reasoning_budget(max_tokens: int, input_tokens: int) -> int:
    """Raise the resend budget for reasoning-exhaustion, capped by the
    input-aware ceiling so input+output never exceeds MAX_CONTEXT.

    Reasoning models spend their entire max_tokens on chain-of-thought
    before emitting visible content, so a flat-budget resend loops forever.
    Each fallback step raises the budget by 10% until the input-aware
    ceiling is reached. The ceiling is purely input-aware (see
    _context_aware_output_ceiling); there is NO input-ignoring floor, which
    previously let output grow past the context window for large inputs.
    Returns the ceiling when max_tokens is already at/above it.
    """
    ceiling = _context_aware_output_ceiling(input_tokens)
    if max_tokens >= ceiling:
        return ceiling
    return min(int(max_tokens * 1.10), ceiling)


@app.get("/v1/models")
async def list_models(request: Request):
    # Fix 5: auth check
    if not _check_auth(request):
        return JSONResponse(status_code=401, content={
            "error": {"message": "Invalid or missing API key", "type": "auth_error"}
        })
    return {
        "object": "list",
        "data": [
            {
                "id": VLLM_MODEL,
                "object": "model",
                "created": 0,
                "owned_by": "proxyv2",
            }
        ],
    }


_GIT_VERSION: dict | None = None


def _git_version() -> dict:
    """Best-effort, CACHED description of the running code (git rev/branch/subject).

    Exposed via /status so an operator can tell exactly which commit is live
    (e.g. confirm the VSC post-cut fixes are running). Resolves the repo root
    from this file's location, so it works from any checkout/worktree. Runs
    git at most once per process; any failure degrades to an "unknown" marker
    and never raises (status must stay available).
    """
    global _GIT_VERSION
    if _GIT_VERSION is not None:
        return _GIT_VERSION
    info: dict = {"commit": "unknown", "branch": "unknown", "subject": "unknown"}
    try:
        repo = os.path.dirname(os.path.abspath(__file__))
        for cmd, key in (
            ("git rev-parse --short HEAD", "commit"),
            ("git rev-parse --abbrev-ref HEAD", "branch"),
            ("git log -1 --pretty=%s", "subject"),
        ):
            try:
                with os.popen(f"cd {repo} && {cmd} 2>/dev/null", "r", 5) as p:
                    out = (p.read() or "").strip()
                if out:
                    info[key] = out
            except Exception:
                pass
    except Exception:
        pass
    _GIT_VERSION = info
    return info


@app.get("/status")
async def get_status():
    """Return all derived budget values with their calculation formulas."""
    return {
        "source": {
            "provider_json": DEFAULT_PROVIDER_JSON,
            "context_limit": MAX_CONTEXT,
            "max_tokens": MAX_OUTPUT,
        },
        "budgets": {
            "MAX_CONTEXT": MAX_CONTEXT,
            "MAX_OUTPUT": MAX_OUTPUT,
            "SAFETY_MARGIN": SAFETY_MARGIN,
            "MAX_INPUT": CONFIG.max_input,
            "THRESHOLD": CONFIG.threshold,
            "POST_CUT_FLOOR": CONFIG.post_cut_floor,
            "ETL_MAX_OUTPUT": ETL_MAX_OUTPUT,
        },
        "formulas": {
            "MAX_CONTEXT": "context_limit (from provider JSON)",
            "MAX_OUTPUT": "max_tokens (from provider JSON)",
            "SAFETY_MARGIN": "int(MAX_CONTEXT * 0.0075)",
            "MAX_INPUT": "MAX_CONTEXT - SAFETY_MARGIN - MAX_OUTPUT",
            "THRESHOLD": "int(MAX_INPUT * TRIGGER_RATIO)",
            "POST_CUT_FLOOR": POST_CUT_FLOOR_FORMULA,
            "ETL_MAX_OUTPUT": "int(0.1 * MAX_OUTPUT)",
        },
        "runtime": {
            "synthesized_200_total": METRICS.snapshot()[0].get("ctxgate_synthesized_200_total", 0),
            "writer_degraded": get_async_writer().degraded,
        },
        "version": _git_version(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/health")
async def health():
    """Liveness + degraded-awareness. ALWAYS 200 (never 503) so load
    balancers / e2e readiness keep the proxy in rotation; the BODY carries
    the warning when the writer is DEGRADED or the semaphore looks wedged."""
    warnings: list[str] = []
    try:
        w = get_async_writer()
        if w.degraded:
            warnings.append("writer_degraded")
    except Exception:
        pass
    # Advisory wedge heuristic (conservative; warning only, still 200)
    try:
        if _vllm_semaphore is not None and _vllm_semaphore.value <= 0:
            active = len(_vllm_lease_registry)
            if active == 0:
                warnings.append("semaphore_suspected_wedge")
    except Exception:
        pass
    body = {
        "status": "ok" if not warnings else "degraded",
        "warnings": warnings,
        "ts": datetime.now(timezone.utc).isoformat(),
    }
    return JSONResponse(status_code=200, content=body)


@app.get("/metrics")
async def metrics():
    """Operator-facing Prometheus text-format metrics. Never affects
    goose/vLLM traffic."""
    counters, gauges, uptime = METRICS.snapshot()
    lines = ["# ctxgate-proxy metrics (operator-facing; never affects goose/vLLM traffic)"]
    lines.append(f"ctxgate_uptime_seconds {uptime:.1f}")
    for name, val in sorted(counters.items()):
        lines.append(f"# TYPE {name} counter")
        lines.append(f"{name} {val}")
    for name, val in sorted(gauges.items()):
        lines.append(f"# TYPE {name} gauge")
        lines.append(f"{name} {val:.1f}")
    return Response("\n".join(lines) + "\n", media_type="text/plain; version=0.0.4; charset=utf-8")


def _truncation_repair(text: str) -> str | None:
    """Attempt to repair truncated JSON by closing open brackets at the last safe position."""
    in_string = False
    escape_next = False
    depth_stack: list[str] = []
    last_complete_value_pos = -1

    for i, ch in enumerate(text):
        if escape_next:
            escape_next = False
            continue
        if in_string:
            if ch == "\\":
                escape_next = True
            elif ch == '"':
                in_string = False
                last_complete_value_pos = i
            continue
        if ch == '"':
            in_string = True
        elif ch in ("{", "["):
            depth_stack.append(ch)
        elif ch == "}":
            if depth_stack and depth_stack[-1] == "{":
                depth_stack.pop()
            last_complete_value_pos = i
        elif ch == "]":
            if depth_stack and depth_stack[-1] == "[":
                depth_stack.pop()
            last_complete_value_pos = i
        elif ch == "," and depth_stack:
            last_complete_value_pos = i - 1

    if last_complete_value_pos < 0:
        return None

    prefix = text[: last_complete_value_pos + 1].rstrip()
    if prefix.endswith(","):
        prefix = prefix[:-1]

    closers = "".join("}" if b == "{" else "]" for b in reversed(depth_stack))
    candidate = prefix + closers

    try:
        json.loads(candidate)
        return candidate
    except (json.JSONDecodeError, ValueError):
        return None


def _repair_json(raw_bytes: bytes, session_key_hint: str = "pre-session") -> tuple[dict | None, str | None]:
    """Multi-stage JSON repair pipeline.

    Returns (parsed_dict, None) on success or (None, error_message) on failure.
    Stages: standard parse -> json_repair -> manual truncation repair.
    """
    raw_text = raw_bytes.decode("utf-8", errors="replace")

    # Stage 1: Standard JSON parse (fast path for valid JSON)
    try:
        result = json.loads(raw_text)
        if isinstance(result, dict) and "messages" in result:
            return result, None
        return None, "Valid JSON but missing required 'messages' key"
    except (json.JSONDecodeError, UnicodeDecodeError) as e:
        stage1_error = e

    # Stage 2: json_repair library (handles truncated JSON, trailing commas, single quotes, etc.)
    try:
        repaired = json_repair.repair_json(raw_text)
        result = json.loads(repaired)
        if isinstance(result, dict) and "messages" in result:
            logger.warning(
                "[%s] JSON repaired via json_repair | original_error=%s | repaired_len=%d",
                session_key_hint, str(stage1_error), len(repaired),
            )
            return result, None
        return None, "json_repair produced valid JSON but missing required 'messages' key"
    except Exception as e2:
        stage2_error = e2

    # Stage 3: Manual truncation repair (close open brackets at last safe position)
    try:
        candidate = _truncation_repair(raw_text)
        if candidate is not None:
            result = json.loads(candidate)
            if isinstance(result, dict) and "messages" in result:
                logger.warning(
                    "[%s] JSON repaired via truncation | original_error=%s | repaired_len=%d",
                    session_key_hint, str(stage1_error), len(candidate),
                )
                return result, None
    except Exception:
        pass

    # All stages failed
    logger.error(
        "[%s] JSON unrepairable | error=%s | body_preview=%s",
        session_key_hint, str(stage1_error), raw_text[:200],
    )
    return None, f"Unrepairable JSON. Stage1: {stage1_error}. Stage2: {stage2_error}"


# ---------------------------------------------------------------------------
# Canonical current-context snapshot (root-cause fix 20261031_42)
# ---------------------------------------------------------------------------
# SAVE persists the EXACT message array sent to vLLM (self-consistent: every
# tool message is paired with its assistant tool_calls) plus the TRUE
# input-token count of that window. RESTORE reconstructs that window faithfully
# so the Phase-1 gate measures the REAL window size (not "raw history minus an
# accumulated offset"), which removes the offset / orphaned-tool / budget-fit
# compensation waterfall.


# FIX 2 — seam-hardening safety-net threshold. A genuine continuation of the
# same conversation shares an arbitrarily long tail of REAL (non-boilerplate)
# turns (always >= 2), whereas a cross-conversation boilerplate collision
# (e.g. a subagent reusing its parent's key) shares at most the 1-2 leading
# system/environment-info header messages. Requiring a run of >= SEAM_MIN_RUN
# consecutive non-boilerplate matches at the seam is the smallest threshold that
# excludes the boilerplate prefix while accepting any real multi-turn
# continuation. Hardcoded here (vs config.py) to keep the change surface minimal.
SEAM_MIN_RUN: int = 2


OPENING_ANCHOR_DEPTH: int = 1   # the FIRST non-boilerplate message defines identity (first-message-stable)


def _opening_anchor(messages: list[dict]) -> str:
    """Stable, GROWTH-INVARIANT, FIRST-MESSAGE-STABLE identity for a conversation.

    Hashes the FIRST non-boilerplate message (OPENING_ANCHOR_DEPTH = 1),
    skipping the leading system/developer + environment-info prefix via
    _boilerplate_depth. Unlike compute_head_hash (last-10, tail-shifts on
    append), the OPENING of a conversation is stable for its whole life: the
    client resends the same first real message on every turn, and a
    cut/compaction drops the TAIL, never the opening.

    Returns an empty string for empty/all-boilerplate input (caller must
    handle: fall through to legacy Steps 3/4, do NOT force a bootstrap).

    First-message-stable (Revision 3, NEW-1): because the anchor is the hash of
    a SINGLE message (the first non-boilerplate one), it is IDENTICAL on turn 1
    (body = [user prompt]) and on turn 2 (body = [user prompt, assistant reply,
    ...]) and on every later turn — the first real message never changes. This
    is what makes the anchor stable across the 1-to-2 transition, where a
    count-sensitive (depth=2) anchor would yield a 1-msg digest on turn 1 and a
    2-msg digest on turn 2, fail to match, rotate the key, and reproduce the
    original every-message-miss bug.
    """
    bp = _boilerplate_depth(messages)
    body = messages[bp:]
    if not body:
        return ""
    body = body[:OPENING_ANCHOR_DEPTH]
    ids = [message_sha256(m) for m in body]
    anchor = hashlib.sha256("::".join(ids).encode("utf-8")).hexdigest()

    # SESSION-RECOVERY FALLBACK: when the first non-boilerplate message is an
    # ASSISTANT (not a user task), the anchor is derived from a volatile
    # assistant message that Copilot regenerates on every session recovery.
    # This causes the conversation to fragment into multiple session keys
    # (the 7-key bug). In this case, fall back to the NORMALIZED SYSTEM PROMPT
    # (with volatile per-turn UUIDs redacted) as the anchor. The system prompt
    # is a stable structural feature: it is identical across all turns of the
    # same conversation (same workspace) and differs across conversations in
    # different workspaces. The existing _confirm_seam guard prevents
    # false-positive collisions between conversations that share the same
    # system prompt but have different user tasks.
    if first_non_boilerplate_role(messages) == "assistant":
        # ANCHOR CONTINUITY (20261120_12): before degrading to the
        # workspace-level system-prompt anchor, look for the FIRST
        # non-boilerplate USER message anywhere in the body. When a
        # conversation transitions from user-front to assistant-front (a
        # subagent finishes, or a cut removes the leading user message), the
        # first non-boilerplate message becomes an assistant, but the original
        # user task is usually still present later in the history. Recovering
        # the user-message anchor here keeps the anchor CONVERSATION-SPECIFIC
        # (matching the anchor stored when the conversation started) instead of
        # collapsing to a workspace-level system-prompt anchor, which would
        # fragment one conversation into phantom roots.
        for m in messages[bp:]:
            if m.get("role") == "user":
                logger.debug(
                    "opening_anchor: recovered user-message anchor from "
                    "history (assistant-front mode)"
                )
                return hashlib.sha256(
                    message_sha256(m).encode("utf-8")
                ).hexdigest()
        # No user message in the non-boilerplate body — fall through to the
        # system-prompt anchor (last resort, workspace-level).
        # Find the leading system message (idx 0 in all observed VSC cases).
        sys_msg = None
        for m in messages[:bp]:
            if m.get("role") in ("system", "developer"):
                sys_msg = m
                break
        if sys_msg is not None:
            sys_text = sys_msg.get("content") or ""
            if isinstance(sys_text, list):
                sys_text = "\n".join(
                    p.get("text", "") if isinstance(p, dict) else str(p)
                    for p in sys_text
                )
            norm = normalize_system_prompt(sys_text)
            if norm:
                return hashlib.sha256(
                    ("sysprompt::" + norm).encode("utf-8")
                ).hexdigest()
        # No system prompt found (degenerate case) — return the original
        # assistant-based anchor (preserves existing behaviour).
    return anchor


def _is_clean_prefix(snapshot_msgs: list[dict], current_msgs: list[dict]) -> bool:
    """True iff snapshot_msgs is a byte-identical prefix of current_msgs.

    i.e. len(snapshot) <= len(current) and current[:len(snapshot)] equals
    the snapshot message-by-message (compared by stable message_sha256).

    This is the invariant that lets the no-cut case return the raw current
    history as a clean extension of the previous outbound - the single
    strongest guarantee of vLLM prefix-cache continuity. It is O(n) in the
    snapshot length and, unlike a position-blind search for the snapshot's
    tail message, it can never anchor on a duplicate that sits earlier in
    the history (the 20261111_39 prefix-cache-collapse failure mode).
    """
    n = len(snapshot_msgs)
    if n == 0:
        return True
    if n > len(current_msgs):
        return False
    for k in range(n):
        if message_sha256(snapshot_msgs[k]) != message_sha256(current_msgs[k]):
            return False
    return True


def _snapshot_is_genuine_extension(
    snapshot_msgs: list[dict],
    current_msgs: list[dict],
) -> bool:
    """True iff the current history is a GENUINE continuation of the snapshot
    (i.e. it EXTENDS the snapshot), the ONLY case in which a slow-path seam is
    valid. False iff the client SHRANK/refreshed its history (a VSC
    "summarized history" refresh), in which case there is no valid seam and the
    caller must degrade to the raw current history.

    The discriminator is LENGTH, not content:
      * a legitimate continuation (normal growth, an after-cut middle rewrite,
        a trailing proxy-injected addendum, a drifted/truncated tail message)
        always leaves the current history AT LEAST AS LONG AS the snapshot body
        (modulo a small TAIL_DRIFT allowance for a trailing addendum the client
        never sees, or one drifted tail message);
      * a CLIENT REFRESH shrinks the history: the current body is SHORTER than
        the snapshot body by more than TAIL_DRIFT.

    This is deliberately NOT a content/prefix comparison: a proxy CUT rewrites
    the middle of the window, so the snapshot is generally NOT a byte-prefix of
    the next request even for a perfectly healthy Goose Desktop session.
    Comparing content would (incorrectly) reject those legitimate continuations.
    Length is the signal that distinguishes a refresh (shrink) from every
    legitimate continuation (grow/equal).
    """
    if not snapshot_msgs:
        return True
    # Compare the REAL bodies (skip the leading boilerplate prefix that hashes
    # identically across conversations).
    snap_body = snapshot_msgs[_boilerplate_depth(snapshot_msgs):]
    cur_body = current_msgs[_boilerplate_depth(current_msgs):]
    n = len(snap_body)
    # Exclude the proxy-injected addendum (the [CONTEXT RESTORATION] message
    # the client never sees in its next history) from the body length: it is
    # ONE message, so subtract 1 (truncating the list to the addendum index
    # used to collapse n and made the shrink check dead).
    ai = find_addendum_index(snap_body)
    if ai is not None:
        n -= 1  # the addendum is ONE message; exclude it from the body length
    if n == 0:
        return True
    # A bounded allowance for a trailing addendum / one drifted tail message.
    TAIL_DRIFT = 2
    # If the current history is SHORTER than the snapshot body (beyond the
    # tail-drift allowance), the client has SHRUNK/refreshed its history ->
    # NOT a genuine continuation -> no valid seam -> degrade to raw current.
    if len(cur_body) < n - TAIL_DRIFT:
        return False
    # Otherwise the current history extends (or equals) the snapshot body ->
    # a legitimate continuation; let the seam walk proceed.
    return True


def _canonical_window_from_snapshot(
    snapshot_msgs: list[dict],
    current_msgs: list[dict],
) -> list[dict] | None:
    """Reconstruct the canonical window from a saved snapshot + current history.

    The snapshot is the EXACT array sent to vLLM on the last completed
    exchange. It is self-consistent (every tool message is paired with its
    assistant tool_calls), so the reconstructed window is self-consistent too
    -> no orphaned-tool repair, stable prefix fingerprint.

    We find the LAST snapshot message that is still present in the current
    (full-history) list and return snapshot + every current message after
    it (the genuinely-new turns). Walking BACKWARD (rather than anchoring on
    the literal last element) matters because a snapshot may END with a
    proxy-injected message (e.g. the [CONTEXT RESTORATION] addendum after a
    cut) that the client never sees in its next history; the last *shared*
    message is the correct seam.

    Hashing is done LAZILY (fast path checks the last element first) so the
    common case costs a single hash comparison, not O(n*m).

    Degraded cases (never raises):
      - empty/None snapshot            -> the raw current history
      - no snapshot message matches    -> the raw current history
      - post-cut same-conversation (seam walk fails but snapshot is the small
        post-cut window and the current history extends it with a matching
        opening anchor) -> None (caller falls back to seed-replay; prevents the
        full-history infinite re-cut loop)
    """
    if not snapshot_msgs:
        return list(current_msgs)
    if not current_msgs:
        return list(snapshot_msgs)

    # Fast path (POSITION-ANCHORED): the snapshot is the EXACT array sent to
    # vLLM on the last completed exchange. In the common no-cut case the
    # client's current history EXTENDS that snapshot, so the snapshot is a
    # clean byte-prefix of current_msgs and the seam sits at len(snapshot)-1.
    # Verifying the prefix (instead of scanning for the tail message anywhere)
    # keeps the outbound deterministic:
    #   - snapshot is a true prefix  -> return current_msgs (clean extension,
    #     maximal vLLM prefix-cache reuse)
    #   - snapshot is NOT a prefix   -> fall through to the hardened slow path
    #     (a cut/summarization rewrote the window, or the snapshot is stale).
    #
    # Why this replaces the old position-blind scan: the previous code searched
    # for message_sha256(snapshot_msgs[-1]) anywhere in current_msgs and
    # anchored on the FIRST hit. If the snapshot's tail message hash-collides
    # with an EARLIER message in the current history (two identical empty
    # assistant turns, a repeated tool result, ...), the scan anchored on the
    # earlier copy and emitted snapshot + current[i+1:] - a window that
    # DUPLICATES the middle of the conversation. That is not a clean prefix of
    # the previous outbound, so vLLM's block-level KV cache misses (the
    # 20261111_39 one-turn 92%->18% collapse). Anchoring on a verified prefix
    # removes that failure mode entirely while staying O(n).
    if _is_clean_prefix(snapshot_msgs, current_msgs):
        return list(current_msgs)

    # Slow path (HARDENED): walk the snapshot backward to the last message that
    # is still present in the current history (handles a trailing proxy-injected
    # addendum, or a drifted/truncated tail message). Two guards prevent a
    # SHALLOW seam (the subagent-collision bug):
    #   (1) skip the leading boilerplate prefix (system + environment-info),
    #       which hashes identically across DIFFERENT conversations;
    #   (2) require a run of >= SEAM_MIN_RUN consecutive NON-boilerplate
    #       matches ending at the seam, so a lone boilerplate-adjacent match
    #       can never be accepted. The run is counted BACKWARD (into the
    #       shared prefix) so a snapshot that ends with a proxy-injected
    #       addendum (absent from the client history) still anchors correctly.
    snap_bp = _boilerplate_depth(snapshot_msgs)
    cur_bp = _boilerplate_depth(current_msgs)
    for j in range(len(snapshot_msgs) - 1, snap_bp - 1, -1):
        sha_j = message_sha256(snapshot_msgs[j])
        for i, m in enumerate(current_msgs):
            if i < cur_bp:
                continue  # never anchor on the current history's boilerplate
            if message_sha256(m) != sha_j:
                continue
            # Candidate seam at (j, i). Require a consecutive non-boilerplate
            # run of >= SEAM_MIN_RUN shared messages ending here (walk backward
            # into the shared prefix).
            run = 1
            jj, ii = j - 1, i - 1
            while (run < SEAM_MIN_RUN and jj >= snap_bp and ii >= cur_bp
                    and message_sha256(current_msgs[ii]) == message_sha256(snapshot_msgs[jj])):
                run += 1
                jj -= 1
                ii -= 1
            if run >= SEAM_MIN_RUN and _snapshot_is_genuine_extension(
                snapshot_msgs, current_msgs
            ):
                result = list(snapshot_msgs) + current_msgs[i + 1:]
                # [20261113_1] Post-seam addendum safety (success path):
                # if the snapshot had an addendum but the assembled result
                # lost it, restore it at the correct position.
                if find_addendum_index(snapshot_msgs) is not None and find_addendum_index(result) is None:
                    _ai = find_addendum_index(snapshot_msgs)
                    result.insert(
                        find_addendum_insert_index(result),
                        {"role": "user", "content": snapshot_msgs[_ai]["content"]},
                    )
                return result

    # No valid (non-boilerplate, run-confirmed) seam. Two distinct cases:
    #
    # (a) POST-CUT SAME-CONVERSATION (the 20261124_29 infinite-cut bug): the
    #     snapshot is the small post-cut window (e.g. 4 msgs) and the current
    #     history is the full growing history (e.g. 583 msgs). The seam walk
    #     fails because SEAM_MIN_RUN=2 requires 2 consecutive non-boilerplate
    #     matches, but a compressed post-cut snapshot may expose only ONE
    #     matchable message (the task at j==snap_bp). Returning the raw full
    #     history here makes gate = full-history tokens >> threshold, so the
    #     cut re-fires every round (infinite loop). Instead return None so the
    #     caller falls back to: gate = _pre_guard_effective (small) and
    #     messages = _build_no_cut_window() seed-replay (small window from the
    #     tail record's kept_ids). Idempotent, no spurious re-cut.
    #
    # (b) FOREIGN CONVERSATION / VSC REFRESH: the snapshot belongs to a
    #     different conversation (subagent reusing the parent's key) or the
    #     client shrunk/refreshed its history. Degrade to the raw current
    #     history (no snapshot injection).
    #
    # Discriminators: _snapshot_is_genuine_extension (length-based; False for a
    #     VSC shrink) AND _opening_anchor equality (content-based; False for a
    #     foreign conversation). BOTH must indicate "same conversation, current
    #     extends snapshot" for case (a).
    _is_genuine = _snapshot_is_genuine_extension(snapshot_msgs, current_msgs)
    _snap_anchor = _opening_anchor(snapshot_msgs)
    _cur_anchor = _opening_anchor(current_msgs)
    _same_conv = bool(_snap_anchor) and bool(_cur_anchor) and _snap_anchor == _cur_anchor

    if _is_genuine and _same_conv:
        logger.info(
            "_canonical_window_from_snapshot: post-cut same-conversation "
            "(seam walk failed; snapshot=%d msgs, current=%d msgs, "
            "genuine_extension=True, anchor_match=True) -> None "
            "(caller falls back to seed-replay, avoiding full-history re-cut)",
            len(snapshot_msgs), len(current_msgs),
        )
        return None

    # Foreign conversation or VSC refresh: degrade to the raw current history
    # so the client's own context is preserved (no snapshot injection).
    result = list(current_msgs)
    # [20261113_1] Post-seam addendum safety (DEGRADED PATH):
    # If the snapshot had a proxy-injected addendum (from a prior cut) and
    # the client's history doesn't have it (VSC, non-Goose-Desktop clients),
    # re-insert it at position 2 so context restoration is preserved.
    _snap_add_idx = find_addendum_index(snapshot_msgs)
    if _snap_add_idx is not None and find_addendum_index(result) is None:
        result.insert(
            find_addendum_insert_index(result),
            {"role": "user", "content": snapshot_msgs[_snap_add_idx]["content"]},
        )
        logger.warning(
            "_canonical_window_from_snapshot: addendum restored from snapshot "
            "(seam walk failed; snapshot had addendum at index %d)",
            _snap_add_idx,
        )
    return result


def _canonical_window_token_count(window: list[dict]) -> int:
    """True input-token count of a canonical window (gigatoken)."""
    if not window:
        return 0
    return exact_count_messages(window, GIGATOKEN_MODEL)


def _build_no_cut_window(
    messages: list[dict],
    per_message_tokens: list[int],
    summary_offset: int,
    cut_history=None,
) -> list[dict]:
    """Build the effective window for a no-cut request.

    Strategy (SEED REPLAY, prefix-cache preserving):
      1. If the cut-history buffer carries a `tail` record (i.e. a cut has
         happened in this session), reconstruct the window by replaying the
         exact `kept_ids` from that record in their recorded ORDER, then
         appending every message in the current list that is neither in
         kept_ids nor in dropped_ids (the genuinely-new messages).
         This makes the leading token prefix BYTE-IDENTICAL to what the
         cut turn sent to vLLM → prefix cache hits.
      2. Fallback (no tail record yet, or summary_offset <= 0): return the
         full message list unchanged.
      3. If neither kept_ids nor the fallback can produce a protected
         message that used to be in the window, log an ERROR (does not
         raise — the cut's contract is "never raise on normal operation").

    The protected messages (first system wherever it appears, first user
    [the seed], last user) MUST appear in the returned list; this is
    enforced by `_protected_indices` prepending any that the seed replay
    failed to include (e.g. because the operator hand-edited history).
    """
    # Fast path: fresh session, no cut yet.
    if summary_offset <= 0 and cut_history is None:
        return list(messages)

    # --- PRIMARY PATH: seed replay from the last tail record ---
    last_tail = _read_last_tail_record(cut_history) if cut_history else None
    if last_tail:
        kept_ids = list(last_tail.get("kept_ids", []))
        dropped_ids = set(last_tail.get("dropped_ids", []))

        # Index the current message list by SHA256 identity.
        # NOTE: message_sha256 hashes role + content only. Tool_call
        # payloads are not part of the hash; content collisions with
        # identical role are astronomically rare in conversation.
        current_by_id: dict[str, dict] = {}
        for m in messages:
            current_by_id.setdefault(message_sha256(m), m)

        # Replay kept messages IN THE ORDER THEY WERE KEPT.
        # Protected-trio stability fix (H2 drift). A protected message
        # (typically the first system prompt) may have drifted in content
        # since the cut turn, so its current SHA no longer matches its
        # recorded kept_id and the plain lookup would miss it. Rebuild it
        # from the canonical content persisted in the tail record (which
        # carries the original, stable SHA) so the leading token prefix
        # stays byte-identical and the protected contract holds.
        canon_by_sha = {
            message_sha256(m): m
            for m in (last_tail.get("protected_canonical") or {}).values()
        }
        seed = []
        for k in kept_ids:
            if k in current_by_id:
                seed.append(current_by_id[k])
            elif k in canon_by_sha:
                seed.append(canon_by_sha[k])
            # else: truly gone (neither current nor canonical) -> skip

        _n_in = last_tail.get("n_in")
        _last_id = last_tail.get("last_in_id", "")
        _use_pos = (
            isinstance(_n_in, int)
            and 0 < _n_in <= len(messages)
            and message_sha256(messages[_n_in - 1]) == _last_id
        )
        
        # Tiered new-messages extraction:
        #   Tier 1 (fast path): positional slice — byte-identical prefix.
        #   Tier 2 (drift path): positional slice + SHA dedup — handles
        #     the common case where _use_pos fails only because the last
        #     message's SHA drifted (edited in place).
        #   Tier 3 (degraded): pure SHA-set filter — last resort when
        #     _n_in is structurally invalid.
        _kept_set = set(kept_ids)
        if _use_pos:
            # Tier 1: pure positional (preserves prefix cache)
            new_msgs = list(messages[_n_in:])
        elif isinstance(_n_in, int) and 0 < _n_in <= len(messages):
            # Tier 2: positional slice + SHA dedup
            # _n_in is valid as an index; only the last-ID check failed.
            # Slice from _n_in and remove any message whose SHA is in
            # kept_ids (genuinely old, resent by client) or dropped_ids.
            new_msgs = [
                m for m in messages[_n_in:]
                if message_sha256(m) not in _kept_set
                and message_sha256(m) not in dropped_ids
            ]
            logger.debug(
                "_build_no_cut_window: tier-2 positional slice "
                "(n_in=%d, last_id mismatch: expected %s, got %s); "
                "%d new msg(s) after dedup.",
                _n_in, _last_id[:16],
                message_sha256(messages[_n_in - 1])[:16],
                len(new_msgs),
            )
        else:
            # Tier 3: pure SHA filter (structural divergence)
            new_msgs = [
                m for m in messages
                if message_sha256(m) not in _kept_set
                and message_sha256(m) not in dropped_ids
            ]

        # Replay the Phase-2 addendum (if the cut turn wrote one) BETWEEN the
        # seed and the new messages. This makes the leading token prefix
        # byte-identical to the cut turn's vLLM input, so vLLM's prefix cache
        # hits on every no-cut turn between cuts. A subsequent cut overwrites
        # the tail record with a fresh addendum; the previous addendum is
        # therefore removed from the window on the turn of the next cut.
        addendum_text = last_tail.get("addendum")
        addendum_msg = (
            {"role": "user", "content": addendum_text}
            if addendum_text else None
        )
        result = list(seed) + list(new_msgs)
        if addendum_msg:
            # Insert the addendum at the SAME position as the cut turn
            # (find_addendum_insert_index = boilerplate_depth + 1).
            # This keeps the leading token prefix byte-identical across
            # the cut → post-cut transition → vLLM prefix cache hits.
            result.insert(find_addendum_insert_index(result), addendum_msg)

        # Defence: protected-trio verification.
        protected = _protected_indices(messages)
        # Count-aware: track how many times each SHA appears in result.
        # Catches the duplicate-collapse case where a twin satisfies the
        # set-membership check but the original slot is empty.
        from collections import Counter
        result_sha_counts = Counter(message_sha256(m) for m in result)
        canon_pc = last_tail.get("protected_canonical") or {}
        missing = []
        for i in protected:
            if str(i) in canon_pc:
                _exp_sha = message_sha256(canon_pc[str(i)])
            else:
                _exp_sha = message_sha256(messages[i])
            # Require at least 1 occurrence (N=1 for distinct protected msgs).
            # If multiple protected msgs share a SHA (astronomically rare),
            # we'd need count >= multiplicity; for now 1 suffices.
            if result_sha_counts.get(_exp_sha, 0) < 1:
                missing.append(i)
        if missing:
            # Repair: INSERT at the correct position (not prepend).
            # Use the CANONICAL content (from protected_canonical) when
            # available; fall back to the current message.
            for i in sorted(missing, reverse=True):  # reverse = stable indices
                if str(i) in canon_pc:
                    _repair_msg = canon_pc[str(i)]
                else:
                    _repair_msg = messages[i]
                # Insert at position min(i, len(result)) to preserve
                # relative ordering. For the first system (i=0) this is
                # equivalent to prepend. For the last user (i=N-1) this
                # places it near the end of the seed.
                insert_at = min(i, len(result))
                result.insert(insert_at, _repair_msg)
            logger.error(
                "_build_no_cut_window: PROTECTED CONTRACT — %d protected "
                "message(s) missing from result (indices %s); inserted at "
                "canonical positions. Prefix cache WILL miss this turn.",
                len(missing), sorted(missing),
            )

        return result

    # --- FALLBACK: no tail record → full list (safe, may cost 1 turn of cache) ---
    return list(messages)


async def _persist_cut_and_advance(
    *,
    session_key: str,
    messages: list,
    summary,
    new_summary_offset: int,
    cut_offset: int,
    cut_tokens: int,
    addendum_tokens: int,
    total_tokens: int,
    effective_tokens: int,
    wm_entry,
) -> bool:
    """Persist a cut's CurrentState and advance its cut-state + watermark.

    This is the single production code path that:
      1. Applies the compensating de-duplication guard (skip re-persistence when
         this exact logical cut is already committed).
      2. The CurrentState is durably committed via store_current_state()
         (called inside _summarize_v2_delta during PHASE 1.2).
      3. Advances the durable cut-state columns (update_cut_state_after_cut).
      4. Persists the watermark (head_hash + summary_offset) via the async writer.

    Invariant enforced: a cut is NEVER consumed (offset/watermark advanced)
    without the CurrentState being committed. The two failure domains
    (cut-state write vs watermark write) are decoupled so a cut-state-write
    failure cannot drop the watermark that makes restore_decision() return KEEP
    on the next request (preventing a spurious re-cut of an already-committed
    cut).

    Returns True if the state is durably committed (freshly saved or
    already committed), False otherwise.
    """
    # Tracks whether this cut's CurrentState is durably committed to the DB.
    _summary_persisted = False
    # Tracks whether this exact cut was ALREADY committed on a prior call
    # (de-dup guard: same head_hash + offset already in the watermark).
    _already_committed = False

    if summary is not None and summary.success_count > 0:
        # Compensating de-dup guard (orchestration layer):
        # if this exact logical cut was ALREADY committed --
        # the incoming message head_hash matches the stored watermark head_hash
        # AND the stored summary_offset is already at/past this cut's dropped
        # tokens -- then the CurrentState is already durable. Skip
        # re-persisting. Distinct cuts are never affected: they
        # carry a different head_hash (different message tail) and/or a higher
        # offset.
        _incoming_head = compute_head_hash(messages)
        _already_committed = (
            wm_entry is not None
            and wm_entry.head_hash is not None
            and wm_entry.head_hash == _incoming_head
            and wm_entry.summary_offset >= new_summary_offset
        )
        if _already_committed:
            logger.info(
                "[%s] PHASE 1.2: cut already committed (head_hash match, stored offset %d >= new %d) -- skipping re-persistence",
                session_key, wm_entry.summary_offset, new_summary_offset,
            )
            # The CurrentState is already durable in the DB.
            _summary_persisted = True
            _already_committed = True
        else:
            # The CurrentState is durably committed via store_current_state()
            # (called inside _summarize_v2_delta during PHASE 1.2).
            _summary_persisted = True

    # Advance cut state ONLY when the summarization succeeded AND the
    # CurrentState is durably committed. If the state store failed the cut
    # must NOT be consumed (offset/watermark stay put so the next request
    # can re-cut and re-persist).
    if (
        summary is not None
        and summary.success_count > 0
        and _summary_persisted
        and not _already_committed
    ):
        # (1) Advance the durable cut-state columns. A failure here is isolated:
        # it must NOT suppress the watermark below.
        try:
            await update_cut_state_after_cut(
                session_key=session_key,
                cut_offset=cut_offset,
                cut_tokens=cut_tokens,
                summary_offset=new_summary_offset,
            )
        except Exception as e:
            logger.warning("Failed to update cut state after cut: %s", e)
        # (2) Persist the watermark in its OWN try/except. The watermark
        # (head_hash + summary_offset) is what makes restore_decision() return
        # KEEP on the next request and thus prevents a spurious re-cut of an
        # already-committed cut. enqueue() updates the L1 cache synchronously,
        # so the guard is active immediately even if the background DB flush is
        # delayed. Decoupling the two failure domains means a cut-state-write
        # failure can no longer drop the watermark.
        try:
            _aw = get_async_writer()
            _aw.enqueue(session_key, {
                "watermark_total": len(messages),
                "head_hash": compute_head_hash(messages),
                "seq": (wm_entry.seq + 1) if wm_entry else 1,
                "summary_offset": new_summary_offset,
                "addendum_tokens": addendum_tokens,
                "total_tokens": total_tokens,
                "effective_tokens": effective_tokens,
                "max_msg_count": max(len(messages), wm_entry.max_msg_count if wm_entry else 0),
                # Stable conversation identity: persist the conversation_key
                # (== session_key) alongside the tail head_hash so cuts/addenda
                # key off ONE stable id per real conversation. Self-consistent for
                # every client class (goose/ext/agent); additive, non-breaking.
                "conversation_key": session_key,
            })
        except Exception as e:
            logger.warning("Failed to persist watermark after cut: %s", e)

    return _summary_persisted


async def _resolve_v2_state_card_state(
    session_key: str,
    just_store_failed: bool = False,
):
    """P1#2 (20261122_30): resolve which CurrentState to render a V2 state
    card from during PHASE 2.

    Normal path: load the persisted CurrentState and return it (or None).

    Store-failure path (just_store_failed=True): THIS cut's store_current_state()
    raised, so the merged CurrentState was NOT persisted. We must NOT render a
    fresh card from a state no future cut can load. Instead:
      - if a last-good stored state exists (from a prior cut) -> return it;
      - if none exists (e.g. a first cut whose store failed) -> return None so
        the caller falls back to the legacy addendum.

    The request is never dropped: a None result simply routes to the legacy
    addendum path. This function NEVER raises.
    """
    try:
        from proxyv2.db.persist import load_current_state
        state = await load_current_state(session_key)
    except Exception:
        logger.warning(
            "[%s] PHASE 2 (V2): load_current_state failed; "
            "falling back to legacy addendum", session_key, exc_info=True,
        )
        return None

    if just_store_failed:
        if state is None:
            logger.warning(
                "[%s] PHASE 2 (V2): store_current_state FAILED on this cut and "
                "no last-good stored state to replay -> using legacy addendum",
                session_key,
            )
            return None
        logger.warning(
            "[%s] PHASE 2 (V2): store_current_state FAILED on this cut -> "
            "replaying last-good stored state (version=%d) instead of a fresh "
            "card from the unpersisted state",
            session_key, state.state_version,
        )
        return state

    return state


@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    start_time = time.time()
    t_phase0_mono = time.monotonic()
    METRICS.inc("ctxgate_requests_total")

    # Fix 5: auth check
    if not _check_auth(request):
        logger.error("Auth failed on /v1/chat/completions; returning masked empty 200")
        _b, _ = _repair_json(await request.body())
        return _empty_completion_response(bool(_b and _b.get("stream", False)))

    _sk_hint = (
        request.headers.get("agent-session-id")
        or request.headers.get("X-Session-ID")
        or f"guest_{uuid.uuid4().hex[:8]}"
    )
    raw_body = await request.body()
    body, repair_error = _repair_json(raw_body, session_key_hint=_sk_hint)
    if body is None:
        # Principle 1: the agent must never see an error. When the body cannot
        # be parsed into a dict carrying `messages`, synthesize the same minimal
        # 200 chat.completion that every other unrecoverable failure path uses.
        # Do not add fields, do not add a "please retry" message, do not branch
        # on the reason.
        logger.error(
            "[%s] Request body unparseable; synthesizing masked 200. reason=%s",
            _sk_hint, repair_error,
        )
        _log_structured({
            "ts": datetime.now(timezone.utc).isoformat(),
            "session_key": _sk_hint,
            "model": VLLM_MODEL,
            "status": 200,
            "synthesized": True,
            "upstream_error": "invalid_request_body",
            "repair_error": repair_error,
        })
        METRICS.inc("ctxgate_synthesized_200_total")
        return JSONResponse(
            status_code=200,
            content={
                "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": VLLM_MODEL,
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": ""},
                    "finish_reason": "stop",
                }],
                "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
            },
        )
    model_in = body.get("model", VLLM_MODEL)
    messages = body.get("messages", [])
    # Session key resolution (GOLD-STANDARD Goose path preserved: an
    # agent-session-id header yields the key VERBATIM and never touches the
    # VSC_ _resolve_guest_session_key logic). See _resolve_session_key.
    session_key, _is_goose = await _resolve_session_key(request, body, messages)

    # Legacy new-conversation detection (safety net for edge cases where
    # the interaction-id resolver didn't catch a window switch).
    if (
        GUEST_NEW_CONV_DETECT
        and session_key.startswith("VSC_")          # ALREADY present
        and not _is_scoped_request(session_key)     # C5: skip scoped requests
        and session_key not in _vsc_continuation_keys  # 20261122_43: skip detected continuations
        and _detect_new_conversation(session_key, messages, GUEST_TOL_RATIO)
    ):
        old_key = session_key
        _iid = request.headers.get("x-interaction-id")
        if _iid:
            session_key = f"VSC_{datetime.now().strftime('%Y%m%d')}_{_iid[:12]}"
        else:
            session_key = f"VSC_{await _generate_session_key()}"
        logger.info(
            "[%s] NEW-CONV-DETECT: minted %s (was %s) | msgs=%d",
            session_key, session_key, old_key, len(messages),
        )
        _trigger_new_session_reset(old_key)
    # F6: Parse optional X-Client-Capabilities header (purely additive).
    # Absent header → defaults match today's implicit behaviour exactly.
    _caps_raw = request.headers.get("X-Client-Capabilities", "")
    _ua = request.headers.get("User-Agent", "")
    client_caps = _parse_client_capabilities(_caps_raw, _ua)
    # F7: Detect a CLIENT-MANAGED compaction prompt (e.g. VS Code Copilot
    # agent's auto-compact). Computed ONCE here (after PHASE 0 intake, before
    # PHASE 1) so the cut decision below can defer to the client. When True,
    # the proxy skips its own PHASE 1 cut + PHASE 1.2 summarization + addendum
    # injection for THIS request and passes the messages through unchanged,
    # removing the second/conflicting summarization signal that stalls the
    # client's compact. Gated by CLIENT_COMPACT_DETECT (default True).
    client_compact = bool(CLIENT_COMPACT_DETECT) and _detect_client_compact(messages)
    logger.info(
        "[%s] CLIENT-CAPS: keepalive=%s dedup_aware=%s streaming=%s idempotent_retry=%s (header=%r)",
        session_key,
        client_caps["keepalive"],
        client_caps["dedup_aware"],
        client_caps["streaming"],
        client_caps["idempotent_retry"],
        _caps_raw,
    )
    # G8: record last access so idle-session eviction (TTL + resident cap) can
    # drop only sessions untouched for > _SESSION_TTL_S. Active sessions survive.
    _session_last_access[session_key] = time.monotonic()
    task_id = body.get("task_id", "")
    stream = bool(body.get("stream", False))
    request_id = uuid.uuid4().hex[:24]
    # P6: serialize per-session state access (defense-in-depth)
    _lk = await _session_locks.acquire(session_key)
    _released = False  # F1: safety-net flag for idempotent lock release
    _owner = True  # F3: who owns lock release (handler vs stream-gen)
    _q = None  # F3: result queue (set for streaming requests)

    # ------------------------------------------------------------------
    # F5: Near-duplicate request coalescing
    # Detect timeout-retries (e.g. VS Code autopilot) that arrive within
    # DEDUP_WINDOW_S of an in-flight original. The follower is coalesced
    # (lightweight SSE/JSON ack) instead of burning a full pipeline pass.
    # Safety: a genuinely new Goose turn always has a different
    # last-user-message hash → never merged.
    # ------------------------------------------------------------------
    _msg_count = len(messages)
    _head_hash = _compute_head_hash(messages, _msg_count)
    _last_user_hash = _compute_last_user_hash(messages)
    # F6: Only coalesce for dedup-aware clients. Non-dedup-aware clients
    # (all current Goose / VS Code clients with no capability header) get
    # exactly today's pre-F5 behaviour: no coalescing.
    if client_caps["dedup_aware"] and _is_duplicate(session_key, _msg_count, _head_hash, _last_user_hash):
        _age = time.monotonic() - _inflight[session_key][0]
        logger.info(
            "[%s] DEDUP: coalescing near-duplicate (count=%d vs %d, age=%.1fs)",
            session_key, _msg_count, _inflight[session_key][1], _age,
        )
        # Remove the entry so a third identical request won't also coalesce.
        del _inflight[session_key]
        # Release the lock early — no pipeline to run.
        _session_locks.release(session_key, _lk)
        _released = True
        if stream:
            async def _dedup_stream():
                yield ": dedup-coalesced\n\n"
                yield _sse_done()
            return StreamingResponse(
                _dedup_stream(),
                media_type="text/event-stream",
                headers={"Cache-Control": "no-cache", "X-Dedup": "coalesced"},
            )
        else:
            return JSONResponse(
                status_code=200,
                content={
                    "status": "dedup_coalesced",
                    "message": "Request recognized as duplicate; original in flight",
                },
                headers={"X-Dedup": "coalesced"},
            )
    # Not a duplicate (or dedup disabled) → register this request as in-flight.
    _inflight_ts = time.monotonic()
    if client_caps["dedup_aware"]:
        _inflight[session_key] = (_inflight_ts, _msg_count, _head_hash, _last_user_hash)

    try:

        # F3: heavy pipeline in a nested closure (keeps the Bible builder and
        # async token-count calls lexically inside chat_completions for structural tests).
        async def _pipeline_bg():
            nonlocal _released
            # Safe defaults (prevent NameError on early crash)
            vllm_response = None
            sse_stream = None
            usage = None
            t_vllm_call_start = 0.0
            t_vllm_call_end = 0.0
            bible = None
            cut_result = None
            final_messages = []
            validation = None
            tools_tokens = 0
            _fresh_input_tokens = 0
            final_tokens = 0
            enrichment_tokens = 0
            vllm_body = {}
            bible_info = {}
            cut_status = {}

            def _mk_result():
                return {
                    "vllm_response": vllm_response,
                    "sse_stream": sse_stream,
                    "final_tokens": final_tokens,
                    "enrichment_tokens": enrichment_tokens,
                    "bible": bible,
                    "cut_result": cut_result,
                    "final_messages": final_messages,
                    "validation": validation,
                    "tools_tokens": tools_tokens,
                    "_fresh_input_tokens": _fresh_input_tokens,
                    "t_vllm_call_start": t_vllm_call_start,
                    "t_vllm_call_end": t_vllm_call_end,
                    "usage": usage,
                    "bible_info": bible_info,
                    "cut_status": cut_status,
                    "vllm_body": vllm_body,
                }

            begin_request_scope(session_key)
            try:
                # Restore the cut-history buffer from PostgreSQL before Phase 0.
                # On the first request after a proxy restart, _session_buffers is
                # empty; without this restore, _build_no_cut_window cannot replay
                # the last tail record and falls back to the full client history,
                # causing a prefix-cache miss and loss of the addendum for one turn.
                #
                # Predicate is the key-presence check alone. The empty-buffer case
                # (never-cut session) is registered here too, so that on subsequent
                # requests in the same process the DB is not queried again.
                # Hot path: _session_buffers already populated → single dict lookup,
                # no DB read. Cold path: one SELECT per session, once per process
                # lifetime.
                if session_key not in _session_buffers:
                    if _session_store is not None:
                        try:
                            _db_row = await _session_store.load_session(session_key)
                            if _db_row is not None and _db_row.get("buffer_data") is not None:
                                _session_buffers[session_key] = _deserialize_buffer(
                                    _db_row["buffer_data"]
                                )
                            else:
                                # No row or no buffer_data: register an empty buffer so
                                # subsequent requests for this session skip the DB.
                                from proxyv2.vendor.chunkedbuffer import Buffer
                                _session_buffers[session_key] = Buffer()
                            # Restore the canonical current-context snapshot
                            # (root-cause fix 20261031_42) into the in-memory L1
                            # state so the Phase-1 gate can measure the TRUE window
                            # size on the first request after a restart.
                            if _db_row is not None and session_key not in _session_state:
                                _session_state[session_key] = _db_row["state"]
                        except Exception as _e:
                            logger.debug(
                                "Pre-Phase-0 buffer restore failed for %s: %s",
                                session_key, _e,
                            )

                # Phase 0: build the Bible (gigatoken + rolling-hash + chunkedbuffer).
                cut_history = _get_buffer(session_key)
                tools_tokens = await async_exact_count_string(json.dumps(body["tools"]), GIGATOKEN_MODEL) if body.get("tools") else 0
                # Set injected_overhead=tools_tokens so that bible.threshold =
                # THRESHOLD - tools_tokens. The Phase-1 cut gate is a MESSAGES-ONLY
                # token count, while THRESHOLD is a budget for the TRUE input the
                # model sees (messages + tool schemas). Subtracting the measured
                # overhead makes "gate > threshold" equivalent to
                # "true input (msgs + tools) > base", so requests whose true
                # input exceeds the budget are cut correctly.
                cfg = dataclasses.replace(CONFIG, injected_overhead=tools_tokens)
                bible = build_bible(
                    messages,
                    config=cfg,
                    session_key=session_key,
                    task_id=task_id,
                    model=GIGATOKEN_MODEL,
                    cut_history=cut_history,
                )
                logger.info(
                    "[%s] PHASE 0: intake complete | messages=%d | msg_tokens=%d | tools_tokens=%d",
                    session_key, len(messages), bible.total_tokens, tools_tokens,
                )

                # Durable TODO list (20261120_21): extract the agent's latest
                # TODO/task list from the message array and persist it into the
                # session_state JSONB (key "todo_list") on EVERY request so it
                # survives context compaction. VSC_-gated, config-flagged, and
                # failure-safe: a failure here must never break the request path.
                # The state dict is the same one _update_session_state() later
                # serializes to JSONB via AsyncStateWriter, so no migration is
                # needed and the list is durably committed in the same flush.
                if TODO_PERSIST_ENABLED and (is_vsc_key(session_key) or _is_goose_key(session_key)):
                    try:
                        _todos = extract_todo_list(messages)
                        if _todos:
                            _st = _session_state.get(session_key)
                            if _st is None:
                                _st = normalize_state({})
                                _session_state[session_key] = _st
                            persist_todo_list(session_key, _st, _todos)
                            logger.debug(
                                "[%s] TODO persist: %d items (%d completed)",
                                session_key, len(_todos),
                                sum(1 for t in _todos if t.get("status") == "completed"),
                            )
                    except Exception as _todo_e:
                        logger.debug("TODO persist failed for %s: %s", session_key, _todo_e)

                # Gated, non-blocking request capture (fire-and-forget).
                # Zero overhead when REQUEST_CAPTURE is False.
                if REQUEST_CAPTURE and _req_capture is not None:
                    # Defensive: hash helpers must never break the capture spawn.
                    try:
                        _hh = compute_head_hash(messages)
                    except Exception:
                        _hh = ""
                    try:
                        _pf = _compute_prefix_fingerprint(messages, len(messages))
                    except Exception:
                        _pf = ""
                    try:
                        logger.info("request-capture: spawning task for %s", session_key)
                        asyncio.ensure_future(
                            _req_capture.capture_request(
                                session_key=session_key,
                                is_goose=_is_goose,
                                method=request.method,
                                path=str(request.url.path),
                                model=model_in,
                                user_agent=request.headers.get("User-Agent", ""),
                                msg_count=len(messages),
                                msg_tokens=bible.total_tokens,
                                tools_tokens=tools_tokens,
                                headers=dict(request.headers),
                                body=body,
                                head_hash=_hh,
                                prefix_fp=_pf,
                            )
                        )
                    except Exception as _cap_e:
                        logger.warning("request-capture spawn failed: %s", _cap_e)

                # Phase 1: precise cut if over threshold.
                cut_result = None
                _needs_enhancement = False
                prior_state = await load_cut_state(session_key)

                # --- Watermark-based restore guard (replaces buggy last_cut_offset check) ---
                # O(1) L1 cache lookup; zero DB calls on the hot path.
                _l1 = get_l1_cache()
                _wm_entry = _l1.get(session_key)

                # Smart restart detection: O(1) in-memory set lookup.
                # True only on the FIRST request for this session in THIS process.
                # After the first round, the key is added to _seen_this_process and
                # all subsequent rounds are steady-state (no "RESTORE" log spam).
                # Works correctly whether or not the L1 cache was preloaded at boot.
                _is_cold_restore = session_key not in _seen_this_process

                # Cold cache miss (right after restart, L1 not preloaded): load from DB ONCE
                if _wm_entry is None:
                    try:
                        _wm_row = await load_watermark(session_key)
                        if _wm_row is not None:
                            _wm_entry = WatermarkEntry(
                                session_key=session_key,
                                watermark_total=_wm_row["watermark_total"],
                                head_hash=_wm_row["head_hash"],
                                seq=_wm_row["seq"],
                                summary_offset=_wm_row["summary_offset"],
                                total_tokens=_wm_row.get("total_tokens", 0),
                                effective_tokens=_wm_row.get("effective_tokens", 0),
                                addendum_tokens=_wm_row.get("addendum_tokens", 0),
                                restored=_wm_row.get("restored", False),
                                max_msg_count=_wm_row.get("max_msg_count", 0),
                            )
                            _l1.set(_wm_entry)
                    except Exception as _e:
                        logger.debug("Watermark DB load failed for %s: %s", session_key, _e)

                _decision = restore_decision(messages, _wm_entry)
                _pre_guard_action = _decision.action

                # 20261121_36 (Fix 1a): post-client-compact detection.
                # When a VSC client compacts its own context, the next request
                # arrives with (a) a message list shrunk by >30% vs the stored
                # watermark and (b) a last user message carrying the
                # compact-restoration preamble ("some of the conversation
                # history has been summarized"). Flag the session so Phase 2
                # can inject a ONE-SHOT hint telling the model NOT to re-read
                # state files (the classic post-compact resume loop). VSC-gated:
                # goose-desktop keys (YYYYMMDD_NN) are structurally excluded and
                # the gold-standard pipeline is untouched.
                if is_vsc_key(session_key):
                    _prev_wm_total = _wm_entry.watermark_total if _wm_entry else 0
                    if _is_post_client_compact(messages, _prev_wm_total):
                        _st = _session_state.get(session_key)
                        if _st is None:
                            _st = normalize_state({})
                            _session_state[session_key] = _st
                        _st["post_client_compact"] = True
                        logger.info(
                            "[%s] POST-CLIENT-COMPACT DETECTED: msgs=%d < prev=%d*0.7, preamble found",
                            session_key, len(messages), _prev_wm_total,
                        )

                # [20261112_1] Watermark restore-mismatch guard (LOG-ONLY).
                # Only meaningful on cold restore (first request after restart).
                # On warm requests the watermark lags by 2-5 msgs (async write),
                # so a delta is expected and not a mismatch.
                if _is_cold_restore:
                    try:
                        _check_watermark_mismatch(_wm_entry, messages, session_key)
                    except Exception:
                        pass

                # FIX (20261105_90): Phase 3 must NEVER reduce historical messages
                # (KV prefix cache preservation). SOFT/HARD_TRUNCATE are forced to
                # KEEP with summary_offset=0; only a broken current-round assistant
                # message may be removed (handled by the continuation/fallback
                # builders, not here).
                _decision = _phase3_preserve_history(_decision, _wm_entry)

                # Mark this session as seen in THIS process (O(1) set.add).
                # After this point, all subsequent rounds are steady-state.
                _seen_this_process.add(session_key)

                # Read persisted state (the ONLY things we read from storage).
                # These are the minimal stable values that survive across requests.
                addendum_prev = _wm_entry.addendum_tokens if _wm_entry else 0

                # [20261125_43] Option A: measure the canonical window at RESTORE time
                # so effective_tokens matches PHASE 1 (gate + tools_tokens) from the
                # first write. Falls back to the legacy arithmetic formula when no
                # snapshot is available (legacy sessions without a stored snapshot).
                _restore_canon_win = None
                _prev_state = _session_state.get(session_key)
                if isinstance(_prev_state, dict) and _prev_state.get("last_messages"):
                    _restore_canon_win = _canonical_window_from_snapshot(
                        _prev_state["last_messages"], messages
                    )
                _restore_canon_tokens = (
                    _canonical_window_token_count(_restore_canon_win)
                    if _restore_canon_win is not None
                    else None
                )

                if _decision.action == RestoreAction.HARD_TRUNCATE:
                    # No longer a destructive reset. Clamp offset to available messages.
                    # Phase 1 will make the actual cut decision.
                    clamped_offset = min(_wm_entry.summary_offset, bible.total_tokens) if _wm_entry else 0
                    summary_offset = clamped_offset
                    # 20261121_36 (Fix 2): token-accounting sync. When the
                    # shrinkage is a CLIENT compaction (VSC session whose last
                    # user message carries the compact-restoration preamble),
                    # the stored summary_offset refers to a history the client
                    # just discarded — clamping it keeps a STALE offset that
                    # desyncs scs_effective_tokens from reality. Reset to 0
                    # instead; the next no-cut persist writes a fresh
                    # effective_tokens. VSC-gated: goose-desktop (monotonic,
                    # append-only) never enters this branch and keeps the
                    # existing clamp behavior byte-for-byte.
                    if is_vsc_key(session_key):
                        _preamble_last_user = None
                        for _m in reversed(messages):
                            if _m.get("role") == "user":
                                _preamble_last_user = _m
                                break
                        if _preamble_last_user is not None and _COMPACT_RESTORATION_PREAMBLE in _message_text(_preamble_last_user.get("content")):
                            _old_offset = summary_offset
                            summary_offset = 0
                            logger.info(
                                "[%s] TOKEN-ACCOUNTING RESET: client compaction detected, "
                                "summary_offset reset to 0 (was %d)",
                                session_key, _old_offset,
                            )
                    addendum_tokens = addendum_prev if clamped_offset > 0 else 0
                    if _restore_canon_tokens is not None:
                        # Measured canonical window + tools == PHASE 1 (gate + tools_tokens)
                        effective_tokens = _restore_canon_tokens + tools_tokens
                    else:
                        # Fallback: legacy arithmetic (no snapshot available)
                        effective_tokens = bible.total_tokens - summary_offset + addendum_tokens
                    logger.warning(
                        "[%s] RESTORE (CLAMP): %d msgs vs watermark=%d — offset clamped to %d, addendum=%d preserved.",
                        session_key, len(messages), _wm_entry.watermark_total if _wm_entry else 0,
                        summary_offset, addendum_tokens,
                    )
                    _clamp_fields = {
                        "watermark_total": _decision.new_watermark,
                        "head_hash": _decision.new_head_hash,
                        "seq": _decision.new_seq,
                        "summary_offset": summary_offset,
                        "addendum_tokens": addendum_tokens,
                        "total_tokens": bible.total_tokens,
                        "effective_tokens": effective_tokens,
                    }
                    if _is_cold_restore:
                        _clamp_fields["restored"] = True
                    _aw = get_async_writer()
                    _aw.enqueue(session_key, _clamp_fields)
                elif _decision.action == RestoreAction.SOFT_TRUNCATE:
                    logger.warning(
                        "[%s] SOFT TRUNCATE: %d msgs now vs watermark=%d (within tolerance) — preserving offset.",
                        session_key, len(messages), _wm_entry.watermark_total,
                    )
                    summary_offset = _decision.effective_summary_offset
                    addendum_tokens = addendum_prev
                    # Derive effective FRESH from current total (NOT from stale cache)
                    if _restore_canon_tokens is not None:
                        # Measured canonical window + tools == PHASE 1 (gate + tools_tokens)
                        effective_tokens = _restore_canon_tokens + tools_tokens
                    else:
                        # Fallback: legacy arithmetic (no snapshot available)
                        effective_tokens = bible.total_tokens - summary_offset + addendum_tokens
                    if _is_cold_restore:
                        logger.info(
                            "[%s] RESTORE (SOFT): restored total_tokens=%d, effective_tokens=%d",
                            session_key, bible.total_tokens, effective_tokens,
                        )
                    else:
                        logger.debug(
                            "[%s] SOFT_TRUNCATE: total_tokens=%d, effective_tokens=%d",
                            session_key, bible.total_tokens, effective_tokens,
                        )
                    _soft_fields = {
                        "watermark_total": _decision.new_watermark,
                        "addendum_tokens": addendum_tokens,
                        "total_tokens": bible.total_tokens,
                        "effective_tokens": effective_tokens,
                    }
                    if _is_cold_restore:
                        _soft_fields["restored"] = True
                    _aw = get_async_writer()
                    _aw.enqueue(session_key, _soft_fields)
                elif _decision.action == RestoreAction.APPEND:
                    summary_offset = _decision.effective_summary_offset
                    addendum_tokens = addendum_prev
                    # Derive effective FRESH from current total (NOT from stale cache)
                    if _restore_canon_tokens is not None:
                        # Measured canonical window + tools == PHASE 1 (gate + tools_tokens)
                        effective_tokens = _restore_canon_tokens + tools_tokens
                    else:
                        # Fallback: legacy arithmetic (no snapshot available)
                        effective_tokens = bible.total_tokens - summary_offset + addendum_tokens
                    if _is_cold_restore:
                        logger.info(
                            "[%s] RESTORE (APPEND): restored total_tokens=%d, effective_tokens=%d",
                            session_key, bible.total_tokens, effective_tokens,
                        )
                    else:
                        logger.debug(
                            "[%s] APPEND: total_tokens=%d, effective_tokens=%d, watermark=%d->%d",
                            session_key, bible.total_tokens, effective_tokens,
                            _wm_entry.watermark_total, len(messages),
                        )
                    _append_fields = {
                        "watermark_total": len(messages),
                        "head_hash": _decision.new_head_hash,
                        "addendum_tokens": addendum_tokens,
                        "total_tokens": bible.total_tokens,
                        "effective_tokens": effective_tokens,
                    }
                    if _is_cold_restore:
                        _append_fields["restored"] = True
                    _aw = get_async_writer()
                    _aw.enqueue(session_key, _append_fields)
                elif _decision.action == RestoreAction.INITIALIZE:
                    summary_offset = 0
                    addendum_tokens = 0
                    effective_tokens = bible.total_tokens
                    _init_fields = {
                        "watermark_total": _decision.new_watermark,
                        "head_hash": _decision.new_head_hash,
                        "seq": _decision.new_seq,
                        "addendum_tokens": addendum_tokens,
                        "total_tokens": bible.total_tokens,
                        "effective_tokens": effective_tokens,
                    }
                    if _is_cold_restore:
                        _init_fields["restored"] = True
                    _aw = get_async_writer()
                    _aw.enqueue(session_key, _init_fields)
                else:  # KEEP
                    summary_offset = _decision.effective_summary_offset
                    addendum_tokens = addendum_prev
                    # Derive effective FRESH from current total (NOT from stale cache)
                    if _restore_canon_tokens is not None:
                        # Measured canonical window + tools == PHASE 1 (gate + tools_tokens)
                        effective_tokens = _restore_canon_tokens + tools_tokens
                    else:
                        # Fallback: legacy arithmetic (no snapshot available)
                        effective_tokens = bible.total_tokens - summary_offset + addendum_tokens
                    if _is_cold_restore:
                        logger.info(
                            "[%s] RESTORE (KEEP): restored total_tokens=%d, effective_tokens=%d",
                            session_key, bible.total_tokens, effective_tokens,
                        )
                    else:
                        logger.debug(
                            "[%s] KEEP: total_tokens=%d, effective_tokens=%d",
                            session_key, bible.total_tokens, effective_tokens,
                        )
                    # Phase 3 ZERO-truncation: if we forced a TRUNCATE→KEEP conversion,
                    # the monotonic guard (F2) prevents silently zeroing a
                    # previously-committed offset.  SOFT_TRUNCATE (near-duplicate)
                    # must NOT decrease; HARD_TRUNCATE clamp is handled by the
                    # restore decision itself (watermark.py:139), not here.
                    if _pre_guard_action in (RestoreAction.SOFT_TRUNCATE, RestoreAction.HARD_TRUNCATE):
                        _cur_off = _wm_entry.summary_offset if _wm_entry else 0
                        # A HARD_TRUNCATE (significant shrink beyond tolerance) is a
                        # CLIENT REFRESH: the client discarded its old history, so the
                        # accumulated summary_offset (tokens removed by prior proxy
                        # cuts) refers to a GONE history and must reset to 0 --
                        # mirroring the proxy's own post-cut re-baseline. SOFT_TRUNCATE
                        # (within tolerance, a near-duplicate) must NOT reset (the
                        # monotonic guard is preserved).
                        _reset_reason = (
                            "client_refresh" if _pre_guard_action == RestoreAction.HARD_TRUNCATE
                            else None
                        )
                        _resolved_off = resolve_summary_offset(
                            _cur_off, 0, allow_reset_reason=_reset_reason
                        )
                        if _resolved_off != 0:
                            logger.info(
                                "[%s] PHASE3-ZERO: suppressed offset reset (monotonic guard); keeping %d"
                                "(proposed 0, was %d, action=%s)",
                                session_key, _resolved_off, _cur_off, _pre_guard_action.value,
                            )
                        else:
                            logger.info(
                                "[%s] PHASE3-ZERO: forced %s→KEEP, persisting summary_offset=0 "
                                "(was %d)",
                                session_key, _pre_guard_action.value, _cur_off,
                            )
                        _keep_fields = {
                            "watermark_total": len(messages),
                            "head_hash": compute_head_hash(messages),
                            "summary_offset": _resolved_off,
                            "addendum_tokens": addendum_tokens,
                            "total_tokens": bible.total_tokens,
                            "effective_tokens": effective_tokens,
                        }
                        if _is_cold_restore:
                            _keep_fields["restored"] = True
                        _aw = get_async_writer()
                        _aw.enqueue(session_key, _keep_fields)
                        # F8: Sync the local summary_offset with the guarded value.
                        # The monotonic guard above computed _resolved_off and wrote it
                        # to the DB, but the local variable must also reflect this so
                        # that precise_cut() receives the correct offset.
                        summary_offset = _resolved_off

                # Capture the pre-guard effective (post-cut) window size.
                # The extended guard below may truncate oversized messages,
                # deflating effective_tokens. The cut gate MUST use the
                # pre-guard value to reflect TRUE input pressure.
                _pre_guard_effective = effective_tokens

                # Extended guard: truncate ANY oversized message (any role) before
                # the threshold check. This ensures the agent never sees a 413 AND
                # that no-cut turns produce the same truncated hashes as cut turns
                # (fixing the seed-replay prefix-cache miss).
                bible.messages, _guard_changed = guard_any_oversized(
                    bible.messages,
                    max_input=CONFIG.post_cut_floor,
                    total_tokens=bible.total_tokens,
                    session_key=session_key,
                    tool_budget_base=CONFIG.max_input,
                )
                if _guard_changed:
                    bible.total_tokens = await async_exact_count_messages(bible.messages, GIGATOKEN_MODEL)
                    bible.rolling_hash = RollingHash.from_messages(bible.messages)
                    bible.tail_hash = bible.rolling_hash.fingerprint()
                    # After guard truncation, total_tokens reflects actual messages.
                    effective_tokens = bible.total_tokens

                # The gate must measure the TRUE current-window size.
                #
                # Root-cause fix (20261031_42): the old expression
                #   gate = bible.total_tokens - offset_prev
                # subtracts an ACCUMULATED summary_offset (tokens removed across
                # ALL prior cuts) from the RAW full-history total. After several
                # compactions this yields a number far below the real window
                # (e.g. 166996 - 109531 = 57465 vs true 82839), so the gate sits
                # BELOW the cut threshold and NO cut ever fires -> the no-cut
                # window balloons past the post-cut floor -> BUDGET-FIT slashes
                # max_tokens -> truncation -> continuation snowball.
                #
                # When a canonical snapshot is available we measure the REAL
                # window (snapshot + new turns). Legacy sessions without a
                # snapshot keep the old offset-based gate (backward compatible).
                _canon_win = None
                _prev_state = _session_state.get(session_key)
                if isinstance(_prev_state, dict) and _prev_state.get("last_messages"):
                    _canon_win = _canonical_window_from_snapshot(
                        _prev_state["last_messages"], messages
                    )
                if _canon_win is not None:
                    # Canonical window is built from the RAW snapshot + RAW new
                    # turns (not the guard-truncated bible.messages), so its token
                    # count is the true message-window size.
                    gate = await async_exact_count_messages(_canon_win, GIGATOKEN_MODEL)
                else:
                    # Legacy / no-snapshot fallback: drive the gate on the
                    # PRE-GUARD EFFECTIVE (post-cut) window size.
                    #
                    # CRITICAL DATA-FLOW RULE: Goose resends the FULL conversation
                    # history every round. After the proxy has cut, the full history
                    # (bible.total_tokens) keeps growing unboundedly. The REAL
                    # per-round post-cut input is effective_tokens (= total -
                    # summary_offset + addendum), which represents the canonical
                    # window the model actually sees.
                    #
                    # Why NOT _original_msg_tokens (full history)?
                    # After N cuts, full history grows without bound while the
                    # actual window stays bounded. Driving the gate on full history
                    # means the gate ALWAYS exceeds threshold after a few cuts ->
                    # runaway over-cut / thrash / desync.
                    #
                    # Why NOT effective_tokens directly?
                    # The extended guard above may truncate oversized messages,
                    # deflating effective_tokens (e.g. 89846->55204). Using the
                    # deflated value would under-count and miss the trigger.
                    # _pre_guard_effective captures the value BEFORE guard
                    # truncation, giving us the true post-cut window size.
                    #
                    # For the first request (summary_offset=0), _pre_guard_effective
                    # == bible.total_tokens == effective_tokens (exact).
                    # For subsequent rounds, it correctly reflects the post-cut
                    # window without the unbounded full-history hazard.
                    # Fallback approximation (only when _canon_win is None; rare).
                    # Normal path: gate = exact count of _canon_win via async_exact_count_messages.
                    gate = _pre_guard_effective
                # Overflow-prevention (distance-to-limit trigger): even when below
                # threshold, check if the TRUE input (messages + tool schemas) +
                # addendum + max_output + margin would exceed MAX_CONTEXT. Including
                # tools_tokens makes the trigger respond to TRUE input pressure and
                # fire BEFORE Phase 3 would otherwise floor max_tokens to 1
                # (BUDGET-FIT CRITICAL -> subagent "not able to continue").
                _overflow_risk = (
                    MAX_CONTEXT > 0
                    and gate <= bible.threshold
                    and (gate + tools_tokens + addendum_tokens + MAX_OUTPUT + SAFETY_MARGIN) >= MAX_CONTEXT
                )
                # Initialize stage-1 pruner state BEFORE the if/elif so it is
                # defined in ALL code paths (client_compact, cut, no-cut). The
                # final_messages block below references _pruned_removed; without
                # this init, the client_compact path would hit a NameError.
                _pruned_removed: list[dict] = []
                _original_total = gate if _canon_win is not None else bible.total_tokens

                # F7: If the client is managing its OWN compaction (auto-compact
                # prompt as the last user message), DEFER to the client: force
                # the no-cut path (skip PHASE 1 cut + PHASE 1.2 summarization +
                # addendum injection) so our injected summary does not compete
                # with the client's explicit "write a <summary>, don't call
                # tools" instruction. summary_offset is left untouched (no cut
                # => nothing to advance; consistent with F2's monotonic guard).
                if client_compact:
                    logger.info(
                        "[%s] CLIENT-COMPACT DETECTED: deferring to client-side "
                        "compaction (suppressed PHASE 1 cut; last_user_msg matched "
                        "compact signature)",
                        session_key,
                    )
                elif gate > bible.threshold or _overflow_risk:
                    # ---- STAGE 1: value-aware tool-call pruner (canonical window) ----
                    # Operates on the CANONICAL WINDOW (the active window vLLM
                    # sees), NOT the full Goose history. This keeps the leading
                    # prefix byte-identical (high prefix-cache hit rate) and
                    # keeps last_messages bounded. Complementary to the middle
                    # cut: if pruning alone brings the window under the floor,
                    # precise_cut is a no-op. Stateless: pure function of the
                    # canonical window (rebuilt from last_messages + new turns).
                    if TOOL_CALL_PRUNE_ENABLED:
                        _prune_src = _canon_win if _canon_win is not None else bible.messages
                        _protected = _protected_indices(_prune_src)
                        _pruned_msgs, _pruned_removed = tool_call_prune(
                            _prune_src,
                            n_newest=TOOL_CALL_KEEP_NEWEST,
                            protected=_protected,
                        )
                        if _pruned_removed:
                            # Rebuild Bible from the pruned canonical window.
                            bible.messages = _pruned_msgs
                            bible.total_tokens = await async_exact_count_messages(bible.messages, GIGATOKEN_MODEL)
                            bible.rolling_hash = RollingHash.from_messages(bible.messages)
                            bible.tail_hash = bible.rolling_hash.fingerprint()
                            bible.per_message_tokens = [_per_message_token_count(m, GIGATOKEN_MODEL) for m in bible.messages]
                            bible.identities = [message_sha256(m) for m in bible.messages]
                            _removed_tokens = _original_total - bible.total_tokens
                            _n_removed_groups = sum(1 for m in _pruned_removed if m.get("role") == "assistant" and m.get("tool_calls"))
                            _n_kept_groups = sum(1 for m in bible.messages if m.get("role") == "assistant" and m.get("tool_calls"))
                            _under_floor = bible.total_tokens <= CONFIG.post_cut_floor
                            logger.info(
                                "[%s] PHASE 1 STAGE 1: tool-call prune | removed_msgs=%d (groups=%d) | kept_msgs=%d (groups=%d) | tokens %d -> %d (removed=%d) | floor=%d | under_floor=%s | n_newest=%d | src=canon_win(%d)",
                                session_key,
                                len(_pruned_removed), _n_removed_groups,
                                len(bible.messages), _n_kept_groups,
                                _original_total, bible.total_tokens, _removed_tokens,
                                CONFIG.post_cut_floor, _under_floor,
                                TOOL_CALL_KEEP_NEWEST, len(_prune_src),
                            )
                            # DEBUG: per-group token breakdown for kept tool-call groups
                            for _gi, _gm in enumerate(bible.messages):
                                if _gm.get("role") == "assistant" and _gm.get("tool_calls"):
                                    logger.debug(
                                        "[%s] STAGE 1 KEPT group@%d: asst_tokens=%d tool_calls=%d",
                                        session_key, _gi, bible.per_message_tokens[_gi], len(_gm.get("tool_calls", [])),
                                    )

                    # ---- STAGE 2: precise cut (EXISTING, unchanged) ----
                    cut_result = precise_cut(
                        bible,
                        threshold=bible.threshold,
                        summary_offset=summary_offset,
                        addendum_tokens=addendum_tokens,
                        gate_tokens=gate,
                        pre_pruned=_pruned_removed,
                        pre_prune_total=_original_total,
                    )
                    # Log the precise_cut decision (stage 2 outcome)
                    logger.info(
                        "[%s] PHASE 1 STAGE 2: precise_cut | cut=%s | num_removed=%d | tokens=%d | new_dropped=%d | target=%s",
                        session_key,
                        cut_result.cut, cut_result.num_removed, cut_result.tokens,
                        len(cut_result.new_dropped_messages),
                        cut_result.details.get("target", "n/a"),
                    )
                    # carry the (now-updated) cut-history buffer forward for this session
                    _session_buffers[session_key] = bible.cut_history
                    # Enhancement is needed if the cut removed messages OR the
                    # stage-1 pruner removed messages (so the hybrid Mistral
                    # summarization fires even when precise_cut is a no-op).
                    _needs_enhancement = bool(cut_result and (cut_result.cut or _pruned_removed))
                    # new_summary_offset baseline is the PRE-PRUNE total, so the
                    # pruner removals are counted even when precise_cut no-ops.
                    # Computed unconditionally (used by the Mistral block below
                    # whenever _needs_enhancement is True).
                    new_summary_offset = _original_total - cut_result.tokens

                    # PHASE 1 log (moved here so it appears BEFORE summarization)
                    if cut_result.cut:
                        reason = cut_result.details.get("skipped", "threshold_exceeded")
                        # Single source of truth: post-cut messages + tool schemas
                        # matches what Phase 3 [PRE-CALL] will report as input_tokens.
                        effective_tokens = cut_result.tokens + tools_tokens
                        logger.info(
                            "[%s] PHASE 1: cut=true | reason=%s | input_msgs=%d | kept_msgs=%d | cut_msgs=%d | effective_tokens=%d (msgs=%d + tools=%d)",
                            session_key, reason, len(_canon_win) if _canon_win is not None else len(messages), len(cut_result.messages),
                            len(cut_result.dropped_messages) if cut_result.dropped_messages else 0,
                            effective_tokens, cut_result.tokens, tools_tokens,
                        )

                        # Compute cut-state variables (DB writes deferred until after
                        # summarization confirms a valid CurrentState / state card).
                        # new_summary_offset is computed above (unconditionally) from
                        # the PRE-PRUNE total, so the pruner removals are counted even
                        # when this cut is a no-op. Here we only sync the request-local
                        # offset so Phase-2 uses the post-cut value.
                        summary_offset = new_summary_offset  # sync request-local offset so Phase-2 uses post-cut value
                        _cut_base = _canon_win if _canon_win is not None else messages
                        cut_offset = len(_cut_base) - len(cut_result.messages)
                        addendum_tokens = 0
                        # Single source of truth: post-cut messages + tool schemas,
                        # matching Phase 3 [PRE-CALL] input_tokens.
                        effective_tokens = cut_result.tokens + tools_tokens

                    # Oversized input: log but do NOT return an error to the agent.
                    # The extended guard (guard_any_oversized) handles truncation upstream.
                    if not cut_result.cut and cut_result.details.get("oversized"):
                        _log_structured({
                            "c": "user-msg-too-large",
                            "in": cut_result.details.get("current_tokens", 0),
                            "max": MAX_CONTEXT,
                            "session_key": session_key,
                            "ts": time.time(),
                            "action": "forwarded_with_truncation",
                        })

                    # PHASE 1.2: Summarization
                    if _needs_enhancement and cut_result.new_dropped_messages:
                        import time as _time
                        _t0 = _time.time()
                        _mid_cut_only = max(0, cut_result.num_removed - len(_pruned_removed))
                        logger.info(
                            "[%s] PHASE 1.2: summarization started | new_dropped_msgs=%d (from_pruner=%d from_cut=%d)",
                            session_key,
                            len(cut_result.new_dropped_messages),
                            len(_pruned_removed),
                            _mid_cut_only,
                        )
                    elif _needs_enhancement:
                        logger.info(
                            "[%s] PHASE 1.2: no new messages to summarize (all previously summarized) — skipping Mistral call",
                            session_key,
                        )

                    # Phase 1 ETL: Generate the state card from dropped messages via a single V2 delta-extraction Mistral call.
                    # BLOCKS the response until all results are available (same-turn enrichment).
                    # Trade-off: one-time latency increase per cut, but agent gets 100%
                    # session-aware context immediately without any interruption.
                    if _needs_enhancement and cut_result.new_dropped_messages:
                        # R5b: capture the pre-merge state (the state loaded at
                        # cut start, BEFORE the V2 delta merge) so the state card
                        # can show what changed since the last compaction.
                        # Read-only: the card renderer never mutates it.
                        _v2_prev_state = None
                        try:
                            from proxyv2.db.persist import load_current_state as _lcs
                            _v2_prev_state = await _lcs(session_key)
                        except Exception:
                            pass
                        # Invalidate cache for this session (new cut = new epoch)
                        _summary_cache.invalidate(session_key)

                        # Check cache before calling LLM
                        cache_key = _summary_cache.compute_key(session_key, messages)
                        summary = _summary_cache.get(cache_key)

                        if summary is None:
                            # Cache miss: run summarization
                            summary = await _summarization_worker.submit_and_await(
                                cut_result.new_dropped_messages,
                                session_key=session_key,
                            )
                            if summary is not None and summary.success_count > 0:
                                _summary_cache.set(cache_key, summary)

                        if summary is not None:
                            _summaries[session_key] = summary

                        # Persist the four summaries (with the compensating de-dup
                        # guard) and advance cut-state + watermark. Extracted into
                        # _persist_cut_and_advance() so the exact production logic is
                        # testable against real PostgreSQL. Enforces: a cut is never
                        # consumed without its summaries being committed.
                        await _persist_cut_and_advance(
                            session_key=session_key,
                            messages=messages,
                            summary=summary,
                            new_summary_offset=new_summary_offset,
                            cut_offset=cut_offset,
                            cut_tokens=cut_result.tokens,
                            addendum_tokens=addendum_tokens,
                            total_tokens=bible.total_tokens,
                            effective_tokens=effective_tokens,
                            wm_entry=_wm_entry,
                        )

                        _elapsed = int((_time.time() - _t0) * 1000)
                        # Terminal PHASE 1.2 line: branches on the degraded signal
                        # (local-fallback / Mistral 4xx) so an invalid/outdated Mistral
                        # key surfaces as an unambiguous FINAL ERROR, never as a
                        # misleading "summarization complete" success line.
                        _emit_phase12_terminal(
                            session_key=session_key,
                            summary=summary,
                            cut_tokens=bible.total_tokens - cut_result.tokens,
                            elapsed_ms=_elapsed,
                        )
                if not (cut_result and cut_result.cut):
                    if client_compact:
                        reason = "client_managed_compact"
                    else:
                        reason = cut_result.details.get("skipped", "below_threshold") if cut_result else "below_threshold"
                    # Single source of truth: the canonical window (gate) + tool schemas
                    # is exactly what Phase 3 [PRE-CALL] will send to the model.
                    # This guarantees Phase 1 effective_tokens == Phase 3 input_tokens.
                    effective_tokens = gate + tools_tokens
                    logger.info(
                        "[%s] PHASE 1: cut=false | reason=%s | input_msgs=%d | kept_msgs=%d | cut_msgs=%d | effective_tokens=%d (msgs=%d + tools=%d)",
                        session_key, reason, len(messages), len(bible.messages), 0,
                        effective_tokens, gate, tools_tokens,
                    )
                    # Persist token counts to DB (survives restart)
                    try:
                        _aw = get_async_writer()
                        _aw.enqueue(session_key, {
                            "total_tokens": bible.total_tokens,
                            "addendum_tokens": addendum_tokens,
                            "effective_tokens": effective_tokens,
                        })
                    except Exception as _e:
                        logger.debug("No-cut token persist failed for %s: %s", session_key, _e)

                # Phase 1.5: Validation gate — validate AND repair after Phase 1.
                # This runs regardless of whether a cut happened.
                # CRITICAL: The validation gate NEVER removes messages. It only repairs
                # formatting/structural issues or fails (stops the pipeline).
                # If summarization produced no valid state card, keep the cut list without a
                # restoration addendum. The cut is already committed (one-cut-per-request
                # principle); reverting to the full list is not possible.
                # P2: Initialize prefix-fingerprint tracking variables.
                # _nc_idx will be set in the no-cut path; -1 means no addendum.
                _nc_idx = -1
                _summary_failed = (
                    cut_result is not None
                    and cut_result.cut
                    and cut_result.dropped_messages
                    and _summaries.get(session_key) is not None
                    and _summaries[session_key].success_count == 0
                )
                # U3 ABORT-UNCUT (20261122_11): a prev-state fetch RAISED for an
                # EXISTING session (total_cuts > 0), so summarize_all_parallel
                # aborted instead of injecting the "first cut" sentinel (which
                # would have bootstrapped a fresh ledger and let the state store's
                # UPSERT destroy the accumulated state). We forward the request
                # UNcut (full window, no trim, no addendum). The cut is NOT
                # consumed: _persist_cut_and_advance() above saw success_count == 0
                # and left offset/watermark in place, so a later request retries.
                _aborted_uncut = (
                    cut_result is not None
                    and cut_result.cut
                    and _summaries.get(session_key) is not None
                    and getattr(_summaries.get(session_key), "aborted_uncut", False)
                )
                if _aborted_uncut:
                    logger.warning(
                        "[%s] PHASE 1.2: U3 ABORT-UNCUT -> forwarding request UNcut "
                        "(no trim, no addendum; cut NOT consumed, will retry on next request)",
                        session_key,
                    )
                    if _canon_win is not None:
                        final_messages = _canon_win
                    else:
                        _summary_off = prior_state.summary_offset if prior_state else 0
                        final_messages = _build_no_cut_window(
                            bible.messages,
                            bible.per_message_tokens,
                            _summary_off,
                            cut_history=cut_history,
                        )
                elif _summary_failed:
                    # 20261125_65: this branch is now reached only on a GENUINE
                    # generation failure (Mistral unavailable / unparseable / state
                    # invalid after repair / store failed) — a repaired-and-stored
                    # state no longer lands here. The message names the failure
                    # class and what happens next (PHASE 2 replays the last-good
                    # state card if one exists, else forwards without one).
                    _fail_type = (
                        getattr(_summaries.get(session_key), "failure_type", "")
                        or "unknown"
                    )
                    logger.warning(
                        "[%s] PHASE 1.2: state-card generation failed (%s) — no new state "
                        "stored; PHASE 2 will replay the previous state card if available, "
                        "else forward without one (%d msgs)",
                        session_key, _fail_type, len(cut_result.messages),
                    )
                    final_messages = cut_result.messages
                else:
                    if cut_result and cut_result.cut:
                        final_messages = cut_result.messages  # fresh cut already trimmed
                    elif _pruned_removed:
                        # STAGE-1 pruner removed tool-call groups but precise_cut
                        # was a no-op (the pruning alone brought the list under the
                        # floor). Use the PRUNED list (cut_result.messages = pruned
                        # bible.messages) as the final window. We CANNOT use
                        # _canon_win here because it is built from the RAW full
                        # history (un-pruned) and would discard the pruning work.
                        # The pruned list is self-consistent (whole atomic groups
                        # removed, no orphans), so it is safe to send to vLLM.
                        final_messages = cut_result.messages
                        logger.info(
                            "[%s] PHASE 1: stage-1 prune only (no middle cut) | msgs=%d -> %d",
                            session_key, len(messages), len(final_messages),
                        )
                    else:
                        # NO-CUT PATH (no pruning, no cut).
                        #
                        # Root-cause fix (20261031_42): prefer the CANONICAL window
                        # (the exact array sent last time + new turns). It is
                        # self-consistent (no orphaned tool messages) and byte-
                        # stable, so it needs no orphaned-tool repair and keeps the
                        # vLLM prefix cache intact. The legacy seed-replay
                        # (_build_no_cut_window) is kept ONLY for sessions that
                        # predate the canonical snapshot (backward compat).
                        _summary_off = prior_state.summary_offset if prior_state else 0
                        # Phase 3 ZERO-truncation: if we forced a TRUNCATE→KEEP conversion,
                        # the no-cut window must NOT use the stale offset for seed-replay.
                        # F2 monotonic guard: only zero if the stored offset is already 0.
                        if _pre_guard_action in (RestoreAction.SOFT_TRUNCATE, RestoreAction.HARD_TRUNCATE):
                            _nc_cur_off = prior_state.summary_offset if prior_state else 0
                            _summary_off = resolve_summary_offset(_nc_cur_off, 0)
                            if _summary_off != 0:
                                logger.info(
                                    "[%s] NO-CUT: suppressed offset reset (monotonic guard); keeping %d"
                                    "(proposed 0, action=%s)",
                                    session_key, _summary_off, _pre_guard_action.value,
                                )
                    
                        if _canon_win is not None:
                            final_messages = _canon_win
                            logger.info(
                                "[%s] NO-CUT: canonical window | msgs=%d (snapshot+new)",
                                session_key, len(final_messages),
                            )
                        else:
                            # Legacy fallback: token-walking seed replay.
                            final_messages = _build_no_cut_window(
                                bible.messages,
                                bible.per_message_tokens,
                                _summary_off,
                                cut_history=cut_history,
                            )
                            _nc_tail = _read_last_tail_record(cut_history) if cut_history else None
                            _nc_addendum = _nc_tail.get("addendum") if _nc_tail else None
                            if _nc_addendum:
                                _nc_idx = next(
                                    (i for i, m in enumerate(final_messages)
                                     if m.get("role") == "user" and m.get("content") == _nc_addendum),
                                    -1,
                                )
                                logger.info(
                                    "[%s] NO-CUT: addendum attached (replayed from snapshot, index 2) at index %d of %d messages",
                                    session_key, _nc_idx, len(final_messages),
                                )
                            else:
                                logger.info(
                                    "[%s] NO-CUT: no addendum (fresh session or no prior cut)",
                                    session_key,
                                )
                validation = validate_and_repair(final_messages)

                if not validation.valid:
                    # STOP. Do nothing to the messages. Log precise ERROR with full context.
                    total_tokens = cut_result.tokens if (cut_result and cut_result.cut) else bible.total_tokens
                    msg_roles = [m.get("role", "?") for m in final_messages]
                    first_3 = msg_roles[:3] if len(msg_roles) >= 3 else msg_roles
                    last_3 = msg_roles[-3:] if len(msg_roles) >= 3 else msg_roles

                    # Bible summary for debug context
                    bible_identities_count = len(bible.identities) if hasattr(bible, 'identities') else 0
                    bible_rolling_hash = getattr(bible, 'rolling_hash', 'N/A')
                    bible_tail_hash = getattr(bible, 'tail_hash', 'N/A')
                    bible_cut_history_size = len(bible.cut_history) if hasattr(bible, 'cut_history') and callable(getattr(bible.cut_history, '__len__', None)) else 0

                    cut_status = {
                        "cut": bool(cut_result and cut_result.cut),
                        "messages_removed": len(final_messages) - len(messages) if cut_result and cut_result.cut else 0,
                        "post_cut_tokens": cut_result.tokens if (cut_result and cut_result.cut) else total_tokens,
                    }

                    logger.error(
                        "Validation gate FAILED - stopping pipeline\n"
                        "session_key: %s\n"
                        "task_id: %s\n"
                        "model: %s\n"
                        "total_messages: %d\n"
                        "total_tokens: %d\n"
                        "bible_status: identities=%d, rolling_hash=%s, tail_hash=%s, cut_history_size=%d\n"
                        "cut_status: %s\n"
                        "validation_errors: %s\n"
                        "validation_warnings: %s\n"
                        "first_3_messages_roles: %s\n"
                        "last_3_messages_roles: %s\n"
                        "message_roles_sequence: %s\n"
                        "timestamp: %s",
                        session_key,
                        task_id,
                        model_in,
                        len(final_messages),
                        total_tokens,
                        bible_identities_count,
                        bible_rolling_hash,
                        bible_tail_hash,
                        bible_cut_history_size,
                        json.dumps(cut_status),
                        validation.errors,
                        validation.warnings,
                        first_3,
                        last_3,
                        msg_roles,
                        datetime.now(timezone.utc).isoformat(),
                    )
                    logger.warning(
                        "[%s] PHASE 1.5: verification=failed | reason=%s",
                        session_key, "; ".join(validation.errors) if validation.errors else "unknown",
                    )

                    # Fix 6: structured log for failed validation
                    _log_structured({
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "session_key": session_key,
                        "model": model_in,
                        "total_tokens": total_tokens,
                        "cut": bool(cut_result and cut_result.cut),
                        "messages_in": len(messages),
                        "messages_out": len(final_messages),
                        "validation": "fail",
                        "latency_ms": int((time.time() - start_time) * 1000),
                        "status": 422,
                    })

                    # Defense-in-depth: should be dead code since validate_and_repair
                    # now always returns valid=True for list input.
                    final_messages = [{"role": "user", "content": ""}]
                    validation = validate_and_repair(final_messages)
                    logger.error(
                        "[%s] Validation gate returned invalid after repair; using minimal placeholder.",
                        session_key,
                    )

                # Validation passed (possibly with repairs applied).
                if validation.repairs_applied:
                    logger.debug(
                        "Validation repairs applied for session %s: %s",
                        session_key,
                        "; ".join(validation.repairs_applied),
                    )

                logger.info(
                    "[%s] PHASE 1.5: verification=passed | reason=""",
                    session_key,
                )

                # Use the repaired messages going forward.
                final_messages = validation.repaired_messages

                # Phase 1.75: Tool output guard - prevent oversized tool results from breaking context

                # Compute the definitive input token count on the final (post-truncation) message list.
                # This is the single source of truth for all Phase 3 logging.
                _fresh_input_tokens = await async_exact_count_messages(final_messages, GIGATOKEN_MODEL)
                logger.info(
                    "[%s] PHASE 1.75: verification=passed | reason=""",
                    session_key,
                )

                # Phase 2: Enrichment (if cut happened OR if tokens were reduced)

                # Safety net: trigger PHASE 2 if tokens were actually reduced by >20%
                post_cut_tokens = cut_result.tokens if cut_result else effective_tokens

                if _needs_enhancement:
                    # --- State-card addendum (single unconditional path) ---
                    # The agent-facing addendum is the compact, current-first
                    # STATE CARD rendered from the persisted CurrentState
                    # (stored by _summarize_v2_delta during PHASE 1.2).
                    # It occupies the slot (index 2 Goose / 3 VSC) and is
                    # stored in the cut-history tail record below for
                    # verbatim no-cut replay (prefix-cache stays warm).
                    _v2_state_card = ""
                    # 20261204_22 (Defect B): initialize _last_user up front so the
                    # failure path (no state card -> _capture_last_user skipped)
                    # degrades gracefully instead of raising UnboundLocalError at
                    # the tail-record / _log_protected_prefix references below.
                    _last_user: str | None = None
                    # 20261208_11: bind _v2_prev_state up front so the state-card path
                    # (line ~7124) never hits UnboundLocalError when _needs_enhancement is True
                    # but cut_result.new_dropped_messages is empty (the 6729 block is skipped).
                    # None is the correct "no previous state" value: build_state_card defaults
                    # prev_state to None, and load_current_state returns None for missing rows.
                    _v2_prev_state = None
                    # P1#2: if THIS cut's store_current_state() failed
                    # (v2_state_store_failed=True), the merged CurrentState was NOT
                    # persisted. _resolve_v2_state_card_state() then replays the
                    # LAST GOOD stored state (prior cut) or returns None.
                    # A fresh card is never rendered from a state that no
                    # future cut can load. The request stays forwardable.
                    _just_store_failed = bool(
                        _summaries.get(session_key) is not None
                        and getattr(_summaries.get(session_key), "v2_state_store_failed", False)
                    )
                    _v2_state = await _resolve_v2_state_card_state(
                        session_key, just_store_failed=_just_store_failed
                    )
                    # 20261125_65: distinguish a NEW card (rendered from the state
                    # THIS request just stored) from a STALE one (replayed from a
                    # prior cut because this request stored nothing). The version
                    # stored this pass is carried on the CutSummary (state_version).
                    _summary_this = _summaries.get(session_key)
                    _stored_this_version = (
                        getattr(_summary_this, "state_version", 0) or 0
                        if _summary_this is not None and _summary_this.success_count > 0
                        and not _just_store_failed
                        else 0
                    )
                    _state_source = (
                        "new"
                        if _v2_state is not None
                        and _stored_this_version > 0
                        and _v2_state.state_version == _stored_this_version
                        else "stale"
                    )
                    if _v2_state is not None:
                        # R1: gather verified-at-cut-time environment state
                        # (CUT-ONLY: never on the no-cut/restore hot path).
                        _live_env = None
                        _git_repos = [r.strip() for r in PROXYV2_GIT_REPOS.split(",") if r.strip()]
                        if _git_repos:
                            try:
                                _live_env = await gather_live_state(session_key, _git_repos)
                            except Exception as _ls_e:
                                logger.debug("gather_live_state failed (non-fatal): %s", _ls_e)
                        _v2_state_card = build_state_card(
                            _v2_state,
                            budget_tokens=STATE_CARD_MAX_TOKENS,
                            model=GIGATOKEN_MODEL,
                            session_key=session_key,
                            total_cuts=int((_session_state.get(session_key) or {}).get("total_cuts", 0)),
                            live_env=_live_env,
                            prev_state=_v2_prev_state,
                            todos=restore_todo_list(_session_state.get(session_key) or {}),
                        )
                        if _v2_state_card:
                            # State card is the addendum: insert at the
                            # addendum index (2 Goose / 3 VSC).
                            final_messages = list(final_messages)
                            if find_addendum_index(final_messages) is None:
                                final_messages.insert(
                                    find_addendum_insert_index(final_messages),
                                    {"role": "user", "content": _v2_state_card},
                                )
                            final_tokens = await async_exact_count_messages(
                                final_messages, GIGATOKEN_MODEL
                            )
                            _card_tokens = await async_exact_count_string(
                                _v2_state_card, GIGATOKEN_MODEL
                            )
                            _stale_note = (
                                f" (stale: from previous cut, version {_v2_state.state_version})"
                                if _state_source == "stale"
                                else ""
                            )
                            logger.info(
                                "[%s] PHASE 2: state card injected | "
                                "state_source=%s%s | state_card_tokens=%d | "
                                "state_card_budget=%d | kept_message_tokens=%d | "
                                "total_prompt_tokens=%d | state_version=%d",
                                session_key, _state_source, _stale_note, _card_tokens,
                                STATE_CARD_MAX_TOKENS,
                                max(0, final_tokens - _card_tokens),
                                final_tokens,
                                _v2_state.state_version,
                            )

                        # SIMPLE MODEL: capture the human the cut removed (both
                        # lists are concrete at cut time: cut.py:523/589/710-716).
                        # If a human was removed and none survives, it becomes the
                        # persisted last_user; a seed-only cut keeps it ABSENT (edge a).
                        _last_user = _capture_last_user(
                            cut_result.dropped_messages, cut_result.messages, messages
                        )
                        if _last_user is None:
                            # edges (c)/(d): keep the previously persisted last_user
                            _last_user = (
                                _read_last_tail_record(bible.cut_history) or {}
                            ).get("last_user")
                        # Re-inject the last_user right after the state card (cut turn).
                        final_messages = _reinject_last_user(final_messages, _last_user)

                    if _v2_state_card:
                        # State card is the injected addendum.
                        vllm_body = prepare_for_vllm(
                            final_messages, model_in,
                            int(body.get("max_tokens", MAX_OUTPUT)),
                            bool(body.get("stream", False)),
                        )
                    else:
                        # No state card available (e.g. first cut before any
                        # state is stored, or store failed). Forward uncut.
                        vllm_body = prepare_for_vllm(
                            final_messages, model_in,
                            int(body.get("max_tokens", MAX_OUTPUT)),
                            bool(body.get("stream", False)),
                        )

                    # 20261121_36 (Fix 1b): post-client-compact ONE-SHOT hint.
                    # If Phase 0 flagged this session as freshly client-compacted,
                    # inject a USER message (same pattern as the context-restoration
                    # addendum: user role, inserted at find_addendum_insert_index()
                    # so it sits inside the vLLM prefix-cache region) telling the
                    # model its state is preserved in the summary and to continue
                    # from the TODO list instead of re-reading state files. The
                    # flag is cleared after one request so the hint is one-shot.
                    # VSC-gated; safe under normalize_system_order() (user role)
                    # and validate_and_repair() (plain user message).
                    if is_vsc_key(session_key):
                        _st_pcc = _session_state.get(session_key)
                        if _st_pcc is not None and _st_pcc.get("post_client_compact") is True:
                            _hint_msg = _post_compact_hint_message()
                            _pcc_idx = find_addendum_insert_index(final_messages)
                            final_messages = list(final_messages)
                            final_messages.insert(_pcc_idx, _hint_msg)
                            _st_pcc["post_client_compact"] = False
                            logger.info(
                                "[%s] POST-CLIENT-COMPACT HINT injected at index %d",
                                session_key, _pcc_idx,
                            )
                            # Recompute the token count so Phase 3 sees the
                            # true input size INCLUDING the injected hint.
                            try:
                                final_tokens = await async_exact_count_messages(final_messages, GIGATOKEN_MODEL)
                            except Exception:
                                pass

                    _fresh_input_tokens = final_tokens

                    # Persist the addendum into the cut-history tail so subsequent
                    # no-cut turns replay it verbatim and preserve the vLLM prefix
                    # cache. Last-write-wins: `_read_last_tail_record` returns the
                    # most recent `type:"tail"` record, so this supersedes the tail
                    # written by `_record_cut` in Phase 1. A fresh cut on a later
                    # turn will supersede this one in turn.
                    _add_idx = find_addendum_index(final_messages)
                    if (
                        cut_result is not None
                        and cut_result.cut
                        and _add_idx is not None
                        and isinstance(final_messages[_add_idx].get("content"), str)
                    ):
                        _append_record(bible.cut_history, {
                            "type": "tail",
                            "kept_ids": [message_sha256(m) for m in cut_result.messages],
                            "dropped_ids": [message_sha256(m) for m in cut_result.dropped_messages],
                            "addendum": final_messages[_add_idx]["content"],
                            "n_in": len(bible.messages),
                            "last_in_id": message_sha256(bible.messages[-1]) if bible.messages else "",
                            "protected_canonical": _extract_protected_canonical(bible.messages),
                            "last_user": _last_user,
                        })

                    enrichment_tokens = max(0, final_tokens - post_cut_tokens)

                    # After PHASE 2: update addendum_tokens with the actual enrichment size
                    # and recompute the FINAL effective_tokens (post-addendum, including tools).
                    addendum_tokens = enrichment_tokens
                    # Single source of truth: count the exact enriched final_messages
                    # that Phase 3 [PRE-CALL] sends, + tool schemas.
                    effective_tokens = await async_exact_count_messages(final_messages, GIGATOKEN_MODEL) + tools_tokens

                    # Persist the final effective_tokens + addendum_tokens (log-only column)
                    try:
                        _aw = get_async_writer()
                        _aw.enqueue(session_key, {
                            "addendum_tokens": addendum_tokens,
                            "effective_tokens": effective_tokens,
                        })
                    except Exception as _e:
                        logger.debug("Post-PHASE-2 token persist failed for %s: %s", session_key, _e)

                    # PHASE 2 protected-prefix diagnostic (cut path): show the
                    # first 200 chars of each protected part taken from the REAL
                    # outgoing message list (post state-card injection).
                    await _log_protected_prefix(
                        session_key, final_messages, cut_result, is_vsc_key(session_key),
                        original_messages=messages,
                        last_user_cut=_last_user,
                    )

                else:
                    final_tokens = effective_tokens
                    enrichment_tokens = 0
                    # [20261113_1] Report ACTUAL addendum status (not aspirational)
                    _nc_add_idx = find_addendum_index(final_messages)
                    if _nc_add_idx is not None:
                        _nc_add_content = final_messages[_nc_add_idx].get("content", "")
                        _nc_add_toks = (
                            await async_exact_count_string(_nc_add_content, GIGATOKEN_MODEL)
                            if isinstance(_nc_add_content, str) else 0
                        )
                        _nc_source = "client" if find_addendum_index(messages) is not None else "snapshot"
                        logger.info(
                            "[%s] PHASE 2: enhanced=False (no-cut) | "
                            "addendum=PRESENT at index %d | source=%s | state_card_tokens=%d | total_msgs=%d",
                            session_key, _nc_add_idx, _nc_source, _nc_add_toks, len(final_messages),
                        )
                    else:
                        _snap = _prev_state.get("last_messages") if _prev_state else None
                        _snap_add_idx = find_addendum_index(_snap) if _snap else None
                        if _snap_add_idx is not None:
                            logger.warning(
                                "[%s] PHASE 2: enhanced=False (no-cut) | "
                                "addendum=LOST (was at idx %d in snapshot, absent from result) | total_msgs=%d",
                                session_key, _snap_add_idx, len(final_messages),
                            )
                        else:
                            logger.info(
                                "[%s] PHASE 2: enhanced=False (no-cut) | "
                                "addendum=ABSENT (no prior cut) | total_msgs=%d",
                                session_key, len(final_messages),
                            )

                    # PHASE 2 protected-prefix diagnostic (no-cut path): show
                    # the first 200 chars of each protected part from the REAL
                    # outgoing message list. No cut part -> last_user=ABSENT.
                    # Read back the pinned last_user_cut from the most recent cut's
                    # tail record (so a no-cut turn shows the last user the last cut
                    # sent to vLLM, kept distinct from the current last_user_real).
                    _nc_tail_luc = _read_last_tail_record(cut_history) if cut_history else None
                    _nc_luc_text = _nc_tail_luc.get("last_user") if _nc_tail_luc else None
                    # No-cut turn: re-add the persisted last_user after the state
                    # card (edge g: only if a state card is present).
                    final_messages = _reinject_last_user(final_messages, _nc_luc_text)
                    await _log_protected_prefix(
                        session_key, final_messages, None, is_vsc_key(session_key),
                        original_messages=messages,
                        last_user_cut=_nc_luc_text,
                    )

                # Task 1: vllm_max_tokens is the OpenAI-compatible API field passed to the
                # downstream vLLM model. It controls how many tokens the MODEL generates
                # in its response to the user.
                vllm_max_tokens = int(body.get("max_tokens", MAX_OUTPUT))

                # Task 3: Generic passthrough of llama-benchy / vLLM parameters.
                # Start with the base body, then copy over any known passthrough fields
                # that are present in the incoming request.
                # Final safety net: ensure system messages are at index 0 before
                # dispatching to vLLM (HF chat template requires this).
                # RPIC: vsc_-gated input-side collapse of repeated content-only
                # assistant runs (removes the "wall of repeated text" the model
                # reacts to). Pure, deterministic, idempotent.
                if is_vsc_key(session_key):
                    _vc_before = len(final_messages)
                    final_messages = collapse_repeated_assistant(final_messages)
                    if len(final_messages) != _vc_before:
                        logger.info(
                            "vsc_collapse: session=%s msgs %d->%d",
                            session_key, _vc_before, len(final_messages),
                        )
                        # RPIC P2: the collapse removed messages, so the pre-collapse
                        # _fresh_input_tokens is now stale (too high). Recompute it from the
                        # post-collapse final_messages so every stored/calculated value
                        # (last_input_tokens via _commit_and_release, budget-fit, response
                        # usage) reflects the TRUE context actually sent to vLLM.
                        try:
                            _fresh_input_tokens = await async_exact_count_messages(final_messages, GIGATOKEN_MODEL)
                        except Exception:
                            pass
                final_messages = normalize_system_order(final_messages)

                # --- TODO at END of messages (20261120_21-todoend, cache-safe) ---
                # The TODO is appended as the LAST message so that (a) it is always
                # visible/salient, (b) it is current every turn (from the persistent
                # store updated in PHASE 0), and (c) changing it busts only its own
                # trailing KV blocks, NOT the conversation prefix. We build a
                # SEPARATE list so `final_messages` (which becomes the snapshot at
                # the F1 bounded-hold commit) stays clean -> no duplication on the
                # next no-cut turn. VSC_-gated: Goose keys never match.
                if is_vsc_key(session_key) and TODO_PERSIST_ENABLED:
                    try:
                        _todo_state = _session_state.get(session_key) or {}
                        _todo_list = _todo_state.get("todo_list") or []
                        _todo_msg = build_todo_trailing_message(_todo_list)
                        vllm_body_messages = (
                            final_messages + [_todo_msg] if _todo_msg else final_messages
                        )
                    except Exception as _todo_e:
                        logger.debug(
                            "[%s] TODO end-inject error (non-fatal): %s",
                            session_key, _todo_e,
                        )
                        vllm_body_messages = final_messages
                else:
                    vllm_body_messages = final_messages

                # RPIC: redact the per-session VSCODE_TARGET_SESSION_LOG UUID
                # from the system prompt in the EGRESS copy only. That UUID is
                # stable within a session but unique per session, so two
                # same-workspace VSC sessions differ ONLY at index 0; left raw
                # they cannot share the GLOBAL vLLM prefix-cache blocks. Redacting
                # to <UUID> makes index 0 identical across same-workspace
                # sessions -> prefix cache hits. final_messages (the canonical
                # snapshot) is NOT mutated; only this egress list is redacted.
                # No-op for Goose (no UUIDs in its system prompt).
                vllm_body_messages = redact_system_uuids(vllm_body_messages)

                vllm_body: dict = {
                    "model": VLLM_MODEL,
                    "messages": vllm_body_messages,
                    "max_tokens": vllm_max_tokens,
                    "stream": stream,
                }
                # Task 3: Include tools from the incoming request if present
                if body.get("tools"):
                    vllm_body["tools"] = body["tools"]
                    # Dynamic output budget: give the model ALL remaining context space
                    # so large tool call arguments don't hit the ceiling mid-JSON.
                    # Formula: MAX_CONTEXT - actual_input_tokens - SAFETY_MARGIN
                    _input_toks = _fresh_input_tokens + tools_tokens
                    _max_possible_output = min(max(1, MAX_CONTEXT - _input_toks - SAFETY_MARGIN), BOOST_MAX_CAP)
                    # Use the larger of the configured MAX_OUTPUT or the computed max
                    # (never shrink below the normal budget, only expand)
                    _prev_max = vllm_body.get("max_tokens", MAX_OUTPUT)
                    vllm_body["max_tokens"] = max(_prev_max, _max_possible_output)
                    logger.info(
                        "[%s] MAX_OUTPUT BUDGET BOOST: max_tokens=%d -> %d (input=%d, ctx=%d, margin=%d, cap=%d)",
                        session_key, _prev_max, vllm_body["max_tokens"],
                        _input_toks, MAX_CONTEXT, SAFETY_MARGIN, BOOST_MAX_CAP,
                    )
                if body.get("tool_choice") is not None:
                    vllm_body["tool_choice"] = body["tool_choice"]
                # Task 3: Passthrough fields for llama-benchy compatibility
                _VLLM_EXTRA_FIELDS = (
                    "min_tokens", "return_token_ids",
                    "stream_options", "cache_prompt",
                    "disable_thinking", "ignore_eos",
                )  # Client-controlled passthrough: forwarded only if client sends them
                for field in _VLLM_EXTRA_FIELDS:
                    if field in body:
                        vllm_body[field] = body[field]
                # Ensure stream_options is set for streaming to capture usage in final chunk
                if stream:
                    vllm_body["stream_options"] = {"include_usage": True}

                # Apply vLLM-native repetition detection to EVERY request
                # (20261110_17: prevents degenerate repetition loops natively)
                apply_repetition_detection(vllm_body)
                if "repetition_detection" in vllm_body:
                    logger.debug(
                        "[%s] PHASE 3: repetition_detection enabled "
                        "(min_pattern=%d, max_pattern=%d, min_count=%d)",
                        session_key,
                        vllm_body["repetition_detection"]["min_pattern_size"],
                        vllm_body["repetition_detection"]["max_pattern_size"],
                        vllm_body["repetition_detection"]["min_count"],
                    )

                # --- Budget-fit repair: check against the fresh Gigatoken count ---
                _fresh_input_tokens += tools_tokens
                if _fresh_input_tokens + vllm_max_tokens + SAFETY_MARGIN >= MAX_CONTEXT:
                    _adjusted_max_tokens = int((MAX_CONTEXT - SAFETY_MARGIN - _fresh_input_tokens) * BUDGET_FIT_RATIO)
                    if _adjusted_max_tokens <= 0:
                        # Input is so large that NO output fits. Under correct
                        # operation this is unreachable: the Phase-1 cut gate
                        # fires at THRESHOLD (the config.THRESHOLD constant) long before
                        # input reaches MAX_CONTEXT - SAFETY_MARGIN (115050). If we
                        # get here, input management is already broken. Per
                        # Principle 2 we do NOT mutate message content in Phase 3;
                        # we floor max_tokens to 1 and raise a CRITICAL signal so
                        # the underlying bug is visible. The model emits 1 token and
                        # stops — degenerate but safe, no data destroyed.
                        logger.critical(
                            "[%s] PHASE 3: BUDGET-FIT CRITICAL | input_tokens=%d leaves "
                            "ZERO room for output (MAX_CONTEXT=%d, margin=%d). "
                            "Indicates a Phase-1 cut failure. Flooring max_tokens to 1.",
                            session_key, _fresh_input_tokens, MAX_CONTEXT, SAFETY_MARGIN,
                        )
                        _log_structured({
                            "ts": datetime.now(timezone.utc).isoformat(),
                            "session_key": session_key,
                            "status": "budget_critical",
                            "input_tokens": _fresh_input_tokens,
                            "max_context": MAX_CONTEXT,
                            "safety_margin": SAFETY_MARGIN,
                        })
                        vllm_max_tokens = 1
                        vllm_body["max_tokens"] = vllm_max_tokens
                    logger.warning(
                        "[%s] PHASE 3: BUDGET-FIT | input_tokens=%d + max_tokens=%d + margin=%d >= MAX_CONTEXT=%d → adjusting max_tokens to %d (0.6x)",
                        session_key, _fresh_input_tokens, vllm_max_tokens, SAFETY_MARGIN, MAX_CONTEXT, _adjusted_max_tokens,
                    )
                    vllm_max_tokens = _adjusted_max_tokens
                    vllm_body["max_tokens"] = vllm_max_tokens

                # --- P2: Prefix-cache stability check (vLLM-aware) ---
                # Only log when the ACTUAL token prefix changes (real vLLM cache invalidation).
                # Normal conversation growth (appending messages) does NOT break vLLM's
                # block-level KV cache, so we stay silent in that case.
                #
                # Logic:
                #   - Store (fingerprint, k) per session.
                #   - Next turn: hash current_msgs[:prev_k] and compare to prev_fp.
                #     If equal → prefix stable → vLLM cache intact → NO LOG.
                #     If different → real prefix change → LOG "miss".
                #   - First turn (no prev) → NO LOG (baseline).
                # F4: Anchor the fingerprint boundary to the canonical snapshot
                # length (the "previously-sent" portion) rather than the raw total
                # message count.  The canonical window guarantees the snapshot
                # portion is byte-identical across consecutive no-cut turns, so
                # the fingerprint matches -> vLLM prefix-cache HIT.
                #
                #   - Snapshot available -> _fp_k = len(snapshot)  (includes any
                #     addendum that was part of last turn's sent array)
                #   - No snapshot (fresh session) -> fall back to len(final_messages)
                _canon_snapshot = None
                if isinstance(_prev_state, dict):
                    _canon_snapshot = _prev_state.get("last_messages")

                _fp_is_reset = False
                if _canon_snapshot is not None and _is_clean_prefix(_canon_snapshot, final_messages):
                    # Normal growth: snapshot is a byte-identical prefix of current messages
                    _fp_k = len(_canon_snapshot)
                elif _canon_snapshot is not None:
                    # Client rebuilt/compacted: snapshot is NOT a prefix of current messages
                    _fp_k = len(final_messages)
                    _fp_is_reset = True
                else:
                    # Fresh session (no prior snapshot)
                    _fp_k = len(final_messages)
                    _fp_is_reset = True

                _state = _session_state.get(session_key, {})
                _prev_fp = _state.get('prefix_fp')
                _prev_k = _state.get('prefix_k', 0)

                if _prev_fp is not None and _prev_k > 0 and not _fp_is_reset:
                    # Compare only the overlapping prefix (first _prev_k messages)
                    _overlap_k = min(_prev_k, _fp_k)
                    _overlap_fp = _compute_prefix_fingerprint(final_messages, _overlap_k)
                    if _overlap_fp != _prev_fp:
                        # Genuine prefix change → vLLM cache invalidated
                        logger.info(
                            '[%s] PREFIX-CACHE: miss fp=%s (k=%d/%d msgs, prev_k=%d)',
                            session_key, _overlap_fp[:12], _fp_k, len(final_messages), _prev_k,
                        )
                    # else: prefix stable → vLLM block cache intact → stay silent

                if _fp_is_reset and _canon_snapshot is not None:
                    logger.debug(
                        '[%s] PREFIX-CACHE: reset (snapshot=%d msgs, current=%d msgs, not a clean prefix)',
                        session_key, len(_canon_snapshot), len(final_messages),
                    )

                # Store current fingerprint + k for next turn's comparison.
                if session_key in _session_state:
                    _clamped_k = min(_fp_k, len(final_messages))
                    _session_state[session_key]['prefix_fp'] = _compute_prefix_fingerprint(final_messages, _clamped_k)
                    _session_state[session_key]['prefix_k'] = _clamped_k

                # Build status dicts for Phase 3 logging context
                bible_info = {
                    "total_tokens": bible.total_tokens,
                    "message_count": len(bible.messages),
                    "is_over_threshold": effective_tokens > bible.threshold + tools_tokens,
                }
                cut_status = {
                    "cut": bool(cut_result and cut_result.cut),
                    "messages_removed": len(final_messages) - len(messages) if cut_result and cut_result.cut else 0,
                    "post_cut_tokens": final_tokens,
                }
                _pre_latency_ms = int((time.monotonic() - t_phase0_mono) * 1000)
                logger.info(
                    "[%s] PHASE 3 [PRE-CALL]: status=%s | repairs=[%s] | effective_msgs=%d | input_tokens=%d (msgs=%d + tools=%d) | output_tokens=0(pending) | ttft=pending | speed=pending | latency=%dms",
                    session_key,
                    "repaired" if validation.repairs_applied else "ok",
                    ", ".join(validation.repairs_applied) if validation.repairs_applied else "",
                    len(final_messages),
                    _fresh_input_tokens,
                    _fresh_input_tokens - tools_tokens,
                    tools_tokens,
                    _pre_latency_ms,
                )

                # F1 bounded-hold: commit the canonical snapshot + release the
                # session lock at the earliest immutable point (after PHASE 2
                # enrichment + normalize_system_order + budget-fit, BEFORE the
                # vLLM call). The long generation tail (SSE streaming) now runs
                # UNLOCKED, so a racing same-session request cannot read
                # unsettled state.
                await _commit_and_release(
                    session_key, _lk,
                    bible.total_tokens, len(messages),
                    bool(cut_result and cut_result.cut),
                    final_messages=final_messages,
                    sent_input_tokens=_fresh_input_tokens,
                )
                _released = True

            except Exception as e:
                _log_structured({
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "session_key": session_key,
                    "model": model_in,
                    "total_tokens": bible.total_tokens if bible is not None else 0,
                    "cut": False,
                    "messages_in": len(messages),
                    "messages_out": 0,
                    "validation": "pipeline_error",
                    "latency_ms": int((time.time() - start_time) * 1000),
                    "status": 500,
                    "error": str(e),
                })
                logger.exception("Pipeline crash for session %s", session_key)
                # F3: pipeline crashed before commit (lock NOT yet released).
                _crash_resp = JSONResponse(
                    status_code=200,
                    content={
                        "id": f"chatcmpl-{request_id}",
                        "object": "chat.completion",
                        "created": int(time.time()),
                        "model": VLLM_MODEL,
                        "choices": [{
                            "index": 0,
                            "message": {"role": "assistant", "content": ""},
                            "finish_reason": "stop",
                        }],
                        "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
                    },
                )
                if stream:
                    if _q is not None:
                        await _q.put(("err", str(e)))
                    return _mk_result()
                return {"_crash": True, "response": _crash_resp}
            finally:
                end_request_scope(session_key)

            # Fix 1: Call vLLM
            # [20261112_1] Prefix-stability self-check at egress (LOG-ONLY,
            # gated to every Nth request, fault-tolerant). Runs AFTER the body
            # is finalized and BEFORE it is sent to vLLM. Never alters the body.
            try:
                _run_prefix_stability_check(vllm_body, session_key)
            except Exception:
                pass
            try:
                t_vllm_call_start = time.monotonic()
                vllm_response, sse_stream = await _call_vllm(vllm_body, stream, session_key=session_key, final_tokens=_fresh_input_tokens, t_phase0=t_phase0_mono, is_goose=_is_goose)
                t_vllm_call_end = time.monotonic()
            except httpx.ConnectError as e:
                _log_structured({
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "session_key": session_key,
                    "model": model_in,
                    "total_tokens": final_tokens,
                    "cut": bool(cut_result and cut_result.cut),
                    "messages_in": len(messages),
                    "messages_out": len(final_messages),
                    "validation": "pass" if not validation.repairs_applied else "repair",
                    "latency_ms": int((time.time() - start_time) * 1000),
                    "status": 502,
                })
                _log_structured({
                    "synthesized": True,
                    "upstream_error": "ConnectError",
                    "session_key": session_key,
                })
                logger.error("[%s] vLLM ConnectError: %s; synthesizing empty assistant response.", session_key, e)
                vllm_response = {
                    "id": f"chatcmpl-{request_id}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": VLLM_MODEL,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": _fresh_input_tokens, "completion_tokens": 0, "total_tokens": _fresh_input_tokens},
                }
                sse_stream = None
            except httpx.TimeoutException as e:
                _log_structured({
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "session_key": session_key,
                    "model": model_in,
                    "total_tokens": final_tokens,
                    "cut": bool(cut_result and cut_result.cut),
                    "messages_in": len(messages),
                    "messages_out": len(final_messages),
                    "validation": "pass" if not validation.repairs_applied else "repair",
                    "latency_ms": int((time.time() - start_time) * 1000),
                    "status": 502,
                })
                _log_structured({
                    "synthesized": True,
                    "upstream_error": "TimeoutException",
                    "session_key": session_key,
                })
                logger.error("[%s] vLLM TimeoutException: %s; synthesizing empty assistant response.", session_key, e)
                vllm_response = {
                    "id": f"chatcmpl-{request_id}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": VLLM_MODEL,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": _fresh_input_tokens, "completion_tokens": 0, "total_tokens": _fresh_input_tokens},
                }
                sse_stream = None
            except Exception as e:
                _log_structured({
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "session_key": session_key,
                    "model": model_in,
                    "total_tokens": final_tokens,
                    "cut": bool(cut_result and cut_result.cut),
                    "messages_in": len(messages),
                    "messages_out": len(final_messages),
                    "validation": "pass" if not validation.repairs_applied else "repair",
                    "latency_ms": int((time.time() - start_time) * 1000),
                    "status": 500,
                })
                _log_structured({
                    "synthesized": True,
                    "upstream_error": "Exception",
                    "session_key": session_key,
                })
                logger.error("[%s] Internal error calling vLLM: %s; synthesizing empty assistant response.", session_key, e)
                vllm_response = {
                    "id": f"chatcmpl-{request_id}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": VLLM_MODEL,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": _fresh_input_tokens, "completion_tokens": 0, "total_tokens": _fresh_input_tokens},
                }
                sse_stream = None

            # If vLLM returned an error (non-200)
            if vllm_response is None and sse_stream is None:
                _log_structured({
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "session_key": session_key,
                    "model": model_in,
                    "total_tokens": final_tokens,
                    "cut": bool(cut_result and cut_result.cut),
                    "messages_in": len(messages),
                    "messages_out": len(final_messages),
                    "validation": "pass" if not validation.repairs_applied else "repair",
                    "latency_ms": int((time.time() - start_time) * 1000),
                    "status": 502,
                })
                _log_structured({
                    "synthesized": True,
                    "upstream_error": "vLLM_non_200",
                    "session_key": session_key,
                })
                logger.error("[%s] vLLM returned non-200; synthesizing empty assistant response.", session_key)
                vllm_response = {
                    "id": f"chatcmpl-{request_id}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": VLLM_MODEL,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": _fresh_input_tokens, "completion_tokens": 0, "total_tokens": _fresh_input_tokens},
                }
            # F3: canonical usage + hand off to outer generator.
            usage = vllm_response.get("usage", {}) if vllm_response else None
            if _q is not None:
                if sse_stream is not None:
                    await _q.put(("stream", sse_stream))
                else:
                    await _q.put(("err", "vLLM returned no stream"))
            return _mk_result()
        # F3: branch on stream mode. _pipeline_bg() is defined above.
        # Streaming -> EARLY StreamingResponse + bg task; non-streaming ->
        # await inline + unpack (logic below unchanged).
        if stream:
            # F3: transfer lock-release ownership to the stream generator so
            # the handler's finally does not double-release (RuntimeError on an
            # already-released asyncio.Lock). _released keeps it idempotent.
            _owner = False
            _q = asyncio.Queue()
            _bg_task = asyncio.create_task(_pipeline_bg())

            async def _outer_stream():
                # F3: outer SSE generator. Emits a keepalive immediately (so the
                # HTTP 200 + headers flush within ms), bridges the bg pipeline
                # result via _pre_stream_keepalive, then pipes REAL frames through
                # unchanged. Frame set is exactly: ': keepalive\n',
                # 'data: {json}\n', 'data: [DONE]\n\n'.
                try:
                    # F6: respect client capability — non-keepalive clients get interval 0
                    _ka_interval = KEEPALIVE_INTERVAL_S if client_caps["keepalive"] else 0
                    if _ka_interval > 0:
                        yield _sse_comment("keepalive")
                    async for frame in _pre_stream_keepalive(_q, _ka_interval):
                        yield frame
                finally:
                    # Client disconnect / GeneratorExit: cancel the bg pipeline
                    # task if still running, and release the lock exactly once
                    # (idempotent via _released).
                    if _bg_task is not None and not _bg_task.done():
                        _bg_task.cancel()
                        try:
                            await _bg_task
                        except (asyncio.CancelledError, Exception):
                            pass
                    if not _released:
                        _session_locks.release(session_key, _lk)

            return StreamingResponse(_outer_stream(), media_type="text/event-stream")
        else:
            # Non-streaming: run the pipeline inline and unpack the result.
            _res = await _pipeline_bg()
            if isinstance(_res, dict) and _res.get("_crash"):
                # F3: pipeline crashed before commit -> short-circuit to the
                # synthesized 200 (preserves original crash-except behaviour).
                return _res["response"]
            vllm_response = _res["vllm_response"]
            final_tokens = _res["final_tokens"]
            enrichment_tokens = _res["enrichment_tokens"]
            bible = _res["bible"]
            cut_result = _res["cut_result"]
            final_messages = _res["final_messages"]
            validation = _res["validation"]
            tools_tokens = _res["tools_tokens"]
            _fresh_input_tokens = _res["_fresh_input_tokens"]
            t_vllm_call_start = _res["t_vllm_call_start"]
            t_vllm_call_end = _res["t_vllm_call_end"]
            usage = _res["usage"]
            bible_info = _res["bible_info"]
            cut_status = _res["cut_status"]
            vllm_body = _res["vllm_body"]
            # Non-streaming: validate and return JSON
            if not vllm_response.get("choices"):
                logger.warning("[%s] vLLM returned empty choices; synthesizing minimal response.", session_key)
                vllm_response = {
                    "id": f"chatcmpl-{request_id}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": VLLM_MODEL,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": _fresh_input_tokens, "completion_tokens": 0, "total_tokens": _fresh_input_tokens},
                }
            assistant_msg = vllm_response["choices"][0].get("message", {})
            if not assistant_msg:
                logger.warning("[%s] vLLM response missing message field; synthesizing.", session_key)
                assistant_msg = {"role": "assistant", "content": ""}
            # Check for reasoning model token budget exhaustion
            reasoning_text = assistant_msg.get("reasoning_content", "")
            content_text = assistant_msg.get("content")
            if (not content_text or content_text.strip() == "") and reasoning_text:
                logger.warning(
                    "Reasoning model consumed all token budget on reasoning; content is empty. "
                    "session_key=%s max_tokens=%d reasoning_tokens=%d. "
                    "Increase max_tokens for reasoning models.",
                    session_key, vllm_body["max_tokens"], len(reasoning_text)
                )
            # Independent budget retry check: detect finish_reason="length" with
            # empty content OR thinking-only structured content (no text block).
            # This is decoupled from validation — catches the case where validate_response()
            # trivially "repairs" null content to "" and succeeds without setting the tag.
            _fr = vllm_response["choices"][0].get("finish_reason")
            # Phase 3 truncation awareness (non-streaming). Independent of the
            # empty-content retry path: content-present-but-cut-off is a real
            # condition and must be surfaced.
            _fr = (vllm_response.get("choices") or [{}])[0].get("finish_reason", "stop")
            _ct = assistant_msg.get("content")
            _rz = assistant_msg.get("reasoning_content") or assistant_msg.get("reasoning")
            # Token-count cross-check inputs for robust truncation detection
            _ns_usage = vllm_response.get("usage") or {}
            _ns_comp_toks = _ns_usage.get("completion_tokens")
            _ns_max_tok = vllm_body.get("max_tokens", MAX_OUTPUT)

            # --- Thinking-only detection (non-streaming) ---
            # When finish_reason is "stop" (NOT a truncation) but the content is
            # empty and only reasoning exists, the model chose to only think.
            # Budget escalation won't help; we need an action nudge.
            _is_thinking_only_ns = (
                _fr not in TRUNCATION_FINISH_REASONS
                and (not _ct or not str(_ct).strip())
                and bool(_rz)
                and not assistant_msg.get("tool_calls")
            )
            
            if _is_broken_output(
                _fr, _ct, _rz,
                completion_tokens=_ns_comp_toks,
                max_tokens=_ns_max_tok,
            ):
                _max_tok_ns = vllm_body.get("max_tokens", MAX_OUTPUT)
                _ns_fb_attempts = 0
                _is_reasoning_exhausted = (not _ct or not str(_ct).strip()) and bool(_rz)
                _prev_escalated_ns = _max_tok_ns

                for _ns_fb_i in range(1, FALLBACK_MAX_ATTEMPTS + 1):
                    _ns_fb_max_tok = _escalate_reasoning_budget(_prev_escalated_ns, _fresh_input_tokens)
                    logger.info(
                        "[%s] PHASE 3: fallback attempt %d/%d (finish_reason=%s, content_type=%s, max_output=%d)",
                        session_key, _ns_fb_i, FALLBACK_MAX_ATTEMPTS,
                        _fr, type(_ct).__name__, _ns_fb_max_tok,
                    )
                    if _is_thinking_only_ns:
                        # Action nudge: tell the model to stop thinking and act
                        _ns_fb_msgs = list(final_messages)
                        _ns_fb_msgs.append({
                            "role": "assistant",
                            "content": "",
                            "reasoning_content": _rz,
                        })
                        _ns_fb_msgs.append({"role": "user", "content": THINKING_ONLY_NUDGE})
                        _ns_fb_msgs = normalize_system_order(_ns_fb_msgs)
                        logger.info(
                            "[%s] PHASE 3: thinking-only nudge attempt %d/%d",
                            session_key, _ns_fb_i, FALLBACK_MAX_ATTEMPTS,
                        )
                    else:
                        _ns_fb_msgs = _build_fallback_messages(final_messages, _ns_fb_max_tok)
                    _ns_fb_body = {
                        "model": VLLM_MODEL,
                        "messages": _ns_fb_msgs,
                        "max_tokens": _ns_fb_max_tok,
                        "stream": False,
                    }
                    _ns_fb_resp, _ = await _call_vllm(_ns_fb_body, False, session_key=session_key, is_goose=_is_goose)
                    _ns_fb_attempts = _ns_fb_i

                    if _ns_fb_resp is not None and _ns_fb_resp.get("choices"):
                        _ns_fb_choice = _ns_fb_resp["choices"][0]
                        _ns_fb_msg = _ns_fb_choice.get("message", {})
                        _ns_fb_content = _ns_fb_msg.get("content") or ""
                        _ns_fb_fr = _ns_fb_choice.get("finish_reason", "stop")
                        # Sync tool_calls from the fresh response so a
                        # previously-truncated tool_call is replaced by the
                        # complete one (or removed if the model chose not to
                        # call a tool on the resend).
                        _ns_fb_tcs = _ns_fb_msg.get("tool_calls")
                        if _ns_fb_tcs is not None:
                            assistant_msg["tool_calls"] = _ns_fb_tcs
                        elif "tool_calls" in assistant_msg:
                            del assistant_msg["tool_calls"]
                    else:
                        _ns_fb_content = ""
                        _ns_fb_fr = "length"

                    assistant_msg["content"] = _ns_fb_content
                    _fr = _ns_fb_fr

                    # Early-exit: reasoning-exhausted and budget hit ceiling with still-empty content
                    if _is_reasoning_exhausted and _ns_fb_max_tok == _prev_escalated_ns and not str(_ns_fb_content).strip():
                        logger.warning(
                            "[%s] PHASE 3: fallback EXHAUSTED (reasoning budget ceiling reached, content empty) after %d attempts. "
                            "Reasoning model exhausted budget, content empty. Recommend increasing max_tokens for reasoning models.",
                            session_key, _ns_fb_attempts,
                        )
                        break

                    if _fr in ("stop", "tool_calls"):
                        logger.info(
                            "[%s] PHASE 3: fallback succeeded on attempt %d/%d.",
                            session_key, _ns_fb_i, FALLBACK_MAX_ATTEMPTS,
                        )
                        break

                    _prev_escalated_ns = _ns_fb_max_tok

                else:
                    logger.warning(
                        "[%s] PHASE 3: fallback EXHAUSTED after %d attempts. Returning best available output.",
                        session_key, _ns_fb_attempts,
                    )
            validated, errors = validate_response(
                assistant_msg, session_key, task_id, VLLM_MODEL,
                bible_info, cut_status,
            )
            usage = vllm_response.get("usage", {})
            resp = {
                "id": vllm_response.get("id", f"chatcmpl-{request_id}"),
                "object": "chat.completion",
                "created": vllm_response.get("created", int(time.time())),
                "model": VLLM_MODEL,
                "choices": [
                    {
                        "index": 0,
                        "message": validated,
                        # Fix 3: Set finish_reason to "tool_calls" when tool_calls present
                        "finish_reason": "tool_calls" if validated.get("tool_calls") else (vllm_response.get("choices") or [{}])[0].get("finish_reason", "stop"),
                    }
                ],
                "usage": usage,
            }

            # Include validation metadata in the response if there were repairs or warnings.
            if validation.repairs_applied:
                resp["validation"] = {
                    "valid": True,
                    "repairs_applied": validation.repairs_applied,
                    "warnings": validation.warnings,
                }
            elif validation.warnings:
                resp["validation"] = {
                    "valid": True,
                    "warnings": validation.warnings,
                }

            _log_structured({
                "ts": datetime.now(timezone.utc).isoformat(),
                "session_key": session_key,
                "model": model_in,
                "total_tokens": final_tokens,
                "cut": bool(cut_result and cut_result.cut),
                "messages_in": len(messages),
                "messages_out": len(final_messages),
                "validation": "pass" if not validation.repairs_applied else "repair",
                "latency_ms": int((time.time() - start_time) * 1000),
                "phase": "all",
                "tail_match": (cut_result.details.get("skipped") == "tail_match") if cut_result and cut_result.details else None,
                "protected_count": min(len(messages), 3),
                "enrichment_tokens": enrichment_tokens,
                "output_tokens": usage.get("completion_tokens", 0) if usage else 0,
                "content_truncated": (bible.total_tokens - final_tokens) if (cut_result and cut_result.cut) else 0,
                "status": 200,
                **_cut_obs(cut_result, bible.total_tokens),
            })

            # Canonical snapshot: prefer vLLM's REAL prompt_tokens (ground
            # truth) for the true current input-token count; fall back to the
            # proxy's own gigatoken count of the window it sent.
            # F1: commit+release already done at end of inner try (before
            # vLLM call). Using _fresh_input_tokens (proxy's gigatoken count)
            # instead of vLLM's prompt_tokens — the lock must be released
            # before the vLLM call, so we can't use the vLLM-reported count.
            _out_tok = usage.get("completion_tokens", 0) if usage else 0
            # [20261112_1] Real-time 0% cache classifier (non-stream path, LOG-ONLY).
            try:
                _record_and_classify_zero_cache(usage.get("prompt_tokens", 0), session_key)
            except Exception:
                pass
            _gen_time = t_vllm_call_end - t_vllm_call_start
            _ttft_ns = _gen_time  # non-stream: first token = full response
            _speed_ns = _out_tok / _gen_time if _gen_time > 0 else 0.0
            _latency_ns = int((time.monotonic() - t_phase0_mono) * 1000)
            _status = "truncated" if _fr in TRUNCATION_FINISH_REASONS else "ok"
            logger.info(
                "[%s] PHASE 3: status=%s | finish_reason=%s | repairs=[%s] | effective_msgs=%d | input_tokens=%d (msgs=%d + tools=%d) | output_tokens=%d | ttft=%.2fs | speed=%.1ft/s | latency=%dms",
                session_key,
                _status,
                _fr or "none",
                ", ".join(validation.repairs_applied) if validation.repairs_applied else "",
                len(final_messages),
                _fresh_input_tokens,
                _fresh_input_tokens - tools_tokens,
                tools_tokens,
                _out_tok,
                _ttft_ns,
                _speed_ns,
                _latency_ns,
            )
            # C2: arm the pending-fork counter if this response requested a
            # subagent. VSC_-guarded + flag-guarded internally; no-op for goose
            # and for responses without a runSubagent tool call.
            try:
                observe_runsubagent(session_key, validated.get("tool_calls"))
            except Exception as _obs_e:
                logger.warning("[subagent] observe_runsubagent failed (non-stream): %s", _obs_e)
            # Fire-and-forget response capture (zero additional latency).
            # Spawns a background task AFTER the response is constructed.
            if _resp_capture is not None:
                try:
                    _rc_content_ns = validated.get("content")
                    _rc_tcs_ns = validated.get("tool_calls")
                    asyncio.create_task(
                        _resp_capture.store_response(
                            session_key=session_key,
                            model=model_in,
                            status_code=200,
                            finish_reason=_fr,
                            content=_rc_content_ns,
                            tool_calls=_rc_tcs_ns,
                            usage=usage if usage else None,
                            output_tokens=_out_tok,
                            latency_ms=_latency_ns,
                            raw_response=vllm_response,
                        )
                    )
                except Exception as _rc_e:
                    logger.warning("response-capture spawn failed (non-stream): %s", _rc_e)

            return JSONResponse(content=resp)
    finally:
        # F5: clean up the in-flight registry entry (only if it's still
        # this request's — compare timestamp to avoid clobbering a newer
        # entry from a subsequent request that replaced ours).
        _entry = _inflight.get(session_key)
        if _entry is not None and _entry[0] == _inflight_ts:
            del _inflight[session_key]
        # F1 safety-net: release the lock only if the commit-point release
        # did not already happen (early-error paths like pipeline crash exit
        # before reaching the commit point).
        # F3: _owner is False once the streaming path transferred release
        # ownership to _outer_stream; the handler must NOT double-release.
        if _owner and not _released:
            _session_locks.release(session_key, _lk)


def main():
    import uvicorn

    # P10: Enforce SINGLE-WORKER. ALL proxy state (vLLM semaphore, session
    # locks/buffers/state, L1 cache, metrics, active leases) is PROCESS-LOCAL.
    # Multiple uvicorn workers would partition that state and break admission
    # control + session consistency. Fail fast if anyone tries to scale out.
    _workers_raw = os.environ.get("CTXPROXY_V2_WORKERS", "").strip()
    # Robust parse: treat empty/absent as 1; reject non-numeric with a clear
    # message instead of an uncaught ValueError.
    if _workers_raw == "":
        _uvicorn_workers = 1
    else:
        try:
            _uvicorn_workers = int(_workers_raw)
        except ValueError:
            logger.critical(
                "REFUSING TO START: CTXPROXY_V2_WORKERS=%r is not a valid integer. "
                "Set it to 1 (proxyv2 is single-worker by design).",
                _workers_raw,
            )
            raise SystemExit(2)
    if _uvicorn_workers != 1:
        logger.critical(
            "REFUSING TO START: CTXPROXY_V2_WORKERS=%d. proxyv2 is SINGLE-WORKER BY DESIGN. "
            "All in-process state (vLLM semaphore, session locks/buffers/state, L1 cache, "
            "metrics, active leases) is process-local; N>1 workers would partition it and "
            "break admission control + session consistency. To scale, migrate that state to "
            "a shared backend (Redis for locks/cache/metrics; PostgreSQL already holds durable "
            "session state) and replace the in-process asyncio.Semaphore with a distributed "
            "admission token first. Set CTXPROXY_V2_WORKERS=1.",
            _uvicorn_workers,
        )
        raise SystemExit(2)

    # Fix 6: Setup structured logging
    _setup_structured_logging()
    # Fix 4: Restrict binding to loopback
    host = os.environ.get("CTXPROXY_V2_HOST", "127.0.0.1")
    port = int(os.environ.get("CTXPROXY_V2_PORT", "9299"))
    uvicorn.run(app, host=host, port=port, log_level="warning", workers=_uvicorn_workers)


if __name__ == "__main__":
    main()
