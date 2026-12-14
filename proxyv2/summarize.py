"""proxyv2 summarization module (state-card / CTXGATE_STATE_V2).

Produces a structured CurrentState from dropped messages via a single Mistral
semantic-delta call. The CurrentState is persisted to proxyv2.current_state
and rendered into a compact state card for the agent-facing addendum.
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from proxyv2.config import (
    GIGATOKEN_MODEL,
    SUMMARIZE_REMOVED_MAX_TOKENS,
    SUMMARY_V2_MAX_TOKENS,
)
from proxyv2.mistral import MISTRAL_MODEL, _BreakerOpen, _check_summarize_breaker, mistral_call
from proxyv2.quality_score import score_state_card
from proxyv2.session_state_model import (
    CurrentState,
    _as_str,
    merge,
    repair_state,
    validate_state,
)
from proxyv2.summary_prompts import (
    V2_DELTA_SCHEMA,
    V2_SYSTEM_PROMPT,
    render_state_digest,
)
from proxyv2.tok.exact import exact_count_messages, exact_count_string
from proxyv2.tok.gt_core import _get_tokenizer

logger = logging.getLogger("proxyv2.summarize")

# Regex patterns for near-duplicate detection (P2#12).
_TIMESTAMP_RE = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}")
_UUID_RE = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
_DECISION_KEYWORDS = re.compile(
    r"\b(decided|chose|we will|must|agreed|concluded)\b", re.IGNORECASE
)
_TECH_IDENTIFIER = re.compile(
    r"(\b\S+\.(py|js|ts|tsx|jsx|java|go|rs|rb|sh|sql|json|ya?ml|toml)\b)"
    r"|(\b[0-9a-f]{7,40}\b)"
    r"|(\bcommit[:\s])"
    r"|(:\d{2,5}\b)"
    r"|(\bdef\s+[A-Za-z_]\w*[(])"
)


def _score_message_relevance(m: dict) -> int:
    """Score a single message's relevance (0-100) for removed-slice selection.

    Deterministic scoring (no LLM, no randomness):
      - Base (any non-trivial message): +5
      - User instructions: +40
      - Decision keywords (decided/chose/must/agreed/concluded): +25
      - Error/exception content (Error/Exception/Traceback/FAILED): +20
      - Technical identifiers (file paths, commit hashes, port numbers): +15
      - Tool results with substance (>200 chars): +10
    """
    role = (m.get("role") or "").lower()
    raw = m.get("content")
    if isinstance(raw, list):
        text = "".join(p.get("text", "") for p in raw if isinstance(p, dict))
    else:
        text = raw or ""
    stripped = text.strip()

    score = 5  # base for any non-trivial message

    if role == "user":
        score += 40

    if _DECISION_KEYWORDS.search(stripped):
        score += 25

    if any(kw in stripped for kw in ("Error", "Exception", "Traceback", "FAILED")):
        score += 20

    if _TECH_IDENTIFIER.search(stripped):
        score += 15

    if role in ("tool", "toolresponse", "tool_response") and len(stripped) > 200:
        score += 10

    return min(score, 100)


def _normalize_for_near_dup(text: str) -> str:
    """Normalize text for near-duplicate detection (P2#12).

    Strips timestamps, UUIDs, and collapses whitespace.
    Catches the same content with slightly different volatile tokens
    (e.g. the same test run with different timestamps).
    """
    t = _TIMESTAMP_RE.sub("", text)
    t = _UUID_RE.sub("", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t



def preprocess_removed_slice(messages: list[dict]) -> list[dict]:
    """Deterministic preprocessing of the removed slice (V2 path only).

    Reduces the slice BEFORE it goes to Mistral:
      1. Remove exact-duplicate tool output blocks.
      2. Remove NEAR-duplicate tool output blocks (P2#12): same content with
         volatile tokens (timestamps/UUIDs) normalized away.
      3. Drop trivial assistant messages (pure acknowledgments).
      4. Drop empty messages.
    Preserves chronological order and any message with decisions/identifiers.
    """
    if not messages:
        return messages

    result: list[dict] = []
    seen_tool_outputs: set[str] = set()
    seen_normalized: set[str] = set()  # P2#12: near-dup keys

    _trivial = frozenset({
        "ok", "okay", "sure", "done", "yes", "no", "thanks", "thank you",
        "got it", "understood", "alright", "sounds good", "let me do that",
        "will do", "on it", "working on it", "gotcha", "yep", "yup", "nope",
    })

    for m in messages:
        role = (m.get("role") or "").lower()
        raw = m.get("content")
        if isinstance(raw, list):
            text = "".join(
                p.get("text", "") for p in raw if isinstance(p, dict)
            )
        else:
            text = raw or ""
        stripped = text.strip()

        if role in ("tool", "toolresponse", "tool_response"):
            key = stripped[:500]
            if key in seen_tool_outputs:
                continue
            seen_tool_outputs.add(key)

            # P2#12: near-duplicate detection — normalize the first 500 chars
            # (strip timestamps, UUIDs, collapse whitespace) and drop the message
            # if a previously seen message normalizes to the same string. This
            # catches the same tool output with slightly different volatile
            # tokens (e.g. the same test run with different timestamps).
            norm_key = _normalize_for_near_dup(stripped[:500])
            if norm_key in seen_normalized:
                logger.debug(
                    "V2: preprocess — near-duplicate tool output dropped "
                    "(normalized first-500 match)")
                continue
            seen_normalized.add(norm_key)

        if role == "assistant" and not m.get("tool_calls"):
            if stripped.lower() in _trivial and len(stripped) < 30:
                continue

        if not stripped:
            continue

        result.append(m)

    return result


def cap_removed_slice_tail(
    messages: list[dict],
    max_tokens: int,
    model: str,
) -> list[dict]:
    """Cap the preprocessed removed-slice to *max_tokens* tokens (P1#4).

    Relevance-aware selection (deterministic, no LLM):
      1. If the total is within budget, return the slice unchanged.
      2. Otherwise, ALWAYS keep the first message (if it is a user message —
         the session objective) and the last 20% of messages by position
         (the most recent work).
      3. Score the remaining (middle) messages with _score_message_relevance()
         and fill the leftover budget with the highest-scoring ones, preserving
         chronological order in the output.
      4. If budget remains after all middle messages are considered, keep more
         from the head (oldest first).
      5. If the always-kept set alone exceeds the budget, fall back to the
         legacy tail-walk so the token cap is NEVER exceeded.

    The output is always in chronological (original) order.
    """
    if not messages:
        return messages

    total = exact_count_messages(messages, model)
    if total <= max_tokens:
        return messages

    n = len(messages)
    per = [exact_count_messages([m], model) for m in messages]

    def _text_of(m: dict) -> str:
        raw = m.get("content")
        if isinstance(raw, list):
            return "".join(p.get("text", "") for p in raw if isinstance(p, dict))
        return raw or ""

    # Always-keep regions (by original index).
    head_idx: set[int] = set()
    if n > 0 and (messages[0].get("role") or "").lower() == "user":
        head_idx.add(0)
    tail_count = max(1, n // 5)  # last 20% (at least 1 message)
    tail_idx = set(range(n - tail_count, n))
    always_kept = head_idx | tail_idx
    middle_idx = [i for i in range(n) if i not in always_kept]

    # Tokens already committed to the always-kept regions.
    committed = sum(per[i] for i in always_kept)
    if committed > max_tokens:
        # The always-kept set alone exceeds the budget. Fall back to the
        # legacy tail-walk so the cap is guaranteed (deterministic).
        kept: list[dict] = []
        running = 0
        for i in range(n - 1, -1, -1):
            if running + per[i] > max_tokens and kept:
                break
            kept.append(messages[i])
            running += per[i]
        kept.reverse()
        logger.debug(
            "V2: slice cap — total=%d tokens, kept=%d msgs (%d tokens), "
            "dropped=%d msgs (head=%d, mid=%d) [fallback tail-walk]",
            total, len(kept), running, n - len(kept), 0, 0,
        )
        return kept

    # Fill the remaining budget with the highest-relevance middle messages.
    remaining_budget = max_tokens - committed
    scored = [(i, _score_message_relevance(messages[i])) for i in middle_idx]
    # Deterministic: sort by score desc, then by original position asc.
    scored.sort(key=lambda t: (-t[1], t[0]))
    chosen = set(always_kept)
    for i, _score in scored:
        if remaining_budget <= 0:
            break
        if per[i] > remaining_budget:
            continue  # does not fit; try the next (smaller) message
        chosen.add(i)
        remaining_budget -= per[i]

    # If budget remains after all middle messages, keep more from the head
    # (oldest first).
    if remaining_budget > 0:
        for i in range(n):
            if remaining_budget <= 0:
                break
            if i in chosen:
                continue
            if per[i] > remaining_budget:
                continue
            chosen.add(i)
            remaining_budget -= per[i]

    # Chronological output (original order).
    kept = [messages[i] for i in sorted(chosen)]
    kept_tokens = sum(per[i] for i in chosen)
    if kept_tokens > max_tokens:
        # Safety net: never exceed the cap. Fall back to the legacy tail-walk.
        kept = []
        running = 0
        for i in range(n - 1, -1, -1):
            if running + per[i] > max_tokens and kept:
                break
            kept.append(messages[i])
            running += per[i]
        kept.reverse()
        kept_tokens = running

    dropped = n - len(kept)
    dropped_head = len([i for i in head_idx if i not in chosen])
    dropped_mid = len([i for i in middle_idx if i not in chosen])
    logger.debug(
        "V2: slice cap — total=%d tokens, kept=%d msgs (%d tokens), "
        "dropped=%d msgs (head=%d, mid=%d)",
        total, len(kept), kept_tokens, dropped, dropped_head, dropped_mid,
    )
    return kept


def build_v2_delta_messages(
    messages: list[dict],
    prev_state,
    model: str,
) -> list[dict]:
    """Build the messages array for the V2 delta-extraction Mistral call.

    The user message contains:
      - <previous_state>: compact CurrentState digest (NOT the 14K narrative)
      - <removed_messages>: preprocessed + capped slice

    The system prompt is V2_SYSTEM_PROMPT (semantic delta extractor).
    """
    preprocessed = preprocess_removed_slice(messages)
    capped = cap_removed_slice_tail(preprocessed, SUMMARIZE_REMOVED_MAX_TOKENS, model)

    tok = _get_tokenizer(model)
    try:
        rendered = tok.apply_chat_template(capped, tokenize=False, add_generation_prompt=False)
    except Exception:
        rendered = "\n".join(
            f"{m.get('role', 'user')}: {m.get('content', '')}" for m in capped
        )

    digest = render_state_digest(prev_state)

    # BOOTSTRAP case (D21 PDCA-1): a FRESH session has no prior state, so the
    # first cut is a baseline-establishment, NOT a delta. The base prompt frames
    # objective_change as "null if unchanged" — with no baseline the model emits
    # null, the merged CurrentState gets a blank objective, validate_state fails,
    # and the V2 path silently falls back to the local path. Tell the model
    # explicitly that a bootstrap must emit the FULL initial state. This branch
    # only fires when prev_state is None, so the normal delta path is untouched.
    if prev_state is None:
        bootstrap_note = (
            "\n<bootstrap>\n"
            "This is a FRESH session: <previous_state> is (none). This is a BOOTSTRAP, "
            "not a delta. Establish the baseline: objective_change MUST be the "
            "session's objective (non-null), and emit execution_position, next_action, "
            "and every active task you can identify in the slice. Do NOT emit null for "
            "objective_change.\n"
            "</bootstrap>\n"
        )
    else:
        bootstrap_note = ""

    user_text = (
        "<previous_state>\n"
        + digest + "\n"
        + "</previous_state>\n"
        + bootstrap_note
        + "<removed_messages>\n"
        + rendered + "\n"
        + "</removed_messages>\n"
        + "Emit the compact delta JSON object now."
    )

    return [
        {"role": "system", "content": V2_SYSTEM_PROMPT},
        {"role": "user", "content": user_text},
    ]



def parse_delta_response(response: Any) -> dict | None:
    """Parse a Mistral delta response into a validated delta dict.

    Returns the delta dict if valid, None if unparseable/invalid.
    """
    if not isinstance(response, dict):
        return None

    if response.get("__empty") or response.get("__deterministic_4xx"):
        return None

    valid = True
    tu = response.get("task_updates")
    if tu is not None:
        if not isinstance(tu, list):
            valid = False
        else:
            for item in tu:
                if not isinstance(item, dict):
                    valid = False
                    break
                for k in ("id", "description", "status"):
                    if k not in item:
                        valid = False
                        break
                if not valid:
                    break

    for key in ("new_blockers", "resolved_blockers", "new_decisions",
                "new_constraints", "evidence_refs"):
        v = response.get(key)
        if v is not None:
            if not isinstance(v, list):
                valid = False
                break
            for item in v:
                if not isinstance(item, str):
                    valid = False
                    break
            if not valid:
                break

    for key in ("objective_change", "execution_position", "next_action"):
        v = response.get(key)
        if v is not None and not isinstance(v, str):
            valid = False
            break

    cd = response.get("changed_decisions")
    if cd is not None:
        if not isinstance(cd, list):
            valid = False
        else:
            for item in cd:
                if not isinstance(item, dict) or "old" not in item or "new" not in item:
                    valid = False
                    break

    if not valid:
        logger.warning("parse_delta_response: invalid delta structure, keys=%s",
                       list(response.keys()))
        return None

    return response


def delta_to_merge_deltas(delta: dict, prev_state) -> dict:
    """Convert a parsed V2 delta object into the merge() input format.

    merge() expects: objective, execution_position, next_action, add_items,
    set_status, remove_items, supersede_items, blockers, decisions,
    constraints, evidence_refs.

    Blockers are a REPLACE operation in merge(), so we compose the full new
    list here: previous blockers minus resolved, plus new ones.
    """
    out: dict = {}

    if delta.get("objective_change"):
        out["objective"] = delta["objective_change"]
    if delta.get("execution_position"):
        out["execution_position"] = delta["execution_position"]
    if delta.get("next_action"):
        out["next_action"] = delta["next_action"]

    add_items: list[dict] = []
    set_status: list[dict] = []
    for tu in (delta.get("task_updates") or []):
        if not isinstance(tu, dict):
            continue
        item_id = tu.get("id", "")
        desc = tu.get("description", "")
        status = tu.get("status", "ACTIVE")
        evidence = tu.get("evidence")
        if not item_id:
            continue
        entry = {"id": item_id, "description": desc, "status": status}
        if evidence:
            entry["evidence"] = evidence
        add_items.append(entry)
        set_status.append({"id": item_id, "status": status})

    if add_items:
        out["add_items"] = add_items
    if set_status:
        out["set_status"] = set_status

    # Blockers: compose the full new list (merge replaces the whole list).
    prev_blockers = list(prev_state.blockers) if prev_state is not None else []
    resolved = [b.strip().lower() for b in (delta.get("resolved_blockers") or [])]
    remaining = [
        b for b in prev_blockers
        if b.strip().lower() not in resolved
    ]
    out["blockers"] = remaining + list(delta.get("new_blockers") or [])

    if delta.get("new_decisions"):
        out["decisions"] = list(delta["new_decisions"])

    # P1#6: changed_decisions — replace an existing decision. Each {old, new}
    # pair becomes a merge op: merge() removes `old` from the decisions list and
    # appends `new`. If `old` is not in the current state, merge() logs a
    # WARNING and skips the pair (orphan prevention — the new text is NOT added).
    cd = delta.get("changed_decisions")
    if cd:
        out["changed_decisions"] = [
            {"old": _as_str(item.get("old")), "new": _as_str(item.get("new"))}
            for item in cd
            if isinstance(item, dict)
        ]

    if delta.get("new_constraints"):
        out["constraints"] = list(delta["new_constraints"])
    if delta.get("evidence_refs"):
        out["evidence_refs"] = list(delta["evidence_refs"])

    return out


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------
@dataclass


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------
@dataclass
class CutSummary:
    """Result of a summarization pass over dropped messages.

    In the state-card (CTXGATE_STATE_V2) path the authoritative state is the
    CurrentState stored via store_current_state(). The CutSummary carries
    metadata about the summarization call (tokens, model, success/failure)
    and flags for the server to handle edge cases (store failure, abort).
    """

    tokens_used: int
    model: str
    timestamp: str  # ISO format (UTC)
    success_count: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    degradation_reason: str = ""
    degraded: bool = False
    v2_state_store_failed: bool = False
    aborted_uncut: bool = False
    # PHASE 1.2 deterministic state-card quality score (0-100) + verdict word.
    # 0/"FALLBACK" when the local fallback was used (Mistral unavailable/invalid).
    quality_score: int = 0
    quality_verdict: str = ""
    # 20261125_65: WHY the fallback was triggered (distinguishes the failure
    # class so the terminal log line and operator action are accurate).
    # Valid values: "lm_unavailable" (breaker/timeout/HTTP error/exception),
    # "parse_failed" (unparseable/truncated output), "validation_failed"
    # (state invalid after repair), "store_failed" (DB store failed),
    # "" (no failure — normal success).
    failure_type: str = ""
    # 20261125_65: the state_version of the CurrentState stored this pass (0 when
    # no state was stored, e.g. fallback). Lets PHASE 2 tell a NEW card (just
    # stored) from a STALE one (replayed from a prior cut).
    state_version: int = 0


async def summarize_all_parallel(
    messages: list[dict],
    client=None,
    timeout: float | None = None,
    session_key: str = "",
) -> CutSummary:
    """Produce a structured CurrentState from dropped messages via the V2
    semantic-delta path. This is the single, unconditional summarization path.

    The function NEVER raises. It always returns a CutSummary.
    """
    import time as _time

    if timeout is not None:
        D = timeout
    else:
        D = float(os.environ.get("SUMMARIZE_TIMEOUT_S", "180"))

    t_start = _time.monotonic()

    try:
        return await _summarize_v2_delta(
            messages=messages,
            client=client,
            D=D,
            t_start=t_start,
            session_key=session_key,
        )
    except Exception:
        logger.exception(
            "summarize_all_parallel: V2 path failed, returning local fallback. session=%s",
            session_key,
        )
        return _v2_local_fallback(messages, None, session_key, failure_type="lm_unavailable")
async def _summarize_v2_delta(
    messages: list[dict],
    client,
    D: float,
    t_start: float,
    session_key: str,
) -> CutSummary:
    """V2 delta-extraction path (CTXGATE_STATE_V2=ON).

    Makes ONE Mistral call with the V2 delta schema, merges the result
    into the previous CurrentState, validates, and stores. Falls back
    to the local fallback if the delta is invalid or Mistral fails.
    """
    import time as _time

    # 1. Load the previous CurrentState.
    # V2 U3 data-integrity guard (mirrors the always-on legacy guard): if the
    # state fetch RAISES for a CONFIRMED existing session (total_cuts > 0),
    # abort uncut — do NOT treat it as a fresh session (that would let a
    # bootstrap delta overwrite the accumulated state).
    prev_state: CurrentState | None = None
    _state_fetch_raised = False
    _total_cuts = 0
    if session_key:
        try:
            from proxyv2.db.session_state_repo import get_state
            _st = await get_state(session_key)
            _total_cuts = int(_st.get("total_cuts", 0)) if _st else 0
        except Exception:
            _total_cuts = 0
        try:
            from proxyv2.db.persist import load_current_state
            prev_state = await load_current_state(session_key)
        except Exception:
            logger.warning("[%s] V2: load_current_state failed", session_key, exc_info=True)
            prev_state = None
            _state_fetch_raised = True
        if _state_fetch_raised and _total_cuts > 0:
            logger.warning(
                "[%s] PHASE 1.2: U3 ABORT-UNCUT (V2) | state fetch raised for EXISTING "
                "session (total_cuts=%d) | aborting, forwarding UNcut",
                session_key, _total_cuts,
            )
            return CutSummary(
                tokens_used=0,
                model="aborted-uncut",
                timestamp=datetime.now(timezone.utc).isoformat(),
                success_count=0,
                degraded=True,
                degradation_reason="state_fetch_failed_existing_session",
                aborted_uncut=True,
            )

    # P2#10: state-version / cut-offset desync detection (diagnostic only).
    # Each real cut bumps state_version by 1, so state_version should track
    # total_cuts closely. If the loaded state is MORE THAN 5 versions behind
    # the session's total_cuts, the state is likely stale (e.g. a store
    # failure on a prior cut, or a re-bootstrap). We do NOT abort or modify
    # anything — just log a WARNING so the desync is visible in the logs.
    if prev_state is not None and _total_cuts > prev_state.state_version + 5:
        logger.warning(
            "[%s] V2: state desync — state_version=%d but total_cuts=%d "
            "(diff=%d); state may be stale",
            session_key, prev_state.state_version, _total_cuts,
            _total_cuts - prev_state.state_version,
        )

    # P1#5: capture the call type NOW (before step 5 may reassign prev_state
    # to a fresh CurrentState in the bootstrap case). bootstrap = fresh session
    # (no prior state); incremental = a delta on top of an existing state.
    _call_type = "bootstrap" if prev_state is None else "incremental"

    # 2. Build V2 delta messages
    msgs = build_v2_delta_messages(messages, prev_state, GIGATOKEN_MODEL)

    # 3. ONE Mistral call with V2 schema
    response = None
    usage: dict = {}
    try:
        _check_summarize_breaker()
    except _BreakerOpen:
        logger.info("[%s] V2: circuit breaker OPEN, falling back", session_key)
        return _v2_local_fallback(messages, prev_state, session_key, failure_type="lm_unavailable")

    remaining = D - (_time.monotonic() - t_start)
    if remaining <= 3.0:
        logger.warning("[%s] V2: insufficient time remaining=%.1fs", session_key, remaining)
        return _v2_local_fallback(messages, prev_state, session_key, failure_type="lm_unavailable")

    # P1#5: wall-clock latency of the Mistral call (for the metrics log line).
    _call_t0 = _time.monotonic()
    try:
        result = await asyncio.wait_for(
            mistral_call(
                messages=msgs,
                system=V2_SYSTEM_PROMPT,
                is_summarization=True,
                etl_max_output=SUMMARY_V2_MAX_TOKENS,
                temperature=0.1,
                json_mode=True,
                schema=V2_DELTA_SCHEMA,
                reject_truncated=True,
                client=client,
                return_usage=True,
                session_key=session_key,
                max_wait=remaining,
                max_tokens=SUMMARY_V2_MAX_TOKENS,
            ),
            timeout=remaining,
        )
        if isinstance(result, tuple) and len(result) == 2:
            response, usage = result
        elif isinstance(result, dict):
            response, usage = result, {}
    except asyncio.TimeoutError:
        logger.warning("[%s] V2: mistral call timed out", session_key)
    except Exception:
        logger.warning("[%s] V2: mistral call failed", session_key, exc_info=True)
    _latency_ms = int((_time.monotonic() - _call_t0) * 1000)

    # 3b. P2#9: explicit truncation check. mistral_call(reject_truncated=True)
    # returns the (truncated) content AND stamps usage_info["finish_reason"] when
    # the model hit its output cap (finish_reason in length/model_length). A
    # truncated delta JSON is INVALID — do not rely on the JSON parse failing by
    # accident; detect the truncation explicitly and fall back deterministically.
    _finish_reason = (usage or {}).get("finish_reason")
    if _finish_reason in ("length", "model_length"):
        logger.warning(
            "[%s] V2: Mistral output truncated (finish_reason=length) — falling back",
            session_key,
        )
        return _v2_local_fallback(messages, prev_state, session_key, failure_type="parse_failed")

    # 4. Parse the delta
    delta = parse_delta_response(response) if response is not None else None

    if delta is None:
        logger.warning("[%s] V2: delta parse failed, falling back", session_key)
        return _v2_local_fallback(messages, prev_state, session_key, failure_type="parse_failed")

    # 5. Convert to merge deltas and merge
    try:
        merge_deltas = delta_to_merge_deltas(delta, prev_state)
        if prev_state is None:
            # First cut (bootstrap): create a fresh state. The bootstrap prompt
            # instructs the model to emit the full initial state; objective_change
            # is the objective. (If the model still emits null, validate_state
            # below catches the blank objective and we fall back cleanly.)
            prev_state = CurrentState(
                objective=delta.get("objective_change") or "",
                execution_position=delta.get("execution_position") or "",
                next_action=delta.get("next_action") or "",
                state_version=0,
            )
        new_state = merge(prev_state, merge_deltas)
    except Exception:
        logger.warning("[%s] V2: merge failed", session_key, exc_info=True)
        return _v2_local_fallback(messages, prev_state, session_key, failure_type="lm_unavailable")

    # 6. Validate
    # 20261125_65: a validation failure due to terminal items lacking evidence
    # NO LONGER discards the entire (valid) Mistral output. We repair those
    # specific items in place (downgrade DONE/SHIPPED -> IN_PROGRESS) and store
    # the rest. Only if problems REMAIN after repair (a different, unrepairable
    # validation rule) do we fall back.
    problems = validate_state(new_state)
    if problems:
        logger.warning("[%s] V2: state validation found issues: %s", session_key, problems)
        new_state, repairs = repair_state(new_state)
        if repairs:
            logger.warning("[%s] V2: state repaired: %s", session_key, repairs)
        problems = validate_state(new_state)
        if problems:
            logger.warning(
                "[%s] V2: state validation still failing after repair: %s — falling back",
                session_key, problems,
            )
            return _v2_local_fallback(messages, prev_state, session_key, failure_type="validation_failed")

    # 7. Store
    # P1#2 (20261122_30): a store failure is NOT silent. We set
    # v2_state_store_failed=True + degraded=True on the CutSummary so the
    # server PHASE 2 branch knows the merged state was NOT persisted and must
    # not render a fresh state card from it. The request is never crashed.
    _store_failed = False
    if session_key:
        try:
            from proxyv2.db.persist import store_current_state
            await store_current_state(session_key, new_state)
        except Exception:
            _store_failed = True
            logger.warning(
                "[%s] V2: store_current_state FAILED — state not persisted; "
                "next cut may re-bootstrap", session_key, exc_info=True,
            )

    # 8. Build CutSummary from the merged state
    input_tokens = exact_count_messages(msgs, GIGATOKEN_MODEL)
    output_tokens = usage.get("completion_tokens", 0)


    # P1#5: V2 efficiency metrics. call_type distinguishes bootstrap (fresh
    # session, prev_state was None) from incremental cuts; retry_count is the
    # number of 402/503 backoff attempts; truncated flags a length-capped
    # response; digest_tokens is the size of the <previous_state> digest sent
    # to Mistral; latency_ms is the wall-clock time of the Mistral call.
    _retry_count = int((usage or {}).get("retry_count", 0) or 0)
    _truncated = _finish_reason in ("length", "model_length")
    _digest_tokens = exact_count_string(
        render_state_digest(new_state), GIGATOKEN_MODEL
    )
    logger.info(
        "[%s] V2: delta merged | version=%d | type=%s | tokens_in=%d | "
        "tokens_out=%d | digest=%d | retries=%d | truncated=%s | latency=%dms",
        session_key, new_state.state_version, _call_type, input_tokens,
        output_tokens, _digest_tokens, _retry_count, _truncated, _latency_ms,
    )

    # PHASE 1.2: deterministic state-card quality score (measurement only,
    # non-fatal — a scoring bug must never break the summarization path).
    _qs = {"score": 0, "verdict": "NA", "breakdown": {}, "weakness": "n/a"}
    try:
        _qs = score_state_card(delta, new_state, degraded=False)
        logger.info(
            "[%s] PHASE 1.2: STATE-CARD QUALITY | score=%d/100 | verdict=%s | core=%d specificity=%d work=%d concision=%d | weakness=%s",
            session_key, _qs["score"], _qs["verdict"],
            _qs["breakdown"].get("core", 0), _qs["breakdown"].get("specificity", 0),
            _qs["breakdown"].get("work", 0), _qs["breakdown"].get("concision", 0),
            _qs["weakness"],
        )
    except Exception:
        logger.info(
            "[%s] PHASE 1.2: STATE-CARD QUALITY | score=NA | verdict=NA | weakness=scoring_error",
            session_key, exc_info=True,
        )
        _qs = {"score": 0, "verdict": "NA", "breakdown": {}, "weakness": "scoring_error"}

    # success_count=1 reflects the single V2 state write (current_state table).
    return CutSummary(
        tokens_used=input_tokens + output_tokens,
        model=MISTRAL_MODEL,
        timestamp=datetime.now(timezone.utc).isoformat(),
        success_count=1,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        # P1#2 (20261122_30): surface the store failure. The merged state is
        # valid (Mistral produced it) but was NOT persisted, so the next cut
        # will re-bootstrap from the last good stored state (or None).
        v2_state_store_failed=_store_failed,
        degraded=_store_failed,
        degradation_reason=(
            "v2_state_store_failed"
            if _store_failed
            else ""
        ),
        quality_score=int(_qs.get("score", 0) or 0),
        quality_verdict=str(_qs.get("verdict", "") or ""),
        # 20261125_65: a store failure is a distinct failure class (the state
        # was valid + merged but NOT persisted). Empty on a clean success.
        failure_type="store_failed" if _store_failed else "",
        state_version=new_state.state_version,
    )




def _v2_local_fallback(
    messages: list[dict],
    prev_state: "CurrentState | None",
    session_key: str,
    failure_type: str = "lm_unavailable",
) -> CutSummary:
    """Local fallback for the V2 path (Mistral unavailable / invalid delta).

    Returns a minimal degraded CutSummary so the cut process completes.
    The CurrentState is NOT updated (no state change is recorded), so the
    next cut will re-attempt with the same previous state.

    failure_type records WHY the fallback was triggered (lm_unavailable /
    parse_failed / validation_failed / store_failed) so the terminal log line
    and operator action are accurate.
    """
    # PHASE 1.2: surface the degraded quality score. The local fallback is a
    # safety net, not quality output -> score 0, verdict FALLBACK (non-fatal).
    _qs = {"score": 0, "verdict": "FALLBACK", "breakdown": {}, "weakness": "mistral_unavailable_or_invalid_output"}
    try:
        _qs = score_state_card(None, None, degraded=True)
    except Exception:
        logger.info(
            "[%s] PHASE 1.2: STATE-CARD QUALITY | score=NA | verdict=NA | weakness=scoring_error",
            session_key, exc_info=True,
        )
        _qs = {"score": 0, "verdict": "NA", "breakdown": {}, "weakness": "scoring_error"}
    logger.info(
        "[%s] PHASE 1.2: STATE-CARD QUALITY | score=%d/100 | verdict=%s | weakness=%s (local-fallback)",
        session_key, _qs["score"], _qs["verdict"], _qs["weakness"],
    )
    return CutSummary(
        tokens_used=0,
        model="local-fallback",
        timestamp=datetime.now(timezone.utc).isoformat(),
        success_count=0,
        degraded=True,
        degradation_reason="v2_local_fallback",
        quality_score=int(_qs.get("score", 0) or 0),
        quality_verdict=str(_qs.get("verdict", "") or ""),
        failure_type=failure_type,
    )

