"""Phase 1 - the precise surgical cut.

Given a Bible, decide whether the message set exceeds the configured threshold
and, if so, perform EXACTLY ONE precise surgical cut so the result lands at-or-under
the post-cut floor (int(MAX_INPUT * POST_CUT_FLOOR_RATIO)).

Guarantees
----------
* Token counting goes through gigatoken exclusively (proxy.token.exact).
* The cut algorithm goes through agent-message-trim exclusively
  (proxy.vendor.agent_message_trim.trim_messages).
* Cut history is recorded in chunkedbuffer (proxy.vendor.chunkedbuffer).
* The cut is idempotent: if the uncut tail matches the tail recorded after a
  previous cut, we do NOT re-cut (never re-cut recorded history).
* At most one cut per request scope (SingleCutGuard).
* The cut never raises on normal operation; on unexpected failure it degrades
  gracefully to returning the original messages with cut=False.

Protected messages (NEVER touched by the cut, always kept):
  * 1st system message (index 0 if role=system)
  * 1st user message (first role=user)
  * last user message (final role=user in the list)
Everything else (middle/rolling-window messages) is droppable.

The cut uses the drop_middle strategy: it preserves the protected messages and
removes the oldest droppable (non-protected) messages/groups first, binary-
searching for the minimum removal that fits under the post-cut floor.
"""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field

from proxyv2.bible import Bible, build_bible
from proxyv2.config import CUT_TOLERANCE_RATIO, SAFETY_MARGIN
from proxyv2.addendum_layout import find_addendum_index
from proxyv2.message_structure import _boilerplate_depth
from proxyv2.message_classifier import classify_all as _mc_classify_all, last_human as _mc_last_human
from proxyv2.rolling_hash import message_sha256

# The ONLY allowed token counter (gigatoken).
from proxyv2.tok.exact import exact_count_messages
from proxyv2.validate import validate_openai_conformance

# The ONLY allowed cut tool.
from proxyv2.vendor.agent_message_trim import trim_messages, _group_boundaries

# The cut-history buffer.
from proxyv2.vendor.chunkedbuffer import Buffer, make_cut_entry

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Single-cut-per-request guard
# ---------------------------------------------------------------------------
class SingleCutViolation(RuntimeError):
    """Raised when a second cut is attempted in the same request scope."""


class SingleCutGuard:
    """Ensures at most one cut per request scope (keyed by session)."""

    def __init__(self) -> None:
        self._cut_done = False


    def assert_(self, context: str = "") -> None:
        if self._cut_done:
            raise SingleCutViolation(
                f"Second cut detected in same request scope ({context}). "
                "Only one cut per request is permitted."
            )
        self._cut_done = True


_request_guards: dict[str, SingleCutGuard] = {}


def begin_request_scope(session_key: str) -> SingleCutGuard:
    g = SingleCutGuard()
    _request_guards[session_key] = g
    return g


def end_request_scope(session_key: str) -> None:
    _request_guards.pop(session_key, None)


def get_request_guard(session_key: str) -> SingleCutGuard:
    if session_key not in _request_guards:
        _request_guards[session_key] = SingleCutGuard()
    return _request_guards[session_key]


# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------
@dataclass
class CutResult:
    """Outcome of the Phase-1 precise-cut decision."""
    messages: list[dict]
    tokens: int
    cut: bool = False
    num_removed: int = 0
    new_bible: Bible | None = None
    details: dict = field(default_factory=dict)
    dropped_messages: list[dict] = field(default_factory=list)
    new_dropped_messages: list[dict] = field(default_factory=list)



# ---------------------------------------------------------------------------
# Protected-message identification
# ---------------------------------------------------------------------------
def _protected_indices(messages: list[dict]) -> set[int]:
    """Identify the indices of PROTECTED messages that the cut must never touch.

    Protected (always kept, across EVERY path — cut AND no-cut):
      * FIRST system message (wherever it appears — 1st role=system)
      * FIRST user message (the conversation SEED — defines the task)
      * the first NON-BOILERPLATE message (the true seed for VSC env-boilerplate)
      * the STATE-CARD addendum ([CONTEXT RESTORATION]) if present
      * the LAST genuine user message (last HUMAN per message_classifier) —
        protected with the EXACT same lifecycle as state_card: it survives all
        cuts and can only be replaced when a NEW last_user is detected.
    Everything else (middle / rolling-window messages) is droppable.
    """
    protected: set[int] = set()

    # 1st system message (protect the first system wherever it appears)
    first_system: int | None = next(
        (i for i, m in enumerate(messages) if m.get("role") == "system"),
        None,
    )
    if first_system is not None:
        protected.add(first_system)

    # 1st user message (the seed)
    first_user: int | None = next(
        (i for i, m in enumerate(messages) if m.get("role") == "user"),
        None,
    )
    if first_user is not None:
        protected.add(first_user)

    # The first NON-BOILERPLATE message is the true seed (the task). For
    # clients that inject leading boilerplate user messages (e.g. VSC's
    # <environment_info> env-user), the FIRST user is boilerplate and the REAL
    # task is the first non-boilerplate message. Protect it so the cut never
    # drops the task. (For goose, bp points at the same first user already
    # protected above, so this is a no-op there.)
    bp = _boilerplate_depth(messages)
    if bp < len(messages) and messages[bp].get("role") == "user":
        protected.add(bp)

    # The STATE-CARD addendum ([CONTEXT RESTORATION]) if present in the
    # incoming list (post-compaction clients include it in their history).
    # No-op (returns None) on a fresh pre-compaction list, where the card is
    # injected later in PHASE 2.
    card_idx = find_addendum_index(messages)
    if card_idx is not None:
        protected.add(card_idx)

    # The LAST genuine user message (HUMAN per message_classifier), protected
    # with the EXACT same lifecycle as the state_card: it survives all cuts and
    # can only be replaced when a NEW last_user is detected (a new user message
    # that becomes the new last_user). This mirrors the state_card protection:
    # once established, it is in the protected set so the cut algorithm does
    # NOT remove it. No-op if the last HUMAN is already protected (e.g. it IS
    # the seed/first user, or it IS the state-card addendum — though the
    # state_card is classified as STATE_CARD, not HUMAN, so they are distinct).
    _lh = _mc_last_human(_mc_classify_all(messages))
    if _lh is not None:
        protected.add(_lh.idx)

    return protected


def _extract_protected_canonical(messages: list[dict]) -> dict:
    """Persist canonical content of the protected trio (first system, first
    user, last user) so a post-restart no-cut turn can replay the EXACT
    cut-time content (stable SHA) even if the client's current copy drifted.
    Returns {str(index): message_dict}."""
    prot = _protected_indices(messages)
    return {str(i): messages[i] for i in sorted(prot)}


def _reinsert_protected(messages: list[dict], kept: list[dict]) -> list[dict]:
    """Ensure every protected message survives the cut.

    agent-message-trim natively protects all system + first user + last user,
    but protects ALL system, not just the first. To guarantee the exact
    protected contract, we re-insert any protected message that was dropped,
    then restore the original ordering.

    Returns a new list (originals not mutated).
    """
    prot = _protected_indices(messages)
    if not prot:
        return list(kept)

    kept_ids = {id(m) for m in kept}
    missing = [m for i, m in enumerate(messages) if i in prot and id(m) not in kept_ids]
    if not missing:
        return list(kept)

    # Merge: keep existing kept order, insert missing protected at their
    # original positions, then sort by original index to restore ordering.
    merged = list(kept) + missing
    # Map each object to its original index (stable for kept, original for missing)
    orig_index = {id(m): i for i, m in enumerate(messages)}
    merged.sort(key=lambda m: orig_index.get(id(m), len(messages)))
    return merged


def _protected_min_tokens(messages: list[dict], token_counter) -> int:
    """F9: Sum the token cost of exactly the PROTECTED messages.

    The protected trio (first system, first user, last user) is inviolable —
    the trimmer will never drop them. This function returns their combined
    token cost so the cut target can be clamped to a physically achievable
    lower bound. Without this clamp, the F8 gate-token adjustment can drive
    the target below the protected floor, making the target unachievable and
    triggering a misleading "FLOOR VIOLATED … Bug in swap logic" error.

    Parameters
    ----------
    messages : list[dict]
        The full message list.
    token_counter : callable
        A callable that takes a list of message dicts and returns an int
        token count (e.g. the gigatoken-based _counter closure).

    Returns
    -------
    int
        Total token count of the protected messages (0 if none).
    """
    prot = _protected_indices(messages)
    if not prot:
        return 0
    prot_msgs = [messages[i] for i in sorted(prot)]
    return token_counter(prot_msgs)


# ---------------------------------------------------------------------------
# chunkedbuffer record framing (JSON lines)
# ---------------------------------------------------------------------------
def _append_record(buffer: Buffer, record: dict) -> int:
    """Append a JSON-line record to the buffer; return its byte offset."""
    offset = buffer.total_size
    data = (json.dumps(record, separators=(",", ":")) + "\n").encode("utf-8")
    buffer.write(data)
    return offset


def _read_records(buffer: Buffer) -> list[dict]:
    """Read all JSON-line records currently in the buffer (unread region)."""
    raw = buffer.peek(buffer.remaining)
    if not raw:
        return []
    recs: list[dict] = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            recs.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return recs




def _read_last_tail_record(buffer: Buffer) -> dict | None:
    """Return the full most recent 'tail' record dict, if any."""
    rec: dict | None = None
    for r in _read_records(buffer):
        if r.get("type") == "tail":
            rec = r
    return rec


_MAX_CUT_HISTORY_RECORDS = 32
_KEEP_ON_COMPACT = 8


def _compact_cut_history(buffer: Buffer) -> None:
    """Cap cut-history growth.

    The last tail record is the only one consumed by `_read_last_tail_record`
    and `_build_no_cut_window`. Older records are dead weight. When the buffer
    exceeds `_MAX_CUT_HISTORY_RECORDS`, rewrite it as JSONL containing only the
    last `_KEEP_ON_COMPACT` records. The `cut_count` field (used only in
    `details`, never read downstream) remains monotonic for any live session.
    """
    records = _read_records(buffer)
    if len(records) <= _MAX_CUT_HISTORY_RECORDS:
        return
    kept = records[-_KEEP_ON_COMPACT:]
    new_data = b"".join(
        (json.dumps(r, separators=(",", ":")) + "\n").encode("utf-8")
        for r in kept
    )
    buffer.clear()
    buffer.write(new_data)


# ---------------------------------------------------------------------------
def _check_prefix_intact(original: list[dict], kept: list[dict]) -> bool | None:
    """FIX 3: Check if the first 3 messages of the original are intact in kept."""
    if len(original) < 3 or len(kept) < 3:
        return None
    for i in range(3):
        if original[i].get("role") != kept[i].get("role"):
            return False
        if original[i].get("content") != kept[i].get("content"):
            return False
    return True


# ---------------------------------------------------------------------------
# Stage 1 - value-aware tool-call pruner (runs before the middle cut)
# ---------------------------------------------------------------------------
def tool_call_prune(
    messages: list[dict],
    n_newest: int = 7,
    protected: set[int] | None = None,
) -> tuple[list[dict], list[dict]]:
    """Stage-1 value-aware tool-call pruner.

    Keeps:
      * all system messages,
      * all user messages,
      * all pure-assistant messages (assistant with NO tool_calls = conclusions),
      * the *n_newest* NEWEST tool-call groups (atomic: assistant-with-tool_calls
        + its contiguous role=tool responses).

    Removes:
      * all OLDER tool-call groups (the assistant-with-tool_calls message AND
        every one of its role=tool responses, as an atomic unit).

    A tool-call group is identified by ``_group_boundaries``: a group is a
    single message when start == end (system / user / pure-assistant) and a
    multi-message span when start < end (an assistant-with-tool_calls plus its
    tool responses). Because pure-assistant / user / system messages are
    single-message groups, they are structurally never selected for pruning -
    this guarantees every conclusion, user turn, and system prompt survives.

    The function is a PURE function of its input (same input -> same output),
    matching the stateless proxy contract: Goose resends the full history every
    request, so there is no cross-request memory of what was pruned before.
    Pruning an already-pruned list (which has <= n_newest groups) is a no-op.

    Parameters
    ----------
    messages : list[dict]
        The OpenAI-format message list (the incoming full history).
    n_newest : int
        Number of NEWEST tool-call groups to keep. Older groups are removed.
        Default 9 (per the design). 0 or negative disables pruning.
    protected : set[int] | None
        Indices that must NEVER be removed (from ``_protected_indices``). Any
        tool-call group containing a protected index is skipped (kept), so the
        protected contract is never violated.

    Returns
    -------
    tuple[list[dict], list[dict]]
        (kept, removed). ``kept`` is the pruned message list (new list; input
        not mutated). ``removed`` is the list of pruned messages (the older
        tool-call groups, in original order) - these are handed to the
        hybrid Mistral summarizer via ``precise_cut(pre_pruned=...)``.
        When there is nothing to prune, ``removed`` is empty and ``kept`` is a
        copy of the input.
    """
    if n_newest is None or n_newest <= 0:
        return list(messages), []

    groups = _group_boundaries(messages)

    # Tool-call groups are the multi-message spans (start < end). Single
    # messages (system / user / pure-assistant) have start == end and are
    # therefore never pruned.
    tc_groups = [(gs, ge) for (gs, ge) in groups if gs < ge]

    if len(tc_groups) <= n_newest:
        # Nothing to prune: at most n_newest tool-call groups present.
        return list(messages), []

    # Keep the NEWEST n_newest groups; remove the older ones (oldest first).
    groups_to_remove = tc_groups[:-n_newest]

    remove_set: set[int] = set()
    for (gs, ge) in groups_to_remove:
        # Never remove a group that contains a protected index.
        if protected and any(idx in protected for idx in range(gs, ge + 1)):
            continue
        for idx in range(gs, ge + 1):
            remove_set.add(idx)

    if not remove_set:
        return list(messages), []

    kept = [m for i, m in enumerate(messages) if i not in remove_set]
    removed = [m for i, m in enumerate(messages) if i in remove_set]
    return kept, removed


def precise_cut(
    bible: Bible,
    threshold: int | None = None,
    *,
    post_cut_floor: int | None = None,
    guard: SingleCutGuard | None = None,
    summary_offset: int = 0,
    addendum_tokens: int = 0,
    gate_tokens: int | None = None,
    pre_pruned: list[dict] | None = None,
    pre_prune_total: int | None = None,
) -> CutResult:
    """Perform the Phase-1 precise surgical cut decision.

    Parameters
    ----------
    bible : Bible
        The Phase-0 Bible describing the incoming message set.
    threshold : int, optional
        The trigger threshold (cut happens when total > threshold). Defaults to
        bible.threshold (the config.THRESHOLD constant).
    post_cut_floor : int, optional
        The ceiling the cut must bring the result down to-or-under. Defaults to
        bible.config.post_cut_floor (int(MAX_INPUT * POST_CUT_FLOOR_RATIO)).
    guard : SingleCutGuard, optional
        An explicit guard. If None, one is looked up / created for
        bible.session_key.
    summary_offset : int, optional
        Cumulative tokens removed by all prior cuts (persisted in DB).
        Used to compute effective_tokens = input_tokens - summary_offset.
        Default 0 (no prior cut → effective_tokens = full input_tokens).
    addendum_tokens : int, optional
        Token count of the session-state addendum (SCS addendum) already
        known from the DB. Used in the overflow-prevention check to determine
        whether a cut is necessary even when effective_tokens is below the
        threshold. Default 0.
    gate_tokens : int, optional
        The true canonical window token count (includes snapshot messages not
        present in bible.messages). When provided, this value is used as
        effective_tokens for the threshold/overflow decision instead of
        computing from bible.total_tokens. This ensures the cut gate reflects
        the ACTUAL input that will be sent to vLLM. Default None (legacy
        behavior: effective_tokens = total - summary_offset).
    pre_pruned : list[dict], optional
        The messages removed by the STAGE-1 tool-call pruner (which runs before
        this cut, in server.py). These are NOT part of bible.messages (already
        removed), so they are merged into the dropped set here for two purposes:
        (1) the watermark filter (so they are summarized once, not re-summarized
        on the next request when Goose resends the full history), and (2) the
        tail record (so their ids are recorded as dropped). Default None (no
        stage-1 pruning; legacy behavior unchanged).
    pre_prune_total : int, optional
        The total token count of the message list BEFORE the stage-1 pruner
        ran (i.e. the original bible.total_tokens). When provided, it is used
        as the baseline for removed_tokens so that the pruner removals are
        counted even when this cut is a no-op (cut=False, e.g. the pruner
        alone brought the list under the floor). Default None (baseline is
        bible.total_tokens, the legacy behavior).

    Returns
    -------
    CutResult
        The cut outcome. cut=True only when a cut actually happened.
    """
    threshold = bible.threshold if threshold is None else int(threshold)
    post_cut_floor = (
        bible.config.post_cut_floor if post_cut_floor is None else int(post_cut_floor)
    )
    msgs = list(bible.messages)
    total = bible.total_tokens

    # 1) Compute effective tokens for the gate decision.
    #    When gate_tokens is provided (canonical window size including snapshot
    #    messages), use it directly — this is the TRUE input sent to vLLM.
    #    Otherwise fall back to the legacy formula:
    #      effective_tokens = input_tokens - summary_offset
    #    - No prior cut (summary_offset=0): effective_tokens = full input_tokens
    #    - After prior cut(s): effective_tokens = new growth since last cut point
    #    The cut gate is on effective_tokens, NOT on total/raw tokens.
    if gate_tokens is not None:
        effective_tokens = gate_tokens
    else:
        effective_tokens = total - summary_offset
    if effective_tokens < 0:
        effective_tokens = 0  # safety: never go negative

    # Track whether this cut was forced by overflow prevention (below threshold
    # but input+addendum+output+margin >= MAX_CONTEXT).
    _overflow_prevention = False

    # Read tail record for watermark filtering (used later for summarization dedup)
    recorded = _read_last_tail_record(bible.cut_history)

    if gate_tokens is not None and gate_tokens != total:
        _gate_note = f" | gate_tokens={gate_tokens}"
        if addendum_tokens > 0:
            logger.info(
                "[%s] PHASE 1: gate=%d (msgs-only) | raw_tokens=%d (bible) | summary_offset=%d | threshold=%d (base-overhead)%s | addendum_tokens=%d",
                bible.session_key, effective_tokens, total, summary_offset, threshold, _gate_note, addendum_tokens,
            )
        else:
            logger.info(
                "[%s] PHASE 1: gate=%d (msgs-only) | raw_tokens=%d (bible) | summary_offset=%d | threshold=%d (base-overhead)%s",
                bible.session_key, effective_tokens, total, summary_offset, threshold, _gate_note,
            )
    elif addendum_tokens > 0:
        logger.info(
            "[%s] PHASE 1: effective_tokens=%d | raw_tokens=%d | summary_offset=%d | threshold=%d | addendum_tokens=%d",
            bible.session_key, effective_tokens, total, summary_offset, threshold, addendum_tokens,
        )
    else:
        logger.info(
            "[%s] PHASE 1: effective_tokens=%d | raw_tokens=%d | summary_offset=%d | threshold=%d",
            bible.session_key, effective_tokens, total, summary_offset, threshold,
        )

    # 2) Gate on effective_tokens (NOT total).
    #    If the effective window (tokens not yet cut) is at-or-below threshold,
    #    no cut is needed. This provides true idempotency: after a cut brings
    #    the window down, subsequent requests with small additions won't re-trigger.
    if effective_tokens <= threshold:
        # 2a) Overflow-prevention check: even when below threshold, the
        #     combination of input + addendum + max_output + margin may
        #     exceed MAX_CONTEXT. Force a cut to prevent Phase 3 from
        #     drastically reducing max_tokens.
        max_context = getattr(bible.config, "max_context", 0)
        if max_context > 0:
            safety_margin = SAFETY_MARGIN
            estimated_max_output = bible.config.max_output
            projected_total = effective_tokens + addendum_tokens + estimated_max_output + safety_margin
            if projected_total >= max_context:
                _overflow_prevention = True
                logger.info(
                    "[%s] PHASE 1: OVERFLOW PREVENTION — effective=%d + addendum=%d + max_out=%d + margin=%d = %d >= MAX_CONTEXT=%d → forcing cut",
                    bible.session_key, effective_tokens, addendum_tokens,
                    estimated_max_output, safety_margin, projected_total, max_context,
                )
                # Fall through to the cut logic below (do NOT return no-cut).
                # We skip the "below_effective_threshold" early return.
            else:
                validation = validate_openai_conformance(msgs)
                return CutResult(
                    messages=msgs, tokens=total, cut=False,
                    details={
                        "skipped": "below_effective_threshold",
                        "effective_tokens": effective_tokens,
                        "total_tokens": total,
                        "summary_offset": summary_offset,
                        "addendum_tokens": addendum_tokens,
                        "validation": {
                            "valid": validation.valid,
                            "errors": validation.errors,
                            "warnings": validation.warnings,
                        },
                    },
                )
        else:
            # No max_context configured — fall back to original behavior.
            validation = validate_openai_conformance(msgs)
            return CutResult(
                messages=msgs, tokens=total, cut=False,
                details={
                    "skipped": "below_effective_threshold",
                    "effective_tokens": effective_tokens,
                    "total_tokens": total,
                    "summary_offset": summary_offset,
                    "addendum_tokens": addendum_tokens,
                    "validation": {
                        "valid": validation.valid,
                        "errors": validation.errors,
                        "warnings": validation.warnings,
                    },
                },
            )

    # 3) Enforce the single-cut-per-request invariant.
    guard = guard if guard is not None else get_request_guard(bible.session_key)
    guard.assert_("P1")

    # 4) Perform ONE precise cut via agent-message-trim (gigatoken counter).
    #    The cut targets the POST-CUT FLOOR (int(MAX_INPUT * POST_CUT_FLOOR_RATIO)), not the
    #    trigger threshold, so the result lands well under the input budget.
    model = bible.model

    def _counter(ms: list[dict]) -> int:
        return exact_count_messages(ms, model)

    # Fixed-floor contract: ALL cuts target the same post_cut_floor.
    cut_count = len([e for e in _read_records(bible.cut_history) if e.get("type") == "cut"])
    target = post_cut_floor

    # F8: Gate-token-aware cut target.
    # When gate_tokens > threshold, the canonical window (snapshot + bible
    # messages) exceeds the threshold. The snapshot portion is NOT present in
    # bible.messages, so trimming bible.messages down to post_cut_floor alone
    # may leave the post-cut canonical window (snapshot + kept) still above
    # threshold. Adjust the target so that:
    #   snapshot_portion + new_total <= threshold
    # i.e.  new_total <= threshold - snapshot_portion
    #
    # F9: The adjusted target is clamped to _protected_min (the token cost of
    # the inviolable protected trio). Without this clamp, when
    # (threshold - snapshot_portion) is small or negative, the target drops
    # to 0 (or below the protected floor), making it physically unachievable.
    # The trimmer correctly refuses to drop protected messages and stops at
    # the protected floor, then the old floor-check logged a misleading
    # "FLOOR VIOLATED … Bug in swap logic" ERROR. Now the target is always
    # >= protected_min, so the trimmer can always reach it.
    _protected_min = _protected_min_tokens(msgs, _counter)
    if gate_tokens is not None and gate_tokens > threshold and gate_tokens > total:
        # F8 fix: the gate is measured on the pre-prune canonical window,
        # but STAGE 1 has already removed tool-call messages from `total`.
        # The true snapshot is the pre-prune canonical window minus the
        # pre-prune bible total — NOT gate_tokens - post_prune_total (which
        # would count pruned tool calls as snapshot).
        _pruned_portion = 0
        if pre_prune_total is not None:
            _pruned_portion = max(0, pre_prune_total - total)
        _snapshot_portion = max(0, gate_tokens - total - _pruned_portion)
        _raw_adjusted = min(post_cut_floor, threshold - _snapshot_portion)
        _adjusted_target = max(_protected_min, _raw_adjusted)
        if _adjusted_target < target:
            logger.info(
                "[%s] PHASE 1: gate_override | gate_tokens=%d > threshold=%d "
                "(bible_effective=%d would be below; forcing cut on canonical window) "
                "| snapshot_portion=%d (pruned=%d) | target adjusted %d -> %d | protected_min=%d",
                bible.session_key, gate_tokens, threshold,
                total - summary_offset, _snapshot_portion, _pruned_portion,
                target, _adjusted_target, _protected_min,
            )
            target = _adjusted_target

    # Identify protected messages up front so we can guarantee they survive.
    protected = _protected_indices(msgs)

    try:
        kept, dropped = trim_messages(
            msgs,
            max_tokens=target,
            strategy="drop_middle",
            keep_system=True,
            token_counter=_counter,
            return_dropped=True,
            protected_indices=protected,
        )
    except Exception as e:  # graceful degradation; must not raise on normal op
        validation = validate_openai_conformance(msgs)
        return CutResult(
            messages=msgs, tokens=total, cut=False,
            details={
                "error": repr(e),
                "validation": {
                    "valid": validation.valid,
                    "errors": validation.errors,
                    "warnings": validation.warnings,
                },
            },
        )

    # 5) Guarantee the protected contract: re-insert any protected message the
    #    trimmer dropped (it natively protects all-system + first/last user
    #    but protects ALL system, not just the first).
    kept = _reinsert_protected(msgs, kept)

    # 5a-bis) Enforce assistant/tool pairing. A `tool` message whose parent
    # assistant tool_call is not in `kept` is structurally invalid per the
    # OpenAI spec. Dropping it here prevents validate_and_repair from
    # laundering it into a `user` message downstream.
    _kept_assistant_tool_ids = {
        tc.get("id")
        for m in kept
        if m.get("role") == "assistant"
        for tc in (m.get("tool_calls") or [])
        if isinstance(tc, dict) and tc.get("id")
    }
    _orphan_count = 0
    _kept_filtered: list[dict] = []
    for m in kept:
        if (
            m.get("role") == "tool"
            and m.get("tool_call_id") is not None
            and m.get("tool_call_id") not in _kept_assistant_tool_ids
        ):
            _orphan_count += 1
            continue
        _kept_filtered.append(m)
    if _orphan_count:
        logger.warning(
            "[%s] PRECISE_CUT: dropped %d orphaned tool message(s) "
            "to preserve OpenAI assistant/tool pairing.",
            bible.session_key, _orphan_count,
        )
    kept = _kept_filtered

    # 5a) (removed) — the relevance swap was a second transformation after
    #     trim_messages. It violated the single-cut invariant and, because
    #     _score_message rewarded message length, it pulled large tool results
    #     back into the kept set, inflating the total past post_cut_floor
    #     (see session 20261023_118). Removed. trim_messages alone is the cut.

    # 5b) Recompute the ACTUAL dropped set after step 5a's swaps.
    #     Set arithmetic over message identity is the single source of truth.
    _kept_id_set = {id(m) for m in kept}
    dropped = [m for m in msgs if id(m) not in _kept_id_set]

    # Merge STAGE-1 pruner removals. These were removed from bible.messages
    # BEFORE this cut (in server.py), so they are not in msgs and not in the
    # set-difference above. Adding them here ensures they are (a) watermark-
    # filtered (summarized once, not re-summarized on the next request when
    # Goose resends the full history) and (b) recorded in the tail record
    # dropped_ids. No-op when pre_pruned is None/empty (legacy behavior).
    if pre_pruned:
        dropped = list(dropped) + list(pre_pruned)

    dropped_ids: list[str] = []
    if dropped:
        dropped_ids = [message_sha256(m) for m in dropped]

    # ------------------------------------------------------------------
    # Defence-in-depth: verify the protected contract held.
    # By construction this MUST be True (step 5 re-inserts missing
    # protected; step 5a skips protected ids). If it ever fails, a
    # regression has silently corrupted the conversation. Log loudly
    # and surface in `details`, but DO NOT raise — the cut's contract
    # is "never raise on normal operation".
    # ------------------------------------------------------------------
    _protected_ids_final = {id(msgs[i]) for i in protected}
    _kept_ids_final = {id(m) for m in kept}
    _protected_violations = _protected_ids_final - _kept_ids_final
    _protected_survived = not _protected_violations
    if not _protected_survived:
        _violation_roles = [
            msgs[i].get("role", "?")
            for i in range(len(msgs))
            if id(msgs[i]) in _protected_violations
        ]
        logger.error(
            "[%s] PRECISE_CUT: PROTECTED CONTRACT VIOLATED — %d protected "
            "message(s) missing from kept set. Roles: %s. Protected indices: %s. "
            "This should never happen; report as a bug.",
            bible.session_key,
            len(_protected_violations),
            _violation_roles,
            sorted(protected),
        )

    # Watermark filter: only genuinely-new dropped messages go to summarization.
    # Messages already in the prior tail record's dropped_ids were previously
    # summarized; re-sending them would bloat the Mistral payload.
    prior_dropped_ids: set[str] = set()
    if recorded:
        prior_dropped_ids = set(recorded.get("dropped_ids", []))
    new_dropped_messages: list[dict] = []
    if dropped:
        new_dropped_messages = [
            m for m in dropped
            if message_sha256(m) not in prior_dropped_ids
        ]

    # Policy: if message-level trimming cannot bring us under target, signal oversized
    new_total_check = _counter(kept)
    if new_total_check > target and len(dropped) == 0:
        validation = validate_openai_conformance(kept)
        return CutResult(
            messages=kept,
            tokens=new_total_check,
            cut=False,
            details={
                "oversized": True,
                "current_tokens": new_total_check,
                "target": target,
                "validation": {
                    "valid": validation.valid,
                    "errors": validation.errors,
                    "warnings": validation.warnings,
                },
            },
        )

    if new_total_check > target and len(dropped) > 0:
        # F9: Distinguish "target was unachievable (we're at the protected
        # floor)" from a genuine anomaly. When the trimmer has dropped all
        # droppable messages and the result sits at (or very near) the
        # protected-minimum, the target was simply below what's physically
        # possible — this is NOT a swap-logic bug. Log a clear WARNING.
        # Reserve the hard ERROR for a true anomaly: new_total exceeds BOTH
        # target AND protected_min by a wide margin with nothing left to drop.
        _tolerance = max(100, int(_protected_min * CUT_TOLERANCE_RATIO))
        if new_total_check <= _protected_min + _tolerance:
            logger.warning(
                "[%s] PRECISE_CUT: target unachievable — stopped at protected "
                "floor (new=%d, protected_min=%d, requested_target=%d); "
                "keeping %d protected msg(s). Not a swap bug; the target was "
                "below the inviolable protected minimum.",
                bible.session_key, new_total_check, _protected_min, target,
                len(protected),
            )
        else:
            logger.error(
                "[%s] PRECISE_CUT: FLOOR VIOLATED — new=%d > target=%d AND "
                "> protected_min=%d (overage_vs_protected=%d) after dropping "
                "%d msgs. Genuine anomaly: investigate swap logic.",
                bible.session_key, new_total_check, target, _protected_min,
                new_total_check - _protected_min, len(dropped),
            )

    # FIX 1 safety net: if somehow kept is empty, preserve at least the last user message
    if not kept:
        last_user = next((m for m in reversed(msgs) if m.get("role") == "user"), None)
        if last_user is not None:
            kept = [last_user]

    # 5c) Validate the post-cut message list for OpenAI conformance.
    validation = validate_openai_conformance(kept)

    new_total = exact_count_messages(kept, model)
    # Baseline for removed_tokens: use the pre-prune total when the stage-1
    # pruner ran, so the pruner removals are counted even if this cut is a
    # no-op (cut=False). Otherwise fall back to the (post-prune) bible total.
    _baseline = pre_prune_total if pre_prune_total is not None else total
    removed_tokens = _baseline - new_total

    # 6) Record the cut in the chunkedbuffer cut-history.
    _record_cut(bible, kept, dropped, new_total, removed_tokens, dropped_ids=dropped_ids)

    # 7) Build the post-cut Bible (carries the same cut_history buffer).
    new_bible = build_bible(
        kept,
        config=bible.config,
        session_key=bible.session_key,
        task_id=bible.task_id,
        model=bible.model,
        cut_history=bible.cut_history,
    )

    # KEY CHANGE: cut reflects ACTUAL removal, not initial threshold
    was_cut = len(dropped) > 0
    return CutResult(
        messages=kept,
        tokens=new_total,
        cut=was_cut,
        num_removed=len(dropped),
        new_bible=new_bible,
        dropped_messages=dropped,
        new_dropped_messages=new_dropped_messages,
        details={
            "dropped_count": len(dropped),
            "removed_tokens": removed_tokens,
            "deficit_was": total - threshold,
            "overflow_prevention": _overflow_prevention,
            "addendum_tokens": addendum_tokens,
            "new_tail": new_bible.identities,
            "landed_within": new_total <= target,
            "post_cut_floor": post_cut_floor,
            "adaptive_target": target,
            "cut_count": cut_count,
            "protected_indices": sorted(protected),
            "protected_prefix_intact": _check_prefix_intact(msgs, kept) if len(kept) >= 3 else None,
            "protected_survived": _protected_survived,
            "validation": {
                "valid": validation.valid,
                "errors": validation.errors,
                "warnings": validation.warnings,
            },
        },
    )


def _extract_topics(dropped: list[dict]) -> list[str]:
    """FIX 6: Extract topic keywords from dropped messages.

    Takes the first 5 words of each dropped message content, deduplicates,
    and returns a list of unique topic fragments.
    """
    topics: list[str] = []
    seen: set[str] = set()
    for msg in dropped:
        content = msg.get("content") or ""
        if not content:
            continue
        words = content.split()[:5]
        if words:
            fragment = " ".join(words)
            if fragment not in seen:
                seen.add(fragment)
                topics.append(fragment)
    return topics[:10]


def _record_cut(
    bible: Bible,
    kept: list[dict],
    dropped: list[dict],
    new_total: int,
    removed_tokens: int,
    dropped_ids: list[str] | None = None,
) -> None:
    """Record the cut + the new surviving tail in the chunkedbuffer history."""
    buf: Buffer = bible.cut_history

    # Ensure protected messages are never dropped
    prot = _protected_indices(bible.messages)
    prot_hashes = {message_sha256(bible.messages[i]) for i in prot}
    if prot_hashes:
        kept = [m for m in kept] + [m for m in dropped if message_sha256(m) in prot_hashes]
        dropped = [m for m in dropped if message_sha256(m) not in prot_hashes]

    # One validated cut-history entry per the vendored schema.
    first_sha = message_sha256(dropped[0]) if dropped else (bible.identities[0] if bible.identities else "")
    entry = make_cut_entry(
        message_sha256=first_sha,
        offset_in_chunkedbuffer=buf.total_size,
        token_count=removed_tokens,
        phase="input",
        cut_reason="precise_cut",
        summarized=False,
    )
    # FIX 6: Add topics extracted from dropped messages
    topics = _extract_topics(dropped)
    _append_record(buf, {"type": "cut", **entry, "topics": topics})

    # Record the surviving tail (kept + dropped IDs) so future requests can
    # detect "already cut" and stay idempotent.
    kept_ids = [message_sha256(m) for m in kept]
    if dropped_ids is None:
        dropped_ids = [message_sha256(m) for m in dropped]
    _append_record(buf, {
        "type": "tail",
        "kept_ids": kept_ids,
        "dropped_ids": dropped_ids,
        "n_in": len(bible.messages),
        "last_in_id": message_sha256(bible.messages[-1]) if bible.messages else "",
        "protected_canonical": _extract_protected_canonical(bible.messages),
    })
    _compact_cut_history(buf)
