"""Phase 2: State-card enrichment after Phase 1 precise cut.

Inserts the compact state card (rendered from the persisted CurrentState)
at the addendum index so it sits inside the vLLM prefix-cache region,
then prepares the vLLM request body.

If Phase 1 did NOT cut, messages pass through unchanged to vLLM.
"""
from __future__ import annotations

import logging

from proxyv2.config import (
    GIGATOKEN_MODEL,
    STATE_CARD_HARD_CEILING,
    STATE_CARD_MAX_TOKENS,
)
from proxyv2.session_state_model import CurrentState, TaskStatus
from proxyv2.tok.exact import exact_count_string

logger = logging.getLogger(__name__)
STATE_CARD_HEADER = (
    "[CONTEXT RESTORATION] Context compacted. Read top-to-bottom: CURRENT TASK "
    "first, history last. Items tagged [DONE]/[SHIPPED] are complete — do NOT "
    "re-do them."
)

# Statuses that mean "finished / no longer in flight" (completion-guard tier).
_SC_TERMINAL = frozenset({TaskStatus.DONE, TaskStatus.SHIPPED, TaskStatus.SUPERSEDED})
# Statuses that are in flight and must NEVER be dropped (active tier).
_SC_IN_FLIGHT = frozenset({TaskStatus.ACTIVE, TaskStatus.IN_PROGRESS, TaskStatus.BLOCKED})

def _sc_label(status: TaskStatus) -> str:
    """Render a TaskStatus as its bracketed tag (IN_PROGRESS -> [IN-PROGRESS])."""
    return "[" + status.value.replace("_", "-") + "]"


def _sc_fold(text: str, limit: int) -> str:
    """Compress a description to at most *limit* chars (shorten, not delete).

    Keeps the leading identifier-bearing prefix, marks the cut with an ellipsis.
    Texts already within the limit are returned unchanged (stable output).
    """
    t = " ".join(str(text).split())
    if len(t) <= limit:
        return t
    return t[: max(0, limit - 1)].rstrip() + "…"


def _sc_split(text: str, limit: int) -> list[str]:
    """Split a long string into <=limit-char chunks (no word loss)."""
    t = " ".join(str(text).split())
    if len(t) <= limit:
        return [t] if t else []
    return [t[i : i + limit] for i in range(0, len(t), limit)]


def _sc_lines_for_budget(items: list[str], limit: int, count: int) -> list[str]:
    """Render *count* items as <=limit-char lines; longer items are split into
    continuation lines so no content is lost when the budget is tight."""
    out: list[str] = []
    for it in items[:count]:
        out.extend(_sc_split(it, limit))
    return out


def _sc_item_lines(items: list, limit: int, count: int) -> list[str]:
    """Render work items as '[STATUS] description' lines (<=limit chars each;
    longer descriptions are split into continuation lines, never dropped)."""
    out: list[str] = []
    for w in items[:count]:
        desc = _sc_fold(w.description, max(16, limit - 14))
        out.extend(_sc_split(_sc_label(w.status) + " " + desc, limit))
    return out


def build_state_card(
    state: CurrentState,
    budget_tokens: int | None = None,
    model: str | None = None,
    session_key: str | None = None,
) -> str:
    """Render a CurrentState into the agent-facing [CONTEXT RESTORATION] card.

    Priority order (mandatory): objective -> execution position -> next action
    -> active work (+blockers) -> critical constraints -> completion guard ->
    evidence pointers. Empty sections are omitted entirely. Statuses are
    rendered as TaskStatus tags ([IN-PROGRESS], [DONE], ...).

    Budget: the rendered card is measured with the repo token counter
    (exact_count_string). If it exceeds *budget_tokens* (default
    STATE_CARD_MAX_TOKENS), the priority-ordered overflow ladder in
    _fit_state_card() compresses ONLY the compressible tiers (completion-
    guard detail first, then evidence pointers) and NEVER drops or
    compresses the objective, next action, constraints, blockers, or the
    ACTIVE/IN_PROGRESS/BLOCKED items. If the card still exceeds the budget
    after all compression, it is allowed to grow up to
    STATE_CARD_HARD_CEILING and an overflow event is logged (session_key,
    tier, final token count).

    The full canonical history (legacy signal tables + current_state row) is
    untouched: this is a pure projection of the structured state.
    """
    model = model or GIGATOKEN_MODEL
    budget = STATE_CARD_MAX_TOKENS if budget_tokens is None else int(budget_tokens)
    card = _sc_render(state, 10 ** 9, 10 ** 9)
    if not card:
        return ""
    if exact_count_string(card, model) <= budget:
        return card
    return _fit_state_card(state, budget, model, session_key)


def _sc_render(state: CurrentState, guard_limit: int, ev_limit: int) -> str:
    """Render the state card with independent length caps for the two
    COMPRESSIBLE tiers: *guard_limit* for the completion-guard lines and
    *ev_limit* for the evidence-pointer lines.

    The PROTECTED tiers (objective, execution position, next action, active
    work, blockers, constraints) are ALWAYS rendered in full, no matter the
    caps — the overflow invariant. limit=10**9 renders everything in full.
    """
    parts: list[str] = [STATE_CARD_HEADER]

    if state.objective and state.objective.strip():
        parts.append("## CURRENT OBJECTIVE")
        parts.append(" ".join(state.objective.split()))
    if state.execution_position and state.execution_position.strip():
        parts.append("## EXECUTION POSITION")
        parts.append(" ".join(state.execution_position.split()))
    if state.next_action and state.next_action.strip():
        parts.append("## NEXT ACTION")
        parts.append(" ".join(state.next_action.split()))

    active = [w for w in state.active_work if w.status in _SC_IN_FLIGHT]
    if active or state.blockers:
        parts.append("## ACTIVE WORK")
        for w in active:
            parts.append(_sc_label(w.status) + " " + " ".join(w.description.split()))
        for b in state.blockers:
            if b and b.strip():
                parts.append("[BLOCKED] " + " ".join(b.split()) + " (waiting on)")

    cons = [c for c in state.constraints if c and c.strip()] if state.constraints else []
    if cons:
        parts.append("## CRITICAL CONSTRAINTS")
        for c in cons:
            parts.append("- " + " ".join(c.split()))

    guard = [w for w in state.active_work if w.status in _SC_TERMINAL]
    if guard:
        parts.append("## COMPLETION GUARD (do NOT re-do)")
        for w in guard:
            desc = _sc_fold(w.description, max(16, guard_limit - 14))
            line = _sc_label(w.status) + " " + desc
            if w.evidence and w.evidence.strip():
                line += " (evidence: " + _sc_fold(w.evidence, max(12, guard_limit - 30)) + ")"
            parts.extend(_sc_split(line, guard_limit))

    evs = [e for e in state.evidence_refs if e and e.strip()] if state.evidence_refs else []
    if evs:
        parts.append("## EVIDENCE POINTERS")
        for e in evs:
            parts.extend(_sc_split("- " + " ".join(e.split()), ev_limit))

    if len(parts) == 1:  # only the header: nothing to restore
        return ""
    return "\n".join(parts)


def _fit_state_card(
    state: CurrentState,
    budget: int,
    model: str,
    session_key: str | None,
) -> str:
    """Priority-ordered overflow compression for the state card.

    The invariant: active/forward information (objective, next action,
    constraints, blockers, ACTIVE/IN_PROGRESS/BLOCKED items) is NEVER
    dropped or compressed to hit the token target. Only compressible
    history yields, in priority order:
      1. Compress verbose descriptions within the COMPLETION-GUARD tier
         (shorten, not delete) — the first thing to yield.
      2. (Merging related active items is deliberately NOT done: it risks
         losing dependencies, and the invariant forbids touching active info.)
      3. objective + next_action + all constraints + all blockers + all
         ACTIVE/IN_PROGRESS/BLOCKED items stay INTACT (never touched).
      4. Replace verbose COMPLETION-GUARD detail with compact one-liners.
      5. If still over, trim the EVIDENCE POINTERS tier (least critical
         first) — the second thing to yield.
      6. If STILL over the soft budget, allow the card to exceed it up to
         STATE_CARD_HARD_CEILING (no active info dropped) and record an
         overflow event (structured log: session_key, tier, final tokens).
    """
    # Step 1+4: compress the completion-guard tier first (guard_limit drops).
    for guard_limit in (500, 320, 200, 120):
        card = _sc_render(state, guard_limit, 10 ** 9)
        toks = exact_count_string(card, model)
        if toks <= budget:
            logger.info(
                "state_card_overflow_resolved: session=%s tier=completion-guard "
                "guard_limit=%d final_tokens=%d budget=%d",
                session_key, guard_limit, toks, budget,
            )
            return card

    # Step 5: completion-guard is fully compressed; now compress the
    # evidence-pointers tier (evidence yields second, least critical first).
    for ev_limit in (200, 120, 80):
        card = _sc_render(state, 120, ev_limit)
        toks = exact_count_string(card, model)
        if toks <= budget:
            logger.info(
                "state_card_overflow_resolved: session=%s tier=completion-guard+evidence "
                "guard_limit=120 ev_limit=%d final_tokens=%d budget=%d",
                session_key, ev_limit, toks, budget,
            )
            return card

    # Step 6: still over after all compression. Allow the card to exceed the
    # soft budget (up to the hard ceiling) WITHOUT dropping active info, and
    # record the overflow event.
    card = _sc_render(state, 120, 80)
    toks = exact_count_string(card, model)
    logger.warning(
        "STATE_CARD_OVERFLOW: session=%s tier=completion-guard+evidence "
        "final_tokens=%d soft_budget=%d hard_ceiling=%d (active info kept intact)",
        session_key, toks, budget, STATE_CARD_HARD_CEILING,
    )
    if toks > STATE_CARD_HARD_CEILING:
        logger.error(
            "STATE_CARD_CEILING_BREACH: session=%s final_tokens=%d exceeds "
            "hard_ceiling=%d — active info kept intact, context budget at risk",
            session_key, toks, STATE_CARD_HARD_CEILING,
        )
    return card


# ---------------------------------------------------------------------------
# Message enrichment
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Addendum-drift guard (20261112_1) — LOG-ONLY.
#
# Tracks the addendum text (by SHA-256) per session and warns when it changes
# between requests WITHOUT a compaction. The addendum is expected to change
# after a cut, so a prompt-token drop suppresses the warning. Never mutates the
# addendum or its injection; never raises.
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# vLLM body construction
# ---------------------------------------------------------------------------
def prepare_for_vllm(
    messages: list[dict],
    model: str,
    vllm_max_tokens: int,
    stream: bool,
) -> dict:
    """Construct the OpenAI-compatible /v1/chat/completions request body.

    vllm_max_tokens is the OpenAI-compatible API field passed to the
    downstream vLLM model. It controls how many tokens the MODEL generates
    in its response to the user.

    """
    body: dict = {
        "model": model,
        "messages": messages,
        "max_tokens": vllm_max_tokens,
        "stream": stream,
    }
    return body
