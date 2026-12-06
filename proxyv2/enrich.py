"""Phase 2: State-card enrichment after Phase 1 precise cut.

Inserts the compact state card (rendered from the persisted CurrentState)
at the addendum index so it sits inside the vLLM prefix-cache region,
then prepares the vLLM request body.

If Phase 1 did NOT cut, messages pass through unchanged to vLLM.
"""
from __future__ import annotations

import logging
import re

from proxyv2.config import (
    GIGATOKEN_MODEL,
    STATE_CARD_HARD_CEILING,
    STATE_CARD_MAX_TOKENS,
)
from proxyv2.session_state_model import CurrentState, TaskStatus
from proxyv2.tok.exact import exact_count_string

logger = logging.getLogger(__name__)
def _state_card_header(state: CurrentState, total_cuts: int) -> str:
    """Render the state-card header with version, cut count, and timestamp (R5)."""
    return (
        f"[CONTEXT RESTORATION] Context compacted. Snapshot v{state.state_version}, "
        f"{total_cuts} cut(s), captured {state.last_updated}. "
        "Read top-to-bottom: CURRENT TASK first, history last. "
        "Items tagged [DONE]/[SHIPPED] are complete — do NOT re-do them."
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
    total_cuts: int = 0,
    live_env: dict | None = None,
    prev_state: CurrentState | None = None,
    todos: list[dict] | None = None,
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
    card = _sc_render(state, 10 ** 9, 10 ** 9, total_cuts, live_env=live_env, prev_state=prev_state, todos=todos)
    if not card:
        return ""
    if exact_count_string(card, model) <= budget:
        return card
    return _fit_state_card(state, budget, model, session_key, total_cuts, live_env=live_env, prev_state=prev_state, todos=todos)


def _sc_env_lines(live_env: dict) -> list[str]:
    """Render the verified-at-cut-time environment as card lines (R1).

    Pure projection of the live_env dict (no I/O). Each unreadable field is
    shown as "(unavailable at cut time)". Containers are capped at 8. Returns
    [] when there is nothing to show (the section is then omitted).
    """
    lines: list[str] = []
    git = live_env.get("git") or {}
    if git:
        for repo, data in git.items():
            head = (data.get("head") or "").strip() or "(unavailable at cut time)"
            branch = (data.get("branch") or "").strip() or "(unavailable at cut time)"
            lines.append("- " + repo + ": HEAD " + head + ", branch " + branch)
    db = live_env.get("db") or {}
    if db:
        for name, ver in db.items():
            v = (ver or "").strip() or "(unavailable at cut time)"
            lines.append("- " + name + ": " + v)
    containers = live_env.get("containers") or []
    if containers:
        for c in containers[:8]:
            lines.append("- container: " + c)
    return lines


# R6: a git SHA token (7-40 hex chars) inside an evidence ref.
_SC_SHA_RE = re.compile(r"\b[0-9a-f]{7,40}\b", re.IGNORECASE)


def _sc_merged_sha_index(live_env: dict) -> dict:
    """Merge the per-repo sha_index maps into one {sha: subject} (R6)."""
    idx: dict[str, str] = {}
    for _repo, data in (live_env.get("git") or {}).items():
        for k, v in (data.get("sha_index") or {}).items():
            idx[k] = v
    return idx


def _sc_session_commit_lines(live_env: dict) -> list[str]:
    """Render THIS SESSION'S COMMITS lines (R3): per repo, the one-line
    subjects from session_commits (capped at 10). Returns [] when empty."""
    lines: list[str] = []
    for repo, data in (live_env.get("git") or {}).items():
        commits = data.get("session_commits") or []
        if commits:
            lines.append("- " + repo + ":")
            for c in commits[:10]:
                lines.append("  " + c)
    return lines


def _sc_enrich_evidence(evs: list[str], sha_index: dict) -> list[str]:
    """R6: append the commit subject to evidence refs that match a known SHA.

    For each ref, try the whole ref then any hex token inside it, looking up
    sha_index (full key first, then the 7-char short form). If a subject is
    found, append ": <subject>"; otherwise the ref is left bare. Pure
    projection (no I/O, no mutation of the input list).
    """
    if not sha_index:
        return list(evs)
    out: list[str] = []
    for e in evs:
        enriched = e
        candidates = [e.strip()] + _SC_SHA_RE.findall(e)
        subject = None
        for c in candidates:
            c = c.strip()
            if not c:
                continue
            s = sha_index.get(c) or sha_index.get(c[:7])
            if s:
                subject = s
                break
        if subject:
            enriched = e + ": " + subject
        out.append(enriched)
    return out


def _sc_changes_since(prev_state: CurrentState | None, state: CurrentState) -> list[str]:
    """R5b: project what changed since the last compaction (READ-ONLY).

    Compares prev_state (the state at the previous cut) to state (the state
    just merged) and renders: objective change, superseded decision
    replacements (last 5), and work items that moved to DONE/SHIPPED since
    prev. Returns [] when prev_state is None (first cut) or nothing changed
    (the section is then omitted). Never mutates either state.
    """
    if prev_state is None:
        return []
    lines: list[str] = []
    # Objective change
    if prev_state.objective.strip() != state.objective.strip():
        lines.append("- objective: " + " ".join(prev_state.objective.split()) + " -> " + " ".join(state.objective.split()))
    # Superseded decision replacements (last 5)
    for s in state.superseded[-5:]:
        if s.get("old") and s.get("new"):
            lines.append("- decision: " + " ".join(str(s["old"]).split()) + " -> " + " ".join(str(s["new"]).split()))
    # Work items that moved to a terminal status since prev
    prev_terminal = {w.id: w.status for w in prev_state.active_work}
    for w in state.active_work:
        prev_status = prev_terminal.get(w.id)
        if prev_status is not None and prev_status not in _SC_TERMINAL and w.status in _SC_TERMINAL:
            lines.append("- " + _sc_label(w.status) + " " + " ".join(w.description.split()))
    return lines


def _sc_render(
    state: CurrentState,
    guard_limit: int,
    ev_limit: int,
    total_cuts: int = 0,
    live_env: dict | None = None,
    render_env: bool = True,
    prev_state: CurrentState | None = None,
    todos: list[dict] | None = None,
) -> str:
    """Render the state card with independent length caps for the two
    COMPRESSIBLE tiers: *guard_limit* for the completion-guard lines and
    *ev_limit* for the evidence-pointer lines.

    The PROTECTED tiers (objective, execution position, next action, active
    work, blockers, constraints) are ALWAYS rendered in full, no matter the
    caps — the overflow invariant. limit=10**9 renders everything in full.
    """
    parts: list[str] = [_state_card_header(state, total_cuts)]

    if state.objective and state.objective.strip():
        parts.append("## CURRENT OBJECTIVE")
        parts.append(" ".join(state.objective.split()))
    if state.execution_position and state.execution_position.strip():
        parts.append("## EXECUTION POSITION")
        parts.append(" ".join(state.execution_position.split()))

    # R1: verified-at-cut-time environment (compressible tier — dropped first
    # on overflow, before any active info). Only present when live_env was
    # gathered (cut path) and has content.
    if render_env and live_env:
        _env_lines = _sc_env_lines(live_env)
        if _env_lines:
            parts.append("## ENVIRONMENT (verified at cut time)")
            parts.extend(_env_lines)

    # R3: this session's commits (compressible tier, tied to render_env).
    # Replaces the hallucinated "master 78fd15a" with verified, attributed SHAs.
    if render_env and live_env:
        _sc_lines = _sc_session_commit_lines(live_env)
        if _sc_lines:
            parts.append("## THIS SESSION'S COMMITS")
            parts.extend(_sc_lines)

    if state.next_action and state.next_action.strip():
        parts.append("## NEXT ACTION")
        parts.append(" ".join(state.next_action.split()))

    # R5b: what changed since the last compaction (READ-ONLY projection of
    # prev_state vs state; omitted entirely on the first cut). Compressible.
    _chg = _sc_changes_since(prev_state, state)
    if _chg:
        parts.append("## CHANGES SINCE LAST COMPACTION")
        parts.extend(_chg)

    active = [w for w in state.active_work if w.status in _SC_IN_FLIGHT]
    if active or state.blockers:
        parts.append("## ACTIVE WORK")
        for w in active:
            parts.append(_sc_label(w.status) + " " + " ".join(w.description.split()))
        for b in state.blockers:
            if b and b.strip():
                parts.append("[BLOCKED] " + " ".join(b.split()) + " (waiting on)")

    # R2: durable TODO list (de-gated for Goose sessions). Reuses the pure
    # render_todo_list() from todo_store. Compressible tier.
    if todos:
        from proxyv2.todo_store import render_todo_list as _rtl
        _todo_rendered = _rtl(todos)
        if _todo_rendered:
            parts.append("## TODO LIST (durable)")
            parts.extend(_todo_rendered.split("\n"))

    cons = [c for c in state.constraints if c and c.strip()] if state.constraints else []
    if cons:
        parts.append("## CRITICAL CONSTRAINTS")
        for c in cons:
            parts.append("- " + " ".join(c.split()))

    # R4: decisions that were replaced — the agent must NOT re-apply the old
    # form. Compressible tier (yields before active info on overflow).
    sup = [s for s in state.superseded if s and s.get("old") and s.get("new")] if state.superseded else []
    if sup:
        parts.append("## SUPERSEDED (do not re-apply)")
        for s in sup[-10:]:
            parts.append("- ~~" + " ".join(str(s["old"]).split()) + "~~ -> replaced by: " + " ".join(str(s["new"]).split()))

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
        # R6: enrich refs that match a known SHA with the commit subject.
        _sha_index = _sc_merged_sha_index(live_env) if live_env else {}
        parts.append("## EVIDENCE POINTERS")
        for e in _sc_enrich_evidence(evs, _sha_index):
            parts.extend(_sc_split("- " + " ".join(e.split()), ev_limit))

    if len(parts) == 1:  # only the header: nothing to restore
        return ""
    return "\n".join(parts)


def _fit_state_card(
    state: CurrentState,
    budget: int,
    model: str,
    session_key: str | None,
    total_cuts: int = 0,
    live_env: dict | None = None,
    prev_state: CurrentState | None = None,
    todos: list[dict] | None = None,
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
    # Step 0 (R1): the ENVIRONMENT section is the FIRST compressible tier to
    # yield — drop it entirely before touching the completion-guard detail.
    # This keeps active/forward info intact and is cheaper than compressing.
    render_env = True
    if live_env:
        card = _sc_render(state, 10 ** 9, 10 ** 9, total_cuts, live_env=live_env, render_env=False, prev_state=prev_state, todos=todos)
        toks = exact_count_string(card, model)
        if toks <= budget:
            logger.info(
                "state_card_overflow_resolved: session=%s tier=environment-dropped "
                "final_tokens=%d budget=%d",
                session_key, toks, budget,
            )
            return card
        # Env did not resolve the overflow; keep it dropped from here on.
        render_env = False

    # Step 1+4: compress the completion-guard tier first (guard_limit drops).
    for guard_limit in (500, 320, 200, 120):
        card = _sc_render(state, guard_limit, 10 ** 9, total_cuts, live_env=live_env, render_env=render_env, prev_state=prev_state, todos=todos)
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
        card = _sc_render(state, 120, ev_limit, total_cuts, live_env=live_env, render_env=render_env, prev_state=prev_state, todos=todos)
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
    card = _sc_render(state, 120, 80, total_cuts, live_env=live_env, render_env=render_env, prev_state=prev_state, todos=todos)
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
