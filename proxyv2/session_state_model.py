"""proxyv2 structured current-state model (state-v2 foundation).

A deterministic, versioned, structured representation of a session's current
authoritative state. This is the FOUNDATION layer: later delegates will wire
Mistral deltas and the addendum to it. This module is pure (no I/O) so it can be
unit-tested in isolation; persistence lives in proxyv2.db.persist.

Design goals
------------
* **Versioned & deterministic**: every real change bumps state_version by exactly
  1. A no-op merge (one that changes nothing) does NOT bump the version, which is
  what makes the merge idempotent-friendly (applying the same delta twice is safe).
* **Safe status parsing**: unknown / malformed / missing status tokens map to
  ACTIVE -- NEVER to DONE/SHIPPED -- so an unrecognized item stays visible as
  active and is never silently hidden as complete.
* **Rejectable invalid states**: validate_state() returns a list of problems; an
  empty list means the state is valid.

JSON-serializability
--------------------
CurrentState.to_dict() produces a plain JSON-serializable dict (enums as their
string values). CurrentState.from_dict() reconstructs a fully-typed instance.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from proxyv2.config import (
    STATE_V2_MAX_BLOCKERS,
    STATE_V2_MAX_CONSTRAINTS,
    STATE_V2_MAX_DECISIONS,
    STATE_V2_MAX_EVIDENCE_REFS,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Task status
# ---------------------------------------------------------------------------
class TaskStatus(str, Enum):
    """Lifecycle status of a single work item.

    Ordering (for reference / progress tracking):
      ACTIVE -> IN_PROGRESS -> DONE -> SHIPPED
      BLOCKED is a side state (can be entered from ACTIVE/IN_PROGRESS).
      SUPERSEDED means the item was replaced by a newer one (removed from the
      active set, kept for audit).
    """

    ACTIVE = "ACTIVE"
    IN_PROGRESS = "IN_PROGRESS"
    BLOCKED = "BLOCKED"
    DONE = "DONE"
    SHIPPED = "SHIPPED"
    SUPERSEDED = "SUPERSEDED"


# The set of statuses that mean "this item is finished / no longer in flight".
# Used by validation: an in-flight item (ACTIVE/IN_PROGRESS/BLOCKED) that is
# marked DONE/SHIPPED MUST carry evidence.
_TERMINAL_STATUSES = frozenset({TaskStatus.DONE, TaskStatus.SHIPPED})
_IN_FLIGHT_STATUSES = frozenset(
    {TaskStatus.ACTIVE, TaskStatus.IN_PROGRESS, TaskStatus.BLOCKED}
)

# D21 PDCA-3: hard cap on how many work items a CurrentState keeps. The
# <previous_state> digest (render_state_digest) is re-sent to Mistral on EVERY
# cut, so an unbounded active_work list would grow the V2 input unboundedly and
# push the state card past its hard ceiling (the card's overflow ladder never
# drops active info). merge() trims oldest TERMINAL items first, then oldest
# in-flight, to stay at or under this cap. 50 items keeps the digest well under
# the 8000-token removed-slice budget and the card under its 5000 soft budget.
MAX_ACTIVE_WORK = 50


def parse_status(token: Any) -> TaskStatus:
    """Map a status string (or arbitrary token) to a TaskStatus.

    CRITICAL SAFETY RULE: unknown / malformed / missing / empty values map to
    ACTIVE -- NEVER to DONE or SHIPPED. An unrecognized item must stay visible
    as active so it is never silently hidden as complete.

    Matching is case-insensitive and tolerant of surrounding whitespace and a
    leading/trailing colon. Non-string tokens (None, numbers, dicts, ...) are
    treated as malformed -> ACTIVE.
    """
    if token is None:
        return TaskStatus.ACTIVE
    if not isinstance(token, str):
        return TaskStatus.ACTIVE
    norm = token.strip().strip(":").strip().upper()
    if not norm:
        return TaskStatus.ACTIVE
    # Exact match against the enum values.
    for member in TaskStatus:
        if member.value == norm:
            return member
    # Tolerate a few common synonyms, but NEVER map to a terminal status.
    _SYNONYMS = {
        "TODO": TaskStatus.ACTIVE,
        "OPEN": TaskStatus.ACTIVE,
        "NEW": TaskStatus.ACTIVE,
        "PENDING": TaskStatus.ACTIVE,
        "STARTED": TaskStatus.IN_PROGRESS,
        "WORKING": TaskStatus.IN_PROGRESS,
        "DOING": TaskStatus.IN_PROGRESS,
        "INPROGRESS": TaskStatus.IN_PROGRESS,
        "COMPLETE": TaskStatus.DONE,
        "COMPLETED": TaskStatus.DONE,
        "FINISHED": TaskStatus.DONE,
        "RESOLVED": TaskStatus.DONE,
        "CLOSED": TaskStatus.SUPERSEDED,
        "DEPRECATED": TaskStatus.SUPERSEDED,
        "REPLACED": TaskStatus.SUPERSEDED,
    }
    if norm in _SYNONYMS:
        return _SYNONYMS[norm]
    # Unknown -> safe default (never terminal).
    return TaskStatus.ACTIVE


# ---------------------------------------------------------------------------
# Work item
# ---------------------------------------------------------------------------
@dataclass
class WorkItem:
    """A single unit of work tracked in the current state.

    evidence: optional provenance (commit / path / test / ref) that justifies a
    terminal (DONE/SHIPPED) status. Required for terminal items by validation.
    """

    id: str
    description: str
    status: TaskStatus = TaskStatus.ACTIVE
    evidence: str | None = None

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "description": self.description,
            "status": self.status.value,
            "evidence": self.evidence,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "WorkItem":
        if not isinstance(d, dict):
            raise ValueError(f"WorkItem.from_dict: expected dict, got {type(d).__name__}")
        wid = d.get("id")
        if not isinstance(wid, str) or not wid:
            raise ValueError(f"WorkItem.from_dict: missing/invalid 'id': {wid!r}")
        desc = d.get("description", "")
        if not isinstance(desc, str):
            desc = str(desc) if desc is not None else ""
        ev = d.get("evidence")
        ev = ev if isinstance(ev, str) and ev else None
        return cls(
            id=wid,
            description=desc,
            status=parse_status(d.get("status")),
            evidence=ev,
        )


# ---------------------------------------------------------------------------
# Current state
# ---------------------------------------------------------------------------
@dataclass
class CurrentState:
    """The session's current authoritative state (structured + versioned).

    JSON-serializable via to_dict()/from_dict(). state_version is a monotonically
    increasing integer bumped by exactly 1 per real (non-no-op) merge.
    last_updated is an ISO-8601 UTC timestamp string.
    """

    objective: str = ""
    execution_position: str = ""
    next_action: str = ""
    active_work: list[WorkItem] = field(default_factory=list)
    blockers: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    evidence_refs: list[str] = field(default_factory=list)
    # R4: decisions that were replaced (superseded) by a newer decision.
    # Each entry: {"old": str, "new": str, "at_version": int}. Capped at 15
    # (oldest dropped first). Rendered as a SUPERSEDED section in the card so
    # the agent does NOT re-apply an overturned decision.
    superseded: list[dict] = field(default_factory=list)
    state_version: int = 0
    last_updated: str = ""

    # -- JSON (de)serialization -------------------------------------------
    def to_dict(self) -> dict:
        return {
            "objective": self.objective,
            "execution_position": self.execution_position,
            "next_action": self.next_action,
            "active_work": [w.to_dict() for w in self.active_work],
            "blockers": list(self.blockers),
            "decisions": list(self.decisions),
            "constraints": list(self.constraints),
            "evidence_refs": list(self.evidence_refs),
            "superseded": [dict(s) for s in self.superseded],
            "state_version": self.state_version,
            "last_updated": self.last_updated,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CurrentState":
        if not isinstance(d, dict):
            raise ValueError(f"CurrentState.from_dict: expected dict, got {type(d).__name__}")
        active_work = [WorkItem.from_dict(w) for w in (d.get("active_work") or [])]
        ver = d.get("state_version", 0)
        try:
            ver = int(ver)
        except (TypeError, ValueError):
            ver = 0
        lu = d.get("last_updated", "")
        lu = lu if isinstance(lu, str) else str(lu)
        return cls(
            objective=_as_str(d.get("objective")),
            execution_position=_as_str(d.get("execution_position")),
            next_action=_as_str(d.get("next_action")),
            active_work=active_work,
            blockers=[_as_str(x) for x in (d.get("blockers") or [])],
            decisions=[_as_str(x) for x in (d.get("decisions") or [])],
            constraints=[_as_str(x) for x in (d.get("constraints") or [])],
            evidence_refs=[_as_str(x) for x in (d.get("evidence_refs") or [])],
            superseded=[
                {"old": _as_str(s.get("old")), "new": _as_str(s.get("new")), "at_version": int(s.get("at_version", 0) or 0)}
                for s in (d.get("superseded") or [])
                if isinstance(s, dict)
            ],
            state_version=ver,
            last_updated=lu,
        )

    # -- content identity (ignores version + timestamp) --------------------
    def _content_key(self) -> tuple:
        """A hashable fingerprint of the state EXCLUDING state_version and
        last_updated. Two states with the same content_key are content-identical
        even if their versions/timestamps differ. This is the basis of the
        merge idempotency guarantee."""
        return (
            self.objective,
            self.execution_position,
            self.next_action,
            tuple((w.id, w.description, w.status.value, w.evidence or "") for w in self.active_work),
            tuple(self.blockers),
            tuple(self.decisions),
            tuple(self.constraints),
            tuple(self.evidence_refs),
            tuple((s.get("old", ""), s.get("new", ""), s.get("at_version", 0)) for s in self.superseded),
        )


def _as_str(v: Any) -> str:
    if v is None:
        return ""
    if isinstance(v, str):
        return v
    return str(v)


# ---------------------------------------------------------------------------
# Merge
# ---------------------------------------------------------------------------
def merge(prev: CurrentState, deltas: dict) -> CurrentState:
    """Apply a set of *deltas* to *prev* and return a NEW CurrentState.

    Pure and deterministic: it never mutates *prev*.

    Recognized delta keys (all optional; absent keys leave the field unchanged):
      * objective            : str          -> replace objective
      * execution_position   : str          -> replace execution_position
      * next_action          : str          -> replace next_action
      * add_items            : list[dict]   -> append new WorkItems
                                                 ({id, description, status, evidence})
      * set_status           : list[dict]   -> {id, status} transitions
      * remove_items         : list[str]    -> drop items by id
      * supersede_items      : list[str]    -> mark items SUPERSEDED by id
      * blockers             : list[str]    -> replace blockers
      * decisions            : list[str]    -> APPEND (deduped, order-preserving)
      * constraints          : list[str]    -> replace constraints
      * evidence_refs        : list[str]    -> APPEND (deduped, order-preserving)
      * changed_decisions    : list[dict]   -> {old, new} REPLACE a decision; the old
                                                 text is removed and the new text is
                                                 appended. If `old` is not found the
                                                 pair is skipped (orphan prevention).

    Idempotency guarantee
    ---------------------
    The merged state is compared (content-only, via _content_key()) to *prev*.
    If applying *deltas* changes NOTHING, the function returns *prev* UNCHANGED
    (same state_version, same last_updated) -- so a no-op delta never bumps the
    version. If anything changed, a new state is returned with
    state_version = prev.state_version + 1 and a fresh last_updated. This is what
    makes applying the same delta twice safe: the second application is a no-op
    and leaves the version alone.
    """
    if not isinstance(deltas, dict):
        raise TypeError(f"merge: deltas must be a dict, got {type(deltas).__name__}")

    # Start from a deep-ish copy of prev's fields.
    objective = deltas.get("objective", prev.objective)
    execution_position = deltas.get("execution_position", prev.execution_position)
    next_action = deltas.get("next_action", prev.next_action)
    blockers = list(deltas.get("blockers", prev.blockers))
    constraints = list(deltas.get("constraints", prev.constraints))

    # Items: work on a dict keyed by id for deterministic transitions.
    items: dict[str, WorkItem] = {w.id: w for w in prev.active_work}

    # 1. Add new items (an add with an existing id updates description/evidence
    #    but leaves status to the set_status step; if status is given on the add
    #    and the item is new, honor it).
    for raw in (deltas.get("add_items") or []):
        it = WorkItem.from_dict(raw)
        if it.id in items:
            logger.debug(
                "V2: merge add_items id collision id=%s — updating existing",
                it.id,
            )
            existing = items[it.id]
            # Update description/evidence; keep existing status unless the delta
            # explicitly sets it (handled by set_status). If the incoming item
            # carries a status and the existing one is still ACTIVE (untouched),
            # adopt it so a re-issued add is not lost.
            items[it.id] = WorkItem(
                id=existing.id,
                description=it.description or existing.description,
                status=it.status if existing.status == TaskStatus.ACTIVE else existing.status,
                evidence=it.evidence or existing.evidence,
            )
        else:
            items[it.id] = it

    # 2. Status transitions (ACTIVE->IN_PROGRESS->DONE etc.).
    for raw in (deltas.get("set_status") or []):
        if not isinstance(raw, dict):
            continue
        iid = raw.get("id")
        if iid not in items:
            logger.warning(
                "V2: merge set_status on unknown id=%s — ignored",
                iid,
            )
            continue  # transition on unknown id is a no-op (idempotent)
        new_status = parse_status(raw.get("status"))
        items[iid] = WorkItem(
            id=items[iid].id,
            description=items[iid].description,
            status=new_status,
            evidence=items[iid].evidence,
        )

    # 3. Supersede (mark SUPERSEDED, keep for audit).
    for iid in (deltas.get("supersede_items") or []):
        if iid in items:
            items[iid] = WorkItem(
                id=items[iid].id,
                description=items[iid].description,
                status=TaskStatus.SUPERSEDED,
                evidence=items[iid].evidence,
            )

    # 4. Remove (drop from the active set entirely).
    for iid in (deltas.get("remove_items") or []):
        items.pop(iid, None)

    # 4b. Changed decisions (P1#6): replace an existing decision. The old text
    #     MUST already be in the state; if it is not found the pair is skipped
    #     (the new text is NOT added) to avoid orphan entries. We collect the
    #     removed (old) and added (new) texts here and apply them in step 5 so
    #     they compose correctly with the append-style `decisions` merge.
    removed_decisions: set[str] = set()
    added_decisions: list[str] = []
    for raw in (deltas.get("changed_decisions") or []):
        if not isinstance(raw, dict):
            continue
        old = _as_str(raw.get("old"))
        new = _as_str(raw.get("new"))
        if not old or not new:
            continue
        if old not in prev.decisions:
            logger.warning(
                "V2: changed_decisions — old decision not found: %s",
                old,
            )
            continue
        removed_decisions.add(old)
        added_decisions.append(new)

    # R4: record superseded decision pairs (old -> new) for the card.
    # Cap at 15 (oldest dropped first). Only pairs where `old` was actually
    # found in prev.decisions are recorded (orphan prevention, same as above).
    superseded = list(prev.superseded)
    for raw in (deltas.get("changed_decisions") or []):
        if not isinstance(raw, dict):
            continue
        old = _as_str(raw.get("old"))
        new = _as_str(raw.get("new"))
        if not old or not new:
            continue
        if old not in prev.decisions:
            continue
        superseded.append({"old": old, "new": new, "at_version": prev.state_version + 1})
    if len(superseded) > 15:
        superseded = superseded[-15:]

    # Preserve original ordering of surviving items, then append any newly added
    # items that were not already in prev (deterministic: prev order first).
    ordered: list[WorkItem] = []
    seen: set[str] = set()
    for w in prev.active_work:
        if w.id in items and w.id not in seen:
            ordered.append(items[w.id])
            seen.add(w.id)
    for iid, w in items.items():
        if iid not in seen:
            ordered.append(w)
            seen.add(iid)

    # 5. Append-style lists (decisions, evidence_refs): dedupe, order-preserving.
    decisions = _append_dedup(prev.decisions, deltas.get("decisions"))
    # Apply the changed_decisions replacements: drop the removed (old) texts, then
    # append the new ones (deduped, order-preserving).
    if removed_decisions:
        decisions = [d for d in decisions if d not in removed_decisions]
    if added_decisions:
        decisions = _append_dedup(decisions, added_decisions)
    evidence_refs = _append_dedup(prev.evidence_refs, deltas.get("evidence_refs"))

    # 6. Bounded growth (D21 PDCA-3): cap active_work so a long session does NOT
    #    grow the <previous_state> digest (and the state card) unboundedly. The
    #    digest is re-sent to Mistral on EVERY cut, so unbounded active_work would
    #    defeat the V2 efficiency goal and push the state card past its hard
    #    ceiling (the card's overflow ladder never drops active info). Trim the
    #    OLDEST TERMINAL items (DONE/SHIPPED/SUPERSEDED) first — they are the least
    #    actionable — then the oldest in-flight items only if still over the cap.
    #    In-flight (ACTIVE/IN_PROGRESS/BLOCKED) items are always preferred to keep.
    if len(ordered) > MAX_ACTIVE_WORK:
        terminal = [w for w in ordered if w.status in _TERMINAL_STATUSES]
        in_flight = [w for w in ordered if w.status not in _TERMINAL_STATUSES]
        overflow = len(ordered) - MAX_ACTIVE_WORK
        drop_ids: set[str] = set()
        # Oldest terminal first (ordered preserves insertion order).
        for w in terminal[:overflow]:
            drop_ids.add(w.id)
        overflow -= len(terminal[:overflow])
        # Then oldest in-flight, only if still over.
        if overflow > 0:
            for w in in_flight[:overflow]:
                drop_ids.add(w.id)
        ordered = [w for w in ordered if w.id not in drop_ids]

    # 7. P1#3: cap the other unbounded lists (blockers, decisions, constraints,
    #    evidence_refs) so a long session does NOT grow the <previous_state>
    #    digest (and the state card) unboundedly. Each list is trimmed from the
    #    FRONT (oldest first) to at most its cap — the same oldest-first pattern
    #    as the active_work trim above. The most recent entries are kept.
    blockers = _trim_to_cap(blockers, STATE_V2_MAX_BLOCKERS, "blockers")
    decisions = _trim_to_cap(decisions, STATE_V2_MAX_DECISIONS, "decisions")
    constraints = _trim_to_cap(constraints, STATE_V2_MAX_CONSTRAINTS, "constraints")
    evidence_refs = _trim_to_cap(evidence_refs, STATE_V2_MAX_EVIDENCE_REFS, "evidence_refs")

    candidate = CurrentState(
        objective=objective,
        execution_position=execution_position,
        next_action=next_action,
        active_work=ordered,
        blockers=blockers,
        decisions=decisions,
        constraints=constraints,
        evidence_refs=evidence_refs,
        superseded=superseded,
        state_version=prev.state_version,  # provisional; bumped below if changed
        last_updated=prev.last_updated,
    )

    # Idempotency: if content is unchanged, return prev as-is (no version bump).
    if candidate._content_key() == prev._content_key():
        return prev

    # A real change: bump version by exactly 1 and refresh the timestamp.
    from datetime import datetime, timezone
    candidate.state_version = prev.state_version + 1
    candidate.last_updated = datetime.now(timezone.utc).isoformat()
    return candidate


def _append_dedup(existing: list[str], incoming: list[str] | None) -> list[str]:
    """Append incoming items to existing, deduping (order-preserving). If
    incoming is None, return existing unchanged."""
    if incoming is None:
        return list(existing)
    out = list(existing)
    seen = set(out)
    for x in incoming:
        xs = _as_str(x)
        if xs and xs not in seen:
            out.append(xs)
            seen.add(xs)
    return out


def _trim_to_cap(items: list[str], cap: int, name: str) -> list[str]:
    """Deterministically trim a list to at most `cap` items by dropping the
    OLDEST (front) entries first. Returns the list unchanged when it is at or
    under the cap. Logs a DEBUG line when trimming occurs."""
    if cap <= 0 or len(items) <= cap:
        return list(items)
    logger.debug("V2: trimmed %s from %d to %d (cap %d)", name, len(items), cap, cap)
    return list(items[len(items) - cap:])


def _estimate_tokens(text: str) -> int:
    """Cheap token estimate for the digest budget guard: word count as a proxy
    (no tokenizer dependency, keeps this module pure). Deterministic."""
    return len(text.split())


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def validate_state(state: CurrentState) -> list[str]:
    """Validate a candidate CurrentState. Returns a list of problem strings.

    An EMPTY list means the state is valid. Problems detected:
      * missing/blank objective (a state must know its objective)
      * a work item with a missing/blank id
      * a work item with a terminal status (DONE/SHIPPED) but NO evidence
        (an in-flight item that is claimed done must be backed by evidence)
      * duplicate work-item ids
    """
    problems: list[str] = []

    if not state.objective or not state.objective.strip():
        problems.append("objective is missing or blank")

    seen_ids: set[str] = set()
    for w in state.active_work:
        if not w.id or not w.id.strip():
            problems.append(f"work item has missing/blank id: {w!r}")
            continue
        if w.id in seen_ids:
            problems.append(f"duplicate work item id: {w.id!r}")
        seen_ids.add(w.id)
        if w.status in _TERMINAL_STATUSES and not (w.evidence and w.evidence.strip()):
            problems.append(
                f"work item {w.id!r} is {w.status.value} without evidence "
                "(a terminal item must cite a commit/path/test/ref)"
            )
    return problems


# ---------------------------------------------------------------------------
# Repair (20261125_65)
# ---------------------------------------------------------------------------
def repair_state(state: CurrentState) -> tuple[CurrentState, list[str]]:
    """Repair a state that fails validate_state() due to terminal items
    lacking evidence, WITHOUT discarding the state.

    For every work item whose status is terminal (DONE/SHIPPED) and whose
    evidence is missing/blank, downgrade the status to IN_PROGRESS. The item
    is kept (never removed) so the work stays visible as in-flight.

    This is conservative: a terminal claim without evidence is downgraded to
    in-flight rather than the whole (possibly large, valid) state being
    thrown away. Other validation problems (blank objective, duplicate ids,
    blank item ids) are NOT touched here — the caller re-runs validate_state()
    and only falls back if problems remain.

    Returns (state, repairs) where repairs is a list of human-readable
    descriptions (empty when nothing needed repair). The state is mutated in
    place and also returned for convenience.
    """
    repairs: list[str] = []
    for w in state.active_work:
        if w.status in _TERMINAL_STATUSES and not (w.evidence and w.evidence.strip()):
            repairs.append(
                f"work item {w.id!r} downgraded {w.status.value}->IN_PROGRESS (no evidence)"
            )
            w.status = TaskStatus.IN_PROGRESS
    return state, repairs
