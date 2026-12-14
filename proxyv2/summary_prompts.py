"""Summary prompts module for the CTXPROXY state-card (CTXGATE_STATE_V2) solution.

Provides the V2 semantic-delta system prompt, JSON schema, and the
render_state_digest() projection of the structured CurrentState that the
delta-extraction Mistral call receives as <previous_state>.

No dependencies beyond the standard library. No network. No database.
"""

from __future__ import annotations

from proxyv2.config import STATE_DIGEST_MAX_TOKENS

# ---------------------------------------------------------------------------
# state-v2 (D18): Mistral semantic-DELTA extraction layer.
#
# The summarization call receives a compact <previous_state> digest (the
# structured CurrentState) plus a bounded, preprocessed slice of the removed
# messages, and emits ONLY the meaningful changes (a delta object). The delta
# is merged deterministically into the previous CurrentState
# (session_state_model.merge) and stored — see summarize.py.
# ---------------------------------------------------------------------------

V2_STATUS_TAGS = (
    "[ACTIVE]", "[IN-PROGRESS]", "[BLOCKED]", "[DONE]", "[SHIPPED]", "[SUPERSEDED]"
)

V2_SYSTEM_PROMPT = """You are a semantic delta extractor. A slice of an AI coding agent's conversation (<removed_messages>) is being deleted from its context window. The session's authoritative state BEFORE the slice is given in <previous_state> (a compact structured state, NOT a narrative). Emit ONLY the meaningful CHANGES the slice introduces, as ONE compact JSON delta object. Do NOT restate the previous state and do NOT narrate activity.

RULES
1. Every task/work item you emit MUST start with exactly one status tag as its FIRST token: [ACTIVE] [IN-PROGRESS] [BLOCKED] [DONE] [SHIPPED] or [SUPERSEDED]. The tag describes the item's status AFTER this slice.
2. ANTI-LOOP: never re-emit a task, decision, constraint, or fact that is already present in <previous_state> with the same status and unchanged meaning. Emit it only if its status genuinely changed (e.g. [ACTIVE] -> [DONE]) or its content materially changed.
3. next_action must be FORWARD-LOOKING: the one concrete step not yet done (exact command/path/ID). Never restate completed work.
4. Use only what is in <removed_messages>. No inference, advice, or recommendations. If unsure, omit the field (null / empty array).
5. Copy every identifier verbatim: full file paths, class/function names, commit hashes, ports, numbers with units, error messages, test/report refs. Prefer exact identifiers over prose.
6. A terminal status ([DONE]/[SHIPPED]) REQUIRES an evidence ref (commit hash, file path, test name, or report ref). A terminal item without evidence is invalid.
7. Empty arrays / null are correct when nothing changed. Never pad. The output must be SMALL: fewer tokens than a full narrative.
8. Changed decisions: when a previous decision is superseded, emit it in changed_decisions with the old and new text. Do NOT re-emit it as a new decision.
9. In-flight operations: long-running operations (builds, deployments, migrations) that are currently executing. Track them as IN_PROGRESS tasks.

DELTA OBJECT
Emit the object defined by the provided JSON schema. Field semantics (only the non-obvious parts):
- objective_change: the new objective ONLY if it changed; null if unchanged.
- task_updates[].id: reuse the previous_state id for status transitions; a short new id for new tasks.
- task_updates[].status: one of ACTIVE, IN_PROGRESS, BLOCKED, DONE, SHIPPED, SUPERSEDED (no brackets).
- resolved_blockers: quote the previous_state blocker text so it can be matched.
Return the JSON object now."""

# Vibe-CLI-optimized minimal system prompt (session 20261204_22).
# The vibe CLI enforces JSON output via --output json, so the prompt is
# reduced to the bare field list: no rules, no examples, fewer tokens.
V2_SYSTEM_PROMPT_VIBE = """You are a text-only JSON generator. You have NO tools and cannot call any tools.
Do NOT use bash, do NOT read files, do NOT search, do NOT load skills.
Your ONLY job: read the user message and output a single raw JSON object.
Output ONLY the JSON. No text before or after. No code fences. No markdown.
The first character must be { and the last must be }.

Fields: objective_change(string|null), execution_position(string|null),
next_action(string|null), task_updates(array of {id,description,status}),
new_blockers(array of string), resolved_blockers(array of string),
new_decisions(array of string), new_constraints(array of string),
evidence_refs(array of string), changed_decisions(array of {old,new}).

status values: ACTIVE, IN_PROGRESS, BLOCKED, DONE, SHIPPED, SUPERSEDED."""

V2_DELTA_SCHEMA: dict = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "objective_change": {
            "type": ["string", "null"],
            "description": "New objective only if it changed in this slice; null if unchanged.",
        },
        "execution_position": {
            "type": ["string", "null"],
            "description": "Where work stands after the slice (one line, exact identifiers); null if unchanged.",
        },
        "next_action": {
            "type": ["string", "null"],
            "description": "The one concrete next step not yet done; null if unchanged.",
        },
        "task_updates": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["id", "description", "status"],
                "properties": {
                    "id": {"type": "string", "description": "Stable item id (previous_state id for transitions; short new id for new tasks)."},
                    "description": {"type": "string", "description": "What the item is (self-contained, exact identifiers)."},
                    "status": {"type": "string", "enum": ["ACTIVE", "IN_PROGRESS", "BLOCKED", "DONE", "SHIPPED", "SUPERSEDED"], "description": "Status AFTER this slice."},
                    "evidence": {"type": ["string", "null"], "description": "Commit/path/test/ref. REQUIRED for DONE/SHIPPED."},
                },
            },
        },
        "new_blockers": {"type": "array", "items": {"type": "string"}, "description": "Blockers that newly appeared."},
        "resolved_blockers": {"type": "array", "items": {"type": "string"}, "description": "Previous-state blockers resolved by this slice (quoted for matching)."},
        "new_decisions": {"type": "array", "items": {"type": "string"}, "description": "Decisions made in this slice."},
        "new_constraints": {"type": "array", "items": {"type": "string"}, "description": "New rules/limits binding on future actions."},
        "evidence_refs": {"type": "array", "items": {"type": "string"}, "description": "Important new evidence refs to keep."},
        "changed_decisions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "old": {"type": "string", "description": "The previous decision text (must match an existing decision in previous_state)"},
                    "new": {"type": "string", "description": "The updated decision text"}
                },
                "required": ["old", "new"]
            },
            "description": "Decisions that have CHANGED. The old text is removed and the new text replaces it. Use this when a previous decision is superseded by a new one. Do NOT use for brand-new decisions (use new_decisions for those)."
        },
    },
}

def render_state_digest(state) -> str:
    """Serialize a CurrentState into the compact <previous_state> digest.

    This is what the V2 delta prompt receives INSTEAD of the 14K-char
    rolling narrative: a small, structured, line-oriented digest.
    Accepts a CurrentState (uses to_dict()) or a plain dict. Returns "(none)"
    for a missing/empty state (first cut).
    """
    if state is None:
        return "(none)"
    d = state.to_dict() if hasattr(state, "to_dict") else state
    if not isinstance(d, dict) or not d:
        return "(none)"
    lines: list[str] = []
    obj = (d.get("objective") or "").strip()
    if obj:
        lines.append("objective: " + obj)
    pos = (d.get("execution_position") or "").strip()
    if pos:
        lines.append("execution_position: " + pos)
    na = (d.get("next_action") or "").strip()
    if na:
        lines.append("next_action: " + na)
    work = d.get("active_work") or []
    if work:
        lines.append("active_work:")
        for w in work:
            if not isinstance(w, dict):
                continue
            wid = w.get("id") or "?"
            desc = (w.get("description") or "").strip()
            st = (w.get("status") or "ACTIVE").strip().upper()
            ev = (w.get("evidence") or "").strip()
            line = "  - [" + st + "] " + str(wid) + ": " + desc
            if ev:
                line += " (evidence: " + ev + ")"
            lines.append(line)
    blockers = [b for b in (d.get("blockers") or []) if b and str(b).strip()]
    if blockers:
        lines.append("blockers:")
        for b in blockers:
            lines.append("  - " + str(b).strip())
    decisions = [x for x in (d.get("decisions") or []) if x and str(x).strip()]
    if decisions:
        lines.append("decisions:")
        for x in decisions:
            lines.append("  - " + str(x).strip())
    constraints = [x for x in (d.get("constraints") or []) if x and str(x).strip()]
    if constraints:
        lines.append("constraints:")
        for x in constraints:
            lines.append("  - " + str(x).strip())
    refs = [x for x in (d.get("evidence_refs") or []) if x and str(x).strip()]
    if refs:
        lines.append("evidence_refs:")
        for x in refs:
            lines.append("  - " + str(x).strip())
    ver = d.get("state_version", 0)
    lines.append("state_version: " + str(ver))
    out = "\n".join(lines).strip()
    if not out:
        return "(none)"

    # P1#3: token-budget guard. If the rendered digest exceeds
    # STATE_DIGEST_MAX_TOKENS, deterministically drop the OLDEST decisions and
    # evidence_refs (front-first) until it fits. Core fields (objective,
    # execution_position, next_action, active_work, blockers, constraints) are
    # never touched. The loop is bounded: each iteration removes one entry or
    # exits, so it cannot run unboundedly.
    def _est_tokens(t: str) -> int:
        return len(t.split())

    if _est_tokens(out) > STATE_DIGEST_MAX_TOKENS:
        def _render():
            ls: list[str] = []
            o2 = (d.get("objective") or "").strip()
            if o2:
                ls.append("objective: " + o2)
            p2 = (d.get("execution_position") or "").strip()
            if p2:
                ls.append("execution_position: " + p2)
            n2 = (d.get("next_action") or "").strip()
            if n2:
                ls.append("next_action: " + n2)
            w2 = d.get("active_work") or []
            if w2:
                ls.append("active_work:")
                for w in w2:
                    if not isinstance(w, dict):
                        continue
                    wid = w.get("id") or "?"
                    desc = (w.get("description") or "").strip()
                    st = (w.get("status") or "ACTIVE").strip().upper()
                    ev = (w.get("evidence") or "").strip()
                    ln = "  - [" + st + "] " + str(wid) + ": " + desc
                    if ev:
                        ln += " (evidence: " + ev + ")"
                    ls.append(ln)
            b2 = [b for b in (d.get("blockers") or []) if b and str(b).strip()]
            if b2:
                ls.append("blockers:")
                for b in b2:
                    ls.append("  - " + str(b).strip())
            if decisions:
                ls.append("decisions:")
                for x in decisions:
                    ls.append("  - " + str(x).strip())
            c2 = [x for x in (d.get("constraints") or []) if x and str(x).strip()]
            if c2:
                ls.append("constraints:")
                for x in c2:
                    ls.append("  - " + str(x).strip())
            if refs:
                ls.append("evidence_refs:")
                for x in refs:
                    ls.append("  - " + str(x).strip())
            ls.append("state_version: " + str(ver))
            return "\n".join(ls).strip()

        while _est_tokens(out) > STATE_DIGEST_MAX_TOKENS:
            if decisions:
                decisions.pop(0)
            elif refs:
                refs.pop(0)
            else:
                break
            out = _render()
    return out
