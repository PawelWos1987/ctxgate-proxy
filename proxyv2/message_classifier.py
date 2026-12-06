"""Deterministic message classifier for PHASE 2 PROTECTED-PREFIX logging.

Classifies every user-role message by content signature (14 ordered rules,
most-specific-first, HUMAN fail-safe). Pure, deterministic, O(n).
No LLM, no network, no randomness, no I/O.

Taxonomy (MsgClass):
  NON_USER          - role is not "user"
  EMPTY             - user role but empty/whitespace-only content
  HUMAN             - unrecognized non-empty user message (fail-safe)
  TERMINAL_NOTIF    - [Terminal <uuid> notification: ...]
  STATE_CARD        - contains [CONTEXT RESTORATION]
  COMPACT_SUMMARY   - "Some of the conversation history has been summarized"
  SUBAGENT_PROMPT   - "Subagent ID: ..."
  SUBAGENT_RESULT   - "Subagent <id> completed:"
  SYSTEM_NOTIFICATION - <system_notification> ...
  TURN_CONTEXT      - <turn-context> ...
  ATTACHMENTS       - <attachments> ...
  CURRENT_DATETIME  - <current_datetime> ...
  FINAL_OUTPUT_REMINDER - "You MUST call ..."
  CHUNK_DOC         - "Chunk N of M."
  CONTEXT_INJECT    - <context> ...
  ENV_BOILERPLATE   - <environment_info> / <workspace_info> / <environment> / <system_reminder>
  TOOL_RESULT       - "Output of terminal ..."

HUMAN fail-safe rationale: any non-empty user message that does not match a
known injection signature is treated as HUMAN. This ensures a new injection
type degrades safely (visible in logs) rather than being silently dropped.
A genuine human message that happens to start with a known signature is an
acceptable rare false-negative (the signature prefixes are machine-specific).

Special HUMAN extractions (run BEFORE the 14-rule loop in classify_message):
  <userRequest>  - VSC/Copilot bundles the genuine request inside an injection
                   message (env tags + context + <userRequest>). The inner
                   content IS the human seed; the message is classified HUMAN
                   with the request text (not the full injection).
  "Subagent ID:" - Goose subagent task prompts start with "Subagent ID: X"
                   followed by the actual task body. The body IS the human
                   seed; the message is classified HUMAN with the body text.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, List


class MsgClass:
    """String-enum labels for the 14-rule classifier + 3 meta classes."""
    NON_USER = "NON_USER"
    EMPTY = "EMPTY"
    HUMAN = "HUMAN"
    TERMINAL_NOTIF = "TERMINAL_NOTIF"
    STATE_CARD = "STATE_CARD"
    COMPACT_SUMMARY = "COMPACT_SUMMARY"
    SUBAGENT_PROMPT = "SUBAGENT_PROMPT"
    SUBAGENT_RESULT = "SUBAGENT_RESULT"
    SYSTEM_NOTIFICATION = "SYSTEM_NOTIFICATION"
    TURN_CONTEXT = "TURN_CONTEXT"
    ATTACHMENTS = "ATTACHMENTS"
    CURRENT_DATETIME = "CURRENT_DATETIME"
    FINAL_OUTPUT_REMINDER = "FINAL_OUTPUT_REMINDER"
    CHUNK_DOC = "CHUNK_DOC"
    CONTEXT_INJECT = "CONTEXT_INJECT"
    ENV_BOILERPLATE = "ENV_BOILERPLATE"
    TOOL_RESULT = "TOOL_RESULT"


@dataclass(frozen=True)
class Classification:
    """Result of classifying a single message."""
    idx: int
    role: str
    label: str
    text: str


# ---------------------------------------------------------------------------
# Content flattening (mirrors server._text)
# ---------------------------------------------------------------------------

def text_of(content: object) -> str:
    """Flatten message content (str OR list-of-parts) to a plain string.

    Mirrors server.py _text(): if content is a list, concatenate the "text"
    of each part where part.get("type") == "text"; if str, return it; else "".
    """
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(p.get("text") or "")
        return "".join(parts)
    return ""


# ---------------------------------------------------------------------------
# Ordered signature rules (most specific first)
# ---------------------------------------------------------------------------

_RE_TERMINAL = re.compile(
    r"^\[Terminal [0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12} notification:"
)
_RE_SUBAGENT_RESULT = re.compile(r"^Subagent \S+ (completed:|was cancelled|cancelled)")
_RE_CHUNK = re.compile(r"^Chunk \d+ of \d+\.")
_RE_USER_REQUEST = re.compile(r"<userRequest>(.*?)</userRequest>", re.DOTALL)


# ---------------------------------------------------------------------------
# Structural pre-strip (v5 hardening: session_key-rotation + open-ended VSC tags)
# ---------------------------------------------------------------------------
# Real-data rationale: small self-closed injection tags (e.g. <current_datetime>
# close_ratio 0.01-0.13) followed by a genuine body are the session_key-rotation
# case (205 real msgs). The VSC injection tag set is open-ended (repoMemory,
# sessionMemory, userMemory, editorContext, reminderInstructions, workspace_info,
# ...), so the strip is structural (any tag name) and INJ_STARTS is only a
# NEGATIVE guard (defensive), not a whitelist.
_XML_SELF_CLOSED = re.compile(r"^\s*<([a-zA-Z][a-zA-Z0-9_-]*)>.*?</\1>\s*", re.DOTALL)

# Known injection markers: if residue STILL starts with one, it is not genuine prose.
# This is a NEGATIVE guard only, not a whitelist of all injection tags.
INJ_STARTS = [
    "<turn-context>", "<system_reminder>", "<environment_info>", "<context>",
    "<system_notification>", "<attachments>", "<current_datetime>", "<workspace_info>",
    "<environment>", "<userRequest>", "<userMemory>", "<sessionMemory>",
    "<repoMemory>", "<editorContext>", "<reminderInstructions>",
]


def strip_leading_xml_blocks(text: str) -> str:
    """Remove leading self-closed <tag>...</tag> blocks (any tag name), looping.

    Returns the remaining text after all leading self-closed XML blocks are
    stripped. If no leading block matches, returns the text unchanged.
    """
    t = text
    while True:
        m = _XML_SELF_CLOSED.match(t)
        if not m:
            break
        t = t[m.end():]
    return t


def is_genuine_prose(residue: str) -> bool:
    """Return True iff residue is genuine human prose (not another injection).

    Checks: non-empty, contains alphanumerics, does not start with a known
    injection marker (INJ_STARTS negative guard), and tag-chars (<,/,=) are
    <= 50% of length.
    """
    if not residue or not residue.strip():
        return False
    r = residue.strip()
    if not re.search(r'[A-Za-z0-9]', r):
        return False
    for s in INJ_STARTS:
        if r.startswith(s):
            return False
    tag_chars = sum(1 for ch in r if ch in '<>/=')
    if tag_chars / len(r) > 0.5:
        return False
    return True


def _extract_user_request(text: str) -> Optional[str]:
    """Extract the inner content of a <userRequest>...</userRequest> block.

    VSC/Copilot bundles the genuine user request inside an injection message
    (env tags + context + reminderInstructions + <userRequest>). The inner
    content IS the human seed. Returns the stripped inner content if it is
    genuine prose, else None.

    Must run BEFORE strip_leading_xml_blocks (which would strip the
    <userRequest> block and lose the genuine request).
    """
    m = _RE_USER_REQUEST.search(text)
    if not m:
        return None
    inner = m.group(1).strip()
    if is_genuine_prose(inner):
        return inner
    return None


def _extract_subagent_body(text: str) -> Optional[str]:
    """Extract the task body from a 'Subagent ID: X' prompt message.

    Goose subagent task prompts start with 'Subagent ID: X' on the first line,
    followed by the actual task body. The body IS the human seed. Returns the
    stripped body if it is genuine prose, else None.

    Must run BEFORE the 14-rule loop (which would match SUBAGENT_PROMPT first
    and prevent HUMAN classification).
    """
    if not text.startswith("Subagent ID: "):
        return None
    nl = text.find("\n")
    if nl == -1:
        return None  # header only, no body
    body = text[nl + 1:].strip()
    if is_genuine_prose(body):
        return body
    return None


def _is_terminal_notif(t: str) -> bool:
    return bool(_RE_TERMINAL.match(t))

def _is_state_card(t: str) -> bool:
    return "[CONTEXT RESTORATION]" in t

def _is_compact_summary(t: str) -> bool:
    return t.startswith("Some of the conversation history has been summarized")

def _is_subagent_prompt(t: str) -> bool:
    return t.startswith("Subagent ID: ")

def _is_subagent_result(t: str) -> bool:
    return bool(_RE_SUBAGENT_RESULT.match(t))

def _is_system_notification(t: str) -> bool:
    return t.startswith("<system_notification>")

def _is_turn_context(t: str) -> bool:
    return t.startswith("<turn-context>")

def _is_attachments(t: str) -> bool:
    return t.startswith("<attachments>")

def _is_current_datetime(t: str) -> bool:
    return t.startswith("<current_datetime>")

def _is_final_output_reminder(t: str) -> bool:
    return t.startswith("You MUST call")

def _is_chunk_doc(t: str) -> bool:
    return bool(_RE_CHUNK.match(t))

def _is_context_inject(t: str) -> bool:
    return t.startswith("<context>")

def _is_env_boilerplate(t: str) -> bool:
    return (
        t.startswith("<environment_info>")
        or t.startswith("<workspace_info>")
        or t.startswith("<environment>")
        or t.startswith("<system_reminder>")
    )

def _is_tool_result(t: str) -> bool:
    return t.startswith("Output of terminal ")


def _rules() -> list:
    """Return the 14 ordered (label, predicate) rules, most-specific-first.

    All predicates run on t = text.lstrip() to handle leading whitespace.
    HUMAN is the implicit fall-through (no rule matches).
    """
    return [
        (MsgClass.TERMINAL_NOTIF, _is_terminal_notif),
        (MsgClass.STATE_CARD, _is_state_card),
        (MsgClass.COMPACT_SUMMARY, _is_compact_summary),
        (MsgClass.SUBAGENT_PROMPT, _is_subagent_prompt),
        (MsgClass.SUBAGENT_RESULT, _is_subagent_result),
        (MsgClass.SYSTEM_NOTIFICATION, _is_system_notification),
        (MsgClass.TURN_CONTEXT, _is_turn_context),
        (MsgClass.ATTACHMENTS, _is_attachments),
        (MsgClass.CURRENT_DATETIME, _is_current_datetime),
        (MsgClass.FINAL_OUTPUT_REMINDER, _is_final_output_reminder),
        (MsgClass.CHUNK_DOC, _is_chunk_doc),
        (MsgClass.CONTEXT_INJECT, _is_context_inject),
        (MsgClass.ENV_BOILERPLATE, _is_env_boilerplate),
        (MsgClass.TOOL_RESULT, _is_tool_result),
    ]


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------

def classify_message(idx: int, msg: dict) -> Classification:
    """Classify a single message by content signature. Pure, deterministic.

    role != user -> NON_USER
    empty text   -> EMPTY
    first matching rule -> that label
    no match     -> HUMAN (fail-safe)
    """
    role = msg.get("role", "")
    text = text_of(msg.get("content"))
    if role != "user":
        return Classification(idx, role, MsgClass.NON_USER, text)
    if not text.strip():
        return Classification(idx, role, MsgClass.EMPTY, text)
    t = text.lstrip()
    # VSC/Copilot: <userRequest> inside an injection message IS the genuine task.
    # Must run BEFORE strip_leading_xml_blocks (which would strip the block).
    ur = _extract_user_request(t)
    if ur is not None:
        return Classification(idx, role, MsgClass.HUMAN, ur)
    # Goose subagent: "Subagent ID: X\n\n<task body>" — the body IS the genuine task.
    # Must run BEFORE the 14-rule loop (which would match SUBAGENT_PROMPT first).
    sb = _extract_subagent_body(t)
    if sb is not None:
        return Classification(idx, role, MsgClass.HUMAN, sb)
    # Structural pre-strip: remove leading self-closed injection blocks (any tag).
    # If genuine prose residue remains -> HUMAN (fixes session_key-rotation
    # false-negative: <current_datetime>-prefix + genuine task body).
    # Pure-injection chains strip to empty residue -> not genuine -> fall through
    # to the 14-rule loop (which classifies them as their injection type).
    residue = strip_leading_xml_blocks(t)
    if residue != t and is_genuine_prose(residue):
        return Classification(idx, role, MsgClass.HUMAN, residue)
    for label, pred in _rules():
        if pred(t):
            return Classification(idx, role, label, text)
    return Classification(idx, role, MsgClass.HUMAN, text)


def classify_all(messages: list) -> list:
    """Classify every message in the list. O(n)."""
    return [classify_message(i, m) for i, m in enumerate(messages)]


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def first_human(cls: list) -> Optional[Classification]:
    """First HUMAN-classified message (forward scan). None if absent."""
    for c in cls:
        if c.label == MsgClass.HUMAN:
            return c
    return None


def last_human(cls: list) -> Optional[Classification]:
    """Last HUMAN-classified message (reverse scan). None if absent."""
    for c in reversed(cls):
        if c.label == MsgClass.HUMAN:
            return c
    return None


def last_human_with_fallback(
    kept: list,
    dropped: list,
) -> Optional[Classification]:
    """Last HUMAN in kept; fall back to last HUMAN in dropped; None if nowhere."""
    c = last_human(kept)
    if c is not None:
        return c
    return last_human(dropped)


# ---------------------------------------------------------------------------
# Snippet (mirrors server._snippet)
# ---------------------------------------------------------------------------

def snippet(c: Optional[Classification]) -> str:
    """First 200 chars of the classified text, or "ABSENT" if empty/None.

    Matches server.py _snippet: no strip, first 200 chars, ABSENT if empty.
    """
    if c is None:
        return "ABSENT"
    t = c.text
    return t[:200] if t else "ABSENT"
