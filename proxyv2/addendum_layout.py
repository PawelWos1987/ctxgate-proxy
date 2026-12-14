"""Addendum layout helpers (20261112_24 — position-2 repositioning).

Leaf module shared by enrich.py and cut.py. Imports only from the
dependency-free message_structure leaf (no circular import possible).

The context-restoration addendum is a user message whose content begins with
the marker "[CONTEXT RESTORATION]". After the 20261112_24 repositioning it
lives at INDEX 2 (right after system[0] + seed[1]) so it sits inside the
vLLM prefix-cache region. These helpers locate it and compute its insert
index in a position-independent, edge-case-safe way.
"""
from __future__ import annotations

from proxyv2.message_structure import _boilerplate_depth

# The exact marker prefix that identifies the addendum message.
ADDENDUM_MARKER = "[CONTEXT RESTORATION]"

# Prefix for the framed re-injection of a last user message that the cut
# removed. The framed message is a user-role message inserted right after the
# state-card addendum so the agent's live intent survives the cut while the
# leading prefix (system, [user_env], 1st user, state_card) stays byte-identical
# for the vLLM prefix cache.
LAST_USER_FRAME_PREFIX = "Last message from user in compacted window is: "

# R8: suffix appended AFTER the raw user text in the framed last-user
# message. Pure append — the prefix (LAST_USER_FRAME_PREFIX + raw text) is
# byte-identical to the pre-R8 format, so the vLLM prefix-cache invariant
# holds. The suffix tells the agent this message was already addressed
# before the compaction and should NOT be treated as a new pending request.
LAST_USER_FRAME_SUFFIX = "  [This message was already addressed before the compaction; do NOT treat it as a new pending request. See the state card above for the current position.]"


def _content_has_marker(content: object) -> bool:
    """True if a message content (str OR list-of-parts) carries the marker."""
    if isinstance(content, str):
        return ADDENDUM_MARKER in content
    if isinstance(content, list):
        for part in content:
            if isinstance(part, dict) and ADDENDUM_MARKER in (part.get("text") or ""):
                return True
    return False


def find_addendum_index(messages: list[dict]) -> int | None:
    """Return the index of the addendum message, or None if absent.

    Scans ALL positions (not just the last) so it works whether the
    addendum is at index 2 (new layout) or at the end (legacy layout
    during migration).
    """
    for i, m in enumerate(messages):
        if m.get("role") == "user" and _content_has_marker(m.get("content")):
            return i
    return None


def find_addendum_insert_index(messages: list[dict]) -> int:
    """Compute the index at which to insert a NEW addendum message.

    Target: right after the first NON-BOILERPLATE message (the seed/task).
    That is _boilerplate_depth(messages) + 1:
      - goose (bp=1: system)            -> insert at 2  (after system+task)  [unchanged]
      - VSC   (bp=2: system+env-user)   -> insert at 3  (after system+env-user+orig-user) [the fix]

    Clamped to the list length for degenerate inputs (never insert past the
    end). len < 2 -> append.
    """
    n = len(messages)
    if n < 2:
        return n  # append (degenerate: no room)
    return min(_boilerplate_depth(messages) + 1, n)
