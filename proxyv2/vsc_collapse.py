"""vsc_collapse: input-side collapse of repeated content-only assistant runs.

Pure, deterministic, idempotent. Collapses runs of >= MIN_RUN consecutive
near-identical content-only assistant messages down to their last (most
recent) occurrence. Designed for VSC_-gated sessions where the client
degrades its own history by dropping tool messages and stripping
tool_calls, leaving a wall of repeated assistant text that makes the
model self-declare "I am stuck in a repetition loop".
"""
from __future__ import annotations

import difflib
import re

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
MIN_RUN: int = 3
SIM_THRESHOLD: float = 0.5
_NORM_CAP: int = 1000


def _assistant_text(m: dict) -> str | None:
    """Return the visible text of a content-only assistant message, else None.

    A content-only assistant message is one with role=="assistant", no usable
    tool_calls, and non-empty content (str or list of text parts).
    """
    if m.get("role") != "assistant":
        return None
    # Must have NO usable tool_calls
    tc = m.get("tool_calls")
    if tc is not None and len(tc) > 0:
        return None
    # Extract content text
    content = m.get("content")
    if content is None:
        return None
    if isinstance(content, str):
        text = content
    elif isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") == "text":
                t = part.get("text")
                if t:
                    parts.append(t)
        text = " ".join(parts)
    else:
        return None
    text = text.strip()
    if not text:
        return None
    return text


def _norm(s: str) -> str:
    """Normalize text for similarity comparison: collapse whitespace, lowercase,
    cap to first _NORM_CAP chars (bounds SequenceMatcher cost).
    """
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s[:_NORM_CAP]


def collapse_repeated_assistant(messages: list[dict]) -> list[dict]:
    """Collapse local runs of consecutive near-identical content-only assistant
    messages to their last (most recent) occurrence.

    Pure, deterministic, idempotent. Returns the input unchanged (same
    content) when no sub-cluster qualifies.

    Algorithm:
    - Walk messages, identifying maximal runs of consecutive indices where
      _assistant_text is not None (content-only assistant).
    - Within each maximal run, split into sub-clusters using a pairwise-chained
      rule: a sub-cluster is a maximal stretch where EVERY adjacent pair has
      SequenceMatcher ratio >= SIM_THRESHOLD. A dissimilar adjacent pair closes
      the current sub-cluster and starts a new one at the next index.
    - Each sub-cluster of length >= MIN_RUN keeps only its LAST message; shorter
      sub-clusters keep all their messages unchanged.
    - Non-content-only-assistant messages (system/user/tool, assistant with
      tool_calls, assistant with no text) are appended verbatim and are hard
      boundaries that end any run.
    """
    n = len(messages)
    if n < MIN_RUN:
        return list(messages)

    output: list[dict] = []
    i = 0
    while i < n:
        if _assistant_text(messages[i]) is None:
            # Not a content-only assistant: append verbatim, breaks any run
            output.append(messages[i])
            i += 1
            continue

        # Start of a potential run: find its extent
        run_start = i
        while i < n and _assistant_text(messages[i]) is not None:
            i += 1
        run_end = i  # exclusive

        # Sub-cluster the run with a greedy pairwise-chained rule.
        j = run_start
        while j < run_end:
            cluster_start = j
            # Extend forward while the next message is similar to the current one.
            while j + 1 < run_end:
                a = _norm(_assistant_text(messages[j]))
                b = _norm(_assistant_text(messages[j + 1]))
                if difflib.SequenceMatcher(None, a, b).ratio() < SIM_THRESHOLD:
                    break
                j += 1
            cluster_end = j + 1  # exclusive
            cluster_len = cluster_end - cluster_start
            if cluster_len >= MIN_RUN:
                # Keep only the LAST message of the sub-cluster
                output.append(messages[cluster_end - 1])
            else:
                # Keep all messages of the short sub-cluster unchanged
                output.extend(messages[cluster_start:cluster_end])
            j = cluster_end

    return output
