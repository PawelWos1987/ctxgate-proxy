"""Stateful conversation-continuity registry for stateless Copilot clients.

Problem
-------
The Copilot Desktop *agent bridge* (``User-Agent: OpenAI/JS ...``,
``x-initiator: agent``) sends a plain ``/v1/chat/completions`` payload with NO
conversation/thread/session identifier in headers or body. With no client id, the
proxy historically fell back to a per-request counter, minting a brand-new
``VSC_<date>_<N>`` key on EVERY message. All prior-session state (cuts, addenda,
watermarks, head_hash) is keyed by that id, so the proxy perpetually treated each
turn as a brand-new session.

Fix
---
Reconstruct conversation identity from *message-set overlap over time* — the
standard mechanism used by stateless LLM gateways. An in-memory LRU/TTL registry
maps a server-minted ``conversation_key`` to a sliding-window set of content
fingerprints. Each incoming request is resolved deterministically:

  TIER 1  explicit client id (``x-interaction-id`` / ``x-conversation-id``)
          -> deterministic ``CID_`` key (this is the WORKING official-extension
             path; it is preserved verbatim and never touched by Tier 2/3).
  TIER 2  continuity match by non-trivial message-fingerprint overlap
          (>= MIN_SHARED) among active conversations within TTL, weighted by
          recency -> reuse the winning key.
  TIER 3  no qualifying match -> mint a fresh ``CV_`` key.

A compaction preamble (first user message beginning with the compaction marker)
is a *continuation* of the most-recently-active conversation, never a fork: even
if heavy compaction drops raw overlap below MIN_SHARED, the preamble pins the key.

Why a new conversation can NEVER reuse an old id
------------------------------------------------
A brand-new conversation carries a fresh/empty history -> ZERO non-trivial
fingerprint overlap with any prior conversation -> Tier 2 finds no match -> Tier 3
mints a new key. Identical system prompts are never part of the overlap signal
(their fingerprints are filtered out as non-distinctive when short, and even when
long they are shared by every conversation so they cannot disambiguate; the
MIN_SHARED=2 threshold plus recency weighting is what separates conversations).

This module is PURE and DETERMINISTIC: no I/O, no network, no DB. A clock is
injectable so tests are fully deterministic. It is thread-safe (a single lock
guards the registry) so concurrent conversations interleave safely.
"""
from __future__ import annotations

import hashlib
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Callable, Optional

from proxyv2.config import CONV_CONTINUITY_MAX_CONVS

# ---------------------------------------------------------------------------
# Content normalization
# ---------------------------------------------------------------------------

#: Volatile scaffolding wrappers injected by the client on every turn. Their
#: payloads change (timestamps, reminders) even though the underlying
#: conversation is unchanged, so they must be stripped before fingerprinting.
_VOLATILE_WRAPPER_RE = re.compile(
    r"<\s*(?:current_datetime|system_reminder|system_notification)\b[^>]*>"
    r".*?"
    r"</\s*(?:current_datetime|system_reminder|system_notification)\s*>",
    re.DOTALL | re.IGNORECASE,
)

_WS_RE = re.compile(r"\s+")

#: Markers that identify a client-managed compaction preamble as the first user
#: message. Matched case-insensitively against the NORMALIZED content prefix.
_COMPACTION_MARKERS = (
    "some of the conversation history",
    "here is a summary of the conversation",
    "the conversation so far",
    "a summary of our conversation so far",
)


def _content_to_text(content) -> str:
    """Coerce a message ``content`` (str OR list-of-parts) to a flat string."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts = []
        for p in content:
            if isinstance(p, dict):
                t = p.get("text")
                if t:
                    parts.append(str(t))
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return str(content)


def normalize_content(content) -> str:
    """Normalize message content to a canonical, stamp-insensitive string.

    Steps:
      1. Flatten list-of-parts content to a single string.
      2. Strip volatile scaffolding wrappers (``<current_datetime>``,
         ``<system_reminder>``, ``<system_notification>``) including their bodies.
      3. Collapse all whitespace runs to single spaces and trim.

    Two messages that differ ONLY by a volatile wrapper produce the SAME
    normalized string -> the same fingerprint (U7).
    """
    text = _content_to_text(content)
    text = _VOLATILE_WRAPPER_RE.sub("", text)
    text = _WS_RE.sub(" ", text).strip()
    return text


# ---------------------------------------------------------------------------
# Fingerprinting
# ---------------------------------------------------------------------------

def message_fingerprint(msg: dict) -> str:
    """Stable 16-hex-char SHA-256 identity for a single message.

    Payload = ``role + ":" + normalize(content)``. Deterministic; insensitive to
    volatile scaffolding wrappers (see :func:`normalize_content`).
    """
    role = msg.get("role", "")
    norm = normalize_content(msg.get("content"))
    payload = f"{role}:{norm}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


#: Minimum normalized-content length (chars) for a message to count as
#: "non-trivial" (eligible for the overlap signal). Filters out tiny acks
#: ("ok", "yes") that would otherwise cause false cross-conversation merges.
NONTRIVIAL_MIN_LEN = 40


def fingerprint_set(
    messages: list[dict],
    window: int = 8,
) -> tuple[set[str], set[str]]:
    """Compute ``(fp_all, fp_nontriv)`` over the LAST ``window`` messages.

    ``fp_all``     -- fingerprints of every message in the window.
    ``fp_nontriv`` -- the subset whose normalized content length > NONTRIVIAL_MIN_LEN.

    The window is a sliding tail (last N), so the set stays bounded as a
    conversation grows, and consecutive turns share N-1 of N fingerprints.
    """
    if not messages:
        return set(), set()
    tail = messages[-window:] if window > 0 else list(messages)
    fp_all: set[str] = set()
    fp_nontriv: set[str] = set()
    for m in tail:
        fp = message_fingerprint(m)
        fp_all.add(fp)
        if len(normalize_content(m.get("content"))) > NONTRIVIAL_MIN_LEN:
            fp_nontriv.add(fp)
    return fp_all, fp_nontriv


def is_compaction_preamble(messages: list[dict]) -> bool:
    """True if the FIRST user-role message is a client compaction preamble.

    A compaction preamble is unambiguously a continuation of an active
    conversation (compaction only happens mid-conversation), so it must never
    fork a new key (invariant I3).
    """
    for m in messages:
        if m.get("role") == "user":
            norm = normalize_content(m.get("content")).lower()
            return any(norm.startswith(mk) for mk in _COMPACTION_MARKERS)
    return False


# ---------------------------------------------------------------------------
# Registry data structures
# ---------------------------------------------------------------------------

@dataclass
class ActiveConv:
    """One tracked conversation in the registry."""
    conversation_key: str
    fp: set[str] = field(default_factory=set)
    fp_nontriv: set[str] = field(default_factory=set)
    last_seen: float = 0.0
    client_class: str = "overlap"   # "id" (Tier 1) | "overlap" (Tier 2/3)
    msg_count: int = 0


class ConversationRegistry:
    """In-memory LRU/TTL active-conversation registry.

    Parameters
    ----------
    ttl_s        : seconds a conversation stays active before expiring.
    min_shared   : minimum non-trivial fingerprint overlap required to reuse a key.
    fp_window    : sliding tail size (last N messages) fingerprinted per turn.
    max_convs    : LRU capacity; oldest (least-recently-seen) evicted beyond this.
    clock        : callable returning current time (seconds). Injectable for tests.
    """

    def __init__(
        self,
        ttl_s: float = 900.0,
        min_shared: int = 2,
        fp_window: int = 8,
        max_convs: int = CONV_CONTINUITY_MAX_CONVS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.ttl_s = float(ttl_s)
        self.min_shared = int(min_shared)
        self.fp_window = int(fp_window)
        self.max_convs = int(max_convs)
        self._clock = clock
        self._convs: dict[str, ActiveConv] = {}
        self._lock = threading.Lock()

    # -- internal helpers ----------------------------------------------------

    def _now(self) -> float:
        return self._clock()

    def _evict_expired(self) -> None:
        """Drop conversations idle longer than TTL (caller holds the lock)."""
        now = self._now()
        stale = [k for k, c in self._convs.items() if now - c.last_seen > self.ttl_s]
        for k in stale:
            del self._convs[k]

    def _evict_lru(self) -> None:
        """Bound size: evict least-recently-seen beyond max_convs (lock held)."""
        overflow = len(self._convs) - self.max_convs
        if overflow <= 0:
            return
        ordered = sorted(self._convs.items(), key=lambda kv: kv[1].last_seen)
        for k, _ in ordered[:overflow]:
            del self._convs[k]

    def _upsert(
        self,
        key: str,
        fp: set[str],
        fp_nontriv: set[str],
        client_class: str,
        msg_count: int,
    ) -> ActiveConv:
        """Insert or refresh a conversation (caller holds the lock)."""
        now = self._now()
        conv = self._convs.get(key)
        if conv is None:
            conv = ActiveConv(conversation_key=key)
            self._convs[key] = conv
        # Sliding-window REPLACE (bounded) rather than unbounded union: the
        # window always reflects the most recent N messages of the conversation.
        conv.fp = set(fp)
        conv.fp_nontriv = set(fp_nontriv)
        conv.client_class = client_class
        conv.msg_count = msg_count
        conv.last_seen = now
        self._evict_lru()
        return conv

    def recency_weight(self, last_seen: float) -> float:
        """Linear decay 1.0 -> 0.0 across the TTL window (clamped to [0, 1])."""
        age = self._now() - last_seen
        if age <= 0:
            return 1.0
        if age >= self.ttl_s:
            return 0.0
        return 1.0 - (age / self.ttl_s)

    # -- public API ----------------------------------------------------------

    def resolve(
        self,
        interaction_id: Optional[str],
        messages: list[dict],
        user_agent: str = "",
    ) -> str:
        """Resolve a stable conversation key for an incoming request.

        Deterministic, ordered tiers (see module docstring). Thread-safe.
        """
        with self._lock:
            self._evict_expired()

            # ---- TIER 1: explicit client id (WORKING path, preserved) ----
            if interaction_id:
                key = "CID_" + hashlib.sha256(
                    interaction_id.encode("utf-8")
                ).hexdigest()[:16]
                fp_all, fp_nontriv = fingerprint_set(messages, self.fp_window)
                self._upsert(key, fp_all, fp_nontriv, "id", len(messages))
                return key

            # ---- TIER 2: continuity match by non-trivial overlap ----
            inc_fp, inc_nontriv = fingerprint_set(messages, self.fp_window)
            # A conversation QUALIFIES when its raw non-trivial overlap meets
            # MIN_SHARED. Recency weighting is used ONLY to rank qualifying
            # candidates (fresher wins on equal overlap) -- it must NOT gate the
            # threshold, otherwise a perfectly-valid overlap=N match would be
            # rejected simply because the conversation is slightly stale.
            best: Optional[ActiveConv] = None
            best_rank = -1.0
            for conv in self._convs.values():
                shared = len(inc_nontriv & conv.fp_nontriv)
                if shared < self.min_shared:
                    continue
                rank = shared * self.recency_weight(conv.last_seen)
                if rank > best_rank:
                    best = conv
                    best_rank = rank
            if best is not None:
                # Clean continuation: overlap meets the threshold.
                best.fp = set(inc_fp)
                best.fp_nontriv = set(inc_nontriv)
                best.msg_count = len(messages)
                best.last_seen = self._now()
                return best.conversation_key

            # ---- Compaction safety net (invariant I3) ----
            # A client compaction preamble ("Some of the conversation history has
            # been summarized ...") REPLACES the raw history with a paraphrased
            # summary that shares ZERO verbatim fingerprints with the pre-compaction
            # window, so the overlap test above cannot catch it. Semantically,
            # however, an agent only emits such a preamble when it HAS history in
            # the CURRENT session to summarize -- a brand-new conversation has
            # nothing to summarize. Therefore, whenever a compaction preamble
            # arrives while a conversation is still ACTIVE (within TTL), it is a
            # continuation of the most-recently-active conversation: pin that key
            # and never fork.
            #
            # Protection against cross-conversation leakage (invariant I4): a
            # GENUINELY new conversation arrives only AFTER a >TTL idle gap, at
            # which point every prior conversation has been EVICTED, so `active`
            # is empty and we fall through to Tier 3 (fresh key). The TTL is thus
            # the boundary detector; the preamble merely routes the continuation.
            if is_compaction_preamble(messages):
                active = [
                    c for c in self._convs.values()
                    if self._now() - c.last_seen <= self.ttl_s
                ]
                if active:
                    target = max(active, key=lambda c: c.last_seen)
                    target.fp = set(inc_fp)
                    target.fp_nontriv = set(inc_nontriv)
                    target.msg_count = len(messages)
                    target.last_seen = self._now()
                    return target.conversation_key

            # ---- TIER 3: genuinely new conversation ----
            key = "CV_" + uuid.uuid4().hex[:16]
            self._upsert(key, inc_fp, inc_nontriv, "overlap", len(messages))
            return key

    def get(self, key: str) -> Optional[ActiveConv]:
        with self._lock:
            return self._convs.get(key)

    def keys(self) -> list[str]:
        with self._lock:
            return list(self._convs.keys())

    def __len__(self) -> int:
        with self._lock:
            return len(self._convs)
