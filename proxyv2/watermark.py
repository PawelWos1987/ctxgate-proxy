"""Watermark-based session restore logic.

Provides:
  - WatermarkEntry: in-memory representation of a session watermark state.
  - compute_head_hash(): deterministic SHA-256 fingerprint of the last N messages.
  - restore_decision(): pure function that decides what to do on restore.

This module has ZERO I/O. All functions are pure and deterministic.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Optional

from proxyv2.config import WATERMARK_TOLERANCE


class RestoreAction(Enum):
    """Possible outcomes of a restore decision."""
    INITIALIZE = "initialize"
    KEEP = "keep"
    APPEND = "append"
    SOFT_TRUNCATE = "soft_truncate"
    HARD_TRUNCATE = "hard_truncate"


@dataclass
class WatermarkEntry:
    """In-memory watermark state for a single session (L1 cache entry)."""
    session_key: str
    watermark_total: int = 0
    head_hash: Optional[str] = None
    seq: int = 0
    summary_offset: int = 0
    total_tokens: int = 0      # Full Goose history token count (as received in PHASE 0)
    effective_tokens: int = 0  # Post-cut token count (what's actually in the context window)
    addendum_tokens: int = 0   # Proxy-only addendum size (reconstructed each request, stable within phase)
    restored: bool = False     # True once the first post-restart restore has completed
    dirty: bool = False
    max_msg_count: int = 0  # Maximum message count observed (for new-conversation detection)
    conversation_key: Optional[str] = None  # Stable conversation id (continuity registry)


@dataclass
class RestoreDecision:
    """Result of a restore_decision() call."""
    action: RestoreAction
    effective_summary_offset: int
    force_recut: bool
    new_watermark: Optional[int] = None
    new_head_hash: Optional[str] = None
    new_seq: Optional[int] = None


def compute_head_hash(messages: list, tail_size: int = 10) -> str:
    """Compute a deterministic SHA-256 hex fingerprint of the last tail_size messages.

    Uses the same per-message identity as rolling_hash.message_sha256 (16-hex-char
    SHA-256 of role+content+tool_calls). Concatenates the last N ids and hashes
    the result. Cost: ~2us for 10 short strings.
    """
    if not messages:
        return hashlib.sha256(b"").hexdigest()

    from proxyv2.rolling_hash import message_sha256

    tail = messages[-tail_size:]
    ids = [message_sha256(m) for m in tail]
    return hashlib.sha256("::".join(ids).encode("utf-8")).hexdigest()


def restore_decision(
    incoming_msgs: list,
    stored: Optional[WatermarkEntry],
) -> RestoreDecision:
    """Pure, deterministic restore decision.

    Args:
        incoming_msgs: The message list from the current request.
        stored: The stored watermark entry (None if no prior state).

    Returns:
        A RestoreDecision indicating what action to take.

    Decision table:
        stored is None                          -> INITIALIZE
        n >= wm AND head_hash matches           -> KEEP
        n >= wm AND head_hash differs           -> APPEND
        wm - tolerance <= n < wm               -> SOFT_TRUNCATE
        n < wm - tolerance                     -> HARD_TRUNCATE (clamp & preserve)
    """
    n = len(incoming_msgs)
    tolerance = WATERMARK_TOLERANCE

    # Case 1: No prior state -> initialize
    if stored is None:
        head = compute_head_hash(incoming_msgs)
        return RestoreDecision(
            action=RestoreAction.INITIALIZE,
            effective_summary_offset=0,
            force_recut=False,
            new_watermark=n,
            new_head_hash=head,
            new_seq=1,
        )

    wm = stored.watermark_total

    # Case 2: Incoming covers the watermark
    if n >= wm:
        current_hash = compute_head_hash(incoming_msgs)
        if current_hash == stored.head_hash:
            # Normal continuation: keep offset, no re-cut
            return RestoreDecision(
                action=RestoreAction.KEEP,
                effective_summary_offset=stored.summary_offset,
                force_recut=False,
            )
        else:
            # Client appended new messages: keep offset, update hash async
            return RestoreDecision(
                action=RestoreAction.APPEND,
                effective_summary_offset=stored.summary_offset,
                force_recut=False,
                new_head_hash=current_hash,
            )

    # Case 3: Slightly below watermark (within tolerance)
    if n >= wm - tolerance:
        # Soft truncation: preserve offset, correct watermark async
        return RestoreDecision(
            action=RestoreAction.SOFT_TRUNCATE,
            effective_summary_offset=stored.summary_offset,
            force_recut=False,
            new_watermark=n,
        )

    # Case 4: Far below watermark -> clamp offset, preserve state.
    # The offset is only valid if it points within the available messages.
    # Phase 1 will make the actual cut decision — we never force a re-cut here.
    clamped_offset = min(stored.summary_offset, n)
    return RestoreDecision(
        action=RestoreAction.HARD_TRUNCATE,
        effective_summary_offset=clamped_offset,
        force_recut=False,
        new_watermark=n,
        new_head_hash=compute_head_hash(incoming_msgs),
        new_seq=stored.seq + 1,
    )
