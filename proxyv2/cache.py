"""Epoch-freeze in-memory cache for CutSummary results.

Avoids re-running 4 LLM calls when the session state (last user message
content + message count) hasn't changed since the last summarization.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass

from proxyv2.summarize import CutSummary


@dataclass
class CacheEntry:
    summary: CutSummary
    epoch_key: str
    created_at: float  # time.monotonic()
    ttl: float = 300.0  # 5 minutes


class SummaryCache:
    """In-memory epoch-freeze cache for CutSummary results."""

    def __init__(self, max_size: int = 1000):
        self._entries: dict[str, CacheEntry] = {}
        self._max_size = max_size
        self.hits = 0
        self.misses = 0

    def compute_key(self, session_key: str, messages: list[dict]) -> str:
        """Deterministic key from session + message fingerprint.

        Uses: session_key + SHA-256 of last user message content (first 16 hex chars) + message count.
        """
        last_user = next(
            (m for m in reversed(messages) if m.get("role") == "user"), None
        )
        content = last_user.get("content", "") if last_user else ""
        if isinstance(content, list):
            # Multi-modal: join text parts
            content = " ".join(
                p.get("text", "") for p in content if isinstance(p, dict)
            )
        content_hash = hashlib.sha256(content.encode()).hexdigest()[:16]
        return f"{session_key}:{content_hash}:{len(messages)}"

    def get(self, key: str) -> CutSummary | None:
        """Retrieve a cached summary. Returns None on miss or expiry."""
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        if time.monotonic() - entry.created_at > entry.ttl:
            del self._entries[key]
            self.misses += 1
            return None
        self.hits += 1
        return entry.summary

    def set(self, key: str, summary: CutSummary) -> None:
        """Store a summary. Evicts oldest entry if at capacity."""
        if len(self._entries) >= self._max_size:
            oldest = min(self._entries, key=lambda k: self._entries[k].created_at)
            del self._entries[oldest]
        self._entries[key] = CacheEntry(
            summary=summary, epoch_key=key, created_at=time.monotonic()
        )

    def invalidate(self, session_key: str) -> None:
        """Remove all entries for a given session. Called on cut events."""
        to_del = [k for k in self._entries if k.startswith(session_key)]
        for k in to_del:
            del self._entries[k]

    def clear(self) -> None:
        """Remove all entries."""
        self._entries.clear()
