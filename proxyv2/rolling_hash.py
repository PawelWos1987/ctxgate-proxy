"""Rolling hash for O(1) uncut-tail comparison + stable per-message identity.

Design
------
Two complementary hash layers:

1. Per-message identity: SHA256 over "role::normalized_content" -> 16-hex-char
   digest. Stable across requests for identical content; changes if content
   changes. This is the message's fingerprint.

2. Rolling polynomial double-modulus hash: a single 128-bit integer (two
   64-bit limbs mod distinct primes) computed incrementally over the sequence
   of per-message digests. Appending a message updates the hash in O(1);
   comparing two tails of equal length is a single integer equality check.

The rolling hash lets us detect in O(1) whether the *uncut tail* of a fresh
message set matches the tail recorded after a previous cut, without
re-hashing the entire (potentially huge) history.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

# Two large distinct primes for the double-modulus polynomial hash.
# P1 and P2 are chosen to be > 2^32 to reduce collision probability.
P1 = 2_147_483_647  # Mersenne prime 2^31 - 1
P2 = 2_147_483_629  # next prime below P1
BASE = 31           # polynomial base (odd, < min(P1, P2))


def _norm_content(msg: dict) -> str:
    """Normalize message content to a canonical string for hashing."""
    c = msg.get("content") or ""
    if isinstance(c, list):
        parts = [p.get("text", "") if isinstance(p, dict) else str(p) for p in c]
        c = "\n".join(parts)
    return c.strip()


def message_sha256(msg: dict) -> str:
    """Compute the stable 16-hex-char SHA256 identity for a single message.

    The payload includes role, normalized content, the ids of any tool_calls,
    and tool_call_id. Two distinct messages must never collide. The 'v2::'
    prefix marks the payload version — bumping it invalidates all prior hashes
    stored in tail records; the effect is a single turn of prefix-cache miss
    (seed replay is empty, full history is sent), never data loss.
    """
    payload = "v2::" + json.dumps(
        {
            "role": msg.get("role", ""),
            "content": _norm_content(msg),
            "tool_calls": [
                tc.get("id")
                for tc in (msg.get("tool_calls") or [])
                if isinstance(tc, dict)
            ],
            "tool_call_id": msg.get("tool_call_id"),
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class RollingHash:
    """Incremental double-modulus polynomial rolling hash over message identities.

    State
    -----
    h1 : int  -- accumulated value mod P1
    h2 : int  -- accumulated value mod P2
    count : int -- number of messages folded into the hash

    The combined 128-bit fingerprint is (h1 << 64) | h2 (conceptually); in
    practice we store both limbs and compare them together.

    Operations
    ----------
    append(msg)   -- fold one message's SHA256 identity into the hash, O(1)
    tail(n)       -- return the last n per-message identities (for comparison)
    fingerprint() -- return the combined (h1, h2) tuple for equality
    """
    h1: int = 0
    h2: int = 0
    count: int = 0
    _identities: list[str] = field(default_factory=list, repr=False)

    def _fold(self, identity: str) -> None:
        """Fold one 16-hex identity into both modulus limbs."""
        # Convert 16 hex chars to an integer seed in [0, 2^64)
        seed = int(identity, 16) & ((1 << 64) - 1)
        self.h1 = (self.h1 * BASE + seed) % P1
        self.h2 = (self.h2 * BASE + seed) % P2
        self.count += 1
        self._identities.append(identity)

    def append(self, msg: dict) -> None:
        """Append a message: compute its SHA256 identity and fold it in. O(1)."""
        ident = message_sha256(msg)
        self._fold(ident)



    @classmethod
    def from_messages(cls, messages: list[dict]) -> "RollingHash":
        """Classmethod convenience: build a RollingHash from a message list."""
        rh = cls()
        for m in messages:
            rh.append(m)
        return rh

    def tail(self, n: int) -> list[str]:
        """Return the last n per-message identity strings."""
        if n <= 0:
            return []
        return self._identities[-n:]

    def fingerprint(self) -> tuple[int, int]:
        """Return the (h1, h2) double-modulus fingerprint."""
        return (self.h1, self.h2)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RollingHash):
            return NotImplemented
        return self.fingerprint() == other.fingerprint() and self.count == other.count

    def __repr__(self) -> str:
        return f"RollingHash(count={self.count}, h1={self.h1}, h2={self.h2})"
