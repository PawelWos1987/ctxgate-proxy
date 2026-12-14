"""Vendored implementation of chunkedbuffer (absent from PyPI).

Pure Python, zero dependencies. Provides a Buffer class with zero-copy
pointer semantics: write() appends bytes, take(n) returns a sub-buffer
view (no copy), skip(n) advances the read pointer.

Used as the shared per-session cut-history buffer by both Phase 1
(precise cut) and Phase 3 (emergency cut).
"""
from __future__ import annotations

import logging
from dataclasses import dataclass

log = logging.getLogger("ctxgate-proxy")


@dataclass
class Buffer:
    """Zero-copy append-only byte buffer with pointer-based views.

    Internal storage is a single bytes object that grows on write().
    take(n) and skip(n) operate on a read-pointer without copying data.

    Attributes
    ----------
    _data : bytes
        The underlying storage.
    _read_pos : int
        Current read pointer offset into _data.
    """

    _data: bytes = b""
    _read_pos: int = 0

    # ------------------------------------------------------------------
    # Core API
    # ------------------------------------------------------------------

    def write(self, data: bytes) -> None:
        """Append *data* to the buffer. O(len(data)) due to bytes concatenation."""
        self._data = self._data + data

    def take(self, n: int) -> "Buffer":
        """Return a sub-buffer view of *n* bytes starting at the current read position.

        This does NOT advance the read pointer. The returned Buffer shares
        the same underlying data (zero-copy).

        Raises
        ------
        IndexError
            If fewer than *n* bytes are available from the read position.
        """
        available = len(self._data) - self._read_pos
        if n < 0:
            raise ValueError(f"take(n) requires n >= 0, got {n}")
        if n > available:
            raise IndexError(
                f"take({n}) exceeds available bytes ({available}) at pos {self._read_pos}"
            )
        # Zero-copy: share the same _data, adjust read_pos
        return Buffer(_data=self._data, _read_pos=self._read_pos)

    def peek(self, n: int) -> bytes:
        """Return *n* bytes from the current read position WITHOUT advancing.

        Unlike take(), this returns actual bytes (a slice). Use for inspection.
        """
        return self._data[self._read_pos:self._read_pos + n]

    def skip(self, n: int) -> None:
        """Advance the read pointer by *n* bytes.

        Raises
        ------
        IndexError
            If *n* would move the pointer past the end of the data.
        """
        if n < 0:
            raise ValueError(f"skip(n) requires n >= 0, got {n}")
        new_pos = self._read_pos + n
        if new_pos > len(self._data):
            raise IndexError(
                f"skip({n}) would exceed buffer end ({len(self._data)}), "
                f"current pos={self._read_pos}"
            )
        self._read_pos = new_pos

    # ------------------------------------------------------------------
    # Utility
    # ------------------------------------------------------------------

    @property
    def remaining(self) -> int:
        """Number of bytes available from the current read position."""
        return len(self._data) - self._read_pos

    @property
    def total_size(self) -> int:
        """Total size of the underlying data."""
        return len(self._data)


    def reset(self) -> None:
        """Reset the read pointer to 0 (data is preserved)."""
        self._read_pos = 0

    def clear(self) -> None:
        """Discard all data and reset the pointer."""
        self._data = b""
        self._read_pos = 0

    def __len__(self) -> int:
        return self.remaining

    def __bool__(self) -> bool:
        return self.remaining > 0

    def __repr__(self) -> str:
        return (
            f"Buffer(total={self.total_size}, read_pos={self._read_pos}, "
            f"remaining={self.remaining})"
        )


# ---------------------------------------------------------------------------
# Entry schema helper for the per-session cut-history buffer
# ---------------------------------------------------------------------------


VALID_PHASES = ("input", "output")
VALID_CUT_REASONS = ("precise_cut", "emergency_cut")


def make_cut_entry(
    message_sha256: str,
    offset_in_chunkedbuffer: int,
    token_count: int,
    phase: str,
    cut_reason: str,
    summarized: bool = False,
) -> dict:
    """Create a validated cut-history entry dict.

    Parameters
    ----------
    summarized : bool
        Whether a phase summary covering this message has already been
        produced (defaults to False; the buffer is append-only so the live
        state is tracked by proxy.session.buffer_registry side-set).

    Raises
    ------
    ValueError
        If phase or cut_reason is not in the allowed sets.
    """
    if phase not in VALID_PHASES:
        raise ValueError(f"Invalid phase: {phase!r} (expected one of {VALID_PHASES})")
    if cut_reason not in VALID_CUT_REASONS:
        raise ValueError(f"Invalid cut_reason: {cut_reason!r} (expected one of {VALID_CUT_REASONS})")
    return {
        "message_sha256": message_sha256,
        "offset_in_chunkedbuffer": offset_in_chunkedbuffer,
        "token_count": token_count,
        "phase": phase,
        "cut_reason": cut_reason,
        "summarized": summarized,
    }
