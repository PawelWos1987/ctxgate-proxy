"""Pure, dependency-free text sanitizer for PostgreSQL-safe storage.

PostgreSQL TEXT type forbids NUL bytes (0x00). When a JSON string
containing a unicode-escape for NUL is materialised into a TEXT or
JSONB column, PostgreSQL raises:

    unsupported Unicode escape sequence
    DETAIL:  backslash-u0000 cannot be converted to text.

This module provides two pure functions that strip such characters
before data reaches the database.

Policy
------
Removed (no valid representation in Postgres text; almost always
artifacts of degenerate model output):

* NUL (0x00) -- mandatory removal
* C0 controls 0x01-0x08, 0x0B, 0x0C, 0x0E-0x1F
  (all C0 range 0x00-0x1F EXCEPT TAB, LF, CR)
* DEL (0x7F)
* C1 controls 0x80-0x9F

Kept (legitimate whitespace):

* TAB (0x09)
* LINE FEED (0x0A)
* CARRIAGE RETURN (0x0D)

All printable characters, spaces, and full Unicode (letters, punctuation,
emoji, diacritics, CJK, etc.) are preserved unchanged.

Both functions are idempotent (f(f(x)) == f(x)) and deterministic.
The module has no I/O and no imports beyond the stdlib, so it can be
imported from any layer without circular-dependency risk.
"""
from __future__ import annotations

# Precomputed deletion table -- built ONCE at module load.
# Maps each unsafe codepoint to None (delete) for str.translate().
_DELETE_TABLE: dict[int, None] = {
    0x00: None,
    **{cp: None for cp in range(0x00, 0x20) if cp not in (0x09, 0x0A, 0x0D)},
    0x7F: None,
    **{cp: None for cp in range(0x80, 0xA0)},
}


def sanitize_text_for_storage(s: str | None) -> str:
    """Remove NUL and unsafe control characters from s.

    None input returns empty string.
    Idempotent, deterministic, O(n) via str.translate.
    """
    if s is None:
        return ''
    return s.translate(_DELETE_TABLE)


def sanitize_structure_for_storage(obj):
    """Recursively sanitize all string values in a nested data structure.

    Walks dicts, lists, tuples. Applies sanitize_text_for_storage to
    every str value. Non-string values pass through unchanged.
    Returns a NEW structure; does not mutate the input.
    """
    if isinstance(obj, str):
        return sanitize_text_for_storage(obj)
    if isinstance(obj, dict):
        return {k: sanitize_structure_for_storage(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(sanitize_structure_for_storage(item) for item in obj)
    return obj
