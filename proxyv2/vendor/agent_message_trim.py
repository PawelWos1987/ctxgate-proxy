"""Vendored implementation of agent-message-trim (absent from PyPI).

Pure Python, zero dependencies. Provides trim_messages() with drop_middle
strategy that preserves system + first user + last user messages and drops
from the middle. Tool-use/tool-result pairs are never split.
"""
from __future__ import annotations

import logging
from typing import Callable, Optional

log = logging.getLogger("ctxgate-proxy")


def _is_tool_pair_start(msg: dict) -> bool:
    """Check if a message starts a tool-call group (assistant with tool_calls)."""
    return msg.get("role") == "assistant" and bool(msg.get("tool_calls"))


def _find_group_end(messages: list[dict], start: int) -> int:
    """Find the end index (inclusive) of a tool-call group starting at *start*.

    A group is: assistant-with-tool_calls + contiguous role=tool messages.
    """
    if not _is_tool_pair_start(messages[start]):
        return start
    end = start
    j = start + 1
    while j < len(messages) and messages[j].get("role") == "tool":
        end = j
        j += 1
    return end


def _group_boundaries(messages: list[dict]) -> list[tuple[int, int]]:
    """Return list of (start, end) inclusive boundaries for each atomic group.

    Groups are:
      - A tool-call group (assistant with tool_calls + its tool responses)
      - A single non-group message
    """
    groups: list[tuple[int, int]] = []
    i = 0
    n = len(messages)
    while i < n:
        if _is_tool_pair_start(messages[i]):
            end = _find_group_end(messages, i)
            groups.append((i, end))
            i = end + 1
        else:
            groups.append((i, i))
            i += 1
    return groups


def trim_messages(
    messages: list[dict],
    max_tokens: int,
    strategy: str = "drop_middle",
    keep_system: bool = True,
    token_counter: Optional[Callable[[list[dict]], int]] = None,
    return_dropped: bool = False,
    immutable_prefix_len: int = 0,
    protected_indices: Optional[set[int]] = None,
) -> "list[dict] | tuple[list[dict], list[dict]]":
    """Trim a list of OpenAI-format messages to fit within *max_tokens*.

    Parameters
    ----------
    messages : list of dict
        OpenAI chat messages (role, content, tool_calls, etc.).
    max_tokens : int
        Maximum allowed token count for the result.
    strategy : str
        "drop_middle" - preserve first user + last user + (optionally) system;
        drop from the middle. Oldest messages removed first.
    keep_system : bool
        If True, always preserve role="system" messages.
    token_counter : callable or None
        Function taking a list of messages and returning an int token count.
        If None, a simple character-based estimate (len/4) is used.
    return_dropped : bool
        If True, return a tuple (kept, dropped) where dropped holds
        the individual messages that were removed (atomic tool-call groups
        intact, oldest first; empty list when no cut happened). If False
        (default), return the kept list only - byte-identical to the
        previous behaviour.
    immutable_prefix_len : int
        Number of leading positions (from index 0) that are IMMUTABLE.
        These positions are added to the protected set and can never be
        dropped, regardless of token pressure. Used to enforce the
        KV-cache prefix contract (positions 0-2: system, seed user,
        seed assistant). Default 0 = no positional protection (legacy).
    protected_indices : set of int or None
        Additional indices to merge into the internal protected set.
        Callers (e.g. precise_cut in cut.py) pass their own protected
        set (state-card addendum, last human, etc.) so the trimmer
        never drops messages the caller considers protected. This
        eliminates the protected-set mismatch that caused the
        PRECISE_CUT floor violation. Default None = no extra protection.

    Returns
    -------
    list[dict]
        The trimmed message list (new list; input not mutated).

    Raises
    ------
    ValueError
        If strategy is not recognized.
    """
    if strategy != "drop_middle":
        raise ValueError(f"Unknown strategy: {strategy!r}; only 'drop_middle' supported")

    if not messages:
        return ([], []) if return_dropped else []

    # Default token counter: rough char-based estimate
    if token_counter is None:
        def _default_counter(msgs: list[dict]) -> int:
            total = 0
            for m in msgs:
                c = m.get("content", "")
                if isinstance(c, str):
                    total += len(c)
                elif isinstance(c, list):
                    for p in c:
                        if isinstance(p, dict) and "text" in p:
                            total += len(p["text"])
                # Account for tool_calls
                tcs = m.get("tool_calls")
                if isinstance(tcs, list):
                    for tc in tcs:
                        fn = tc.get("function", {})
                        args = fn.get("arguments", "")
                        if isinstance(args, str):
                            total += len(args)
                        elif isinstance(args, dict):
                            import json
                            total += len(json.dumps(args))
            return max(1, total // 4)
        token_counter = _default_counter

    # Check if we're already within budget
    current_tokens = token_counter(messages)
    if current_tokens <= max_tokens:
        return (list(messages), []) if return_dropped else list(messages)

    # Identify anchor messages that must be preserved
    system_indices: set[int] = set()
    first_user_idx: Optional[int] = None
    last_user_idx: Optional[int] = None

    for i, m in enumerate(messages):
        if keep_system and m.get("role") == "system":
            system_indices.add(i)
        if m.get("role") == "user":
            if first_user_idx is None:
                first_user_idx = i
            last_user_idx = i

    # Build protected set
    protected: set[int] = set(system_indices)
    if first_user_idx is not None:
        protected.add(first_user_idx)
    if last_user_idx is not None:
        protected.add(last_user_idx)
    # Immutable prefix: first N positions are sacred (KV-cache contract)
    if immutable_prefix_len > 0:
        for i in range(min(immutable_prefix_len, len(messages))):
            protected.add(i)

    # Caller-supplied protected indices (e.g. state-card addendum, last human).
    # Merging here eliminates the protected-set mismatch between trim_messages
    # and _protected_indices in cut.py.
    if protected_indices:
        protected |= protected_indices

    # Compute atomic group boundaries
    groups = _group_boundaries(messages)

    # Map group index -> (start, end)
    # A group is droppable if NONE of its indices are in protected
    droppable_groups: list[int] = []  # group indices that can be dropped
    for gi, (gs, ge) in enumerate(groups):
        if any(idx in protected for idx in range(gs, ge + 1)):
            continue
        droppable_groups.append(gi)

    if not droppable_groups:
        # Nothing can be dropped via normal grouping; keep only anchors.
        log.warning("trim_messages: no droppable groups exist; keeping only anchors (%d msgs, %d tokens > %d)",
                    len(protected), current_tokens, max_tokens)
        result = [m for i, m in enumerate(messages) if i in protected]
        dropped = [m for i, m in enumerate(messages) if i not in protected]
        
        # FIX 4: Emergency truncation — if anchors alone still exceed budget,
        # truncate the largest non-system anchor's content to fit.
        # Never truncate the system prompt.
        anchor_tokens = token_counter(result)
        if anchor_tokens > max_tokens:
            # Find the largest non-system anchor to truncate
            best_idx = -1
            best_content_len = 0
            for i in range(len(result)):
                m = result[i]
                if m.get("role") == "system":
                    continue
                content = m.get("content", "")
                clen = len(content) if isinstance(content, str) else sum(
                    len(p.get("text", "")) for p in content if isinstance(p, dict)
                ) if isinstance(content, list) else 0
                if clen > best_content_len:
                    best_content_len = clen
                    best_idx = i
            
            if best_idx >= 0:
                target_tokens = max_tokens
                # Calculate how much we need to reduce
                # Truncate the content of the largest non-system anchor
                m = result[best_idx]
                content = m.get("content", "")
                if isinstance(content, str) and len(content) > 100:
                    # Estimate: 1 token ≈ 4 chars
                    max_chars = max(100, (target_tokens - (anchor_tokens - best_content_len // 4)) * 4)
                    truncated = content[:max_chars] + "\n[...truncated to fit context budget...]"
                    result[best_idx] = {**m, "content": truncated}
                    log.warning(
                        "trim_messages: emergency truncation applied to anchor at index %d "
                        "(%d chars -> %d chars) to fit %d token budget",
                        best_idx, len(content), len(truncated), max_tokens,
                    )
        
        return (result, dropped) if return_dropped else result

    # Binary search: find the maximum number of oldest droppable groups to remove
    # such that the remaining messages fit within max_tokens.
    # We remove groups from oldest first.
    lo, hi = 0, len(droppable_groups)
    best_remove = 0

    while lo <= hi:
        mid = (lo + hi) // 2
        # Simulate removing the first *mid* droppable groups
        remove_set: set[int] = set()
        for k in range(mid):
            gs, ge = groups[droppable_groups[k]]
            for idx in range(gs, ge + 1):
                remove_set.add(idx)
        remaining = [m for i, m in enumerate(messages) if i not in remove_set]
        if token_counter(remaining) <= max_tokens:
            # Removing *mid* groups fits; try fewer to find the minimum cut
            best_remove = mid
            hi = mid - 1
        else:
            # Not enough removed; need to remove more
            lo = mid + 1

    # Apply the cut
    if best_remove == 0:
        # Cannot fit even dropping all droppable groups.
        # Drop maximum possible: keep only protected/anchor messages.
        log.warning("trim_messages: removed all %d droppable groups but still over budget; keeping only anchors", len(droppable_groups))
        result = [m for i, m in enumerate(messages) if i in protected]
        dropped = [m for i, m in enumerate(messages) if i not in protected]
        return (result, dropped) if return_dropped else result

    remove_set: set[int] = set()
    for k in range(best_remove):
        gs, ge = groups[droppable_groups[k]]
        for idx in range(gs, ge + 1):
            remove_set.add(idx)

    result = [m for i, m in enumerate(messages) if i not in remove_set]
    dropped = [m for i, m in enumerate(messages) if i in remove_set]
    new_tokens = token_counter(result)
    log.info("trim_messages(drop_middle): %d -> %d msgs, %d -> %d tokens (budget %d)",
             len(messages), len(result), current_tokens, new_tokens, max_tokens)
    if return_dropped:
        return result, dropped
    return result
