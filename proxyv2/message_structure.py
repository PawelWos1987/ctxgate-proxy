"""Message structure helpers (leaf module, no proxyv2 imports).

Shared by server.py, cut.py, and addendum_layout.py. Kept dependency-free
(no imports from proxyv2) so any of those modules can import it without
creating a circular import.

Defines the leading-boilerplate detection used to locate the true "seed"
message of a conversation. Boilerplate = the leading system/developer
prompt(s) plus the leading environment/workspace-info user message(s) that
a client injects identically for every conversation under the same
interaction-id (e.g. VS Code Copilot's <environment_info> user message).
The FIRST non-boilerplate message is the real seed (the task).
"""
from __future__ import annotations

import re

# Environment/context markers that identify a leading user message as
# client-injected boilerplate (not a real task turn).
ENV_MARKERS: tuple[str, ...] = (
    "<environment_info>", "<workspace_info>", "<environment>",
    "environment info", "workspace info",
    "<system_reminder>",
)

# UUID pattern (8-4-4-4-12 hex) used to redact volatile per-turn tokens from
# the system prompt. The VSC system prompt contains a VSCODE_TARGET_SESSION_LOG
# line with a per-turn UUID that rotates on every request. Redacting all UUIDs
# makes the prompt a stable conversation identity while preserving its
# structural content.
_UUID_RE = re.compile(
    r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}",
    re.IGNORECASE,
)


def boilerplate_depth(msgs: list[dict]) -> int:
    """Count of LEADING boilerplate messages to skip when locating a seam.

    Boilerplate = the leading system/developer prompt(s) plus the leading
    environment/workspace-info user message(s) that a client injects
    identically for every conversation under the same interaction-id. These
    hash identically across DIFFERENT conversations, so a seam anchored on
    them is a false positive (the subagent-collision bug). Counting them lets
    the backward-walk start BELOW the boilerplate prefix.

    Detection is conservative: a leading user message is treated as
    boilerplate only while the running count is < 2 AND its content carries a
    recognizable environment/context marker. Real task/user turns are never
    swallowed.
    """
    d = 0
    for m in msgs:
        role = m.get("role")
        if role in ("system", "developer"):
            d += 1
            continue
        if role == "user" and d < 2:
            content = (m.get("content") or "")
            cl = content.lower()
            if any(mk in cl for mk in ENV_MARKERS):
                d += 1
                continue
        break
    return d


def first_non_boilerplate_role(msgs: list[dict]) -> str | None:
    """Return the role of the FIRST non-boilerplate message, or None.

    Uses boilerplate_depth to skip the leading system/developer +
    environment-info prefix, then returns the role of the message at that
    index. Returns None if the message list is empty or entirely boilerplate.

    This is the key discriminator for the opening-anchor fallback: when the
    first non-boilerplate message is an assistant (a session-recovery
    scenario where Copilot regenerates the assistant's opening), the anchor
    must NOT be derived from that volatile assistant message. Instead, the
    caller should fall back to a stable structural feature (the normalized
    system prompt).
    """
    if not msgs:
        return None
    bp = boilerplate_depth(msgs)
    if bp >= len(msgs):
        return None
    return msgs[bp].get("role")


def normalize_system_prompt(text: str) -> str:
    """Redact all UUIDs from a system prompt to produce a stable identity.

    The VSC (VS Code Copilot) system prompt contains a volatile
    VSCODE_TARGET_SESSION_LOG line with a UUID that is unique per Copilot
    chat SESSION: it is stable across every turn of that session, but
    differs between sessions (including two sessions in the same workspace).
    This makes the raw system prompt a poor cross-session identity: two
    sessions in the same workspace differ ONLY by this UUID, and a
    session-recovery that mints a new session UUID changes the raw prompt
    hash. (Verified against ctxproxyv2.request_capture: within a session the
    system prompt is byte-identical; across same-workspace sessions the
    VSCODE_TARGET_SESSION_LOG line is the only differing line.)

    Redacting all UUIDs (replacing each with a canonical <UUID> token) makes
    the prompt STABLE across turns while preserving its structural content
    (instructions, skills, tool-use guidelines, etc.). The result is a stable
    conversation identity that is:
      - IDENTICAL for all turns of the same conversation (same workspace)
      - DIFFERENT for conversations in different workspaces (different
        instructions/skills)

    This is the stable structural feature used as the opening-anchor fallback
    when the first non-boilerplate message is an assistant (the
    session-recovery scenario).
    """
    if not text:
        return ""
    return _UUID_RE.sub("<UUID>", text)


# Backward-compatible alias: server.py historically referenced the private
# name _boilerplate_depth. Keep both names pointing at the same function.
_boilerplate_depth = boilerplate_depth


def redact_system_uuids(messages: list[dict]) -> list[dict]:
    """Return a copy of messages with volatile UUIDs redacted from system prompts.

    The VSC (VS Code Copilot) system prompt carries a UUID in the
    VSCODE_TARGET_SESSION_LOG line that is unique per Copilot chat SESSION:
    stable across every turn of that session, but different between sessions
    (including two sessions in the same workspace, which differ ONLY by this
    UUID). Because vLLM's block-level prefix cache is GLOBAL across sessions,
    leaving that UUID raw makes two same-workspace sessions' leading token
    sequences diverge at index 0, so they cannot share cached KV blocks.
    (Verified against ctxproxyv2.request_capture: within a session the system
    prompt is byte-identical; across same-workspace sessions the
    VSCODE_TARGET_SESSION_LOG line is the only differing line.)

    Redacting every UUID in system-role messages to the canonical <UUID> token
    (via normalize_system_prompt) makes index 0 byte-identical across turns of
    the same conversation, so the prefix cache can hit. The redaction is:
      * PURE: returns a new list; the input list and its dicts are not mutated
        (the canonical snapshot / final_messages is left untouched).
      * SCOPE: only system/developer-role messages are touched; user,
        assistant and tool messages are returned by reference (shared).
      * IDEMPOTENT: normalize_system_prompt replaces UUIDs with <UUID>; a
        second pass finds no UUIDs and is a no-op.
      * NO-OP for Goose: the Goose system prompt contains no UUIDs, so this
        leaves Goose sessions byte-identical (zero impact).

    Content may be a plain string OR a list of parts (each a dict with a
    "text" field). Both shapes are handled.
    """
    if not messages:
        return messages
    result: list[dict] = []
    for m in messages:
        if m.get("role") in ("system", "developer"):
            content = m.get("content")
            if isinstance(content, str):
                redacted = normalize_system_prompt(content)
                if redacted != content:
                    result.append({**m, "content": redacted})
                    continue
            elif isinstance(content, list):
                new_parts = []
                changed = False
                for p in content:
                    if isinstance(p, dict) and isinstance(p.get("text"), str):
                        rt = normalize_system_prompt(p["text"])
                        if rt != p["text"]:
                            p = {**p, "text": rt}
                            changed = True
                    new_parts.append(p)
                if changed:
                    result.append({**m, "content": new_parts})
                    continue
            # content unchanged (no UUIDs) -> share the original dict
            result.append(m)
        else:
            result.append(m)
    return result

