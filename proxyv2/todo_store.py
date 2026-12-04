"""Durable TODO list persistence and rehydration.

Stores the agent's TODO/task list in the session_state JSONB (key: "todo_list")
so it survives context compaction. After every cut, the TODO list is re-injected
into the addendum so the model always knows its current task state.

Root cause this fixes (session VSC_20261120_a31feef2-b6d__224080dc): when the
proxy performed a context cut, the agent's TODO list (which only existed in the
conversation context) was wiped. The agent reset its TODO list, lost 7 completed
items, degenerated into a repetitive "re-establish ground truth" loop, and died
with 14 TODOs open. Persisting the list in the durable session_state JSONB and
re-injecting it into the addendum after every cut means the model always knows
its current task state.

The TODO list is a list of dicts:
    [{"id": 1, "text": "Implement auth", "status": "completed"},
     {"id": 2, "text": "Write tests", "status": "in_progress"},
     {"id": 3, "text": "Deploy", "status": "not_started"}]

Status values: "completed", "in_progress", "not_started"

Design notes:
  - This module is a LEAF: it imports only the standard library (json, re,
    logging). No proxyv2 imports, so it can be imported and unit-tested without
    a live database, FastAPI app, or tokenizer.
  - Every public function is failure-safe: it never raises into the caller.
    Malformed input degrades to None / an empty list / a safe default.
"""
from __future__ import annotations

import json
import logging
import re

logger = logging.getLogger("proxyv2.todo_store")

# ---------------------------------------------------------------------------
# Canonical constants
# ---------------------------------------------------------------------------

STATUS_COMPLETED = "completed"
STATUS_IN_PROGRESS = "in_progress"
STATUS_NOT_STARTED = "not_started"

#: The exact marker line that identifies the TODO LIST section inside an
#: addendum (used for idempotent replace in inject_into_addendum).
TODO_SECTION_MARKER = "TODO LIST (durable, survives compaction):"

#: Function-name substrings (matched case-insensitively) that identify a TODO
#: tool call: update_todo, todo_write, update_todos, write_todos, set_todos, ...
_TODO_NAME_SUBSTRINGS = ("todo",)

#: Status -> display symbol.
_STATUS_SYMBOL = {
    STATUS_COMPLETED: "\u2705",        # check mark
    STATUS_IN_PROGRESS: "\U0001F527",  # wrench
    STATUS_NOT_STARTED: "\u2B1C",      # white large square
}

#: Section headers that may follow the TODO LIST section (used to bound an
#: in-place replacement so we never clobber a following section).
_SECTION_HEADER_RE = re.compile(
    r"^\s*(WORKING MEMORY|SESSION STATE LEDGER|RECENT PHASE SUMMARIES|"
    r"DURABLE SESSION LEDGER|GOAL|STATE|NEXT|CONSTRAINTS|IN-FLIGHT)\s*:",
    re.MULTILINE,
)


# ---------------------------------------------------------------------------
# Normalization helpers
# ---------------------------------------------------------------------------

def _normalize_status(value) -> str:
    """Coerce an arbitrary status value to a canonical status string."""
    if value is None:
        return STATUS_NOT_STARTED
    if isinstance(value, bool):
        return STATUS_COMPLETED if value else STATUS_NOT_STARTED
    s = str(value).strip().lower()
    if s in ("completed", "complete", "done", "finished"):
        return STATUS_COMPLETED
    if s in (
        "in_progress", "in-progress", "in progress", "doing",
        "active", "started", "wip", "working",
    ):
        return STATUS_IN_PROGRESS
    if s in (
        "not_started", "not started", "not-started", "pending", "todo", "open",
        "queued", "planned", "new", "",
    ):
        return STATUS_NOT_STARTED
    return STATUS_NOT_STARTED


def _clean_text(text: str) -> str:
    """Collapse whitespace and strip a leading markdown checkbox marker."""
    t = " ".join(text.split())
    m = re.match(r"^\[[ xX]\]\s*", t)
    if m:
        t = t[m.end():]
    return t.strip()


def _guess_status_from_text(text: str) -> str:
    """Best-effort status inference from a plain-text TODO line."""
    t = text.strip()
    if t.startswith("[x]") or t.startswith("[X]"):
        return STATUS_COMPLETED
    if t.startswith("[ ]"):
        return STATUS_NOT_STARTED
    tl = t.lower()
    if tl.startswith("done:") or " (done)" in tl or tl.endswith("\u2705"):
        return STATUS_COMPLETED
    if tl.startswith("wip:") or " (in progress)" in tl or " (wip)" in tl:
        return STATUS_IN_PROGRESS
    return STATUS_NOT_STARTED


def _normalize_item(item, idx: int) -> dict | None:
    """Normalize a single TODO item (str or dict) to {id, text, status}.

    Returns None when the item carries no usable text.
    """
    if isinstance(item, str):
        text = item.strip()
        if not text:
            return None
        return {
            "id": idx + 1,
            "text": _clean_text(text),
            "status": _guess_status_from_text(text),
        }
    if isinstance(item, dict):
        text = None
        for key in ("text", "content", "description", "title", "task", "name", "what"):
            v = item.get(key)
            if isinstance(v, str) and v.strip():
                text = v.strip()
                break
        if text is None:
            return None
        status = None
        for key in ("status", "state", "done", "completed", "complete"):
            if key in item and item[key] is not None:
                status = _normalize_status(item[key])
                break
        if status is None:
            status = STATUS_NOT_STARTED
        id_val = item.get("id")
        if id_val is None:
            id_val = idx + 1
        try:
            id_int = int(id_val)
        except (ValueError, TypeError):
            id_int = idx + 1
        return {"id": id_int, "text": _clean_text(text), "status": status}
    return None


def _extract_items_from_payload(payload) -> list | None:
    """Extract a raw list of items from a parsed JSON payload.

    Handles: payload is a list; payload is a dict holding a list under a common
    key (todos/items/todo_list/tasks/todo/list/data); payload is a single-item
    dict.
    """
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict):
        for key in ("todos", "items", "todo_list", "todoList", "tasks", "todo", "list", "data"):
            v = payload.get(key)
            if isinstance(v, list):
                return v
        return [payload]  # a single-item dict
    return None


def _normalize_items(raw_items) -> list[dict] | None:
    """Normalize a raw list of items to canonical form; None if empty."""
    if not isinstance(raw_items, list):
        return None
    normalized = []
    for i, item in enumerate(raw_items):
        n = _normalize_item(item, i)
        if n is not None:
            normalized.append(n)
    return normalized if normalized else None


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def _parse_tool_call_args(args_raw) -> list[dict] | None:
    """Parse a tool call's arguments (JSON string or dict) into items.

    STRICT-FIRST. Tool-call arguments are framework-validated in practice,
    so the primary path is strict ``json.loads``. A genuinely malformed payload
    is treated as "no TODO list" (returns None) — we must NOT inject spurious
    items into the model's post-compaction context.

    20261121_36b (Layer 5): a bounded lenient fallback activates ONLY on
    strict-parse failure. The VSC_20261121_f776a18c-3b9 incident produced
    manage_todo_list args that were TWO concatenated JSON objects
    (``{"a":1}{"todoList":[...]}``) — strict ``json.loads`` rejects the whole
    string ("Extra data"), so the valid second object (the real TODO list)
    was lost and ``state.todo_list`` stayed empty, turning every
    "pick the next TODO" nudge into a dead-end. The fallback extracts the
    LAST balanced ``{...}`` object in the string and strict-parses just that.
    It never invents data: garbage with no balanced object still returns
    None, and a balanced object that is not itself valid JSON returns None.
    This is a recovery path for a known malformed shape, not a general
    lenient repairer.
    """
    payload = args_raw
    if isinstance(args_raw, str):
        s = args_raw.strip()
        if not s:
            return None
        try:
            payload = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            # 20261121_36b (Layer 5): strict failed. Try to recover the LAST
            # balanced {...} object (handles concatenated-JSON args). Returns
            # None when no such object exists or it is not valid JSON.
            payload = _extract_last_balanced_object(s)
            if payload is None:
                return None
    items = _extract_items_from_payload(payload)
    if items is None:
        return None
    return _normalize_items(items)


def _extract_last_balanced_object(s: str) -> dict | None:
    """Return the LAST balanced ``{...}`` object in ``s`` as a parsed dict.

    20261121_36b (Layer 5) lenient fallback helper. Scans ``s`` for top-level
    balanced ``{...}`` objects (tracking nesting depth and string literals so
    braces inside JSON strings are not miscounted) and returns the LAST one,
    parsed with strict ``json.loads``. Returns None when there is no balanced
    object, or when the last one is not itself valid JSON. This recovers the
    valid trailing object from concatenated-JSON tool-call args (e.g.
    ``{"a":1}{"todoList":[...]}``) without inventing data for genuine garbage.
    """
    # Collect all top-level balanced {...} spans.
    spans: list[tuple[int, int]] = []
    depth = 0
    start = -1
    in_str = False
    esc = False
    for i, ch in enumerate(s):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                start = i
            depth += 1
        elif ch == "}":
            if depth > 0:
                depth -= 1
                if depth == 0 and start != -1:
                    spans.append((start, i))
                    start = -1
    if not spans:
        return None
    # Take the LAST balanced object.
    _s0, _e0 = spans[-1]
    candidate = s[_s0:_e0 + 1]
    try:
        obj = json.loads(candidate)
    except (json.JSONDecodeError, ValueError, TypeError):
        return None
    if not isinstance(obj, dict):
        return None
    return obj


def _extract_from_content(content) -> list[dict] | None:
    """Extract a TODO list from structured assistant message content.

    Looks for a <todo_list>...</todo_list> block or a leading TODO: block.
    Best-effort: returns normalized items or None.
    """
    if content is None:
        return None
    if isinstance(content, list):
        content = "".join(
            p.get("text", "") for p in content if isinstance(p, dict)
        )
    if not isinstance(content, str) or not content.strip():
        return None
    m = re.search(r"<todo_list>(.*?)</todo_list>", content, re.DOTALL | re.IGNORECASE)
    if m:
        items = _parse_todo_block_lines(m.group(1))
        if items:
            return items
    m = re.search(r"^\s*TODO:\s*\n((?:[ \t]*[-*]?\s*.+\n?)+)", content, re.MULTILINE)
    if m:
        items = _parse_todo_block_lines(m.group(1))
        if items:
            return items
    return None


def _parse_todo_block_lines(block: str) -> list[dict] | None:
    """Parse a block of TODO lines (one per line) into normalized items."""
    items = []
    for line in block.splitlines():
        line = line.strip()
        if not line:
            continue
        line = re.sub(r"^[-*]\s*", "", line)
        if not line:
            continue
        items.append(_normalize_item(line, len(items)))
    return items if items else None


def extract_todo_list(messages: list[dict]) -> list[dict] | None:
    """Scan the message array for the most recent TODO list.

    Looks for, in order of preference per message:
      1. Assistant tool calls whose function name contains "todo"
         (case-insensitive): update_todo, todo_write, update_todos,
         write_todos, set_todos, ... The arguments field is a JSON string
         containing the items.
      2. A structured <todo_list>...</todo_list> block or a TODO: block
         in the message content.

    Returns the parsed list of {id, text, status} dicts (the most recent
    occurrence wins), or None if no TODO list is found. Never raises.
    """
    if not isinstance(messages, list):
        return None
    found: list[dict] | None = None
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        # 1. Tool calls.
        tcs = msg.get("tool_calls")
        if isinstance(tcs, list):
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                name = str(fn.get("name") or "").lower()
                if not any(sub in name for sub in _TODO_NAME_SUBSTRINGS):
                    continue
                items = _parse_tool_call_args(fn.get("arguments"))
                if items:
                    found = items
        # 2. Structured content.
        block_items = _extract_from_content(msg.get("content"))
        if block_items:
            found = block_items
    return found


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_todo_list(todos: list[dict]) -> str:
    """Render the TODO list into a compact, token-efficient addendum section.

    Uses a check mark for completed, a wrench for in_progress, a square for
    not_started, and includes an [N/M completed] progress counter.
    """
    if not todos:
        return TODO_SECTION_MARKER + "\nNo TODO items"
    prog = todo_progress(todos)
    lines = [
        TODO_SECTION_MARKER,
        f"[{prog['completed']}/{prog['total']} completed]",
    ]
    for t in todos:
        status = t.get("status", STATUS_NOT_STARTED)
        sym = _STATUS_SYMBOL.get(status, _STATUS_SYMBOL[STATUS_NOT_STARTED])
        suffix = " (in progress)" if status == STATUS_IN_PROGRESS else ""
        lines.append(f"{sym} {t.get('id')}. {t.get('text', '')}{suffix}")
    return "\n".join(lines)


def _find_section_end(text: str, start: int) -> str:
    """Return the portion of text AFTER the section that starts at start.

    Bounded by the next known section header (so an in-place replacement never
    clobbers a following section). Returns "" when the section runs to the end.
    """
    rest = text[start:]
    first_nl = rest.find("\n")
    search_from = first_nl + 1 if first_nl != -1 else len(rest)
    m = _SECTION_HEADER_RE.search(rest, search_from)
    if m:
        line_start = rest.rfind("\n", 0, m.start()) + 1
        return rest[line_start:]
    return ""


def inject_into_addendum(addendum_text: str, todos: list[dict]) -> str:
    """Append (or replace) the TODO LIST section in an addendum string.

    Idempotent: if the addendum already contains a TODO LIST section it is
    replaced in place; otherwise a new section is appended. The rest of the
    addendum is never corrupted.
    """
    rendered = render_todo_list(todos)
    if not addendum_text:
        return rendered
    marker_idx = addendum_text.find(TODO_SECTION_MARKER)
    if marker_idx != -1:
        before = addendum_text[:marker_idx]
        after = _find_section_end(addendum_text, marker_idx)
        return before + rendered + after
    return addendum_text.rstrip() + "\n\n" + rendered


# ---------------------------------------------------------------------------
# Persistence (session_state JSONB, key "todo_list")
# ---------------------------------------------------------------------------

def persist_todo_list(session_key: str, state: dict, todos: list[dict]) -> dict:
    """Store the TODO list in the session state dict under "todo_list".

    The state dict is the same one persisted to the session_state JSONB
    column, so NO schema migration is required. Returns the updated state dict
    (the same object, mutated in place).
    """
    if state is None:
        state = {}
    state["todo_list"] = list(todos) if todos else []
    return state


def restore_todo_list(state: dict) -> list[dict] | None:
    """Read the TODO list from the session state dict.

    Returns a defensively-coerced list of {id, text, status} dicts, or None
    when the key is absent, empty, or malformed.
    """
    if not isinstance(state, dict):
        return None
    todos = state.get("todo_list")
    if not isinstance(todos, list) or not todos:
        return None
    out = []
    for i, t in enumerate(todos):
        if not isinstance(t, dict):
            continue
        text = t.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        try:
            id_int = int(t.get("id", i + 1))
        except (ValueError, TypeError):
            id_int = i + 1
        out.append({"id": id_int, "text": text, "status": _normalize_status(t.get("status"))})
    return out if out else None


def todo_progress(todos: list[dict]) -> dict:
    """Return progress counts for a TODO list.

    Returns a dict with keys: total, completed, in_progress, not_started,
    progress_pct.
    """
    if not todos:
        return {
            "total": 0, "completed": 0, "in_progress": 0,
            "not_started": 0, "progress_pct": 0.0,
        }
    total = len(todos)
    completed = sum(1 for t in todos if _normalize_status(t.get("status")) == STATUS_COMPLETED)
    in_progress = sum(1 for t in todos if _normalize_status(t.get("status")) == STATUS_IN_PROGRESS)
    not_started = sum(1 for t in todos if _normalize_status(t.get("status")) == STATUS_NOT_STARTED)
    pct = round(100.0 * completed / total, 1) if total else 0.0
    return {
        "total": total,
        "completed": completed,
        "in_progress": in_progress,
        "not_started": not_started,
        "progress_pct": pct,
    }
