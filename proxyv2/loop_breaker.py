"""Loop Breaker: proactive detection of repetitive tool-call sequences.

Detects identical/near-identical tool-call sequences across consecutive
turns within a session. When the model degenerates into a repetitive loop
(firing the same tools on the same arguments over and over), this module
surfaces a "premature-stop-suspected" event BEFORE the bad terminal turn
happens.

The LoopDetector is per-session, stored in _session_state under the key
"loop_detector" as a pure JSON-serializable dict. It survives proxy
restarts via the existing AsyncStateWriter persistence path.

Design:
  - TurnFingerprint: a normalized fingerprint of a turn's tool calls.
    Volatile keys (timestamps, hashes, session ids) are stripped and
    values truncated to ~40 chars so near-identical calls match.
    20261123_55: line-range args of idempotent read/search tools are
    quantized into a coarse line bucket ("line_bucket") instead of being
    dropped, so advancing reads of a large file (progress) produce distinct
    fingerprints while re-reading the same range (a true loop) does not.
  - LoopDetector: maintains a rolling window of the last N turn
    fingerprints. A turn is "repetitive" when the last 3+ consecutive
    turns are identical/near-identical. "suspected_premature_stop" is
    True when the streak >= 3.

  20261125_10 (fast-loop): FAST_LOOP_TOOLS (manage_todo_list) are low-value,
  idempotent bookkeeping tools whose args change every turn (the TODO list
  content is updated), so fingerprint-based matching never accumulates a
  streak and the guardrail never fires (root cause of session
  VSC_20261124_482b1719-107: 13 consecutive manage_todo_list turns logged
  only "SUSPECTED" and never fired). A turn consisting ENTIRELY of
  FAST_LOOP_TOOLS is flagged fast_loop=True; two consecutive fast_loop turns
  are a streak continuation (name-level match, like resume_loop), so the
  guardrail fires at the VSC min_streak (2) on the second repetition.
  A single isolated fast-loop turn (streak 1) does NOT fire.

This module is pure (no I/O, no side effects) so it can be imported
from any layer without circular-dependency risk.
"""
from __future__ import annotations

import enum
import hashlib
import json
import os
import re
from collections import deque
from dataclasses import dataclass, field, replace
from typing import Any

# ---------------------------------------------------------------------------
# Configuration defaults (overridable via config.py / .env)
# ---------------------------------------------------------------------------

# Rolling window of turn fingerprints to keep.
DEFAULT_WINDOW = 6

# Minimum consecutive identical/near-identical turns to flag as repetitive.
DEFAULT_MIN_STREAK = 3

# 20261125_10 (fast-loop): low-value, idempotent bookkeeping tools that, when
# repeated across consecutive turns, indicate a stuck loop quickly. Unlike
# read/search tools (where args encode progress), these tools' args change
# every turn (e.g. the TODO list content), so fingerprint-based matching
# never accumulates a streak. The fast_loop flag on TurnFingerprint treats
# consecutive turns consisting ONLY of these tools as a streak continuation
# (name-level match), so the guardrail fires at the VSC min_streak (2)
# instead of never firing.
FAST_LOOP_TOOLS: frozenset[str] = frozenset({"manage_todo_list"})

# Fraction of (name, args) pairs that must match for "near-identical".
NEAR_IDENTICAL_THRESHOLD = 0.80

# Keys considered "volatile" and stripped before fingerprinting.
_VOLATILE_KEYS = frozenset({
    "timestamp", "ts", "time", "date",
    "hash", "sha", "sha256", "md5", "uuid", "id",
    "session_id", "session_key", "conversation_id", "request_id",
    "nonce", "random", "seed",
})

# Per-tool "coarse" arg map for IDEMPOTENT read/search tools.
# For these tools the line-range/offset/pagination args are QUANTIZED into a
# coarse line bucket (see _normalize_args / LINE_BUCKET_SIZE) instead of being
# dropped: two reads of the SAME file in the SAME bucket produce the SAME
# fingerprint (true repetition -> streak accumulates), while reads in DIFFERENT
# buckets (the model advancing through a large file) produce DIFFERENT
# fingerprints (progress -> streak resets). The stable TARGET (filePath / path /
# search scope) is KEPT, so reads of DIFFERENT files stay distinct. Mutating
# tools (replace_string_in_file, edit, write_file, apply_patch, run_in_terminal,
# powershell) are deliberately ABSENT -> they keep full args so genuinely
# distinct edits/commands stay distinct. file_search/glob are also ABSENT: their
# query/pattern IS the target; dropping it would create an empty fingerprint
# and false loops.
#
# 20261123_55 (fingerprint bucketing): the previous behavior DROPPED these
# keys, which collapsed every read of a file to one identical fingerprint and
# made the guardrail false-positive on progressive file reading (advancing
# line ranges were indistinguishable from re-reading the same range).
_COARSE_ARG_KEYS: dict[str, frozenset[str]] = {
    "read_file":   frozenset({"startLine", "endLine", "offset", "line",
                              "start_line", "end_line"}),
    "view":        frozenset({"view_range", "startLine", "endLine", "offset", "line"}),
    "grep":        frozenset({"caseSensitive", "ignoreCase", "contextLines",
                              "maxResults", "offset"}),
    "grep_search": frozenset({"caseSensitive", "ignoreCase", "contextLines",
                              "maxResults", "offset"}),
}

# Keys (lowercased) that represent the START of a line range or pagination
# cursor. When one of these is present in a bucketed tool's args, its value
# is quantized into the line bucket (value // LINE_BUCKET_SIZE). End/size
# keys (endLine, end_line, view_range, contextLines, maxResults) are dropped
# without bucketing — only the start position determines the bucket.
_RANGE_START_KEYS = frozenset({
    "startline", "start_line", "offset", "line",
})

# Maximum length for any single arg value in the fingerprint.
_ARG_VALUE_TRUNCATE = 40

# 20261123_55 (fingerprint bucketing): coarse line-range bucket size for
# idempotent read/search tools. A read of lines [s, e) maps to bucket
# s // LINE_BUCKET_SIZE, so advancing windows (1-100, 101-200, ...) land in
# DISTINCT buckets (progress -> streak resets) while re-reading the same
# window lands in the SAME bucket (true repetition -> streak accumulates).
# Env-overridable via CTXGATE_LINE_BUCKET_SIZE.
LINE_BUCKET_SIZE: int = int(os.environ.get("CTXGATE_LINE_BUCKET_SIZE", "100"))

# 20261121_36b (Layer 2): stuck/loop self-declaration family.
# A turn is flagged ``resume_loop=True`` when its visible text (lowercased)
# contains ANY of these patterns at the start OR within the first 200 chars.
# This replaces the brittle single-prefix startswith("i'm resuming after")
# matcher: the real VSC stuck-loop (session VSC_20261121_f776a18c-3b9, 48
# turns) used ~12 other phrasings ("I'm stuck in a verification loop", ...).
# Deliberately NOT a full-text search: a turn that merely discusses loops
# later in its text (char 200+) must not be flagged.
_STUCK_PATTERNS = (
    "i'm resuming after", "im resuming after",
    "i'm stuck in a", "i'm caught in a", "i'm clearly stuck",
    "i've been looping", "i've been stuck", "i'm looping",
    "breaking the loop", "break this loop", "break the loop",
    "stop narrating", "narrating without acting",
)

# 20261121_36b (Layer 3): read/verify-vs-mutating tool classifier.
# READ/VERIFY tools are idempotent observation actions; a streak of 3+ turns
# consisting ONLY of these tools on the same targets is a "target loop"
# (the model is spinning, re-reading the same things without acting).
# MUTATING tools perform real work; any mutating tool in a turn resets the
# target streak (the model is making progress, not spinning).
# Unknown tools are treated as read/verify (conservative: they never reset
# the streak, they just don't contribute a target when unresolvable).
_READ_VERIFY_TOOLS = frozenset({
    "read_file", "view", "list_dir", "run_in_terminal", "grep",
    "grep_search", "file_search", "search", "glob", "create_file",
    # 20261125_13: Code Mode (Goose Desktop) extension-style inner tool names
    # (idempotent read/search/observe actions).
    "mcp_filesystem_http__read_text_file",
    "mcp_filesystem_http__read_media_file",
    "mcp_filesystem_http__read_multiple_files",
    "mcp_filesystem_http__list_directory",
    "mcp_filesystem_http__list_allowed_directories",
    "mcp_filesystem_http__get_file_info",
    "mcp_filesystem_http__search_files",
    "mcp_filesystem_http__search_within_files",
    "mcp_filesystem_http__tree",
    "database_inspector__postgres_mcp_query",
    "database_inspector__postgres_mcp_db_context",
    "database_inspector__postgres_mcp_list_databases",
    "jina__read_url", "jina__search_web", "jina__search_arxiv",
    "jina__search_ssrn", "jina__search_images", "jina__sort_by_relevance",
    "jina__deduplicate_strings",
    "firecrawl__firecrawl_scrape", "firecrawl__firecrawl_search",
    "firecrawl__firecrawl_map",
    "shell_executor__run_process",
})
_MUTATING_TOOLS = frozenset({
    "write_file", "edit_file", "replace_string_in_file", "apply_patch",
    "delete_file", "move_file", "copy_file", "powershell",
    # 20261125_13: Code Mode (Goose Desktop) extension-style inner tool names.
    # execute_javascript wrapper turns are fingerprinted by their INNER
    # tools.call(...) invocations, so the classifier must know these names.
    "mcp_filesystem_http__write_file", "mcp_filesystem_http__edit_file",
    "mcp_filesystem_http__delete_file", "mcp_filesystem_http__move_file",
    "mcp_filesystem_http__copy_file", "mcp_filesystem_http__create_directory",
    "database_inspector__postgres_mcp_modify",
    "database_inspector__postgres_mcp_bulk_load_csv",
    "todo__todo_write", "firecrawl__firecrawl_save_skill",
    "firecrawl__firecrawl_monitor_create", "firecrawl__firecrawl_monitor_update",
    "firecrawl__firecrawl_monitor_delete",
})

# 20261125_13: wrapper tools whose arguments embed a program (JavaScript) that
# makes the REAL sub-tool calls via tools.call("<extension>__<tool>", {...}).
# Fingerprinting the wrapper itself collapses every Code Mode turn to the same
# 40-char code prefix (false premature-stop streaks), so wrapper turns are
# fingerprinted by their INNER tool calls instead.
_WRAPPER_TOOLS = frozenset({"execute_javascript"})


# High-entropy payload tools whose primary argument is a large command string.
# Fingerprinting these by a stable hash of the FULL value (not a 40-char
# truncation) prevents distinct commands sharing a long prefix from collapsing
# to identical fingerprints (false premature-stop streaks).
_HIGH_ENTROPY_TOOLS = frozenset({
    "shell_executor__run_process",
    "run_in_terminal",
    "powershell",
})

# 20261125_47 (L2): tool-class-aware target fingerprinting.
# Maps a tool name to the argument key(s) that identify its TARGET
# (what the tool operates on). For these tools the normalized-args
# fingerprint is reduced to a single stable content id of the
# normalized target, so two calls on DIFFERENT targets always produce
# distinct fingerprints (the 40-char-prefix collision is structurally
# impossible) while the SAME target repeats identically (a genuine
# loop is still caught). Tools absent from this map keep the full
# canonical-args normalization (mutating tools, unknown tools).
TARGET_KEYS: dict[str, tuple[str, ...]] = {
    # file reads / search / inspect -> path (search tools: path + query)
    "mcp_filesystem_http__read_text_file": ("path",),
    "mcp_filesystem_http__read_multiple_files": ("path",),
    "mcp_filesystem_http__read_media_file": ("path",),
    "mcp_filesystem_http__list_directory": ("path",),
    "mcp_filesystem_http__get_file_info": ("path",),
    "mcp_filesystem_http__tree": ("path",),
    "mcp_filesystem_http__search_files": ("path", "query"),
    "mcp_filesystem_http__search_within_files": ("path", "query"),
    # shell -> the command line (full command is the target)
    "shell_executor__run_process": ("command_line",),
    "run_in_terminal": ("command_line",),
    # 20261128_12: the polling target is the terminal UUID (arg key: id).
    # Preserved (NOT volatile-stripped) so same-terminal polls are identical
    # and cross-terminal polls are distinct. A stuck loop re-polls the same ID;
    # legitimate multi-terminal work uses distinct IDs.
    "get_terminal_output": ("id",),  # 20261128_12: arg key is "id" (terminal UUID)
    # web -> url / query
    "jina__read_url": ("url",),
    "jina__search_web": ("query",),
    "firecrawl__firecrawl_scrape": ("url",),
    "firecrawl__firecrawl_search": ("query",),
    # 20261128_6: remaining firecrawl workhorses (site URL / local file)
    "firecrawl__firecrawl_map": ("url",),
    "firecrawl__firecrawl_crawl": ("url",),
    "firecrawl__firecrawl_parse": ("filePath",),
    # db read -> the query
    "database_inspector__postgres_mcp_query": ("query",),
}

# 20261125_47 (L3): workhorse tools — idempotent observation/action tools
# (file reads/search, shell, web, db-read) whose legitimate multi-turn use
# repeats the SAME tool names on DIFFERENT targets. A name-level streak on
# these tools is not a loop signal; the detector must be content-aware:
# exact-equality matching only (no 0.80 near-match), a higher effective
# min_streak, and a distinct-targets reset (all-new targets = progress).
# EXCLUDED: mutating tools (write_file, edit_file, ...) and
# manage_todo_list (handled by FAST_LOOP_TOOLS).
WORKHORSE_TOOLS: frozenset[str] = frozenset({
    "mcp_filesystem_http__read_text_file",
    "mcp_filesystem_http__read_multiple_files",
    "mcp_filesystem_http__read_media_file",
    "mcp_filesystem_http__list_directory",
    "mcp_filesystem_http__get_file_info",
    "mcp_filesystem_http__tree",
    "mcp_filesystem_http__search_files",
    "mcp_filesystem_http__search_within_files",
    "shell_executor__run_process",
    "run_in_terminal",
    # RPIC (20261128_8): get_terminal_output is the idempotent polling
    # companion of run_in_terminal (VS Code Copilot polls it repeatedly
    # on the SAME terminal ID while a long command runs —
    # microsoft/vscode#343084). It must get the workhorse floor
    # (WORKHORSE_MIN_STREAK=4) + content-aware exact-equality +
    # distinct-target reset, exactly like run_in_terminal.
    "get_terminal_output",
    "jina__read_url",
    "jina__search_web",
    "firecrawl__firecrawl_scrape",
    "firecrawl__firecrawl_search",
    # 20261128_6: remaining firecrawl workhorses (map/crawl/parse)
    "firecrawl__firecrawl_map",
    "firecrawl__firecrawl_crawl",
    "firecrawl__firecrawl_parse",
    "database_inspector__postgres_mcp_query",
})

# RPIC (20261128_8): POLLING_TOOLS — the OpenRouter "loopKey: false" class.
# A tool whose JOB is to repeat (polling an in-flight resource: a terminal
# ID, a job ID, a crawl status) is legitimate waiting, not a loop. A turn
# that is POLLING-dominated (ALL of its tool calls are in POLLING_TOOLS)
# must NOT advance the loop streak — it is a no-op for loop detection.
# Structure it so more poll-style tools can be added (e.g. a future
# "check_job_status" / "firecrawl__firecrawl_check_crawl_status").
POLLING_TOOLS: frozenset[str] = frozenset({
    "get_terminal_output",
})

# 20261128_12 (loopfix): explicit loop-breaker state machine.
# IDLE -> SUSPECT -> STREAK -> NUDGED -> ESCALATED -> BROKEN.
# record_turn manages IDLE/SUSPECT/STREAK; the server manages
# NUDGED/ESCALATED/BROKEN via advance_state()/mark_broken().
class LoopState(str, enum.Enum):
    IDLE = "idle"          # no active loop; streak < min_streak
    SUSPECT = "suspect"    # repeat detected (streak >= 2)
    STREAK = "streak"      # streak >= min_streak (loop confirmed)
    NUDGED = "nudged"      # nudge L1 sent; awaiting response
    ESCALATED = "escalated"  # nudge L2+ sent; loop persists
    BROKEN = "broken"      # terminal action fired


# 20261125_47: feature flags (defaults; overridable via config.py / .env).
# LOOP_CONTENT_AWARE gates the L2/L3 content-aware + workhorse layers;
# LOOP_REDACT_SECRETS gates the L5 secret redactor. Imported from
# proxyv2.config when available so the module stays importable standalone.
try:
    from proxyv2.config import LOOP_CONTENT_AWARE, LOOP_REDACT_SECRETS, NO_PROGRESS_TURNS
except Exception:  # pragma: no cover - standalone import fallback
    LOOP_CONTENT_AWARE = True
    LOOP_REDACT_SECRETS = True
    NO_PROGRESS_TURNS = 3

# 20261125_47 (L3): effective min_streak floor for workhorse-dominated
# streaks (legitimate multi-target work must not fire at the plain 3).
WORKHORSE_MIN_STREAK: int = 4

# 20261125_47 (L5): cap on (name, args) pairs kept per fingerprint (state
# size bound; a turn with more calls than this is truncated after sort).
_MAX_PAIRS_PER_FINGERPRINT: int = 16

# 20261125_47 (L5): secret redaction patterns applied to argument strings
# BEFORE fingerprinting (protects the transient in-memory/log path).
_SECRET_PATTERNS = re.compile(
    r"Bearer\s+[A-Za-z0-9._~+/=-]+"
    r"|ghp_[A-Za-z0-9]{8,}"
    r"|sk-[A-Za-z0-9]{16,}"
    r"|AKIA[A-Z0-9]{12,}"
    r"|://[^:/@\s]+:[^@\s]+@"
    r"|password=\S+"
)


def _redact_secrets(s: str) -> str:
    """Replace obvious secret patterns in a string with <REDACTED>."""
    if not s or not LOOP_REDACT_SECRETS:
        return s
    return _SECRET_PATTERNS.sub("<REDACTED>", s)


# ---------------------------------------------------------------------------
# Line-bucket quantization (20261123_55, fingerprint bucketing)
# ---------------------------------------------------------------------------


def _compute_line_bucket(d: dict) -> int:
    """Compute the line bucket index from a parsed args dict.

    Looks for a range-start key (startLine, start_line, offset, line) in the
    dict (case-insensitive). If found and numeric, returns value //
    LINE_BUCKET_SIZE. If no range-start key is present (whole-file read),
    returns 0.
    """
    for k, v in d.items():
        if k.lower() in _RANGE_START_KEYS:
            try:
                return int(v) // LINE_BUCKET_SIZE
            except (TypeError, ValueError):
                return 0
    return 0


# ---------------------------------------------------------------------------
# Coarse target extraction (20261121_36b, Layer 3)
# ---------------------------------------------------------------------------


def _coarse_target(name: str, args_raw: str) -> str | None:
    """Extract a coarse target from a tool call for target-set comparison.

    - file tools (read_file/view/grep/grep_search/...): the file BASENAME of
      the path-like argument. For tools in _COARSE_ARG_KEYS a ":b<bucket>"
      suffix (line bucket, 20261123_55) is appended so the target set is
      range-aware: advancing buckets are distinct targets, the same bucket
      repeats. Other tools keep the bare basename.
    - run_in_terminal / powershell: the command STEM (first 2 non-flag
      tokens, e.g. "git status").
    - search tools (file_search/search/glob): the query/pattern itself.
    - anything else: the first non-empty string arg value (truncated to 40
      chars), or None if the call carries no resolvable target.
    """
    if not args_raw:
        return None
    try:
        d = json.loads(args_raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        return str(args_raw)[:_ARG_VALUE_TRUNCATE] or None
    if not isinstance(d, dict):
        return str(d)[:_ARG_VALUE_TRUNCATE] or None
    # 20261125_13: shell_executor__run_process (Code Mode) joins the
    # command-stem branch; key order command -> cmd -> command_line.
    if name in ("run_in_terminal", "powershell", "shell_executor__run_process"):
        cmd = d.get("command") or d.get("cmd") or d.get("command_line") or ""
        toks = [t for t in str(cmd).split() if not t.startswith("-")]
        return " ".join(toks[:2])[:_ARG_VALUE_TRUNCATE] or None
    for k in ("filePath", "path", "file_path", "filename", "file"):
        v = d.get(k)
        if isinstance(v, str) and v:
            base = v.rsplit("/", 1)[-1][:_ARG_VALUE_TRUNCATE]
            # 20261123_55 (fingerprint bucketing): for bucketed tools, append
            # the line-bucket suffix so the target_set is range-aware.
            # Advancing buckets -> different targets -> low overlap ->
            # target_streak resets. Same bucket -> same target -> overlap
            # continues. Non-bucketed tools keep the bare basename.
            if name in _COARSE_ARG_KEYS:
                bucket = _compute_line_bucket(d)
                return f"{base}:b{bucket}"
            return base
    for k in ("pattern", "query", "regex"):
        v = d.get(k)
        if isinstance(v, str) and v:
            return v[:_ARG_VALUE_TRUNCATE]
    for v in d.values():
        if isinstance(v, str) and v:
            return v[:_ARG_VALUE_TRUNCATE]
    return None


# ---------------------------------------------------------------------------
# Wrapper-tool (Code Mode) helpers (20261125_13)
#
# Goose Desktop (Code Mode) wraps ALL agent actions in ONE tool call:
# execute_javascript with arguments {"code": "<JavaScript>"}. The real work
# is the tools.call("<extension>__<tool>", {...}) invocations INSIDE that
# code string. Fingerprinting the wrapper (40-char code prefix) collapsed
# every Code Mode turn to an identical fingerprint -> false premature-stop
# streaks. These helpers extract the INNER tool calls so the fingerprint
# reflects the real work. All helpers are pure and failure-safe (never
# raise; they degrade to empty/None on any anomaly).
# ---------------------------------------------------------------------------


def _extract_wrapper_code(raw_args: str) -> str:
    """Return the `code` string from a wrapper tool arguments JSON.

    The wrapper arguments are expected to be a JSON object with a string
    `code` key. On any parse failure / missing / non-string key, returns
    "" (the caller then falls back to a stable content hash of "").
    """
    if not raw_args:
        return ""
    try:
        d = json.loads(raw_args)
    except (json.JSONDecodeError, TypeError, ValueError):
        return ""
    if isinstance(d, dict) and isinstance(d.get("code"), str):
        return d["code"]
    return ""


def _parse_js_string(code: str, p: int) -> tuple[str | None, int]:
    """Parse a JS string literal starting at position p.

    If code[p] is one of ' " ` (single, double, backtick quote), read the
    literal honoring backslash escapes (an escaped quote does not end the
    string). Returns (unescaped_content, index_after_closing_quote).
    If code[p] is not a quote, returns (None, p).
    """
    n = len(code)
    if p >= n or code[p] not in ("'", '"', "`"):
        return (None, p)
    q = code[p]
    i = p + 1
    out = []
    while i < n:
        c = code[i]
        if c == chr(92):
            if i + 1 < n:
                nxt = code[i + 1]
                # Unescape the common sequences; keep others verbatim.
                if nxt == "n":
                    out.append(chr(10))
                elif nxt == "t":
                    out.append(chr(9))
                elif nxt == "r":
                    out.append(chr(13))
                elif nxt == "b":
                    out.append(chr(8))
                elif nxt == "f":
                    out.append(chr(12))
                elif nxt == "v":
                    out.append(chr(11))
                elif nxt == "0":
                    out.append(chr(0))
                else:
                    out.append(nxt)  # escaped quote/backtick: verbatim
                i += 2
                continue
        if c == q:
            return ("".join(out), i + 1)
        out.append(c)
        i += 1
    # Unterminated literal: return what we have, pointing past the end.
    return ("".join(out), n)


def _scan_balanced_braces(code: str, p: int) -> tuple[str | None, int]:
    """Scan a balanced {...} object literal starting at position p.

    p must point at an opening "{". Scans forward tracking brace depth.
    When a string-literal start (' " `) is encountered, the scanner SKIPS
    to its matching close quote (honoring backslash escapes) WITHOUT
    counting any braces inside it. Returns
    (full_text_from_open_to_matching_close_brace_inclusive,
    index_after_closing_brace). Returns (None, p) if unbalanced.
    """
    n = len(code)
    if p >= n or code[p] != "{":
        return (None, p)
    depth = 0
    i = p
    while i < n:
        c = code[i]
        if c in ("'", '"', "`"):
            # Skip the whole string literal without counting its braces.
            _, i = _parse_js_string(code, i)
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return (code[p:i + 1], i + 1)
        i += 1
    # Unbalanced (ran off the end).
    return (None, p)


def _js_literal_to_json(obj_text: str) -> str:
    """Best-effort convert a JS object literal to JSON (state-machine tokenizer).

    20261125_47 (L1): replaced the old char-by-char scanner with a proper
    state machine (OUT / SINGLE / DOUBLE / BACKTICK / LINE_COMMENT /
    BLOCK_COMMENT). The backtick state tracks nested-template depth so
    nested template literals are handled. Bare (unquoted) object keys -
    including hyphenated ones - are quoted; single-quoted and backtick
    strings are re-emitted as double-quoted JSON strings; NaN / Infinity /
    -Infinity are normalized to null; a leading BOM is stripped; trailing
    commas before "}" / "]" are removed.

    CRITICAL (20261125_47): if the final json.loads fails, this returns
    json.dumps({"raw_id": _stable_content_id(obj_text)}) INSTEAD of the
    original obj_text unchanged. Two DIFFERENT unparseable literals now
    yield two DIFFERENT 16-hex raw_ids, so the old 40-char-prefix collision
    (two distinct read_text_file paths sharing a 30-char prefix collapsing
    to the same truncated fingerprint) is structurally eliminated.

    Pure function, no signature change. Never raises.
    """
    if not obj_text:
        return obj_text
    text = obj_text.lstrip("\ufeff")
    try:
        out: list[str] = []
        i = 0
        n = len(text)
        OUT = 0
        SINGLE = 1
        DOUBLE = 2
        BACKTICK = 3
        LINE_COMMENT = 4
        BLOCK_COMMENT = 5
        state = OUT
        in_key_pos = True
        tpl_depth = 0
        _cur_str: list[str] = []
        while i < n:
            c = text[i]
            if state == OUT:
                if c == "/" and i + 1 < n and text[i + 1] == "/":
                    state = LINE_COMMENT
                    i += 2
                    continue
                if c == "/" and i + 1 < n and text[i + 1] == "*":
                    state = BLOCK_COMMENT
                    i += 2
                    continue
                if c == "'":
                    state = SINGLE
                    _cur_str.clear()
                    i += 1
                    continue
                if c == '"':
                    state = DOUBLE
                    _cur_str.clear()
                    i += 1
                    continue
                if c == chr(96):
                    state = BACKTICK
                    tpl_depth = 0
                    _cur_str.clear()
                    i += 1
                    continue
                if c.isalpha() or c == "_" or c == "$":
                    j = i
                    while j < n and (text[j].isalnum() or text[j] in "_$-"):
                        j += 1
                    ident = text[i:j]
                    k = j
                    while k < n and text[k] in " \t\r\n":
                        k += 1
                    if in_key_pos and k < n and text[k] == ":":
                        out.append(json.dumps(ident))
                        out.append(text[j:k])
                        in_key_pos = False
                        i = k
                        continue
                    if ident in ("NaN", "Infinity", "-Infinity"):
                        out.append("null")
                    else:
                        out.append(ident)
                    i = j
                    continue
                if c == "{":
                    in_key_pos = True
                elif c == ":":
                    in_key_pos = False
                elif c in (",", "}"):
                    in_key_pos = True
                out.append(c)
                i += 1
                continue
            if state == LINE_COMMENT:
                if c == "\n":
                    state = OUT
                    out.append(c)
                i += 1
                continue
            if state == BLOCK_COMMENT:
                if c == "*" and i + 1 < n and text[i + 1] == "/":
                    state = OUT
                    i += 2
                    continue
                i += 1
                continue
            if state == SINGLE:
                if c == "\\":
                    if i + 1 < n:
                        nxt = text[i + 1]
                        _cur_str.append({"n": "\n", "t": "\t", "r": "\r",
                                         "b": "\b", "f": "\f", "v": "\v",
                                         "0": "\0"}.get(nxt, nxt))
                        i += 2
                        continue
                    i += 1
                    continue
                if c == "'":
                    out.append(json.dumps("".join(_cur_str)))
                    _cur_str.clear()
                    state = OUT
                    in_key_pos = True
                    i += 1
                    continue
                _cur_str.append(c)
                i += 1
                continue
            if state == DOUBLE:
                if c == "\\":
                    if i + 1 < n:
                        nxt = text[i + 1]
                        _cur_str.append({"n": "\n", "t": "\t", "r": "\r",
                                         "b": "\b", "f": "\f", "v": "\v",
                                         "0": "\0", '"': '"', "'": "'",
                                         "\\": "\\"}.get(nxt, nxt))
                        i += 2
                        continue
                    i += 1
                    continue
                if c == '"':
                    out.append(json.dumps("".join(_cur_str)))
                    _cur_str.clear()
                    state = OUT
                    in_key_pos = True
                    i += 1
                    continue
                _cur_str.append(c)
                i += 1
                continue
            if state == BACKTICK:
                if c == "\\":
                    if i + 1 < n:
                        nxt = text[i + 1]
                        _cur_str.append({"n": "\n", "t": "\t", "r": "\r",
                                         "b": "\b", "f": "\f", "v": "\v",
                                         "0": "\0"}.get(nxt, nxt))
                        i += 2
                        continue
                    i += 1
                    continue
                if c == chr(96) and tpl_depth == 0:
                    out.append(json.dumps("".join(_cur_str)))
                    _cur_str.clear()
                    state = OUT
                    in_key_pos = True
                    i += 1
                    continue
                if c == "$" and i + 1 < n and text[i + 1] == "{":
                    tpl_depth += 1
                    i += 2
                    continue
                if c == "}" and tpl_depth > 0:
                    tpl_depth -= 1
                    i += 1
                    continue
                _cur_str.append(c)
                i += 1
                continue
        if state in (SINGLE, DOUBLE, BACKTICK):
            out.append(json.dumps("".join(_cur_str)))
            in_key_pos = True
        s = "".join(out)
        s = re.sub(r"\s*,\s*([}\]])", r"\1", s)
        json.loads(s)
        return s
    except Exception:
        return json.dumps({"raw_id": _stable_content_id(obj_text)})


def _extract_inner_tool_calls(code: str) -> list[tuple[str, str]]:
    """Extract the real tools.call(...) invocations from wrapper code.

    Scans `code` for each occurrence of the marker "tools.call(". For
    each: skip whitespace, parse the first string literal (the inner tool
    NAME) via _parse_js_string; skip whitespace, expect ","; skip
    whitespace; if a "{" is present, capture the balanced object literal
    via _scan_balanced_braces and convert via _js_literal_to_json; append
    (name, args_string). If there is no args object after the name (e.g.
    tools.call("name")), append (name, ""). Advances the search position
    past each processed call so occurrences are not re-matched. Never
    raises; on any anomaly just skips that occurrence and continues.
    Returns the list (may be empty).
    """
    calls = []
    if not code:
        return calls
    marker = "tools.call("
    pos = 0
    n = len(code)
    while True:
        idx = code.find(marker, pos)
        if idx == -1:
            break
        i = idx + len(marker)
        # Skip whitespace before the name.
        while i < n and code[i] in " \t\r\n":
            i += 1
        name, i2 = _parse_js_string(code, i)
        if name is None:
            pos = idx + len(marker)  # not a call we can parse; move on
            continue
        i = i2
        # Skip whitespace; expect "," then an optional "{" args object.
        while i < n and code[i] in " \t\r\n":
            i += 1
        args = ""
        if i < n and code[i] == ",":
            i += 1
            while i < n and code[i] in " \t\r\n":
                i += 1
            if i < n and code[i] == "{":
                obj_text, i2 = _scan_balanced_braces(code, i)
                if obj_text is not None:
                    args = _js_literal_to_json(obj_text)
                    i = i2
        calls.append((name, args))
        # Advance past this processed call (at least to after the name).
        pos = i if i > idx + len(marker) else idx + len(marker) + 1
    return calls


def _stable_content_id(text: str) -> str:
    """Stable 16-hex-char content id for an arbitrary text payload."""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


# RPIC (20261128_8): tail length (chars) of each tool result used for the
# result signature. Terminal/worker output APPENDS at the end (a progressing
# import worker changes the tail; a frozen one does not), so the tail is the
# minimal deterministic slice that captures the "latest state".
RESULT_SIG_TAIL_CHARS = 1000


def compute_result_sig(messages: list[dict]) -> str:
    """RPIC (20261128_8): 16-hex SHA-256 signature of a request's tool RESULTS.

    The loop detector fingerprints turns on (tool_name, normalized_args) ONLY
    and is BLIND to the results the tools return. Two turns with identical
    (tool, args) but DIFFERENT results (a monitored worker advancing) were
    treated as identical -> false-positive loop (session
    VSC_20261128_e0d9ef51-630: 9 turns of the same get_terminal_output +
    run_in_terminal pair while the mail-import worker genuinely progressed
    33 -> 30 NEW / 394 -> 397 IMPORTED).

    This helper scans the message list for role=="tool" messages (the RESULTS
    of the previous turn's tool calls, present in the CURRENT request body),
    takes the TAIL of each content (last RESULT_SIG_TAIL_CHARS chars - a
    terminal that appends output changes at the end; a frozen one does not),
    sorts the snippets by tool_call_id for determinism, and returns a
    16-hex SHA-256. Secrets are redacted first (LOOP_REDACT_SECRETS-gated)
    so a changing token/timestamp inside a secret cannot masquerade as
    progress.

    Pure/deterministic/idempotent. Returns "" when there are no tool-role
    messages (no result signal -> caller treats it as "absent").
    """
    if not messages:
        return ""
    snippets: list[tuple[str, str]] = []
    for m in messages:
        if not isinstance(m, dict) or m.get("role") != "tool":
            continue
        content = m.get("content")
        if not isinstance(content, str) or not content:
            continue
        tail = _redact_secrets(content[-RESULT_SIG_TAIL_CHARS:])
        snippets.append((str(m.get("tool_call_id") or ""), tail))
    if not snippets:
        return ""
    snippets.sort(key=lambda p: p[0])
    joined = "\x00".join(t for _, t in snippets)
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def _stable_code_id(code: str) -> str:
    """Stable 16-hex-char content id for a pure-JS wrapper code string.

    Used to fingerprint wrapper turns that contain NO inner tool calls:
    identical pure-JS blocks produce the same id (match), different blocks
    produce different ids (no false streak).
    """
    return _stable_content_id(code)


def _command_payload(d: dict) -> str:
    """Return the first non-empty command string from a tool-args dict.

    Key order matches the existing _coarse_target branch:
    command -> cmd -> command_line.
    Returns "" if none is present/non-empty.
    """
    for key in ("command", "cmd", "command_line"):
        v = d.get(key)
        if isinstance(v, str) and v:
            return v
    return ""


def _target_fingerprint(name: str, d: dict) -> str:
    """20261125_47 (L2): content-aware target fingerprint for workhorse tools.

    Normalizes the primary target key(s) from the parsed args dict and
    returns a 16-hex stable content id. This makes the fingerprint
    discriminate on the TARGET (file path, URL, query, command) rather
    than the full canonical dict, so reading 4 DIFFERENT files produces
    4 distinct fingerprints while re-reading the SAME file 4x produces
    4 identical fingerprints (genuine loop).

    Normalization rules per target type:
      - paths: os.path.normpath (resolves ., .., //)
      - URLs: lowercase scheme+host, drop fragment
      - queries/commands: trim + collapse whitespace
    """
    keys = TARGET_KEYS.get(name)
    if not keys:
        return ""
    parts: list[str] = []
    for k in keys:
        v = d.get(k)
        if not isinstance(v, str) or not v:
            continue
        nv = v.strip()
        # Path normalization
        if k in ("path", "filePath"):
            nv = os.path.normpath(nv)
        # URL normalization: lowercase scheme+host, drop fragment
        elif k in ("url",):
            try:
                from urllib.parse import urlsplit, urlunsplit
                sp = urlsplit(nv)
                nv = urlunsplit((
                    sp.scheme.lower(),
                    sp.netloc.lower(),
                    sp.path,
                    sp.query,
                    "",  # drop fragment
                ))
            except Exception:
                pass
        # Query/command: collapse whitespace
        elif k in ("query", "command_line", "command"):
            nv = " ".join(nv.split())
        parts.append(nv)
    if not parts:
        return ""
    return _stable_content_id(name + "\x00" + "\x00".join(parts))


# ---------------------------------------------------------------------------
# TurnFingerprint
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class TurnFingerprint:
    """A normalized, hashable fingerprint of a turn's tool calls.

    Two turns are "identical" if their fingerprints match exactly.
    They are "near-identical" if >80% of their (name, args) pairs match.
    """
    # Sorted list of (function_name, normalized_args_json) tuples.
    # Using a tuple of (str, str) pairs makes this hashable and JSON-serializable.
    pairs: tuple[tuple[str, str], ...] = field(default_factory=tuple)

    # 20261121_36: content fingerprint for compaction-resume loops.
    # True when the turn's visible text matches the stuck/loop
    # self-declaration family (_STUCK_PATTERNS, first 200 chars).
    # Two consecutive resume_loop turns are treated as a loop (streak >=
    # min_streak, which is 2 for VSC sessions).
    resume_loop: bool = False

    # 20261121_36b (Layer 3): frozenset of (tool_name, coarse_target) pairs
    # for the turn's tool calls (see _coarse_target). Used by the
    # target-set repetition detector. Empty default = backward compat with
    # fingerprints persisted before this field existed.
    target_set: frozenset = field(default_factory=frozenset)

    # 20261125_10 (fast-loop): True when ALL tools in this turn are in
    # FAST_LOOP_TOOLS (low-value, idempotent bookkeeping tools like
    # manage_todo_list). Their args change every turn (e.g. TODO content
    # updates), so fingerprint-based matching never accumulates a streak.
    # Consecutive fast_loop turns are treated as a streak continuation
    # (name-level match), analogous to the resume_loop logic, so the
    # guardrail fires at the VSC min_streak (2) instead of never firing.
    fast_loop: bool = False

    # 20261128_12 (loopfix): no-progress signal. 16-hex hash of the
    # manage_todo_list arguments (empty if the turn has no
    # manage_todo_list call). Catches the same-TODO-list-re-emitted
    # pattern that tool-fingerprint matching cannot see.
    todo_sig: str = ""

    # RPIC (20261128_8): result-progress dimension. 16-hex signature of
    # the turn's tool RESULTS (compute_result_sig over the request's
    # role=="tool" messages; empty when there are no results). A CHANGING
    # result_sig across turns means the monitored output is advancing
    # (progress, not a loop); a FROZEN/absent one means the existing
    # streak logic applies. Set by record_turn(result_sig=...), never by
    # from_tool_calls (which only sees tool calls, not results).
    result_sig: str = ""

    @classmethod
    def from_tool_calls(cls, tool_calls: list[dict]) -> "TurnFingerprint":
        """Compute a TurnFingerprint from a list of tool_call dicts.

        Each tool_call dict is expected to have the shape:
            {"id": ..., "type": "function",
             "function": {"name": ..., "arguments": "<json-string>"}}

        The arguments string is parsed (if possible) into a dict, volatile
        keys are stripped, values are truncated, and the result is
        re-serialized as a canonical JSON string.
        """
        pairs: list[tuple[str, str]] = []
        targets: set[tuple[str, str]] = set()
        for tc in tool_calls:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            raw_args = fn.get("arguments", "")
            if name in _WRAPPER_TOOLS:
                # 20261125_13: wrapper-aware branch. Parse the embedded
                # JavaScript, extract the REAL inner tools.call(...)
                # invocations, and fingerprint THOSE instead of the wrapper.
                code = _extract_wrapper_code(raw_args)
                inner = _extract_inner_tool_calls(code)
                if inner:
                    for iname, iargs in inner:
                        norm = _normalize_args(iargs, iname)
                        pairs.append((iname, norm))
                        ct = _coarse_target(iname, iargs)
                        if ct is not None:
                            targets.add((iname, ct))
                        # 20261125_47 (L2): also record the target
                        # fingerprint for workhorse tools in the target_set
                        # so the distinct-targets reset (L3) can see it.
                        if LOOP_CONTENT_AWARE and iname in TARGET_KEYS:
                            try:
                                _d = json.loads(iargs)
                                if isinstance(_d, dict):
                                    _tf = _target_fingerprint(iname, _d)
                                    if _tf:
                                        targets.add((iname, _tf))
                            except (json.JSONDecodeError, TypeError):
                                pass
                else:
                    # Pure JS (no inner tool calls): fingerprint by a stable
                    # content hash so identical pure-JS blocks match and
                    # different ones do not.
                    pairs.append(("execute_javascript", _stable_code_id(code)))
            else:
                # Non-wrapper tool: EXACTLY the current behavior, unchanged.
                norm_args = _normalize_args(raw_args, name)
                pairs.append((name, norm_args))
                ct = _coarse_target(name, raw_args)
                if ct is not None:
                    targets.add((name, ct))
                # 20261125_47 (L2): also record the target fingerprint
                # for workhorse tools in the target_set.
                if LOOP_CONTENT_AWARE and name in TARGET_KEYS:
                    try:
                        _d = json.loads(raw_args)
                        if isinstance(_d, dict):
                            _tf = _target_fingerprint(name, _d)
                            if _tf:
                                targets.add((name, _tf))
                    except (json.JSONDecodeError, TypeError):
                        pass
        # Sort for canonical ordering (order of tool calls in a turn is
        # semantically irrelevant for loop detection).
        pairs.sort()
        # 20261125_10 (fast-loop): True when the turn consists ENTIRELY of
        # FAST_LOOP_TOOLS (low-value, idempotent bookkeeping). An empty turn
        # (no tool calls) is NOT a fast_loop turn.
        _fast = bool(pairs) and all(name in FAST_LOOP_TOOLS for name, _ in pairs)
        # 20261128_12 (loopfix): no-progress signal — hash the
        # manage_todo_list args if present (empty if absent).
        _todo_sig = ""
        for name, norm in pairs:
            if name == "manage_todo_list":
                _todo_sig = _stable_content_id(norm)
                break
        return cls(
            pairs=tuple(pairs),
            target_set=frozenset(targets),
            fast_loop=_fast,
            todo_sig=_todo_sig,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-safe dict."""
        return {
            "pairs": [[n, a] for n, a in self.pairs],
            "resume_loop": self.resume_loop,
            # 20261121_36b (Layer 3): sorted list of [tool, target] pairs so
            # the frozenset survives JSON round-trips deterministically.
            "target_set": sorted([n, t] for n, t in self.target_set),
            # 20261125_10 (fast-loop): missing key in old dicts defaults to
            # False in from_dict (backward compat).
            "fast_loop": self.fast_loop,
            # 20261128_12 (loopfix): no-progress signal.
            "todo_sig": self.todo_sig,
            # RPIC (20261128_8): result-progress dimension (missing key in
            # old persisted dicts -> "" in from_dict, backward compat).
            "result_sig": self.result_sig,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "TurnFingerprint":
        """Deserialize from a JSON-safe dict.

        Backward compat: the ``resume_loop`` key is optional (missing key
        defaults to False) so fingerprints persisted before 20261121_36
        deserialize cleanly.
        """
        pairs = tuple((str(n), str(a)) for n, a in d.get("pairs", []))
        # 20261121_36b (Layer 3): missing target_set (pre-change persisted
        # fingerprints) defaults to the empty frozenset — backward compat.
        target_set = frozenset(
            (str(n), str(t)) for n, t in d.get("target_set", [])
        )
        return cls(
            pairs=pairs,
            resume_loop=bool(d.get("resume_loop", False)),
            target_set=target_set,
            # 20261125_10 (fast-loop): backward compat — pre-change persisted
            # fingerprints lack the key; default False.
            fast_loop=bool(d.get("fast_loop", False)),
            # 20261128_12 (loopfix): backward compat — missing key -> "".
            todo_sig=str(d.get("todo_sig", "")),
            # RPIC (20261128_8): backward compat — missing key -> "".
            result_sig=str(d.get("result_sig", "")),
        )

    def matches(self, other: "TurnFingerprint") -> bool:
        """Exact match on content signatures (name-salted)."""
        return self.content_signatures() == other.content_signatures()

    def near_matches(self, other: "TurnFingerprint",
                     threshold: float = NEAR_IDENTICAL_THRESHOLD) -> bool:
        """Near-identical: >threshold fraction of content signatures match.

        Compares the intersection of content-signature sets to the size of
        the smaller set.
        """
        a = self.content_signatures()
        b = other.content_signatures()
        if not a and not b:
            return True
        if not a or not b:
            return False
        intersection = a & b
        denom = min(len(a), len(b))
        return len(intersection) / denom >= threshold

    def content_signatures(self) -> frozenset[str]:
        """Stable content signature per tool call: hash of (name + content).

        The name is a SALT (prevents cross-tool collision); the normalized
        content (args) is the PRIMARY discriminator. Two calls share a
        signature iff same name AND same normalized content.

        This is the content-signature-first matching key: a loop is a
        repetition of CONTENT, never of a tool NAME.
        """
        return frozenset(
            _stable_content_id(f"{n}\x00{a}") for n, a in self.pairs
        )


def _normalize_args(raw: str, tool_name: str = "") -> str:
    """Normalize a tool-call arguments string for fingerprinting.

    - Parses the JSON string into a dict (if possible).
    - Coarse-BUCKETS line-range/offset args for idempotent read/search tools
      (tool-name-conditional, see _COARSE_ARG_KEYS): the range keys are
      removed and replaced with a single "line_bucket" key whose value is
      start // LINE_BUCKET_SIZE. Mutating tools are absent from the map and
      keep their full args.
    - Strips volatile keys (timestamps, hashes, session ids, etc.).
    - Truncates all string values to _ARG_VALUE_TRUNCATE chars.
    - Re-serializes as canonical JSON (sorted keys).
    - If parsing fails: high-entropy payload tools hash the FULL raw text
      into a cmd_id (distinct commands stay distinct); other tools truncate
      the raw string to _ARG_VALUE_TRUNCATE chars.

    20261123_55 (fingerprint bucketing): the previous version DROPPED the
    range keys entirely, which made every read of a file collapse to the same
    fingerprint and caused false positives on progressive file reading
    (advancing line ranges). Now the start position is quantized into a
    coarse bucket so advancing ranges produce distinct fingerprints while
    re-reading the same range stays identical.

    Args:
        raw: The raw arguments JSON string from the tool call.
        tool_name: The tool/function name (e.g. "read_file"). When provided and
            present in _COARSE_ARG_KEYS, the corresponding line-range/offset/
            pagination args are quantized into a "line_bucket" key BEFORE the
            volatile-strip + truncate + canonical re-serialize step. When empty
            or not in the map, behavior is byte-for-byte identical to the
            pre-change version (backward-compat guarantee).
    """
    if not raw:
        return ""
    try:
        d = json.loads(raw)
    except (json.JSONDecodeError, TypeError, ValueError):
        # Not valid JSON. High-entropy payload tools hash the FULL raw
        # text so distinct commands stay distinct (the 40-char truncation
        # collapsed distinct commands sharing a long prefix — the
        # Code Mode false-positive root cause, 20261125_33e). Other
        # tools keep the historical 40-char truncation.
        if tool_name in _HIGH_ENTROPY_TOOLS:
            return json.dumps({"cmd_id": _stable_content_id(str(raw))})
        return str(raw)[:_ARG_VALUE_TRUNCATE]
    if not isinstance(d, dict):
        if tool_name in _HIGH_ENTROPY_TOOLS:
            return json.dumps({"cmd_id": _stable_content_id(str(d))})
        return str(d)[:_ARG_VALUE_TRUNCATE]
    # Coarse-bucket line-range/offset args for idempotent read/search tools
    # ONLY (tool-name-conditional). Mutating tools are absent from the map
    # and keep their full args. (Set entries are lowercased so the comparison
    # is case-insensitive, matching the _VOLATILE_KEYS convention.)
    #
    # 20261123_55 (fingerprint bucketing): BUCKET, DON'T DROP. The range keys
    # are removed from the dict (as before) BUT their start position is
    # quantized into a coarse line bucket and stored as "line_bucket", so:
    #   - same file + same bucket  -> same fingerprint (true repetition)
    #   - same file + diff bucket  -> different fingerprint (progress)
    #   - different files          -> different fingerprint (no false positive)
    # A read with no explicit range (whole file) gets line_bucket 0.
    _coarse = _COARSE_ARG_KEYS.get(tool_name, frozenset())
    if _coarse:
        _coarse_lc = frozenset(k.lower() for k in _coarse)
        _bucket = _compute_line_bucket(d)
        d = {k: v for k, v in d.items() if k.lower() not in _coarse_lc}
        d["line_bucket"] = _bucket
    # High-entropy payload tools: replace the raw args dict with a single
    # canonical key holding a stable hash of the FULL command string.
    # Identical commands -> identical cmd_id (true loop still caught);
    # different commands -> different cmd_id (no false positive on shared prefix).
    if tool_name in _HIGH_ENTROPY_TOOLS:
        # 20261125_33e: guard the empty-payload case. A call with no
        # resolvable command string (e.g. {"command": ""}) would
        # otherwise hash to sha1("") and collapse EVERY such call to one
        # fingerprint (false loop). Preserve the full (canonical) args
        # instead so genuinely distinct calls stay distinct.
        _payload = _command_payload(d)
        if _payload:
            d = {"cmd_id": _stable_content_id(_payload)}
    # 20261125_47 (L2): content-aware target fingerprint for workhorse
    # tools. When the tool is in TARGET_KEYS, replace the full canonical
    # dict with a single 16-hex content id derived from the primary
    # target key(s) (path, url, query, command_line). This makes
    # content_signatures() discriminate on the TARGET, so reading 4
    # DIFFERENT files produces 4 distinct fingerprints while re-reading
    # the SAME file 4x produces 4 identical fingerprints.
    if LOOP_CONTENT_AWARE and tool_name in TARGET_KEYS:
        _tf = _target_fingerprint(tool_name, d)
        if _tf:
            return json.dumps({"target_id": _tf})
    _strip_volatile(d)
    return json.dumps(d, sort_keys=True, ensure_ascii=False)


def _is_content_id(s: str) -> bool:
    """20261125_47 (L5): True if s is already a 16-hex content ID
    (cmd_id, target_id, raw_id). Prevents double-hashing in
    _strip_volatile."""
    if len(s) != 16:
        return False
    try:
        int(s, 16)
        return True
    except ValueError:
        return False


def _is_evaluable(tool_calls: list[dict]) -> bool:
    """20261125_47 (L4): completeness gate for streaming safety.

    Returns True iff the tool_calls list is non-empty AND every
    arguments string json.loads-parses AND, for wrapper tools
    (execute_javascript), the extracted code is non-empty.

    Used by server.py at the two record_turn call sites to SKIP
    recording a turn when the stream was truncated mid-args (the
    arguments string is not a complete JSON literal). This prevents
    partial/truncated tool calls from corrupting the loop detector's
    streak state.

    Pure function, no side effects.
    """
    if not tool_calls:
        return False
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = fn.get("name", "")
        raw_args = fn.get("arguments", "")
        # Every arguments string must be valid JSON.
        try:
            json.loads(raw_args)
        except (json.JSONDecodeError, TypeError, ValueError):
            return False
        # Wrapper tools must have non-empty extracted code.
        if name in _WRAPPER_TOOLS:
            code = _extract_wrapper_code(raw_args)
            if not code:
                return False
    return True


def _strip_volatile(d: dict) -> None:
    """Recursively strip volatile keys and hash string values.

    20261125_47 (L5): hash ALL string values (len > 0) into
    _stable_content_id for the PERSISTED fingerprint. Previously only
    strings > _ARG_VALUE_TRUNCATE (40) were hashed; shorter strings
    (like file paths) were kept as plaintext, which meant the persisted
    fingerprint could contain sensitive data. Now every string value is
    a 16-hex hash, so the persisted dict contains NO arg plaintext.

    Strings that are ALREADY 16-hex content IDs (cmd_id, target_id,
    raw_id) are NOT re-hashed (prevents double-hashing).
    """
    for key in list(d.keys()):
        if key.lower() in _VOLATILE_KEYS:
            del d[key]
            continue
        val = d[key]
        if isinstance(val, dict):
            _strip_volatile(val)
        elif isinstance(val, list):
            for i, item in enumerate(val):
                if isinstance(item, dict):
                    _strip_volatile(item)
                elif isinstance(item, str) and len(item) > 0:
                    if not _is_content_id(item):
                        val[i] = _stable_content_id(_redact_secrets(item))
        elif isinstance(val, str) and len(val) > 0:
            if not _is_content_id(val):
                d[key] = _stable_content_id(_redact_secrets(val))


# ---------------------------------------------------------------------------
# LoopDetector
# ---------------------------------------------------------------------------

class LoopDetector:
    """Per-session loop detector with a rolling window of turn fingerprints.

    Stored in _session_state under the key "loop_detector" as a
    JSON-serializable dict (via to_dict/from_dict). Survives proxy
    restarts via the AsyncStateWriter persistence path.

    Usage:
        det = LoopDetector.from_dict(state.get("loop_detector"))
        status = det.record_turn(tool_calls)
        state["loop_detector"] = det.to_dict()
    """

    def __init__(
        self,
        window: int = DEFAULT_WINDOW,
        min_streak: int = DEFAULT_MIN_STREAK,
    ) -> None:
        self.window = window
        self.min_streak = min_streak
        # Rolling window of TurnFingerprint objects (oldest first).
        self._history: list[TurnFingerprint] = []
        # Current streak of consecutive identical/near-identical turns.
        self._streak: int = 0
        # 20261121_36b (Layer 3): streak of consecutive read/verify-only
        # turns hitting >=80% overlapping target sets. >=3 => target_loop.
        self.target_streak: int = 0
        # 20261125_47 (L3): rolling deque of workhorse target hashes
        # seen in recent turns. Used for the distinct-targets reset:
        # if ALL of a turn's workhorse targets are NEW (not in the
        # deque), the streak resets to 1 (progress, not a loop).
        self._recent_targets: deque[str] = deque(maxlen=window)
        # 20261128_12 (loopfix): state machine + no-progress tracking.
        self._loop_state: LoopState = LoopState.IDLE
        self._todo_streak: int = 0
        self._last_todo_sig: str = ""
        # RPIC (20261128_8): rolling record of the previous turn's result
        # signature, so record_turn can compare turn-over-turn (changing
        # result = progress; frozen/absent = existing streak logic).
        self._last_result_sig: str = ""

    # -- Serialization ------------------------------------------------------

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a pure JSON-serializable dict."""
        return {
            "window": self.window,
            "min_streak": self.min_streak,
            "streak": self._streak,
            # 20261121_36b (Layer 3): target-set streak (missing key in old
            # dicts defaults to 0 in from_dict).
            "target_streak": self.target_streak,
            "history": [fp.to_dict() for fp in self._history],
            # 20261125_47 (L3): workhorse target hashes (missing key in old
            # dicts defaults to empty deque in from_dict).
            "recent_targets": list(self._recent_targets),
            # 20261128_12 (loopfix): state machine + no-progress.
            "loop_state": self._loop_state.value,
            "todo_streak": self._todo_streak,
            "last_todo_sig": self._last_todo_sig,
            # RPIC (20261128_8): result-progress rolling state (missing key
            # in old persisted dicts -> "" in from_dict, backward compat).
            "last_result_sig": self._last_result_sig,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any] | None) -> "LoopDetector":
        """Deserialize from a JSON-safe dict. None → fresh detector."""
        if d is None:
            return cls()
        window = int(d.get("window", DEFAULT_WINDOW))
        min_streak = int(d.get("min_streak", DEFAULT_MIN_STREAK))
        det = cls(window=window, min_streak=min_streak)
        det._streak = int(d.get("streak", 0))
        # 20261121_36b (Layer 3): backward compat — pre-change dicts lack
        # the key; default 0.
        det.target_streak = int(d.get("target_streak", 0))
        det._history = [
            TurnFingerprint.from_dict(h) for h in d.get("history", [])
        ]
        # 20261125_47 (L3): backward compat — pre-change dicts lack
        # the key; default to empty deque.
        _rt = d.get("recent_targets", [])
        det._recent_targets = deque(_rt, maxlen=det.window)
        # 20261128_12 (loopfix): backward-compat deserialization.
        _ls = d.get("loop_state", "idle")
        try:
            det._loop_state = LoopState(_ls)
        except (ValueError, KeyError):
            det._loop_state = LoopState.IDLE
        det._todo_streak = int(d.get("todo_streak", 0))
        det._last_todo_sig = str(d.get("last_todo_sig", ""))
        # RPIC (20261128_8): backward compat — missing key -> "".
        det._last_result_sig = str(d.get("last_result_sig", ""))
        return det

    # -- Core logic ---------------------------------------------------------

    def record_turn(
        self,
        tool_calls: list[dict],
        text: str | None = None,
        result_sig: str | None = None,
    ) -> dict[str, Any]:
        """Record a completed turn's tool calls and return a status dict.

        Args:
            tool_calls: The turn's tool calls (OpenAI/vLLM shape).
            text: OPTIONAL (20261121_36) the turn's visible assistant text.
                When provided and it matches the stuck/loop self-declaration
                family (_STUCK_PATTERNS at the start OR within the first 200
                chars, case-insensitive), the turn's fingerprint is flagged
                ``resume_loop=True`` so two consecutive stuck turns are
                treated as a loop (streak >= min_streak; min_streak is 2 for
                VSC sessions). Existing callers that don't pass ``text`` are
                unchanged (resume_loop stays False).
            result_sig: OPTIONAL (RPIC 20261128_8) 16-hex signature of the
                turn's tool RESULTS (compute_result_sig over the request's
                role=="tool" messages). None/"" = no result signal ->
                behavior is exactly as before (backward compatible). A
                NON-EMPTY result_sig that DIFFERS from the previous turn's
                means the monitored output CHANGED = progress: the streak
                resets to 1 and the no-progress TODO streak decays. A
                FROZEN (identical) result_sig lets the existing
                workhorse/polling logic accumulate and fire (a genuinely
                stuck agent). Gated on LOOP_CONTENT_AWARE.

        Returns:
            {"repetitive": bool, "streak": int,
             "suspected_premature_stop": bool, "resume_loop": bool,
             "target_loop": bool}

        - "repetitive" is True when the last min_streak+ consecutive
          turns are identical/near-identical.
        - "suspected_premature_stop" is True when streak >= min_streak.
        - "resume_loop" (20261121_36b) mirrors the recorded turn's
          content-fingerprint flag.
        - "target_loop" (20261121_36b, Layer 3) is True when the target-set
          streak (consecutive read/verify-only turns on the same targets)
          reaches 3+.
        """
        fp = TurnFingerprint.from_tool_calls(tool_calls)
        # RPIC (20261128_8): result-progress dimension (root-cause fix).
        # The detector was BLIND to tool RESULTS: two turns with identical
        # (tool, args) but DIFFERENT results (a monitored worker advancing)
        # accumulated a streak and false-fired (session
        # VSC_20261128_e0d9ef51-630). A CHANGING result_sig means the
        # monitored output is advancing = PROGRESS: reset the streak to 1
        # and decay the no-progress TODO streak (which suppresses the
        # no-progress-TODO false positive on a progressing session).
        # A FROZEN (identical) result_sig lets the existing workhorse/polling
        # logic accumulate and fire (a genuinely stuck agent). An ABSENT
        # result_sig (None/empty) leaves _last_result_sig untouched so a
        # later result-bearing turn can still be compared. Takes PRECEDENCE
        # over fingerprint matching (checked before the polling branch).
        # Gated on LOOP_CONTENT_AWARE (Goose-safe: flag off = byte-identical
        # to before). Pure/deterministic/idempotent.
        _is_progress = False
        if result_sig is not None:
            fp = replace(fp, result_sig=result_sig)
        if (
            LOOP_CONTENT_AWARE
            and fp.result_sig
            and fp.result_sig != self._last_result_sig
        ):
            # CHANGING result = progress: reset the streak and mark the
            # turn as progress so the fingerprint-matching logic below does
            # NOT re-accumulate it (the monitored output advanced).
            self._streak = 1
            self._todo_streak = max(0, self._todo_streak - 1)
            self._last_result_sig = fp.result_sig
            _is_progress = True
        elif fp.result_sig:
            # Frozen (identical to the previous turn's result): the
            # existing logic below applies (streak may accumulate/fire).
            self._last_result_sig = fp.result_sig
        # 20261121_36: content fingerprint for compaction-resume loops.
        # 20261121_36b (Layer 2): family matcher — the turn is flagged when
        # any stuck/loop self-declaration pattern appears at the start OR
        # within the first 200 chars of the lowercased text (NOT a full-text
        # search, to avoid flagging turns that merely discuss loops later).
        if text is not None:
            _head = text.lower()[:200]
            if any(p in _head for p in _STUCK_PATTERNS):
                fp = TurnFingerprint(
                    pairs=fp.pairs, resume_loop=True, target_set=fp.target_set
                )

        # RPIC (20261128_8) (Fix 2, loopKey: false): a POLLING-dominated
        # turn (all calls in POLLING_TOOLS, e.g. get_terminal_output on an
        # in-flight terminal) is legitimate waiting, NOT a loop. It is a
        # NO-OP for loop detection: the streak is left UNCHANGED (neither
        # incremented nor reset) so a genuine loop that started before the
        # polling window is preserved, and a pure polling session never
        # accumulates a streak. The turn is still appended to the rolling
        # window (observability + target-set bookkeeping) and the returned
        # status reflects the pre-poll streak. Pure/deterministic/idempotent;
        # gated on LOOP_CONTENT_AWARE (Goose-safe: a non-VSC session with
        # the flag off is byte-identical to before).
        _polling_grace = False
        if self._is_polling_fp(fp):
            # 20261128_12 (loopfix): grace-not-immunity for PURE-polling
            # turns (ALL calls in POLLING_TOOLS). Locked decision: a
            # pure-polling turn is a NO-OP — it never advances the
            # streak (legit long-build poll on one terminal). With a NEW
            # target it also resets a prior streak to 1 (grace). With a
            # REPEATED target the streak is left unchanged. MIXED turns
            # (poll + workhorse) do NOT enter this branch and flow into
            # the workhorse logic below, where they CAN accumulate.
            _poll_targets = self._workhorse_targets(fp)
            _is_new_poll_target = bool(_poll_targets) and not any(
                t in self._recent_targets for t in _poll_targets
            )
            if _is_new_poll_target:
                self._streak = 1
                _polling_grace = True
            # 20261128_12: update the target deque so a REPEATED poll of
            # the same terminal is recognized (stays a silent no-op).
            # Without this, every poll looks 'new' and the grace (and
            # its reset) would re-fire on every turn.
            for t in _poll_targets:
                self._recent_targets.append(t)
            # 20261128_12: a pure-polling turn has no manage_todo_list ->
            # decay the todo streak (keeps the no-progress dimension
            # consistent with the normal path).
            self._todo_streak = max(0, self._todo_streak - 1)
            self._history.append(fp)
            if len(self._history) > self.window:
                self._history = self._history[-self.window:]
            _rep_name, _rep_args = self.repeated_fingerprint()
            _np = self._todo_streak >= NO_PROGRESS_TURNS and self._streak >= 2
            return {
                "repetitive": self._streak >= self.min_streak,
                "streak": self._streak,
                "suspected_premature_stop": self._streak >= self.min_streak,
                "resume_loop": fp.resume_loop,
                "target_loop": self.target_streak >= 3,
                "repeated_tool": _rep_name,
                "repeated_args": _rep_args,
                "fast_loop": fp.fast_loop,
                "workhorse_streak": False,
                "distinct_targets_seen": len(self._recent_targets),
                # 20261128_12: True only when a grace was granted
                # (new target); repeated-target polls stay a silent no-op.
                "polling_exempted": _polling_grace,
                # 20261128_12: no-progress + state machine (consistent keys).
                "todo_streak": self._todo_streak,
                "no_progress": _np,
                "loop_state": self._loop_state.value,
            }

        # Compare against the most recent turn in the window.
        # RPIC (20261128_8): a progress turn (changing result_sig) already
        # reset the streak to 1 above; do NOT let the fingerprint-matching
        # logic re-accumulate it (the monitored output advanced = not a loop).
        if _is_progress:
            pass  # progress: streak stays 1
        elif self._history:
            last = self._history[-1]
            # 20261121_36: two CONSECUTIVE compaction-resume turns are a loop
            # even when their tool calls differ (the model re-reads a
            # DIFFERENT state file each turn: STATE.json, then MISSION.md, ...
            # — distinct fingerprints would reset the plain streak). Treat a
            # resume_loop -> resume_loop transition as a streak continuation
            # so streak >= min_streak (2 for VSC) fires.
            if fp.resume_loop and last.resume_loop:
                self._streak += 1
            # 20261125_10 (fast-loop): two CONSECUTIVE fast-loop turns are a
            # loop even when their args differ (manage_todo_list args change
            # every turn as the TODO list is updated). The tool NAME is the
            # loop signal, not the args. Treat a fast_loop -> fast_loop
            # transition as a streak continuation so the guardrail fires at
            # the VSC min_streak (2) instead of never firing. This is the
            # root-cause fix for session VSC_20261124_482b1719-107 where 13
            # consecutive manage_todo_list turns only logged "SUSPECTED" and
            # never fired the guardrail.
            elif fp.fast_loop and last.fast_loop:
                self._streak += 1
            elif fp.matches(last) or fp.near_matches(last):
                # 20261125_47 (L3): workhorse exact-equality check.
                # When BOTH the current and previous turns are
                # workhorse-dominated, require EXACT content-signature
                # equality (drop the 0.80 near_matches tolerance).
                # Non-workhorse turns keep the existing matches OR
                # near_matches behavior.
                if LOOP_CONTENT_AWARE and self._is_workhorse_fp(fp) and self._is_workhorse_fp(last):
                    if fp.content_signatures() == last.content_signatures():
                        self._streak += 1
                    elif (
                        last.content_signatures() <= fp.content_signatures()
                        or fp.content_signatures() <= last.content_signatures()
                    ):
                        # 20261128_12 (loopfix): subset-continuation. One
                        # turn's signatures a SUBSET of the other's (a turn
                        # that adds manage_todo_list to the same poll+run
                        # pair, or drops one call) is a CONTINUATION, not a
                        # reset. Makes the real stuck shape one streak.
                        self._streak += 1
                    else:
                        self._streak = 1  # distinct targets = progress
                else:
                    self._streak += 1
            else:
                # 20261125_47 (L3): distinct-targets reset.
                # When the turn is workhorse-dominated and ALL of its
                # targets are NEW (not seen in the recent window),
                # reset the streak to 1 (the model is making progress,
                # not looping).
                if LOOP_CONTENT_AWARE and self._is_workhorse_fp(fp):
                    _wh_targets = self._workhorse_targets(fp)
                    if _wh_targets and not any(t in self._recent_targets for t in _wh_targets):
                        self._streak = 1
                    else:
                        self._streak = 1  # reset: this turn is new
                else:
                    self._streak = 1  # reset: this turn is new
        else:
            self._streak = 1

        # Append to rolling window.
        self._history.append(fp)
        if len(self._history) > self.window:
            self._history = self._history[-self.window:]

        # 20261125_47 (L3): update the workhorse target deque.
        if LOOP_CONTENT_AWARE:
            _wh_targets = self._workhorse_targets(fp)
            for t in _wh_targets:
                self._recent_targets.append(t)

        # 20261121_36b (Layer 3): target-set repetition detector. Catches
        # spinning loops that never self-declare: 3+ CONSECUTIVE turns that
        # are all read/verify-type (no mutating tool) and hit >=80% of the
        # same coarse targets. Any mutating tool (or an unresolvable
        # target set) resets the streak — that turn is real work, not
        # spinning.
        _all_read_verify = all(
            name in _READ_VERIFY_TOOLS for name, _ in fp.pairs
        ) and bool(fp.pairs)
        if _all_read_verify and fp.target_set:
            if len(self._history) >= 2:
                # A prior turn exists (self._history[-2] is the turn before
                # the one just appended). Compare target sets.
                _last = self._history[-2]
                _a = fp.target_set
                _b = _last.target_set
                if _b:
                    _inter = len(_a & _b)
                    _denom = max(1, min(len(_a), len(_b)))
                    if _inter / _denom >= 0.8:
                        self.target_streak += 1
                    else:
                        self.target_streak = 1
                else:
                    self.target_streak = 1
            else:
                # First qualifying turn — start the streak at 1.
                self.target_streak = 1
        else:
            self.target_streak = 0

        # 20261128_12 (loopfix): no-progress dimension. Track
        # consecutive re-emissions of the same manage_todo_list.
        if fp.todo_sig:
            if fp.todo_sig == self._last_todo_sig:
                self._todo_streak += 1
            else:
                self._todo_streak = 1
                self._last_todo_sig = fp.todo_sig
        else:
            self._todo_streak = max(0, self._todo_streak - 1)

        # 20261125_47 (L3): higher streak threshold for workhorse-dominated
        # streaks. A workhorse turn (reading files, running commands) is
        # more likely to be legitimate than a non-workhorse turn, so we
        # require a longer streak before declaring a loop.
        _wh_dominated = LOOP_CONTENT_AWARE and self._is_workhorse_fp(fp)
        _effective_min_streak = max(self.min_streak, WORKHORSE_MIN_STREAK) if _wh_dominated else self.min_streak

        # 20261128_12 (loopfix): explicit state machine transitions.
        # record_turn manages IDLE/SUSPECT/STREAK only; the server
        # advances NUDGED/ESCALATED/BROKEN. record_turn DOWNGRADES to
        # IDLE when the streak resets to 1 (loop broke).
        if self._streak >= _effective_min_streak:
            if self._loop_state in (LoopState.IDLE, LoopState.SUSPECT):
                self._loop_state = LoopState.STREAK
        elif self._streak == 1:
            self._loop_state = LoopState.IDLE
        elif self._streak >= 2:
            if self._loop_state == LoopState.IDLE:
                self._loop_state = LoopState.SUSPECT
        _no_progress = self._todo_streak >= NO_PROGRESS_TURNS and self._streak >= 2
        repetitive = self._streak >= _effective_min_streak or _no_progress
        _rep_name, _rep_args = self.repeated_fingerprint()
        return {
            "repetitive": repetitive,
            "streak": self._streak,
            "suspected_premature_stop": repetitive,
            # 20261121_36b: additive keys (existing consumers ignore them).
            "resume_loop": fp.resume_loop,
            "target_loop": self.target_streak >= 3,
            # 20261123_55 (Layer 1): the actual repeated tool + args fingerprint.
            "repeated_tool": _rep_name,
            "repeated_args": _rep_args,
            # 20261125_10 (fast-loop): additive key (existing consumers ignore it).
            "fast_loop": fp.fast_loop,
            # 20261125_47 (L6): additive observability keys.
            "workhorse_streak": _wh_dominated,
            "distinct_targets_seen": len(self._recent_targets),
            # RPIC (20261128_8): additive observability (False on the normal
            # path; True only on the polling no-op branch above).
            "polling_exempted": False,
            # 20261128_12 (loopfix): no-progress + state machine.
            "todo_streak": self._todo_streak,
            "no_progress": _no_progress,
            "loop_state": self._loop_state.value,
        }

    def status(self) -> dict[str, Any]:
        """Return the CURRENT loop status WITHOUT recording a new turn.

        Used by the premature-stop guardrail to read the repetitive-turn
        state established by prior tool-carrying turns. Unlike
        record_turn(), this does NOT mutate the window or streak, so
        recording an empty terminal turn here would not reset the streak.

        Returns:
            {"repetitive": bool, "streak": int,
             "suspected_premature_stop": bool, "resume_loop": bool,
             "target_loop": bool}
        """
        # 20261128_6: apply the same workhorse min_streak floor that
        # record_turn() uses. Without this, status() (called by the server
        # guardrail) fires at the plain min_streak (3) for workhorse-dominated
        # streaks, bypassing the WORKHORSE_MIN_STREAK (4) protection.
        _wh_dominated = (
            self._history
            and LOOP_CONTENT_AWARE
            and self._is_workhorse_fp(self._history[-1])
        )
        _effective_min_streak = (
            max(self.min_streak, WORKHORSE_MIN_STREAK)
            if _wh_dominated
            else self.min_streak
        )
        _no_progress = self._todo_streak >= NO_PROGRESS_TURNS and self._streak >= 2
        repetitive = self._streak >= _effective_min_streak or _no_progress
        _rep_name, _rep_args = self.repeated_fingerprint()
        return {
            "repetitive": repetitive,
            "streak": self._streak,
            "suspected_premature_stop": repetitive,
            # 20261121_36b: additive keys (existing consumers ignore them).
            "resume_loop": self._history[-1].resume_loop if self._history else False,
            "target_loop": self.target_streak >= 3,
            # 20261123_55 (Layer 1): the actual repeated tool + args fingerprint.
            "repeated_tool": _rep_name,
            "repeated_args": _rep_args,
            # 20261125_10 (fast-loop): additive key (existing consumers ignore it).
            "fast_loop": self._history[-1].fast_loop if self._history else False,
            # 20261125_47 (L6): additive observability keys.
            "workhorse_streak": (
                LOOP_CONTENT_AWARE and self._is_workhorse_fp(self._history[-1])
            ) if self._history else False,
            "distinct_targets_seen": len(self._recent_targets),
            # RPIC (20261128_8): additive observability — True when the
            # last recorded turn was a polling no-op (streak untouched).
            "polling_exempted": (
                self._history
                and self._is_polling_fp(self._history[-1])
            ),
            # 20261128_12 (loopfix): state machine + no-progress.
            "loop_state": self._loop_state.value,
            "todo_streak": self._todo_streak,
            "no_progress": _no_progress,
        }

    def most_common_tool(self) -> str:
        """Return the most common function name in the current window.

        Used for the structured log event. Returns "" if no tool calls
        have been recorded.
        """
        from collections import Counter
        names: list[str] = []
        for fp in self._history:
            for name, _ in fp.pairs:
                if name:
                    names.append(name)
        if not names:
            return ""
        return Counter(names).most_common(1)[0][0]

    # 20261123_55 (Layer 1): surface the ACTUAL repeated tool + args so
    # the nudge ladder can name exactly what is being repeated.

    def repeated_fingerprint(self) -> tuple[str, str]:
        """Return (tool_name, normalized_args) of the currently-repeating call.

        The tool name is a LABEL for the repeating content (used in the nudge
        text), not the loop signal itself. The loop signal is the content
        signature (see TurnFingerprint.content_signatures). When the streak is
        active, the last turn in the window IS the repeating turn.

        Returns ("", "") when no tool calls have been recorded.
        """
        if not self._history:
            return ("", "")
        last_fp = self._history[-1]
        if not last_fp.pairs:
            return ("", "")
        from collections import Counter
        pair_counts = Counter(last_fp.pairs)
        return pair_counts.most_common(1)[0][0]

    def repeated_tool(self) -> str:
        """Shorthand: just the tool name from repeated_fingerprint()."""
        return self.repeated_fingerprint()[0]

    def repeated_args(self) -> str:
        """Shorthand: just the normalized args from repeated_fingerprint()."""
        return self.repeated_fingerprint()[1]

    # -- 20261125_47 (L3): workhorse helpers -------------------------------

    def _is_polling_fp(self, fp: TurnFingerprint) -> bool:
        """True when the turn is POLLING-dominated (loopKey: false).

        RPIC (20261128_8): a turn where ALL tool calls are in POLLING_TOOLS
        (e.g. get_terminal_output) is legitimate waiting on an in-flight
        resource — it must not advance the loop streak. Gated on
        LOOP_CONTENT_AWARE (consistent with the other content-aware layers);
        an empty turn is NOT polling-dominated.
        """
        if not LOOP_CONTENT_AWARE or not fp.pairs:
            return False
        return all(name in POLLING_TOOLS for name, _ in fp.pairs)

    def _is_workhorse_fp(self, fp: TurnFingerprint) -> bool:
        """True when ALL tool names in the fingerprint are workhorse tools.

        A workhorse turn is one where every tool call is an idempotent
        observation/action tool (file reads, searches, shell, web, db-read).
        Mutating tools (write_file, edit_file) and manage_todo_list are
        EXCLUDED — they are not workhorse tools.
        """
        if not fp.pairs:
            return False
        return all(name in WORKHORSE_TOOLS for name, _ in fp.pairs)

    def _workhorse_targets(self, fp: TurnFingerprint) -> list[str]:
        """Extract workhorse target hashes from a fingerprint's target_set.

        Returns a list of 16-hex target fingerprint strings (from L2)
        for tools in TARGET_KEYS. Used by the distinct-targets reset.
        """
        targets: list[str] = []
        for name, tgt in fp.target_set:
            if name in TARGET_KEYS and len(tgt) == 16:
                targets.append(tgt)
        return targets

    # -- 20261128_12 (loopfix): state machine public API -------------------

    def advance_state(self, nudge_level: int) -> "LoopState":
        """Advance the loop state after the server sends a nudge.

        Level 0 (L1) -> NUDGED; level >= 1 (L2+) -> ESCALATED. Called by
        the server guardrail after building and sending a nudge.
        """
        if nudge_level <= 0:
            self._loop_state = LoopState.NUDGED
        else:
            self._loop_state = LoopState.ESCALATED
        return self._loop_state

    def mark_broken(self) -> None:
        """Mark the loop as BROKEN (terminal action fired).

        Called by the server when the nudge budget is exhausted and the
        terminal (tools-stripped) action is sent.
        """
        self._loop_state = LoopState.BROKEN

    def reset_to_idle(self) -> None:
        """Reset the loop state to IDLE.

        Called on: (a) budget reset when the loop has broken, (b) a
        genuine new user message, (c) session change. Also resets the
        no-progress tracking.
        """
        self._loop_state = LoopState.IDLE
        self._todo_streak = 0
        self._last_todo_sig = ""
        # RPIC (20261128_8): clear the result-progress rolling state too.
        self._last_result_sig = ""
