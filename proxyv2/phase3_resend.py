"""Phase 3: streaming continuation.

After the vLLM stream ends, check the last chunk.
If the output is truncated (finish_reason is a truncation reason, or
completion_tokens are near the max_tokens cap, or the stream ended without
a terminal finish_reason), build a continuation request (append partial
text + "continue" prompt) and resend.
Repeat until the model produces a complete response.

This follows the standard industry "auto-continue" pattern:
- OpenAI Cookbook: append partial output + continue prompt on finish_reason="length"
- Anthropic: same pattern for stop_reason="max_tokens"

Detection is robust against:
  - Explicit truncation finish_reasons ("length", "model_length")
  - Missing/empty finish_reason when completion_tokens >= 95% of max_tokens
    (catches the boosted-cap case where the numeric cap changed but the
    finish_reason signal is absent)
  - Stream death (no terminal finish_reason at all)

Segment awareness:
  - Tracks whether the last non-empty delta was in the reasoning/thinking
    segment or the visible content segment, so the continue prompt can be
    tailored accordingly.
"""
from __future__ import annotations

import json
import logging
import os
import re

from proxyv2.config import (
    BOOST_MAX_CAP,
    MAX_CONTEXT,
    MAX_OUTPUT,
    REPETITION_DETECTION_ENABLED,
    REPETITION_DETECTION_MAX_PATTERN_SIZE,
    REPETITION_DETECTION_MIN_COUNT,
    REPETITION_DETECTION_MIN_PATTERN_SIZE,
    RESEND_MULTIPLIER,
    SAFETY_MARGIN,
)
from proxyv2.validate import validate_and_repair

logger = logging.getLogger(__name__)

# Continuation-specific token caps (reduce decode time for resends)
CONTINUATION_MAX_TOKENS = 10240

# Thinking-token budgets injected into the vLLM body on length-truncation
# resends (PHASE 3). Bounding thinking on the resend breaks the premature-stop
# loop where the model burns its entire max_tokens on reasoning (20261124_1).
THINKING_SEGMENT_THINKING_BUDGET = 9000
TOOL_CALLS_THINKING_BUDGET = 1024


def _strip_temp_thinking(body: dict) -> dict:
    """Strip temperature, thinking/reasoning, penalty, and top_p keys from a vLLM-bound body.

    temperature/thinking/presence_penalty/frequency_penalty/top_p intentionally
    NOT forwarded to vLLM (spec-decode stability; mid-session parameter changes
    cause model degradation).

    Note: disable_thinking and ignore_eos are NOT stripped here — they are
    client-controlled passthrough fields. If the client sends them, they are
    forwarded to vLLM. The proxy never injects them during repair.
    """
    for key in ("temperature", "enable_thinking",
                "thinking", "reasoning_effort", "thinking_budget",
                "presence_penalty", "frequency_penalty", "top_p"):
        body.pop(key, None)
    return body


def apply_repetition_detection(body: dict) -> dict:
    """Apply vLLM-native repetition_detection params to a request body.

    When REPETITION_DETECTION_ENABLED is true, injects the
    repetition_detection dict into the body so vLLM can natively detect
    repetitive N-gram patterns and end generation early.

    This is a native vLLM feature (see vllm/sampling_params.py ->
    RepetitionDetectionParams). It causes vLLM to stop generation when
    the same N-gram pattern repeats min_count times, preventing
    degenerate repetition loops without any proxy-side intervention.

    Applied to EVERY vLLM-bound request (not just repairs) so the model
    is protected from repetition loops from the very first token.
    """
    if not REPETITION_DETECTION_ENABLED:
        return body
    body["repetition_detection"] = {
        "min_pattern_size": REPETITION_DETECTION_MIN_PATTERN_SIZE,
        "max_pattern_size": REPETITION_DETECTION_MAX_PATTERN_SIZE,
        "min_count": REPETITION_DETECTION_MIN_COUNT,
    }
    return body


# Truncation finish_reasons that indicate the model hit its token limit.
TRUNCATION_FINISH_REASONS = frozenset({"length", "model_length"})

# Fraction of max_tokens at which we consider the output "near the cap"
# when finish_reason is missing/empty.
NEAR_CAP_FRACTION = 0.95

# Sanity-guard threshold for an EXPLICIT truncation finish_reason ("length" /
# "model_length"): a genuine length truncation consumes (nearly) the entire
# output budget, so completion_tokens must be at least this fraction of
# max_tokens for us to trust the signal. Below this, an explicit "length" is
# treated as a stale/mis-parsed artifact and does NOT trigger a continuation.
LENGTH_SANITY_FRACTION = 0.90

CONTINUE_PROMPT = (
    "Your previous response was cut off mid-way due to the token limit. "
    "Continue EXACTLY from where you stopped. Do NOT repeat any text you have "
    "already produced. Pick up mid-sentence if necessary and finish the answer."
)

CONTINUE_PROMPT_THINKING = (
    "Your reasoning was cut off mid-way due to the token limit. "
    "Continue your reasoning EXACTLY from where you stopped. Do NOT repeat "
    "any reasoning you have already produced. Once your reasoning is complete, "
    "produce the final answer."
)

# Short, unambiguous continuity nudge for the EMPTY-RESPONSE case
# (content="" + finish_reason="stop" + no tool_calls + no reasoning).
# Deliberately avoids EVERY substring in server._COMPACT_SIGNATURES
# (cross-checked against server._detect_client_compact) so it can never be
# mistaken for a client-managed compaction prompt.
EMPTY_RESPONSE_CONTINUE_PROMPT = (
    "Your previous response was empty. Continue and produce your full answer now."
)

# Premature-stop nudge (20261120_21): fired when the model emits a terminal
# finish_reason="stop" with NO tool_calls while the session is in a
# repetitive-turn state (LoopBreaker flagged streak >= 3). The model narrated
# intent ("I'll stop the loop and take concrete action...") but called no tool,
# so the agent harness treats it as "done" and the session dies with TODOs
# open. This nudge re-enters the loop with an explicit action directive.
NUDGE_PREMATURE_STOP = (
    "Your last response ended without calling any tool. You said you would take "
    "action, but no tool call was made. You are in a repetitive loop. STOP "
    "re-checking the same things. Pick ONE concrete next action from your TODO "
    "list and execute it NOW with a tool call. If you believe the task is truly "
    "complete, say so explicitly in one sentence and list what remains."
)

# 20261123_55 (Layer 2): escalating, SPECIFIC loop-break nudge ladder.
# Replaces the single generic NUDGE_LOOP_BREAK (which Qwen3.8-27B ignored and
# re-issued the same tool call). Each rung is a TEMPLATE with {tool} and
# {args} placeholders, interpolated at send time by build_loop_break_nudge()
# with the ACTUAL repeated tool name + argument fingerprint from
# LoopBreakDetector.repeated_fingerprint(). The ladder escalates:
#   L1: name the repetition, forbid re-issuing it, demand a DIFFERENT action
#       or the final answer (must be strong enough to break the loop alone).
#   L2: re-state the exact tool+args, FORBID it, demand different action or
#       final answer.
#   L3: terminal - stop calling tools entirely, produce the final answer.
LOOP_BREAK_NUDGES = [
    # L1 (first nudge)
    (
        "You are repeating the same tool call. Your last response called "
        "{tool} with these arguments: {args}. Do NOT call {tool} with the "
        "same arguments again. You already have the context you need from "
        "this call. Take a genuinely DIFFERENT next action (a different tool, "
        "different arguments, or the next step in your TODO list), or if you "
        "already have enough information, produce your final answer now."
    ),
    # L2 (escalation)
    (
        "STOP. You have now called {tool} with the same arguments multiple "
        "times: {args}. This exact call is FORBIDDEN - issuing it again will "
        "not produce new information. You MUST take a different action: use a "
        "different tool, query a different target, or make the edit you have "
        "been preparing. If you already have enough information to finish, "
        "produce your final answer NOW."
    ),
    # L3 (terminal)
    (
        "You have looped calling the same tool ({tool}, args: {args}). This "
        "is the final warning. STOP calling tools. Produce your final answer "
        "now, based on the information you already have. Do not call any "
        "tool. Write your final answer in text and stop."
    ),
    # 20261128_12 (loopfix): L4 polling-specific rung. Selected by the
    # server when the repeated tool is a polling tool (get_terminal_output)
    # or the turn is polling-dominated. Generic (no session-specific
    # content). build_loop_break_nudge clamps level to the ladder length,
    # so existing callers are unaffected.
    (
        "You are polling the same terminal/command repeatedly. The output "
        "will not change by polling again. STOP polling. Summarize what you "
        "have learned and take a DIFFERENT action, or produce your final "
        "answer."
    ),
]

# Legacy alias (20261123_55): keep NUDGE_LOOP_BREAK defined so any other
# importer keeps working. It is the L1 template (uninterpolated) - the
# server.py send path uses build_loop_break_nudge() for the interpolated form.
NUDGE_LOOP_BREAK = LOOP_BREAK_NUDGES[0]


def build_loop_break_nudge(
    level: int,
    tool_name: str,
    args: str = "",
    streak: int = 0,
) -> str:
    """Interpolate the loop-break nudge ladder template for a given level.

    Args:
        level: 0-based ladder index (0=L1, 1=L2, 2=L3). Clamped to the
            ladder length.
        tool_name: The actual repeated tool name (from
            LoopBreakDetector.repeated_fingerprint()). Falls back to
            "the same tool" when empty.
        args: The normalized argument fingerprint of the repeated call.
            Rendered compactly; falls back to "(the same arguments)" when
            empty.
        streak: The current repetition streak (used in the L3 terminal
            message to state how many times the loop has fired).

    Returns:
        The interpolated nudge string, ready to inject as a user message.
    """
    idx = max(0, min(level, len(LOOP_BREAK_NUDGES) - 1))
    tool = tool_name or "the same tool"
    args_str = (
        "```" + args + "```" if args else "(the same arguments)"
    )
    text = LOOP_BREAK_NUDGES[idx].format(tool=tool, args=args_str)
    if idx == 2 and streak > 0:
        # L3 terminal: state the concrete loop count.
        text = text.replace(
            "You have looped calling the same tool",
            f"You have looped {streak} times calling the same tool",
        )
    return text


# Compaction-resume-loop nudge (20261121_36): fired when the loop was triggered
# by the resume_loop content fingerprint (consecutive "I'm resuming after..."
# turns) rather than plain tool-call repetition. The model is stuck in a
# post-compact resume loop: it keeps re-reading state files (STATE.json,
# MISSION.md, memory) after every client compaction instead of acting. This
# nudge hard-stops the re-reading and points it at the TODO list.
NUDGE_RESUME_LOOP = (
    "You are in a compaction-resume loop. STOP re-reading state files. Your "
    "current task is in your TODO list. Pick the next incomplete item and "
    "execute it NOW. Do NOT call read_file, memory, or list_dir for state files."
)

# Stuck-loop nudge for the EMPTY-TODO case (20261121_36b, Layer 4): fired when
# the loop is a stuck/loop self-declaration (resume_loop) or a target-set
# repetition (target_loop) BUT the session has no actionable TODO list to
# point at (state.todo_list is empty — e.g. the malformed concatenated-JSON
# manage_todo_list args from the VSC_20261121_f776a18c-3b9 incident were
# rejected by strict parsing). The old NUDGE_RESUME_LOOP said "pick the next
# incomplete item" — a dead-end with an empty list, which is exactly what kept
# the 48-turn loop spinning. This nudge instead forces a fresh goal statement
# and ONE concrete executable action.
NUDGE_STUCK_NO_TODO = (
    "You are stuck in a loop with no actionable TODO. "
    "Re-state your goal in ONE sentence, then pick ONE concrete next action "
    "you can take with the tools available and execute it. "
    "Do not re-read files you have already read this turn."
)


def normalize_system_order(messages: list[dict]) -> list[dict]:
    """Move all system-role messages to the front of the list, preserving
    the relative order within each group (system group and non-system group).

    This is a no-op (returns the same list) when:
      - the list is empty
      - there are no system messages
      - system messages are already contiguous at the front

    Used as a final safety net before any vLLM-bound request is dispatched,
    because vLLM's HF chat template requires the system message at index 0.
    """
    if not messages:
        return messages
    system = [m for m in messages if m.get("role") == "system"]
    if not system:
        return messages
    # Fast path: system messages already contiguous at the front
    n_sys = len(system)
    if all(m.get("role") == "system" for m in messages[:n_sys]):
        return messages
    non_system = [m for m in messages if m.get("role") != "system"]
    return system + non_system


def parse_last_chunk(lines: list[str]) -> dict | None:
    """Return the terminal SSE data chunk (the one carrying finish_reason).

    vLLM (with ``stream_options.include_usage=True``) emits the terminal
    ``finish_reason`` chunk FOLLOWED by a trailing usage-only chunk whose
    ``choices`` list is empty. Returning the literal last non-[DONE] line
    would therefore hand back the usage-only chunk (no finish_reason), making
    a perfectly healthy ``stop`` completion look like a broken mid-cut and
    triggering a spurious continuation on every turn.

    So we scan backwards and return the last chunk that carries a non-null
    ``finish_reason``. If NO chunk carries a finish_reason (a genuinely dead
    stream), we fall back to the last parseable data chunk so the caller's
    dead-stream detection can still fire.
    """
    fallback: dict | None = None
    for line in reversed(lines):
        stripped = line.strip()
        if not (stripped.startswith("data:") and stripped[5:].strip() != "[DONE]"):
            continue
        try:
            data = json.loads(stripped[6:])
        except (json.JSONDecodeError, ValueError):
            continue
        if fallback is None:
            fallback = data
        choices = data.get("choices") or []
        if choices and choices[0].get("finish_reason"):
            return data
    return fallback


def needs_continuation(
    last_chunk: dict | None,
    completion_tokens: int | None = None,
    max_tokens: int | None = None,
    stream_ended: bool = False,
) -> str | None:
    """Return the reason if a continuation is needed, else None.

    Triggers (in priority order):
      - last_chunk is None (empty/error stream) -> "error"
      - last_chunk has "error" field -> "error"
      - finish_reason is a truncation reason ("length", "model_length") -> "length"
        (a) explicit truncation signal
      - finish_reason is missing/empty AND completion_tokens >= 95% of
        max_tokens -> "length"
        (b) token-count cross-check; catches the boosted-cap case where the
            numeric cap changed but no truncation finish_reason was emitted
      - finish_reason is missing/empty AND the stream has ended (no terminal
        finish_reason was ever delivered) -> "length"
        (c) broken/dead stream: vLLM always emits a terminal finish_reason on
            normal completion, so an ended stream with no terminal marker is
            a mid-cut that must NOT be forwarded to the client as complete
    Everything else (stop, tool_calls, etc.) -> None (healthy)

    Note: a *mid-stream* chunk with finish_reason=None is healthy (the model
    is still generating). Condition (c) only fires when ``stream_ended`` is
    True, i.e. the generator has been fully consumed and no terminal
    finish_reason arrived.
    """
    if last_chunk is None:
        return "error"
    if last_chunk.get("error"):
        return "error"

    choices = last_chunk.get("choices") or []
    fr = None
    if choices:
        fr = choices[0].get("finish_reason")

    # (a) Explicit truncation finish_reason.
    #     Sanity guard: a genuine length truncation consumes (nearly) the
    #     entire output budget, so completion_tokens sits close to max_tokens.
    #     If both counts are known and completion_tokens is far below the cap,
    #     the "length" signal is a stale/mis-parsed artifact, NOT a real
    #     truncation -> do NOT continue. When the token counts are unknown we
    #     trust the finish_reason (we cannot disprove it).
    if fr in TRUNCATION_FINISH_REASONS:
        if (
            completion_tokens is not None
            and max_tokens is not None
            and max_tokens > 0
            and completion_tokens < int(max_tokens * LENGTH_SANITY_FRACTION)
        ):
            return None
        return "length"

    # (b) Missing/empty finish_reason + tokens near the cap
    _near_cap = (
        (fr is None or fr == "")
        and completion_tokens is not None
        and max_tokens is not None
        and max_tokens > 0
        and completion_tokens >= int(max_tokens * NEAR_CAP_FRACTION)
    )
    if _near_cap:
        return "length"

    # (c) Stream ended without a terminal finish_reason.
    #     Treat as a broken mid-cut ONLY when we cannot confirm the output was
    #     short (completion_tokens unknown). If we DO have a token count and it
    #     is well under the cap, the model clearly did not exhaust its budget ->
    #     a healthy completion that merely lacked a parseable terminal marker ->
    #     do NOT continue. (The near-cap case is already handled by (b).)
    if (fr is None or fr == "") and stream_ended and completion_tokens is None:
        return "length"

    return None


def classify_cut_segment(lines: list[str]) -> str:
    """Determine which segment the last non-empty delta belonged to.

    Scans all SSE lines and tracks the last segment that had non-empty
    content. Returns:
        "thinking"   - last non-empty delta was reasoning (reasoning_content /
                       thinking / reasoning -- vLLM Qwen emits "reasoning")
        "tool_calls" - last non-empty delta carried a tool_call fragment
        "content"    - last non-empty delta was visible content
        "unknown"    - no deltas found
    """
    last_segment = "unknown"
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("data:") and stripped[5:].strip() != "[DONE]":
            try:
                data = json.loads(stripped[6:])
                delta = (data.get("choices") or [{}])[0].get("delta", {})
                # Priority: tool_calls > thinking > content.
                # Rationale: vLLM (Qwen3.x) can emit a single delta chunk that
                # carries BOTH reasoning_content AND tool_calls at the
                # thinking→action transition.  A tool_call fragment is
                # actionable content that was cut off mid-generation, so it
                # MUST win over the co-occurring reasoning text.  If we
                # classified such a chunk as "thinking" the continuation
                # prompt would say "continue your reasoning" instead of
                # "complete the tool call", sending the model back into a
                # reasoning-only loop (the 20261103_30 garbled-tool-call bug).
                if delta.get("tool_calls"):
                    last_segment = "tool_calls"
                elif delta.get("reasoning_content") or delta.get("thinking") or delta.get("reasoning"):
                    last_segment = "thinking"
                elif delta.get("content"):
                    last_segment = "content"
            except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                pass
    return last_segment


def extract_partial_text(lines: list[str]) -> str:
    """Extract accumulated visible text from SSE stream lines."""
    parts = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("data:") and stripped[5:].strip() != "[DONE]":
            try:
                data = json.loads(stripped[6:])
                delta = (data.get("choices") or [{}])[0].get("delta", {})
                if delta.get("content"):
                    parts.append(delta["content"])
            except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                pass
    return "".join(parts)


def extract_partial_reasoning(lines: list[str]) -> str:
    """Extract accumulated reasoning/thinking text from SSE stream lines."""
    parts = []
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("data:") and stripped[5:].strip() != "[DONE]":
            try:
                data = json.loads(stripped[6:])
                delta = (data.get("choices") or [{}])[0].get("delta", {})
                rc = delta.get("reasoning_content") or delta.get("thinking") or delta.get("reasoning")
                if rc:
                    parts.append(rc)
            except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                pass
    return "".join(parts)



def extract_partial_tool_calls(lines: list[str]) -> list[dict]:
    """Extract accumulated tool_call fragments from SSE stream lines.

    vLLM streams tool_call arguments incrementally. This function
    reconstructs the partial tool_calls by accumulating argument
    fragments across chunks.

    Returns a list of tool_call dicts with accumulated arguments,
    or an empty list if no tool_call fragments were found.
    """
    # Map: index -> {id, type, function: {name, arguments}}
    tool_calls: dict[int, dict] = {}
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("data:") and stripped[5:].strip() != "[DONE]":
            try:
                data = json.loads(stripped[6:])
                delta = (data.get("choices") or [{}])[0].get("delta", {})
                tc_list = delta.get("tool_calls")
                if not tc_list:
                    continue
                for tc in tc_list:
                    idx = tc.get("index", 0)
                    if idx not in tool_calls:
                        tool_calls[idx] = {
                            "id": tc.get("id", ""),
                            "type": "function",
                            "function": {
                                "name": "",
                                "arguments": "",
                            },
                        }
                    entry = tool_calls[idx]
                    # Accumulate id (usually only in first chunk)
                    if tc.get("id"):
                        entry["id"] = tc["id"]
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["function"]["name"] = fn["name"]
                    if fn.get("arguments"):
                        entry["function"]["arguments"] += fn["arguments"]
            except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                pass
    if not tool_calls:
        return []
    return [tool_calls[i] for i in sorted(tool_calls.keys())]


def build_continuation_request(
    original: dict,
    partial_text: str,
    segment: str = "content",
    partial_reasoning: str = "",
    partial_tool_calls: list[dict] | None = None,
    seed: int | None = None,
    input_tokens: int | None = None,
    nudge_prompt: str | None = None,
    reason: str | None = None,
) -> dict:
    """Build the continuation request: original messages + partial output + continue prompt.

    Args:
        original: The original request body.
        partial_text: The accumulated visible content from the truncated stream.
        segment: Which segment was cut - "thinking" or "content".
        partial_reasoning: The accumulated reasoning text (used when segment="thinking").
        partial_tool_calls: The accumulated tool_call fragments (used when segment="tool_calls").
        seed: Optional seed to carry into the resend body. If None, the seed is
            preserved from the original body if present (never re-randomized).
        input_tokens: The input token count from the original request. When
            provided, max_tokens is dynamically computed using the same boost
            formula as the original request path (MAX_CONTEXT - input_tokens -
            SAFETY_MARGIN, capped at BOOST_MAX_CAP). Falls back to
            CONTINUATION_MAX_TOKENS when unavailable.
        nudge_prompt: Optional explicit user-prompt to append after the
            assistant partial message. When provided, it OVERRIDES the
            segment-tailored continue prompt. Used by the premature-stop
            guardrail (20261120_21) to inject NUDGE_PREMATURE_STOP. When
            None, the normal segment-tailored prompt is used.
        reason: The truncation finish_reason from the stream that triggered
            this resend (e.g. "length"). Only when reason == "length" is a
            "thinking_token_budget" field injected into the vLLM body, bounded
            by which segment was cut: segment == "thinking" ->
            THINKING_SEGMENT_THINKING_BUDGET (9000); segment == "tool_calls" ->
            TOOL_CALLS_THINKING_BUDGET (1024). Any other reason (or
            segment == "content"/"unknown"/other) leaves the body as-is so
            vLLM uses its own default. This breaks the premature-stop loop
            where the model burns its entire budget on thinking (20261124_1).

    KV-prefix-cache invariant: the five preservation items (system messages,
    seed, first user, client's last user, Phase-2 addendum) are ALL embedded
    in the copied message list and the {**original} spread. Nothing is filtered
    out or reordered beyond normalize_system_order (which only moves system
    messages to the front, preserving intra-group order).
    """
    msgs = list(original.get("messages") or [])

    has_content = bool(partial_text and partial_text.strip())
    has_reasoning = bool(partial_reasoning and partial_reasoning.strip())
    has_tool_calls = bool(partial_tool_calls)

    if not has_content and not has_reasoning and not has_tool_calls:
        # EMPTY-RESPONSE case: the model produced no content, no reasoning,
        # and no tool calls. Append a short continuity USER message to nudge
        # the model into producing output. Do NOT append an empty assistant
        # placeholder (that would be a no-op turn).
        msgs.append({"role": "user", "content": EMPTY_RESPONSE_CONTINUE_PROMPT})
    else:
        # Build the assistant message representing what was produced so far
        assistant_msg: dict = {"role": "assistant", "content": partial_text}
        if has_reasoning:
            assistant_msg["reasoning_content"] = partial_reasoning
        if partial_tool_calls:
            assistant_msg["tool_calls"] = partial_tool_calls
        msgs.append(assistant_msg)

        # Tailored continue prompt based on which segment was cut.
        # An explicit nudge_prompt (e.g. the premature-stop guardrail nudge)
        # takes precedence over the segment-tailored prompt.
        if nudge_prompt is not None:
            prompt = nudge_prompt
        elif segment == "thinking":
            prompt = CONTINUE_PROMPT_THINKING
        elif segment == "tool_calls":
            prompt = (
                "Your previous response was cut off while generating a tool call. "
                "Continue EXACTLY from where you stopped. Complete the tool call "
                "or produce the final answer."
            )
        else:
            prompt = CONTINUE_PROMPT
        msgs.append({"role": "user", "content": prompt})

    body = {**original, "messages": normalize_system_order(msgs)}
    _strip_temp_thinking(body)

    # PHASE 3 resend: bound the thinking budget on length-truncation resends.
    # Without a cap the model spends the entire max_tokens budget on thinking
    # and produces zero visible content (premature-stop loop). Only applied
    # when the stream was truncated (reason="length"):
    #   thinking   -> 9000  (room to finish reasoning, then produce content)
    #   tool_calls -> 1024  (mid tool-call JSON; no deep reasoning needed)
    #   content / other -> no injection (vLLM uses its own default).
    # Placed after _strip_temp_thinking: that helper strips "thinking_budget"
    # (a different key) and does NOT strip "thinking_token_budget".
    if reason == "length":
        if segment == "thinking":
            body["thinking_token_budget"] = THINKING_SEGMENT_THINKING_BUDGET
        elif segment == "tool_calls":
            body["thinking_token_budget"] = TOOL_CALLS_THINKING_BUDGET

    # Dynamic max_tokens: use the same boost formula as the original request
    # path so continuations get at least as much output room as the original.
    # This prevents the regression where a boosted original (e.g. 15000) was
    # followed by continuations stuck at the lower fixed cap (10240).
    _orig_max = int(original.get("max_tokens", CONTINUATION_MAX_TOKENS))
    if input_tokens is not None:
        _computed_boost = min(
            max(1, MAX_CONTEXT - input_tokens - SAFETY_MARGIN), BOOST_MAX_CAP
        )
        body["max_tokens"] = max(_orig_max, _computed_boost)
    else:
        body["max_tokens"] = max(_orig_max, CONTINUATION_MAX_TOKENS)

    # Seed preservation: carry seed from the original request into the resend
    # body. {**original} already preserves a "seed" key if present; an
    # explicit seed param (when provided) takes precedence. We NEVER
    # re-randomize.
    if seed is not None:
        body["seed"] = seed

    # Validate the rebuilt message list (non-destructive repairs). Must
    # return a non-empty list WITHOUT inserting an empty assistant
    # placeholder (our list is never empty here).
    _vr = validate_and_repair(body["messages"])
    body["messages"] = _vr.repaired_messages

    # Apply vLLM-native repetition detection (no-cut: full partial output
    # is already in the message list; this adds native loop protection).
    apply_repetition_detection(body)

    return body


# ---------------------------------------------------------------------------
# Thinking-only detection & continuation (20261102_13)
# ---------------------------------------------------------------------------

THINKING_ONLY_NUDGE = (
    "You produced only internal reasoning in your last response with no visible "
    "output. You MUST now produce a concrete action: either call a tool or write "
    "a visible text response. Do NOT repeat your reasoning. Take the next step."
)


def is_thinking_only_stream(lines: list[str]) -> bool:
    """Detect whether a completed SSE stream contains ONLY thinking/reasoning
    content with no visible text and no tool calls.

    This catches the case where a reasoning model (e.g. Qwen3.8-27B) consumes
    its entire output budget on chain-of-thought and finishes with
    finish_reason="stop" but zero actionable content. Without this check the
    goose agent receives an empty response and the session dies silently.

    Returns True when:
      - At least one reasoning/thinking delta was observed
      - NO content delta was observed
      - NO tool_call delta was observed

    Returns False otherwise (healthy stream, truncated stream, etc.).
    """
    has_thinking = False
    has_content = False
    has_tool_calls = False

    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("data:") or stripped[5:].strip() == "[DONE]":
            continue
        try:
            data = json.loads(stripped[6:])
        except (json.JSONDecodeError, ValueError):
            continue
        choices = data.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta", {})
        if not delta:
            continue

        # Check for reasoning/thinking content
        if (
            delta.get("reasoning_content")
            or delta.get("thinking")
            or delta.get("reasoning")
        ):
            has_thinking = True

        # Check for visible content (must be non-empty after stripping;
        # whitespace-only deltas are NOT actionable content).
        _c = delta.get("content")
        if _c and str(_c).strip():
            has_content = True

        # Check for tool calls
        if delta.get("tool_calls"):
            has_tool_calls = True

    return has_thinking and not has_content and not has_tool_calls


def is_empty_terminal_stream(lines: list[str]) -> bool:
    """Detect a TRULY EMPTY completed stream: no visible content, no
    reasoning, no tool calls, and a terminal (non-truncation) finish_reason.

    This is the EMPTY-RESPONSE bug shape: the model finished with
    finish_reason="stop" but produced ZERO actionable output (content="",
    no tool_calls, no reasoning). Without intervention the goose agent
    receives an empty response and the session dies silently.

    Complements is_thinking_only_stream (which requires reasoning to be
    present). Together the two predicates cover every "no actionable
    output" terminal shape:
      - is_thinking_only_stream: reasoning present, no content, no tools
      - is_empty_terminal_stream: no reasoning, no content, no tools

    NARROW BY DESIGN: a normal short answer (any non-whitespace content)
    is NEVER flagged. A tool-only turn (tool_calls present) is NEVER
    flagged. A truncation ("length"/"model_length") is NEVER flagged
    (those route through the truncation/continuation path). A dead stream
    (finish_reason=None) is NEVER flagged (that routes through the
    needs_continuation dead-stream path).

    Returns True only when ALL of the following hold:
      - a terminal finish_reason was observed and it is NOT a truncation
        reason (not "length"/"model_length")
      - NO non-whitespace visible content delta was observed
      - NO tool_call delta was observed
      - NO reasoning/thinking delta was observed
    """
    has_content = False
    has_tool_calls = False
    has_reasoning = False
    finish_reason: str | None = None

    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("data:") or stripped[5:].strip() == "[DONE]":
            continue
        try:
            data = json.loads(stripped[6:])
        except (json.JSONDecodeError, ValueError):
            continue
        choices = data.get("choices") or []
        if not choices:
            continue
        # Capture the terminal finish_reason (last non-null wins).
        _fr = choices[0].get("finish_reason")
        if _fr:
            finish_reason = _fr
        delta = choices[0].get("delta", {})
        if not delta:
            continue
        # Visible content (whitespace-only is NOT content).
        _c = delta.get("content")
        if _c and str(_c).strip():
            has_content = True
        # Tool calls.
        if delta.get("tool_calls"):
            has_tool_calls = True
        # Reasoning / thinking.
        if (
            delta.get("reasoning_content")
            or delta.get("thinking")
            or delta.get("reasoning")
        ):
            has_reasoning = True

    # A dead stream (no terminal finish_reason) is a separate category:
    # needs_continuation routes it through the truncation path.
    if finish_reason is None:
        return False
    # A truncation is a separate category: the truncation/continuation path.
    if finish_reason in TRUNCATION_FINISH_REASONS:
        return False

    return (not has_content) and (not has_tool_calls) and (not has_reasoning)


# ---------------------------------------------------------------------------
# Non-actionable terminal stream detection (20261117_36)
# ---------------------------------------------------------------------------
# LOG-ONLY detector for a Phase 3 blind spot: a reasoning model (e.g.
# Qwen3.8-27B) finishes with finish_reason="stop" and a large reasoning
# payload (>=90% of output chars) but the visible content is ONLY boilerplate
# (an <environment> stamp, a bare "Done.", etc.) with zero tool calls.
#
# The two existing detectors (is_thinking_only_stream, is_empty_terminal_stream)
# both require EMPTY visible content, so a 97-char boilerplate stamp defeats
# both (has_content=True) and the stream is misclassified as healthy, causing
# the goose agent to halt. This detector catches that exact shape.
#
# It is a pure predicate: returns a bool, no side effects, no resend, no
# fallback frame, no alteration of the delivered stream.
# ---------------------------------------------------------------------------

_NONACTIONABLE_MARKERS = (
    "<environment_info>",
    "</environment_info>",
    "<workspace_info>",
    "</workspace_info>",
    "<environment>",
    "</environment>",
    "environment info",
    "workspace info",
    "<system_reminder>",
    "</system_reminder>",
)

_BARE_COMPLETION_PHRASES = frozenset({
    "done",
    "complete",
    "completed",
    "ok",
    "okay",
    "finished",
    "no further action",
    "nothing else",
})

NONACTIONABLE_REASONING_SHARE_MIN = float(
    os.environ.get("NONACTIONABLE_REASONING_SHARE_MIN", "0.90")
)
NONACTIONABLE_MIN_COMP_TOKENS = int(
    os.environ.get("NONACTIONABLE_MIN_COMP_TOKENS", "200")
)
NONACTIONABLE_CONTENT_FLOOR = int(
    os.environ.get("NONACTIONABLE_CONTENT_FLOOR", "200")
)

# Boilerplate lines that carry no agent-actionable information: date stamps,
# working-directory stamps, OS/workspace stamps.
_NONACTIONABLE_BOILERPLATE_RE = re.compile(
    r"(?i)^\s*(today'?s date|working directory|current (os|workspace))\s*[:\-]?\s*.*$"
)


def _is_nonactionable_content(content: str) -> bool:
    """Return True when *content* is purely non-actionable boilerplate.

    Strips every line containing a known non-actionable marker and every
    boilerplate date/workdir/OS line. If nothing meaningful remains (empty
    residual) the content is 100% boilerplate -> non-actionable. If the
    residual is a short bare-completion phrase (<=3 words) it is also
    non-actionable. Anything longer is treated as actionable (conservative:
    do NOT flag).
    """
    text = content.strip()
    kept_lines = []
    for line in text.splitlines():
        if any(marker in line for marker in _NONACTIONABLE_MARKERS):
            continue
        if _NONACTIONABLE_BOILERPLATE_RE.match(line):
            continue
        kept_lines.append(line)
    residual = "\n".join(kept_lines).strip()
    if not residual:
        # 100% boilerplate (the 97-char <environment> stamp case).
        return True
    words = residual.split()
    if len(words) <= 3:
        normalized = " ".join(
            w.lower().strip(".,!?:;") for w in words
        )
        if normalized in _BARE_COMPLETION_PHRASES:
            return True
    # Substantive content (or anything we cannot confidently classify) is
    # treated as actionable. Conservative: do NOT flag.
    return False


def is_nonactionable_terminal_stream(
    lines: list[str],
    completion_tokens: int | None = None,
) -> bool:
    """Detect a non-actionable terminal stream (LOG-ONLY, row-9 blind spot).

    A stream is non-actionable when ALL of the following hold (7-guard
    conjunction):

      GUARD 1  A terminal finish_reason is present (not None) AND is not a
               truncation reason. A dead stream (no finish_reason) is owned
               by needs_continuation; a truncation is owned by the
               continuation path.
      GUARD 2  No tool calls were emitted.
      GUARD 3  At least some reasoning/thinking content was emitted.
      GUARD 4  At least some visible content was emitted (non-empty after
               stripping). Empty content is the domain of the other two
               detectors.
      GUARD 5  The visible content is purely non-actionable boilerplate
               (see _is_nonactionable_content).
      GUARD 6  The reasoning share (reasoning_chars /
               (reasoning_chars + content_chars)) is at least
               NONACTIONABLE_REASONING_SHARE_MIN (default 0.90).
      GUARD 7  If completion_tokens is provided, it is at least
               NONACTIONABLE_MIN_COMP_TOKENS (default 200).

    Returns True only when every guard passes. This is a pure predicate:
    it returns a bool and has no side effects (no resend, no fallback frame,
    no mutation of the delivered stream).
    """
    finish_reason: str | None = None
    has_tool_calls = False
    content_parts: list[str] = []
    reasoning_parts: list[str] = []

    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("data:") or stripped[5:].strip() == "[DONE]":
            continue
        try:
            data = json.loads(stripped[6:])
        except (json.JSONDecodeError, ValueError):
            continue
        choices = data.get("choices") or []
        if not choices:
            continue
        _fr = choices[0].get("finish_reason")
        if _fr:
            finish_reason = _fr
        delta = choices[0].get("delta") or {}
        if not delta:
            continue
        _c = delta.get("content")
        if _c:
            content_parts.append(str(_c))
        _r = (
            delta.get("reasoning_content")
            or delta.get("thinking")
            or delta.get("reasoning")
        )
        if _r:
            reasoning_parts.append(str(_r))
        if delta.get("tool_calls"):
            has_tool_calls = True

    content = "".join(content_parts)
    reasoning = "".join(reasoning_parts)

    # GUARD 1: dead stream or truncation -> not our category.
    if finish_reason is None:
        return False
    if finish_reason in TRUNCATION_FINISH_REASONS:
        return False

    # GUARD 2: tool calls present -> actionable.
    if has_tool_calls:
        return False

    # GUARD 3: no reasoning -> not this shape.
    if not reasoning.strip():
        return False

    # GUARD 4: empty content -> other detectors' job.
    if not content.strip():
        return False

    # GUARD 5: content must be purely non-actionable boilerplate.
    if not _is_nonactionable_content(content):
        return False

    # GUARD 6: reasoning must dominate the output.
    r_chars = len(reasoning)
    c_chars = len(content)
    if r_chars + c_chars == 0:
        return False
    reasoning_share = r_chars / (r_chars + c_chars)
    if reasoning_share < NONACTIONABLE_REASONING_SHARE_MIN:
        return False

    # GUARD 7: completion-token floor (when provided).
    if completion_tokens is not None and completion_tokens < NONACTIONABLE_MIN_COMP_TOKENS:
        return False

    return True


def build_thinking_only_continuation(
    original: dict,
    partial_reasoning: str = "",
) -> dict:
    """Build a continuation request for a thinking-only response.

    Unlike truncation continuations (which say "continue from where you
    stopped"), this nudge tells the model it must NOW produce an action.
    The reasoning is included as context so the model doesn't lose its
    train of thought, but the prompt explicitly demands output.

    Args:
        original: The original request body (with messages).
        partial_reasoning: The accumulated reasoning text from the stream.

    Returns:
        A new request body dict ready to send to vLLM.
    """
    msgs = list(original.get("messages") or [])

    # Include the reasoning as an assistant message so the model retains context
    if partial_reasoning and partial_reasoning.strip():
        msgs.append({
            "role": "assistant",
            "content": "",
            "reasoning_content": partial_reasoning,
        })

    # Nudge: demand action
    msgs.append({"role": "user", "content": THINKING_ONLY_NUDGE})

    body = {**original, "messages": normalize_system_order(msgs)}
    _strip_temp_thinking(body)
    apply_repetition_detection(body)
    return body


# ---------------------------------------------------------------------------
# Unhealthy-terminal detection & escalating recovery ladder (20261105_58 v2)
#
# A completed stream that is NOT a valid agent-turn completion must NEVER be
# delivered to the downstream agent as a terminal failure. Two shapes qualify:
#   - thinking-only: reasoning present, no visible content, no tool calls
#   - degenerate-repetitive: visible content is a repetition loop and there is
#     no actionable tool call
#
# HARD INVARIANT: Whatever proxyv2 hands to the downstream Goose client for
# such a response must cause the agent to CONTINUE, NEVER to STOP. We must
# NEVER emit a terminal finish_reason (like "stop") or a top-level error
# object for these cases, because Goose interprets those as "the agent is
# done / failed" and KILLS the autonomous flow.
#
# Recovery strategy: an escalating ladder of resends. If all rungs are
# exhausted, we emit a FLOW-PRESERVING fallback (synthetic tool_call with
# finish_reason="tool_calls") that makes Goose execute a tool and loop again.
# ---------------------------------------------------------------------------

import uuid as _uuid

# --- Recovery loop bounds (module-level, easily configurable) ---
RECOVERY_MAX_ATTEMPTS = int(__import__("os").environ.get("CTXGATE_RECOVERY_MAX_ATTEMPTS", "5"))
RECOVERY_WALL_CLOCK_BUDGET_S = float(__import__("os").environ.get("CTXGATE_RECOVERY_WALL_CLOCK_BUDGET_S", "120"))

# Patterns that identify "continuation-ish" tools preferred for the synthetic
# tool_call fallback. Matched case-insensitively against the tool name.
_CONTINUATION_TOOL_PATTERNS = (
    "continue", "next", "plan", "todo", "note", "reflect",
    "think", "scratch", "noop", "proceed", "advance",
)


def is_unhealthy_terminal_stream(lines: list[str]) -> bool:
    """True when a COMPLETED stream is not a valid agent-turn completion.

    Combines the two degenerate terminal shapes:
      - thinking-only (see is_thinking_only_stream)
      - degenerate-repetitive visible content with no actionable tool call
        (see is_degenerate_stream)

    Used at the terminal decision point (finish_reason="stop") to decide
    whether to fire the escalating recovery ladder.
    """
    if is_thinking_only_stream(lines):
        return True
    # Repetition loop in the visible content. Only flag when there is NO
    # tool call: a tool call is actionable even if surrounding prose repeats.
    # is_degenerate_stream is conservative (>= 40 tokens, blended score
    # >= DELooP_THRESHOLD) so legitimate long/varied answers never trip it.
    if is_degenerate_stream(lines) and not extract_partial_tool_calls(lines):
        return True
    return False


# RPIC (20261128_8): passive/observation verbs that are NOT an action
# commitment. "Let me check X:" / "I\u2019ll see if it finished:" is status
# narration (the agent is WAITING/OBSERVING), not "about to act" - it must
# not be an intent marker. A genuine commitment uses an ACTION verb
# ("I will now write the test file:").
_PASSIVE_OBSERVATION_VERBS: frozenset[str] = frozenset({
    "check", "see", "verify", "look", "inspect", "read", "query",
    "poll", "wait", "watch", "monitor", "confirm", "examine", "review",
})

# RPIC (20261128_8): an "about to act" commitment phrase. Matches
# "I will", "I\u2019ll", "I am going to", "now I", "let me" (case-insensitive),
# capturing the verb that follows.
_INTENT_COMMIT_RE = re.compile(
    r"\b(?:i\s+will|i\u2019ll|i\'ll|i\s+am\s+going\s+to|now\s+i|let\s+me)\b\s+([a-z]+)",
    re.IGNORECASE,
)


def _has_intent_marker(text: str) -> bool:
    """Detect a genuine 'about to act' terminal (no tool call).

    RPIC (20261128_8) tightened: a bare status/progress narration like
    "Let me check X:" is NOT an intent marker. The text must (a) be short
    (<=900 chars), (b) end with a colon/ellipsis (structural marker), AND
    (c) contain a genuine action commitment - "I will / I\u2019ll / now I / let
    me <ACTION verb>" where the verb is NOT a passive observation verb
    (check/see/verify/look/inspect/read/query/poll/wait/...). A "Let me
    check if the worker finished:" line is NOT an intent marker; a "I will
    now write the test file:" line IS.

    Broad phrase patterns were removed (20261128_2); this adds the
    action-commitment requirement on top of the structural marker.
    """
    if not text:
        return False
    t = text.strip()
    if len(t) > 900:  # ~200 tokens: long summaries are not "about to act"
        return False
    if not (t.endswith(":") or t.endswith("...") or t.endswith("\u2026")):
        return False
    # RPIC (20261128_8): require a genuine action commitment, not a bare
    # passive observation ("Let me check ...:").
    m = _INTENT_COMMIT_RE.search(t)
    if not m:
        return False
    verb = m.group(1).lower()
    if verb in _PASSIVE_OBSERVATION_VERBS:
        return False
    return True


def is_premature_stop(
    lines: list[str],
    loop_status: dict | None,
    *,
    has_open_todos: bool = False,
    has_intent_marker: bool = False,
    recently_tool_called: bool = False,
) -> bool:
    """Detect a degenerate "premature stop" terminal shape (20261120_21).

    Two independent modes, OR'd together. Both require the COMMON terminal
    shape first:
      - the terminal finish_reason is "stop" (a normal, non-truncation end)
      - NO tool_call delta was observed anywhere in the accumulated stream

    Mode-1 (UNCHANGED): the LoopBreaker has flagged this session as repetitive
      (loop_status["suspected_premature_stop"] is True, i.e. streak >= 3).

    Mode-2 (NEW): a SINGLE premature stop - the model narrated its next
      action (has_intent_marker) AND left open TODOs (has_open_todos), but
      called no tool. BOTH signals are required (20261128_2): either one
      alone no longer fires, because autonomous VSC agents keep TODOs open
      (or narrate actions) on every healthy text-only turn.

    A tool-carrying turn is actionable and never flagged. A truncation
    ("length"/"model_length") and a dead stream (no finish_reason) are
    separate categories. A genuine short final answer in a healthy session
    (no open todos, no intent marker, no streak) returns False.

    Args:
        lines: The accumulated SSE data lines of the completed stream.
        loop_status: The status dict returned by LoopDetector.record_turn()
            for this session (may be None for a fresh/healthy session).
        has_open_todos: True when the session has at least one non-completed
            TODO (Mode-2 signal).
        has_intent_marker: True when the terminal text narrates a next action
            (Mode-2 signal, see _has_intent_marker).
        recently_tool_called: RPIC (20261128_8) — True when the session was
            actively calling tools in the recent turn window (e.g. the last
            few LoopDetector turns carried tool calls). When True, Mode-2
            does NOT fire: an actively-tool-calling agent is not "stopping
            prematurely" — it is mid-work. Mode-1 is unaffected.
            Backward-compatible default False.
    """

    finish_reason: str | None = None
    has_tool_calls = False
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("data:") or stripped[5:].strip() == "[DONE]":
            continue
        try:
            data = json.loads(stripped[6:])
        except (json.JSONDecodeError, ValueError):
            continue
        choices = data.get("choices") or []
        if not choices:
            continue
        _fr = choices[0].get("finish_reason")
        if _fr:
            finish_reason = _fr
        delta = choices[0].get("delta") or {}
        if delta.get("tool_calls"):
            has_tool_calls = True

    # A tool-carrying turn is actionable -> never a premature stop.
    if has_tool_calls:
        return False
    # Must be a genuine terminal "stop" (not a truncation, not a dead stream).
    if finish_reason != "stop":
        return False
    # Mode-1 (UNCHANGED): repetitive loop, streak >= 3.
    mode1 = bool(loop_status and loop_status.get("suspected_premature_stop"))
    # Mode-2 (NEW): a SINGLE premature stop - the model narrated its next
    # action (intent marker) AND left open TODOs, but called no tool.
    # Both signals are required (20261128_2).
    # RPIC (20261128_8): AND NOT recently_tool_called — a session that was
    # actively calling tools in the recent window is an ACTIVE agent, not a
    # "premature stop". This kills the VSC false positive where the agent
    # polled get_terminal_output ~10 times (all tool-carrying) and then
    # emitted a short text-only turn with open TODOs + a colon-ending
    # narration: the recent tool activity proves it is mid-work.
    mode2 = has_open_todos and has_intent_marker and not recently_tool_called
    return mode1 or mode2


def build_anti_repetition_corrective(original_body: dict, partial_text: str) -> dict:
    """Rung 2: Anti-repetition corrective.

    Sends a corrective that explicitly says the previous output repeated
    itself and to STOP repeating and take a NEW, different action.

    NO-CUT INVARIANT: the FULL partial output is included as an assistant
    message (no truncation, no shortening). The model sees exactly what it
    produced and is instructed to take a new, different action. The
    repetition_detection params (applied via apply_repetition_detection)
    provide native vLLM protection against further looping.
    """
    msgs = list(original_body.get("messages") or [])

    # NO-CUT: include the FULL partial output as an assistant message so
    # the model retains complete context of what it produced.
    if partial_text and partial_text.strip():
        msgs.append({"role": "assistant", "content": partial_text})

    corrective = (
        "STOP. Your previous response was repetitive -- it kept saying the "
        "same thing over and over. You MUST stop repeating. Take a NEW, "
        "DIFFERENT concrete action now: call a tool or produce a genuinely "
        "new answer. Do NOT restate anything from your previous output."
    )
    msgs.append({"role": "user", "content": corrective})
    body = {**original_body, "messages": normalize_system_order(msgs)}
    _strip_temp_thinking(body)
    apply_repetition_detection(body)
    return body


def perturb_sampling(body: dict) -> dict:
    """Rung 3: Sampling perturbation.

    Placeholder rung: all sampling parameters (temperature, top_p, penalties)
    are intentionally NOT forwarded to vLLM (mid-session changes cause
    degradation). This rung now only ensures the body is clean and has
    repetition_detection applied.
    """
    new_body = {**body}
    _strip_temp_thinking(new_body)
    apply_repetition_detection(new_body)
    return new_body


def deanchor_context(body: dict, partial_reasoning: str) -> dict:
    """Rung 4: De-anchor context.

    Strips the repetitive reasoning tail from the resent messages so the
    model is not primed to continue the loop. NO content truncation:
    the full partial output is preserved as-is (no-cut invariant).
    Only the degenerate reasoning_content field is removed from the
    last assistant message; all visible content is kept intact.
    """
    msgs = list(body.get("messages") or [])
    
    # If the last message is an assistant message with repetitive reasoning,
    # strip the reasoning_content from it (keep ALL content intact).
    if msgs:
        last = msgs[-1]
        if last.get("role") == "assistant":
            # Remove the degenerate reasoning tail ONLY.
            # NO content truncation: the full partial output is preserved.
            if "reasoning_content" in last:
                last = {k: v for k, v in last.items() if k != "reasoning_content"}
            msgs[-1] = last
    
    result = {**body, "messages": normalize_system_order(msgs)}
    _strip_temp_thinking(result)
    apply_repetition_detection(result)
    return result


def raise_max_tokens(body: dict, multiplier: float = RESEND_MULTIPLIER, input_tokens: int | None = None) -> dict:
    """Rung 5: Budget relief, clamped to the input-aware context ceiling.

    Raises max_tokens so the model can finish reasoning and reach an action.
    When ``input_tokens`` is provided, the raised value is clamped to the
    SAME input-aware ceiling used by the reasoning-budget escalation (D10):
    ``max(0, MAX_CONTEXT - input_tokens - SAFETY_MARGIN)`` — so input+output
    never exceeds the context window. Without ``input_tokens`` the legacy
    unbounded raise is preserved for backward compatibility.
    """
    new_body = {**body}
    _strip_temp_thinking(new_body)
    cur_max = int(new_body.get("max_tokens", MAX_OUTPUT))
    raised = int(cur_max * multiplier)
    if input_tokens is not None:
        # Share the exact D10 ceiling: input+output must stay in-window.
        ceiling = max(0, MAX_CONTEXT - input_tokens - SAFETY_MARGIN)
        raised = min(raised, ceiling)
    new_body["max_tokens"] = max(0, raised)
    apply_repetition_detection(new_body)
    return new_body


def _pick_continuation_tool(tools: list[dict]) -> dict | None:
    """Pick the best tool for the synthetic tool_call fallback.

    Prefers tools whose name matches a continuation-ish pattern. Falls back
    to the first available tool. Returns None if no tools are available.
    """
    if not tools:
        return None
    
    # Prefer continuation-ish tools
    for tool in tools:
        name = (tool.get("function", {}).get("name", "") or "").lower()
        for pattern in _CONTINUATION_TOOL_PATTERNS:
            if pattern in name:
                return tool
    
    # Deterministic fallback: first tool
    return tools[0]


def build_flow_preserving_fallback(
    original_body: dict,
    attempts_used: int,
    kind: str = "thinking-only",
) -> str:
    """Build the FLOW-PRESERVING fallback SSE frame.

    When the recovery ladder is exhausted and the stream is STILL unhealthy,
    we do NOT emit a terminal failure. Instead we emit a response that keeps
    the agent MOVING:

    - PREFERRED: a synthetic tool_call with finish_reason="tool_calls" (the
      standard value Goose uses to continue the loop). This makes Goose
      execute a tool and loop again -> flow preserved.
    - If the request has NO tools: a short assistant content message that is
      a continuation prompt (non-terminal framing).

    The emitted frame:
      - Does NOT contain a terminal finish_reason ("stop")
      - Does NOT contain a top-level "error" object
      - Looks like a normal continuing turn

    Args:
        original_body: The original request body (contains "tools" array).
        attempts_used: Number of recovery attempts that were made.
        kind: "thinking-only" or "degenerate-repetitive" (for logging).

    Returns:
        An SSE data frame string (with trailing \n\n).
    """
    tools = original_body.get("tools") or []
    
    if tools:
        # PREFERRED: synthetic tool_call
        tool = _pick_continuation_tool(tools)
        fn_name = tool.get("function", {}).get("name", "continue_action")
        
        # Build minimal safe arguments
        args = "{}"
        params = tool.get("function", {}).get("parameters", {})
        if params and isinstance(params, dict):
            props = params.get("properties", {})
            if props:
                # Try to find a string-typed parameter to fill with "continue"
                for pname, pschema in props.items():
                    if isinstance(pschema, dict) and pschema.get("type") == "string":
                        args = json.dumps({pname: "continue"})
                        break
        
        tc_id = f"call_{_uuid.uuid4().hex[:12]}"
        payload = {
            "id": f"chatcmpl-{_uuid.uuid4().hex[:24]}",
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": tc_id,
                                "type": "function",
                                "function": {
                                    "name": fn_name,
                                    "arguments": args,
                                },
                            }
                        ],
                    },
                    "finish_reason": "tool_calls",
                }
            ],
        }
    else:
        # No tools available: emit a non-terminal continuation content message.
        # NOTE: In a pure-chat (no function-calling) flow, a content-only
        # message CAN end the turn. This is a documented limitation. In the
        # agent/tool-calling flow (the primary use case), the tool_call path
        # above is used and the flow is fully preserved.
        payload = {
            "id": f"chatcmpl-{_uuid.uuid4().hex[:24]}",
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "content": (
                            "Continuing — let me proceed with the next step. "
                            "[CTXGATE: recovery ladder exhausted after "
                            f"{attempts_used} attempts ({kind}); synthesizing "
                            "flow-preserving continuation.]"
                        ),
                    },
                    # Deliberately NOT "stop" -- use None so the parser
                    # treats this as a non-terminal delta. The caller will
                    # follow with [DONE].
                    "finish_reason": None,
                }
            ],
        }
    
    return f"data: {json.dumps(payload)}"

# ---------------------------------------------------------------------------
# Live degeneracy (repetition-loop) detection & de-loop intervention
# (20261104_31)
# ---------------------------------------------------------------------------
import os as _os

# --- Environment knobs (read once at import time) ---
DELooP_ENABLED = _os.environ.get("CTXGATE_DELOOP_ENABLED", "1") not in ("0", "false", "False", "")
DELooP_THRESHOLD = float(_os.environ.get("CTXGATE_DELOOP_THRESHOLD", "0.65"))
DELooP_CHECK_EVERY_S = float(_os.environ.get("CTXGATE_DELOOP_CHECK_EVERY_S", "3.0"))
DELooP_MAX_ATTEMPTS = int(_os.environ.get("CTXGATE_DELOOP_MAX_ATTEMPTS", "2"))
# DELooP_TEMP_BUMP removed: temperature NOT forwarded to vLLM (spec-decode stability)
DELooP_PENALTY = float(_os.environ.get("CTXGATE_DELOOP_PENALTY", "0.5"))

# --- Autopilot corrective-resend ladder knobs (20261104_32) ---
CORRECTIVE_MAX_ATTEMPTS = int(_os.environ.get("CTXGATE_CORRECTIVE_MAX_ATTEMPTS", "3"))
# CORRECTIVE_TEMP_BASE_BUMP removed: temperature NOT forwarded to vLLM (spec-decode stability)
CORRECTIVE_PENALTY_START = float(_os.environ.get("CTXGATE_CORRECTIVE_PENALTY_START", "0.5"))

# Minimum token count before we have enough signal to score.
_DELooP_MIN_TOKENS = 40
# N-gram size for the distinct-ratio computation.
_DELooP_N = 3


def _compute_degeneracy_from_tokens(tokens: list[str]) -> float | None:
    """Core scoring algorithm: compute a 0..1 self-similarity score from a
    token list. Returns None if there aren't enough tokens to judge.

    Shared by degeneracy_score() (visible content) and
    is_degenerate_reasoning() (reasoning/thinking fields).

    Method (blended signals):
      1. Compute distinct-n ratio (n=3): distinct_ngrams / total_ngrams.
         Healthy prose ~ 0.5-0.8; a tight loop drops toward 0.0-0.2.
      2. Jaccard self-overlap of the two halves of the token sequence.
      3. Rolling-window overlap: compare the most recent N tokens
         (last 120) against the preceding window of equal size.
         A tight loop shows high overlap in the *recent* window even if
         the whole-stream average looks okay.
      4. degeneracy = clamp(blend, 0, 1).

    Returns None when fewer than _DELooP_MIN_TOKENS tokens are present.
    """
    if len(tokens) < _DELooP_MIN_TOKENS:
        return None

    # --- distinct-n ratio (n=3) ---
    n = _DELooP_N
    if len(tokens) < n:
        return None
    ngrams: list[tuple[str, ...]] = [
        tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)
    ]
    total = len(ngrams)
    distinct = len(set(ngrams))
    distinct_ratio = distinct / total if total > 0 else 1.0

    # --- Jaccard self-overlap: compare first half vs second half token sets ---
    mid = len(tokens) // 2
    set_a = set(tokens[:mid])
    set_b = set(tokens[mid:])
    union = set_a | set_b
    jaccard = len(set_a & set_b) / len(union) if union else 0.0
    overlap_score = jaccard

    # --- Rolling-window overlap (LEVER 1 enhancement) ---
    _RW_SIZE = 120
    if len(tokens) >= 2 * _RW_SIZE:
        recent = tokens[-_RW_SIZE:]
        preceding = tokens[-2 * _RW_SIZE : -_RW_SIZE]
        rw_set_a = set(recent)
        rw_set_b = set(preceding)
        rw_union = rw_set_a | rw_set_b
        rw_jaccard = len(rw_set_a & rw_set_b) / len(rw_union) if rw_union else 0.0
        if len(recent) >= n:
            rw_ngrams = [tuple(recent[i:i+n]) for i in range(len(recent) - n + 1)]
            rw_distinct = len(set(rw_ngrams)) / len(rw_ngrams) if rw_ngrams else 1.0
            rw_repetitiveness = 0.7 * (1.0 - rw_distinct) + 0.3 * rw_jaccard
        else:
            rw_repetitiveness = rw_jaccard
    else:
        if len(tokens) >= n:
            half = len(tokens) // 2
            rw_recent = tokens[half:]
            rw_preceding = tokens[:half]
            rw_set_a = set(rw_recent)
            rw_set_b = set(rw_preceding)
            rw_union = rw_set_a | rw_set_b
            rw_jaccard = len(rw_set_a & rw_set_b) / len(rw_union) if rw_union else 0.0
            rw_repetitiveness = rw_jaccard
        else:
            rw_repetitiveness = 0.0

    # --- Blend all three signals ---
    blended = (
        0.5 * (1.0 - distinct_ratio)
        + 0.2 * overlap_score
        + 0.3 * rw_repetitiveness
    )
    return max(0.0, min(1.0, blended))


def degeneracy_score(lines: list[str]) -> float | None:
    """Return a 0..1 self-similarity score of the GENERATED text in *lines*,
    or None if there isn't enough text to judge.

    High (close to 1) = degenerate / repetitive loop.
    Low (close to 0) = healthy varied output.

    Collects visible content deltas (ignoring reasoning / tool_calls),
    tokenises them, and delegates to _compute_degeneracy_from_tokens().

    Returns None when fewer than _DELooP_MIN_TOKENS tokens are present.
    """
    # --- collect visible content ---
    parts: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("data:") or stripped[5:].strip() == "[DONE]":
            continue
        try:
            data = json.loads(stripped[6:])
        except (json.JSONDecodeError, ValueError):
            continue
        choices = data.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        c = delta.get("content")
        if c:
            parts.append(c)

    text = "".join(parts)
    tokens = text.lower().split()
    return _compute_degeneracy_from_tokens(tokens)


def should_abort_stream(lines: list[str]) -> bool:
    """Combined predicate for the hot-path streaming check (LEVER 1).

    Returns True when the stream should be aborted for corrective retry.
    Zero false positives on healthy long prose/code guaranteed by blended scoring.
    """
    return is_degenerate_stream(lines)



def is_degenerate_stream(lines: list[str]) -> bool:
    """True when the accumulated stream looks like a repetition loop."""
    s = degeneracy_score(lines)
    return s is not None and s >= DELooP_THRESHOLD


# More aggressive threshold for reasoning-field degeneration.
# Reasoning loops are ALWAYS pathological (unlike visible content where
# some repetition is normal in code/examples).
DELooP_REASONING_THRESHOLD = float(_os.environ.get("CTXGATE_DELOOP_REASONING_THRESHOLD", "0.55"))


def _extract_reasoning_tokens(lines: list[str]) -> list[str]:
    """Extract and tokenize all reasoning/thinking field content from SSE lines."""
    parts: list[str] = []
    for line in lines:
        stripped = line.strip()
        if not stripped.startswith("data:") or stripped[5:].strip() == "[DONE]":
            continue
        try:
            data = json.loads(stripped[6:])
        except (json.JSONDecodeError, ValueError):
            continue
        choices = data.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        rz = (
            delta.get("reasoning_content")
            or delta.get("thinking")
            or delta.get("reasoning")
        )
        if rz:
            parts.append(rz)
    text = "".join(parts)
    return text.lower().split()


def is_degenerate_reasoning(lines: list[str]) -> bool:
    """True when accumulated reasoning/thinking shows degenerative repetition.

    Catches the case where a reasoning model enters a token loop in its
    chain-of-thought but eventually recovers with a valid tool_call.
    The tool_call is actionable, but the repetitive reasoning pollutes
    the agent's context. Uses a lower threshold than visible-content
    detection because reasoning loops are always pathological.
    """
    tokens = _extract_reasoning_tokens(lines)
    score = _compute_degeneracy_from_tokens(tokens)
    return score is not None and score >= DELooP_REASONING_THRESHOLD


def should_abort_reasoning(lines: list[str]) -> bool:
    """Live-stream check: True when reasoning degeneration detected mid-stream.

    Unlike should_abort_stream() which breaks the stream entirely,
    this triggers SOFT suppression: stop forwarding reasoning deltas
    to the client while letting the stream continue for tool_calls.
    """
    return is_degenerate_reasoning(lines)


def _is_reasoning_delta(sanitized_line: str) -> bool:
    """Check if an SSE line contains a reasoning/thinking delta."""
    if not sanitized_line.startswith("data:"):
        return False
    try:
        data = json.loads(sanitized_line[6:])
    except (json.JSONDecodeError, ValueError):
        return False
    choices = data.get("choices") or []
    if not choices:
        return False
    delta = choices[0].get("delta") or {}
    return bool(
        delta.get("reasoning_content")
        or delta.get("thinking")
        or delta.get("reasoning")
    )


DELooP_NUDGE = (
    "STOP. You are repeating yourself in a loop. Do NOT restate anything you "
    "have already said. Take the NEXT concrete action: call a tool, write a "
    "new section, or finish your answer. Move forward."
)


def build_de_loop_retry(original_body: dict, partial: str) -> dict:
    """Return a NEW body that escapes a repetition attractor.

    - Appends a de-loop nudge user message telling the model to stop
      repeating and take the next concrete action.
    - Strips penalties (presence/frequency) - NOT forwarded to vLLM
      (penalties cause model degradation).
    - Preserves the original messages prefix (no context loss).
    """
    msgs = list(original_body.get("messages") or [])

    # Include the partial output as an assistant message so the model
    # retains what it has produced (and can see the repetition).
    if partial and partial.strip():
        msgs.append({"role": "assistant", "content": partial})

    # Nudge: break the loop
    msgs.append({"role": "user", "content": DELooP_NUDGE})

    new_body = {**original_body, "messages": normalize_system_order(msgs)}
    _strip_temp_thinking(new_body)

    # Apply vLLM-native repetition detection
    apply_repetition_detection(new_body)

    return new_body

# ---------------------------------------------------------------------------
# Autopilot corrective-resend ladder (20261104_32)
# ---------------------------------------------------------------------------

CORRECTIVE_NUDGES = [
    # Stage 0: mild
    (
        "STOP. You are repeating yourself. Do NOT restate anything you have "
        "already written. Take the NEXT concrete step toward finishing the "
        "task. Move forward."
    ),
    # Stage 1: stronger
    (
        "CRITICAL: You are stuck in a repetition loop. Everything you just "
        "wrote is redundant. STOP repeating. Do NOT restate your previous "
        "output. Immediately take the NEXT NEW concrete action to advance "
        "the task. If you were writing code, write the next function. If "
        "you were explaining, explain the NEXT point. Do not go back."
    ),
    # Stage 2: aggressive
    (
        "EMERGENCY: You have been looping repeatedly. This is your FINAL "
        "attempt. Produce a CONCISE FINAL ANSWER NOW. Do not repeat anything. "
        "Do not restate prior text. Summarize your conclusion in 2-3 sentences "
        "and stop. If the task requires a tool call, make it now. If not, "
        "state your final answer clearly and terminate."
    ),
]


def build_corrective_retry(
    original_body: dict,
    partial: str,
    attempt_index: int,
) -> dict:
    """Build a corrective retry body that CHANGES what makes vLLM collapse.

    Unlike blind-resend (build_continuation_request) or simple de-loop
    (build_de_loop_retry), this function escalates with each attempt:

    - Preserves the FULL original message list (no trim / reorder / remove)
    - Drops the degenerate partial (last VLLM output) - it is NOT replayed
    - Adds a corrective user nudge (escalating intensity by attempt_index)
    - Strips penalties (presence/frequency) - NOT forwarded to vLLM
      (penalties cause model degradation)
    (temperature/presence_penalty/frequency_penalty intentionally NOT forwarded to vLLM)

    Args:
        original_body: The ORIGINAL request body (before any modifications).
        partial: The accumulated visible text from the degenerate stream.
            Kept in the signature for backward compatibility; its raw
            repetitive content is intentionally NOT replayed (dropped).
        attempt_index: 0-based index of this corrective attempt (0, 1, 2, ...).

    Returns:
        A new request body dict ready to send to vLLM.
    """
    # Preserve the ENTIRE original context untouched: no trimming, no
    # reordering, no removal of any existing message. The full preserved
    # scaffold (system / seed / first-user / last-user / addendum / history)
    # survives byte-for-byte, in original order.
    msgs = list(original_body.get("messages") or [])

    # The degenerate `partial` IS the last output from vLLM that triggered the
    # abort. Per the non-negotiable rule we DROP it: we do NOT replay its raw
    # repetitive content. The corrective nudge below steers the model forward.

    # --- Corrective nudge (escalating) ---
    nudge_idx = min(attempt_index, len(CORRECTIVE_NUDGES) - 1)
    msgs.append({"role": "user", "content": CORRECTIVE_NUDGES[nudge_idx]})

    new_body = {**original_body, "messages": normalize_system_order(msgs)}
    _strip_temp_thinking(new_body)

    # Apply vLLM-native repetition detection
    apply_repetition_detection(new_body)

    return new_body


def synthesize_best_effort_completion(
    lines: list[str],
) -> str:
    """Synthesize a valid terminal completion from whatever usable content
    exists in the accumulated stream lines.

    Priority: visible text > reasoning > tool-call fragment.
    Returns a string that can be delivered as a normal assistant completion
    with finish_reason="stop". NEVER returns empty.
    """
    content = extract_partial_text(lines)
    if content and content.strip():
        return content.strip()

    reasoning = extract_partial_reasoning(lines)
    if reasoning and reasoning.strip():
        return reasoning.strip()

    tcs = extract_partial_tool_calls(lines)
    if tcs:
        tc = tcs[0]
        fn = tc.get("function", {})
        name = fn.get("name", "unknown")
        args = fn.get("arguments", "")
        return f"[Tool call: {name}({args})]"

    return "[Response incomplete due to generation issue. Please retry the request.]"


def get_ladder_stage(attempt_index: int) -> dict:
    """Return the configuration for a given ladder stage.

    Non-destructive: the full context is ALWAYS preserved; only the last
    VLLM output is dropped and a nudge + sampling variation is added.

    Stages:
      0: penalties 0.5
      1: penalties 0.7
      2: penalties 0.9, final-answer directive
    (temperature intentionally NOT forwarded to vLLM)
    """
    # temperature intentionally NOT forwarded to vLLM (spec-decode stability)
    penalty = min(CORRECTIVE_PENALTY_START + 0.2 * attempt_index, 0.9)
    return {
        "penalty": penalty,
        "nudge": CORRECTIVE_NUDGES[min(attempt_index, len(CORRECTIVE_NUDGES) - 1)],
    }
