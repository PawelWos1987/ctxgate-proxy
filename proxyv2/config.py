"""Configuration for the proxyv2 precise-cut pipeline.

The threshold / budget numbers are DERIVED from the goose custom-provider
definition (context_limit / max_tokens) rather than hard-coded, so the cut
point always tracks the real model window.

Derived at runtime from the provider JSON (path configurable via .env):
    context_limit  ->  MAX_CONTEXT
    max_tokens     ->  MAX_OUTPUT

Derivation (all integers, computed in CutConfig.from_provider()):
    MAX_CONTEXT     = context_limit            (from provider JSON)
    MAX_OUTPUT      = max_tokens               (from provider JSON)
    SAFETY_MARGIN   = int(MAX_CONTEXT * 0.0075)
    MAX_INPUT       = MAX_CONTEXT - SAFETY_MARGIN - MAX_OUTPUT
    THRESHOLD       = int(MAX_INPUT * TRIGGER_RATIO)   # module constant, ONE source of truth
    POST_CUT_FLOOR  = int(MAX_INPUT * POST_CUT_FLOOR_RATIO)

THRESHOLD (and TRIGGER_RATIO) are defined ONCE as module-level constants
in this file; CutConfig.threshold returns the THRESHOLD constant directly.

The output has ONLY one gate: MAX_OUTPUT. There is NO output_reserve.
The input budget is just MAX_INPUT.

THRESHOLD is the point the Phase-1 precise cut triggers at (total > THRESHOLD).
POST_CUT_FLOOR is the ceiling the cut must bring the result down to-or-under.

Configuration is loaded from a .env file in the same directory as this module.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path

# ---------------------------------------------------------------------------
# .env loading (minimal inline parser — no external dependency)
# ---------------------------------------------------------------------------

def _load_dotenv(path: Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file.

    Handles:
      - blank lines
      - comment lines starting with #
      - quoted values (single or double quotes)
      - inline comments after unquoted values are NOT supported (keep it simple)
    """
    env: dict[str, str] = {}
    if not path.exists():
        return env
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if "=" not in line:
                continue
            key, _, value = line.partition("=")
            key = key.strip()
            value = value.strip()
            # Strip matching quotes
            if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
                value = value[1:-1]
            env[key] = value
    return env


# Load .env from the same directory as this file
_ENV_PATH = Path(__file__).parent / ".env"
_env_vars = _load_dotenv(_ENV_PATH)

# Apply .env values to os.environ (real env vars take precedence)
for _k, _v in _env_vars.items():
    os.environ.setdefault(_k, _v)

# ---------------------------------------------------------------------------
# Configuration values (from .env with sensible defaults)
# ---------------------------------------------------------------------------

PORT: int = int(os.environ.get("CTXPROXY_V2_PORT", "9299"))

# Location of the goose custom-provider definition we derive from.
DEFAULT_PROVIDER_JSON = os.path.expanduser(
    os.environ.get("PROVIDER_JSON_PATH", "~/.config/goose/custom_providers/custom_qwen.json")
)

# The tokenizer model that gigatoken can actually resolve in this environment
# (cached locally). Must match the model served by vLLM so that
# chat template rendering produces identical token counts.
GIGATOKEN_MODEL = os.environ.get("GIGATOKEN_MODEL", "")
# Machine-specific: point this at your local tokenizer dir (or a model hub id)
# via .env / environment. Must match the model served by vLLM.

# The model name advertised to clients and sent to vLLM.
# This matches the Goose provider definition and the vLLM instance.
VLLM_MODEL = os.environ.get("CTXGATE_VLLM_MODEL", "Qwen3.8-27B")

# The vLLM server URL


def load_provider_config(path: str | None = None) -> dict:
    """Read context_limit / max_tokens from a goose custom-provider JSON.

    Falls back to the documented defaults if the file is missing or malformed.
    """
    path = path or DEFAULT_PROVIDER_JSON
    defaults = {"context_limit": 53248, "max_tokens": 5000}  # Fallback only used if provider JSON is missing/malformed; runtime values come from the JSON.
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = json.load(fh)
        models = data.get("models") or []
        if models:
            m = models[0]
            return {
                "context_limit": int(m.get("context_limit", defaults["context_limit"])),
                "max_tokens": int(m.get("max_tokens", defaults["max_tokens"])),
            }
    except (OSError, ValueError, TypeError, IndexError):
        pass
    return defaults


# Derived from the provider config (same source as CutConfig.max_output).
MAX_OUTPUT = load_provider_config()["max_tokens"]

# Full context window size (from provider JSON). Used for budget retry (Section 4.4).
MAX_CONTEXT = load_provider_config()["context_limit"]

# Safety margin: 0.75% of context window. Used for budget retry calculation.
SAFETY_MARGIN = int(MAX_CONTEXT * 0.0075)

# ---------------------------------------------------------------------------
# Fixed output cap for ALL Mistral summarization calls.
#
# The summarization pipeline (V2 delta layer) sends max_tokens to Mistral
# (mistral-small-latest). This value is ALWAYS sent, decoupled from the dynamic
# output-budget math, so it is a sane, always-valid number. It avoids the
# max_tokens=0 case (a prefill-only request that Mistral rejects with a
# deterministic HTTP 400 because prompt_logprobs=True is required).
# Override via CTXGATE_LM_SUMMARY_MAX_TOKENS env var.
# ---------------------------------------------------------------------------
MISTRAL_SUMMARY_MAX_TOKENS: int = int(os.environ.get("CTXGATE_LM_SUMMARY_MAX_TOKENS", "12000"))

# Cap for the dynamic output-budget boost. The auto-computed boost must never
# push max_tokens above this, even when the context window has far more free
# space. Used by both the original request path (server.py) and continuation
# requests (phase3_resend.py).
BOOST_MAX_CAP = 20000

# Maximum number of times to resend to vLLM for truncated output (continuation loop).
MAX_CONTINUATION_ATTEMPTS = 2

# Maximum unified fallback resend attempts (Phase 3).
FALLBACK_MAX_ATTEMPTS = 1000

# F3: Pre-stream SSE keepalive interval (seconds). While the heavy pipeline
# (PHASE 1.2 summarization, etc.) runs in a background task before the vLLM
# stream starts, the outer generator emits ': keepalive' comment frames on
# this interval to keep short-timeout clients (VS Code autopilot) alive.
# Set to 0 to disable pre-stream keepalives entirely.
KEEPALIVE_INTERVAL_S: float = float(os.environ.get("CTXGATE_KEEPALIVE_INTERVAL_S", "5.0"))

# Goose User-Agent pattern for keepalive suppression.
# The goose Rust SSE parser cannot handle ': keepalive' comment frames
# (WHATWG spec violation in the parser). When a request's User-Agent
# header contains this pattern (case-insensitive substring match), the
# proxy forces keepalive=False so no SSE comment frames are emitted.
# Default "goose" matches goose/1.50.0, goose-cli/x.y.z, goose-desktop/x.y.z, etc.
GOOSE_UA_PATTERN: str = os.environ.get("CTXGATE_GOOSE_UA_PATTERN", "goose")

# F5: Near-duplicate request deduplication. When a client (e.g. VS Code
# autopilot) fires a timeout-retry within DEDUP_WINDOW_S of the original,
# and the message count differs by at most DEDUP_MSG_TOL, the proxy
# coalesces the retry with the in-flight original instead of running a
# second full pipeline pass.
DEDUP_WINDOW_S: float = float(os.environ.get("CTXGATE_DEDUP_WINDOW_S", "5.0"))
DEDUP_MSG_TOL: int = int(os.environ.get("CTXGATE_DEDUP_MSG_TOL", "3"))

# F7: Client-managed compaction detection & deferral.
# When a client (e.g. VS Code Copilot agent) appends its OWN auto-compact
# prompt as the last user message (instructing the model to emit
# <analysis>/<summary> tags and stop), the proxy DEFERS to the client: it
# skips its own PHASE 1 cut + PHASE 1.2 summarization + addendum injection for
# that request so the two competing summarization signals do not collide and
# stall the agent. Set CTXGATE_CLIENT_COMPACT_DETECT=0/false/no to disable.
CLIENT_COMPACT_DETECT: bool = os.environ.get(
    "CTXGATE_CLIENT_COMPACT_DETECT", "true"
).lower() in ("1", "true", "yes")

# Request capture: when enabled, every /v1/chat/completions request is
# fire-and-forget recorded into proxyv2.request_capture for offline analysis.
# Default OFF — zero overhead when disabled.
REQUEST_CAPTURE: bool = os.environ.get("CTXGATE_REQUEST_CAPTURE", "false").strip().lower() in ("1", "true", "yes", "on")

# Guest new-conversation detection: when a stateless guest client
# (e.g., GitHub Copilot Chat) opens a new chat window, detect it via
# content analysis and mint a fresh session key.
GUEST_NEW_CONV_DETECT: bool = os.environ.get("CTXGATE_GUEST_NEW_CONV_DETECT", "1") == "1"
GUEST_TOL_RATIO: float = float(os.environ.get("CTXGATE_GUEST_TOL_RATIO", "0.05"))

# ---------------------------------------------------------------------------
# Conversation-continuity registry (STABLE CONVERSATION IDENTITY fix).
#
# Fixes the Copilot Desktop *agent bridge* (User-Agent "OpenAI/JS ...",
# x-initiator: agent) which sends NO conversation id, causing the proxy to mint
# a fresh VSC_<date>_<N> key on EVERY message. When ENABLED, no-id agent
# requests are resolved via stateful message-overlap matching (see
# proxyv2.conversation_registry) so one real conversation maps to ONE stable
# conversation_key.
#
# DEFAULT OFF: with the flag off the registry is never consulted and behavior is
# byte-identical to today (Goose Desktop + official extension paths are
# unaffected regardless of the flag). Enable per-deployment via .env / env var.
# ---------------------------------------------------------------------------
CONV_CONTINUITY_ENABLED: bool = os.environ.get(
    "CTXGATE_CONV_CONTINUITY", "false"
).strip().lower() in ("1", "true", "yes", "on")
CONV_CONTINUITY_TTL_S: float = float(os.environ.get("CTXGATE_CONV_CONTINUITY_TTL_S", "900"))
CONV_CONTINUITY_MIN_SHARED: int = int(os.environ.get("CTXGATE_CONV_CONTINUITY_MIN_SHARED", "2"))
CONV_CONTINUITY_FP_WINDOW: int = int(os.environ.get("CTXGATE_CONV_CONTINUITY_FP_WINDOW", "8"))
CONV_CONTINUITY_MAX_CONVS: int = int(os.environ.get("CTXGATE_CONV_CONTINUITY_MAX_CONVS", "10000"))
# ---------------------------------------------------------------------------
# Subagent scope isolation (VS Code Copilot Agent mode) — C1
#
# PRIMARY activation gate is the VSC_ prefix (unconditional, goose-safe).
# This flag is the SECONDARY rollout control: it gates rollout WITHIN the
# VSC population only (A/B, canary, rollback of VSC scope-isolation). It is
# NOT the goose-safety mechanism — goose (non-VSC) is excluded by the prefix
# regardless of this flag.
# ---------------------------------------------------------------------------
SUBAGENT_ISOLATION_ENABLED: bool = os.environ.get(
    "CTXGATE_SUBAGENT_ISOLATION", "true").strip().lower() in ("1","true","yes","on")
SUBAGENT_FORK_MAX_START: int = int(os.environ.get("CTXGATE_SUBAGENT_FORK_MAX_START", "8"))
SUBAGENT_GROW_BAND:     int = int(os.environ.get("CTXGATE_SUBAGENT_GROW_BAND", "10"))
SUBAGENT_COMPACT_TOL:   int = int(os.environ.get("CTXGATE_SUBAGENT_COMPACT_TOL", "60"))
SUBAGENT_MAX_CHILDREN:  int = int(os.environ.get("CTXGATE_SUBAGENT_MAX_CHILDREN", "32"))
# The VSC_ prefix constant (single source of truth for the primary gate).
VSC_PREFIX: str = "VSC_"

# RPIC (20261128_8): VSC loop-breaker min_streak — aligned with
# DEFAULT_MIN_STREAK=3. The workhorse floor (WORKHORSE_MIN_STREAK=4) +
# the polling-tool exemption (POLLING_TOOLS) already protect legitimate
# terminal-output polling; the aggressive 2 caused false positives on
# get_terminal_output (session VSC_20261128_13819f00-a6d).
VSC_MIN_STREAK: int = 3

# ---------------------------------------------------------------------------
# VSC_ continuation detection (20261122_43) — client-trimmed continuation.
# A Copilot Chat client that starts a NEW x-interaction-id but CONTINUES the
# SAME conversation (resending its client-trimmed history) used to mint a
# brand-new VSC_ key and reset the lifecycle. When this flag is ON and the
# incoming non-trivial fingerprint overlap with an existing VSC_ session
# meets VSC_CONTINUATION_MIN_SHARED, the EXISTING key + lifecycle are kept.
#
# DEFAULT OFF: with the flag off the detector never runs and behavior is
# byte-identical to today. VSC_-only (gated on is_vsc_key + interaction_id);
# the Goose Desktop pipeline is structurally unreachable (see plan §5).
# ---------------------------------------------------------------------------
VSC_CONTINUATION_ENABLED: bool = os.environ.get(
    "CTXGATE_VSC_CONTINUATION", "false"
).strip().lower() in ("1", "true", "yes", "on")
VSC_CONTINUATION_MIN_SHARED: int = int(os.environ.get("CTXGATE_VSC_CONTINUATION_MIN_SHARED", "10"))
VSC_CONTINUATION_FP_WINDOW: int = int(os.environ.get("CTXGATE_VSC_CONTINUATION_FP_WINDOW", "100"))



# Maximum input tokens: context minus safety margin minus reserved output.
MAX_INPUT = MAX_CONTEXT - SAFETY_MARGIN - MAX_OUTPUT

# Single source of truth for the Phase-1 cut trigger threshold.
# TRIGGER_RATIO is the ratio of MAX_INPUT at which the Phase-1 precise cut fires.
# THRESHOLD = int(MAX_INPUT * TRIGGER_RATIO) — the ONE place this value is defined.
TRIGGER_RATIO: float = 0.98
THRESHOLD: int = int(MAX_INPUT * TRIGGER_RATIO)

# Single source of truth for the Phase-1 post-cut floor ratio.
# post_cut_floor = int(max_input * POST_CUT_FLOOR_RATIO).
POST_CUT_FLOOR_RATIO: float = 0.49

# Single source of truth for the POST_CUT_FLOOR formula string, referenced by
# server.py /status "formulas" so the displayed formula can never drift from
# the actual computation in CutConfig.post_cut_floor. Derived from the ratio
# above so it can never go stale.
POST_CUT_FLOOR_FORMULA = f"int(MAX_INPUT * {POST_CUT_FLOOR_RATIO})"

# ETL output budget: fraction of MAX_OUTPUT per single Mistral summarization call
ETL_MAX_OUTPUT = int(0.1 * MAX_OUTPUT)  # per-call ETL output budget

# --- Summarization output budget tuning (Change A) ---
# Output budget scales with input size: budget = prompt_tokens * RATIO, clamped to [FLOOR, MAX_OUTPUT].
# Grounded in production evidence (session 20261030_49): a 15959-token prompt
# produced a 2768-token summary (observed ratio ~0.173). The old 0.10 ratio gave
# only ~1595 tokens, forcing a wasted doubling retry. 0.35 gives ~2x headroom over
# the observed need (15959*0.35 ~= 5585) while staying under MAX_OUTPUT (7500).
# The floor keeps small slices from truncating; max_tokens is a CAP (pay-per-token),
# so a generous floor costs nothing when the model finishes early.
SUMMARIZE_BUDGET_RATIO = float(os.environ.get("CTXGATE_SUMMARIZE_BUDGET_RATIO", "0.35"))   # output budget as a fraction of prompt tokens
SUMMARIZE_BUDGET_FLOOR = int(os.environ.get("CTXGATE_SUMMARIZE_BUDGET_FLOOR", "2500"))   # minimum output budget (prevents truncation on small slices)

# --- F10: adaptive summary output budget (fixes finish_reason=length truncation) ---
# The PHASE 1.2 output budget is no longer a pure function of total prompt size.
# It is additionally scaled by the VOLUME of content being summarized, because a
# large, content-rich cut needs proportionally more output than a small one. The
# old fixed 0.35 ratio under-provisioned such cuts, so the model hit its output
# cap mid-summary (finish_reason=length) and the addendum came back incomplete.
# Two adaptive signals feed the budget (see summarize._etl_budget):
#   - dropped content tokens: new state that must be folded into the summary
#   - previous rolling-summary tokens: carried forward verbatim into the new RS
# Both are bounded by MAX_OUTPUT and by the context-window headroom, so the
# total (input + output) never exceeds MAX_CONTEXT - SAFETY_MARGIN.
SUMMARIZE_DROPPED_UPLIFT_RATIO = float(os.environ.get("SUMMARIZE_DROPPED_UPLIFT_RATIO", "0.12"))



# Minimum output budget for reasoning models. Their CoT consumes tokens before
# 'content' is emitted; below this, content is frequently empty (Failure Mode 2).


@dataclass
class CutConfig:
    """Threshold and budget configuration for Phase 1 precise cut.

    The budget has exactly two numbers:
      * MAX_INPUT  -- maximum total input tokens (context minus safety margin
        minus the reserved output budget).
      * MAX_OUTPUT -- the single output gate (the model's max_tokens).

    There is NO output_reserve: the output is gated only by MAX_OUTPUT.

    Attributes
    ----------
    max_input : int
        Maximum total input tokens allowed (context minus safety margin minus
        the reserved output budget).
    max_output : int
        The single output gate (model max_tokens). Output has only this gate.
    max_context : int
        The total context window size (e.g. 94100). Used for overflow
        prevention checks in Phase 1.
    injected_overhead : int
        The measured token overhead injected by the proxy (e.g. tool schemas).
        Subtracted from the base THRESHOLD so that the messages-only cut gate
        is compared against the true input budget (messages + overhead).
    model : str
        Model name / local path used for gigatoken tokenizer resolution.
    """
    max_input: int = 0  # overwritten by from_provider(); 0 = "not yet derived"
    max_output: int = 5000  # default; overwritten by from_provider()
    max_context: int = 0  # total context window; overwritten by from_provider()
    injected_overhead: int = 0
    model: str = GIGATOKEN_MODEL

    @property
    def threshold(self) -> int:
        """The trigger threshold: THRESHOLD minus the measured injected overhead.

        threshold = THRESHOLD - self.injected_overhead, where THRESHOLD is the
        module-level base constant int(MAX_INPUT * TRIGGER_RATIO) (the single
        source of truth for the Phase-1 cut trigger) and injected_overhead is
        the measured token overhead the proxy injects (e.g. tool schemas).

        WHY the subtraction: the Phase-1 cut gate is a MESSAGES-ONLY token count
        (what cut.py logs as the gate), while THRESHOLD is a budget for the TRUE
        input the model sees (messages + injected overhead). Subtracting the
        measured overhead from the base makes the gate comparison
        "gate > threshold" equivalent to "true input (msgs + tools) > base",
        so requests whose true input exceeds the budget are cut correctly.
        The 2% headroom (TRIGGER_RATIO = 0.98) ensures the model has sufficient
        output budget after the cut, preventing the "below_threshold"
        false-negative for inputs that are large but just under the 98% mark.
        """
        return THRESHOLD - self.injected_overhead

    @property
    def post_cut_floor(self) -> int:
        """The post-cut ceiling: int(MAX_INPUT * POST_CUT_FLOOR_RATIO).

        After a cut, the remaining tokens must be <= this value.
        Computed as int(max_input * POST_CUT_FLOOR_RATIO) at call time.
        POST_CUT_FLOOR_RATIO is the single source of truth for the ratio.
        """
        return int(self.max_input * POST_CUT_FLOOR_RATIO)

    @classmethod
    def from_provider(cls, path: str | None = None) -> "CutConfig":
        """Build a CutConfig derived from a goose custom-provider JSON."""
        prov = load_provider_config(path)
        max_context = prov["context_limit"]
        max_output = prov["max_tokens"]
        safety_margin = SAFETY_MARGIN
        max_input = max_context - safety_margin - max_output
        return cls(
            max_input=max_input,
            max_output=max_output,
            max_context=max_context,
            injected_overhead=0,
            model=GIGATOKEN_MODEL,
        )


# Module-level convenience: the canonical derived configuration.
CONFIG = CutConfig.from_provider()

# ---------------------------------------------------------------------------
# Centralized tunables (added 2026-11-09, session 20261109_25).
#
# These constants centralize values previously hard-coded across server.py,
# summarize.py, phase3_resend.py, mistral.py, cut.py, tool_guard.py,
# validate.py, watermark.py, async_writer.py, worker/worker.py and db/.
# Each is overridable via its CTXGATE_* environment variable; the default
# equals the former hard-coded literal, so runtime behavior is unchanged.
# ---------------------------------------------------------------------------

# --- server.py: session lifecycle, vLLM streaming, capture, budget fit ---
# Session TTL (seconds) before an idle resident session is evicted.
SESSION_TTL_S: float = float(os.environ.get("CTXGATE_SESSION_TTL_S", "1800.0"))
# Maximum number of resident sessions held in memory.
MAX_RESIDENT_SESSIONS: int = int(os.environ.get("CTXGATE_MAX_RESIDENT_SESSIONS", "10000"))
# Interval (seconds) between eviction sweeps of expired sessions.
EVICTION_INTERVAL_S: int = int(os.environ.get("CTXGATE_EVICTION_INTERVAL_S", "60"))
# Warm-up period (seconds) before stall detection activates.
STALL_WARMUP_S: float = float(os.environ.get("CTXGATE_STALL_WARMUP_S", "10.0"))
# Maximum retries when a vLLM call fails transiently.
VLLM_MAX_RETRIES: int = int(os.environ.get("CTXGATE_VLLM_MAX_RETRIES", "3"))
# Timeout (seconds) for a stalled vLLM stream.
VLLM_STREAM_TIMEOUT_S: float = float(os.environ.get("CTXGATE_VLLM_STREAM_TIMEOUT_S", "300.0"))
# Fraction of max_tokens at which truncated-output detection triggers.
TRUNCATION_DETECT_RATIO: float = float(os.environ.get("CTXGATE_TRUNCATION_DETECT_RATIO", "0.95"))
# Cap (bytes) on raw request/response capture payloads.
RAW_CAPTURE_CAP_BYTES: int = int(os.environ.get("CTXGATE_RAW_CAPTURE_CAP_BYTES", "262144"))
# Ratio used to decide whether a request fits within its token budget.
BUDGET_FIT_RATIO: float = float(os.environ.get("CTXGATE_BUDGET_FIT_RATIO", "0.6"))
# Interval (seconds) between keepalive pings during vLLM stream TTFT gap.
VLLM_STREAM_KEEPALIVE_INTERVAL_S: float = float(os.environ.get("CTXGATE_VLLM_STREAM_KEEPALIVE_INTERVAL_S", "15.0"))

# --- summarize.py: self-healing retry policy ---
# Exponential backoff factor between self-heal retries.
SELFHEAL_BACKOFF_FACTOR: float = float(os.environ.get("CTXGATE_SELFHEAL_BACKOFF_FACTOR", "2.0"))
# Maximum number of self-heal retries before giving up.
SELFHEAL_MAX_RETRIES: int = int(os.environ.get("CTXGATE_SELFHEAL_MAX_RETRIES", "3"))
# Fraction by which the input slice shrinks on each self-heal retry.
SELFHEAL_SHRINK_FRACTION: float = float(os.environ.get("CTXGATE_SELFHEAL_SHRINK_FRACTION", "0.25"))

# --- summarize.py: Mistral retry + enhanced local fallback (20261120_21) ---
# Enable a single retry with backoff for transient Mistral errors (429, 5xx,
# connection timeout, RateLimitWaitExceeded) before falling through to the
# next step in the ladder. Permanent 4xx errors (400/401/402/403) are NOT
# retried — they go straight to the next step.
MISTRAL_RETRY_ENABLED: bool = os.environ.get("MISTRAL_RETRY_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
# Delay (seconds) before the single Mistral retry.
MISTRAL_RETRY_DELAY_S: float = float(os.environ.get("MISTRAL_RETRY_DELAY_S", "2.0"))
# Gate the enhanced local fallback that reconstructs state anchors (goal,
# in-flight tasks, next_action, constraints) from the cut messages when
# Mistral is unavailable. When False, uses the old minimal fallback
# (last user text only, no structured state).
LOCAL_FALLBACK_ENHANCED: bool = os.environ.get("LOCAL_FALLBACK_ENHANCED", "true").strip().lower() in ("1", "true", "yes", "on")


# --- summarize.py: local gemma ETL for constraint extraction (20261120_21) ---
# When Mistral is unavailable and the local fallback must RECONSTRUCT state,
# the async callers invoke a small local gemma model to extract explicit
# constraints from the user messages (far more reliable than keyword-guessing).
# The gemma call lives in a separate async function (summarize.py) so the pure
# sync _local_fallback stays I/O-free. All flags are failure-safe: if gemma is
# disabled/unavailable, the keyword-guessing fallback in _local_fallback is used.
GEMMA_ETL_ENABLED: bool = os.environ.get("CTXGATE_GEMMA_ETL_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")
GEMMA_ETL_URL: str = os.environ.get("CTXGATE_GEMMA_ETL_URL", "http://localhost:1234/api/v1/chat")
GEMMA_ETL_MODEL: str = os.environ.get("CTXGATE_GEMMA_ETL_MODEL", "gemma-4-e4b-it-qat")
GEMMA_ETL_TIMEOUT: float = float(os.environ.get("CTXGATE_GEMMA_ETL_TIMEOUT", "30"))


STATE_V2_MAX_BLOCKERS: int = int(os.environ.get("CTXGATE_STATE_V2_MAX_BLOCKERS", "20"))
STATE_V2_MAX_DECISIONS: int = int(os.environ.get("CTXGATE_STATE_V2_MAX_DECISIONS", "50"))
STATE_V2_MAX_CONSTRAINTS: int = int(os.environ.get("CTXGATE_STATE_V2_MAX_CONSTRAINTS", "20"))
STATE_V2_MAX_EVIDENCE_REFS: int = int(os.environ.get("CTXGATE_STATE_V2_MAX_EVIDENCE_REFS", "30"))
STATE_DIGEST_MAX_TOKENS: int = int(os.environ.get("CTXGATE_STATE_DIGEST_MAX_TOKENS", "2000"))
# Caps above bound the four unbounded CurrentState lists (blockers,
# decisions, constraints, evidence_refs) in merge(); the digest budget
# bounds the <previous_state> digest re-sent to Mistral on every cut.

# --- state-v2: Mistral semantic-delta layer (20261122_11, D18) ---
# Effective max_tokens for the V2 delta-extraction Mistral call. The legacy
# path keeps MISTRAL_SUMMARY_MAX_TOKENS (12000). Rationale (measured baseline):
# the max natural completion was 11,714 tokens and the one request that
# truncated needed 12,373 (> 12,000); 14,000 = 11,714 x 1.2 headroom, which
# eliminates the 11.7% finish_reason=length truncation rate.
SUMMARY_V2_MAX_TOKENS: int = int(os.environ.get("CTXGATE_SUMMARY_V2_MAX_TOKENS", "14000"))
# Input cap for the <removed_messages> slice in the V2 delta path: the
# preprocessed slice is capped to the most-recent N tokens (tail-kept).
SUMMARIZE_REMOVED_MAX_TOKENS: int = int(os.environ.get("CTXGATE_SUMMARIZE_REMOVED_MAX_TOKENS", "8000"))

# --- state-v2: agent-facing state card (20261122_11, D19) ---
# When CTXGATE_STATE_V2 is ON, the [CONTEXT RESTORATION] addendum is the
# COMPACT, current-first STATE CARD rendered from the persisted CurrentState
# (enrich.build_state_card) instead of the history-dominated legacy multi-section
# addendum. The card occupies the SAME slot (index 2 Goose / 3 VSC) and is
# stored in the cut-history tail record for verbatim no-cut replay, exactly
# like the legacy addendum.
#
# STATE_CARD_MAX_TOKENS is a STARTING soft target for the rendered card, not a
# magic lock: the overflow ladder (enrich._fit_state_card) compresses the
# compressible tiers (completion-guard detail, evidence pointers) first and
# NEVER drops the objective / next action / constraints / blockers / active
# items to hit it. If the card still exceeds the soft target after all
# compression, it is allowed to grow up to STATE_CARD_HARD_CEILING (the safe
# ceiling beyond which the card would threaten the context window) and an
# overflow event is recorded (structured log: session_key, tier, tokens).
STATE_CARD_MAX_TOKENS: int = int(os.environ.get("CTXGATE_STATE_CARD_MAX_TOKENS", "5000"))
# Hard ceiling: the state card may exceed STATE_CARD_MAX_TOKENS up to this
# value without dropping active/forward information (overflow event logged).
STATE_CARD_HARD_CEILING: int = int(os.environ.get("CTXGATE_STATE_CARD_HARD_CEILING", "8000"))

# --- R1 (20261202_1): verified-at-cut-time environment gather ---
# Comma-separated list of git repo roots to probe at cut time (e.g.
# "/home/user/backend/repo1,/home/user/backend/repo2"). Empty (default) =>
# the git section of the state card is omitted gracefully — the proxy stays
# generic and the operator configures their own repos. DB-version and
# container probes are OPTIONAL and OFF by default (most deployments do not
# run the client's DB/docker on the proxy host).
PROXYV2_GIT_REPOS: str = os.environ.get("PROXYV2_GIT_REPOS", "")
PROXYV2_LIVE_DB: bool = os.environ.get("PROXYV2_LIVE_DB", "0") == "1"
PROXYV2_LIVE_DBS: str = os.environ.get("PROXYV2_LIVE_DBS", "WinantsDB,FitboardDB")
PROXYV2_LIVE_CONTAINERS: bool = os.environ.get("PROXYV2_LIVE_CONTAINERS", "0") == "1"
# Per-probe timeout (seconds) for the live-state gather; the whole gather is
# also bounded by this value so a cut is never blocked for long.
PROXYV2_LIVE_STATE_TIMEOUT_S: float = float(os.environ.get("PROXYV2_LIVE_STATE_TIMEOUT_S", "5.0"))
# Bounded exponential backoff for 402/503 responses on the summarization
# call (previously 402 triggered an immediate re-attempt, the #1 retry
# waste). Base delay doubles per attempt, capped; at most N retries.
LM_402_BACKOFF_BASE_DELAY_S: float = float(os.environ.get("CTXGATE_LM_402_BACKOFF_BASE_DELAY_S", "1.0"))
LM_402_BACKOFF_CAP_S: float = float(os.environ.get("CTXGATE_LM_402_BACKOFF_CAP_S", "10.0"))
LM_402_BACKOFF_MAX_RETRIES: int = int(os.environ.get("CTXGATE_LM_402_BACKOFF_MAX_RETRIES", "3"))

# --- phase3_resend.py: unified fallback resend sizing ---
# Multiplier applied to the original budget when resending (Phase 3).
RESEND_MULTIPLIER: float = float(os.environ.get("CTXGATE_RESEND_MULTIPLIER", "1.5"))

# --- vLLM native repetition detection (20261110_17) ---
# When enabled, passes repetition_detection params to vLLM on EVERY request.
# vLLM natively detects repetitive N-gram patterns and ends generation early,
# preventing the model from entering degenerate repetition loops.
# See: vllm/sampling_params.py -> RepetitionDetectionParams
REPETITION_DETECTION_ENABLED: bool = os.environ.get("CTXGATE_REPETITION_DETECTION", "true").strip().lower() in ("1", "true", "yes", "on")
REPETITION_DETECTION_MIN_PATTERN_SIZE: int = int(os.environ.get("CTXGATE_REP_DET_MIN_PATTERN_SIZE", "32"))
REPETITION_DETECTION_MAX_PATTERN_SIZE: int = int(os.environ.get("CTXGATE_REP_DET_MAX_PATTERN_SIZE", "256"))
REPETITION_DETECTION_MIN_COUNT: int = int(os.environ.get("CTXGATE_REP_DET_MIN_COUNT", "3"))

# --- Loop Breaker (20261120_21) ---
# Proactive detection of repetitive tool-call sequences within a session.
# When the model degenerates into a loop (same tools, same args, N+ turns),
# the LoopDetector flags the session as "suspected_premature_stop" BEFORE the
# bad terminal turn (finish_reason=stop + no tool_calls) happens.
# VSC_-gated in server.py; failure-safe (never breaks the request path).
LOOP_BREAKER_ENABLED: bool = os.environ.get("CTXGATE_LOOP_BREAKER", "true").strip().lower() in ("1", "true", "yes", "on")
# Rolling window of turn fingerprints kept per session.
LOOP_BREAKER_WINDOW: int = int(os.environ.get("CTXGATE_LOOP_BREAKER_WINDOW", "6"))
# Minimum consecutive identical/near-identical turns to flag as repetitive.
LOOP_BREAKER_MIN_STREAK: int = int(os.environ.get("CTXGATE_LOOP_BREAKER_MIN_STREAK", "3"))
# Maximum premature-stop nudges per session turn-batch (bounds the nudge loop).
MAX_PREMATURE_STOP_NUDGES: int = int(os.environ.get("CTXGATE_MAX_PREMATURE_STOP_NUDGES", "2"))
# Maximum loop-break nudges per SESSION (20261123_55). Session-scoped: persists
# across turn-batches so the escalating ladder (L1 -> L2 -> L3) can escalate
# before the decisive terminal action fires, and the 1/2 -> 2/2 re-fire cycle is
# broken structurally. Distinct from MAX_PREMATURE_STOP_NUDGES so the two
# guardrails stay independent. Default raised from 2 to 3.
MAX_LOOP_BREAK_NUDGES: int = int(os.environ.get("CTXGATE_MAX_LOOP_BREAK_NUDGES", "3"))
# Qwen3.8-27B instruct-mode presence_penalty applied ONLY to the loop-break
# re-send (20261123_55) to suppress token-level repetition, per the official
# model card (presence_penalty 0-2 reduces endless repetition). repetition_penalty
# stays 1.0; reasoning_effort is NOT lowered (lower effort increases agentic
# failures/retries). Applied only on the loop-break re-send path, never to the
# global sampling defaults for normal turns.
LOOP_BREAK_PRESENCE_PENALTY: float = float(os.environ.get("CTXGATE_LOOP_BREAK_PRESENCE_PENALTY", "1.5"))

# --- Durable TODO List (20261120_21) ---
# Persist the agent's TODO/task list in the session_state JSONB (key
# "todo_list") so it survives context compaction. On every request the latest
# TODO list is extracted from the message array and stored; after every cut the
# list is re-injected into the [CONTEXT RESTORATION] addendum so the model
# always knows its current task state (fixes the premature-stop / restoration-
# loop bug). VSC_-gated and failure-safe in server.py.
TODO_PERSIST_ENABLED: bool = os.environ.get("TODO_PERSIST_ENABLED", "true").strip().lower() in ("1", "true", "yes", "on")

# --- mistral.py: rate limiting, circuit breakers, client pool ---
# Max retries on HTTP 429 from the LM endpoint.
LM_429_MAX_RETRIES: int = int(os.environ.get("CTXGATE_LM_429_MAX_RETRIES", "2"))
# Cap (seconds) on honoring Retry-After headers from 429 responses.
LM_429_RETRY_AFTER_CAP: float = float(os.environ.get("CTXGATE_LM_429_RETRY_AFTER_CAP", "10.0"))
# Base delay (seconds) for 429 backoff.
LM_429_BASE_DELAY: float = float(os.environ.get("CTXGATE_LM_429_BASE_DELAY", "1.0"))
# Consecutive-failure threshold that trips the LM circuit breaker.
LM_BREAKER_THRESHOLD: int = int(os.environ.get("CTXGATE_LM_BREAKER_THRESHOLD", "8"))
# Cooldown (seconds) before the LM circuit breaker closes again.
LM_BREAKER_COOLDOWN_S: float = float(os.environ.get("CTXGATE_LM_BREAKER_COOLDOWN_S", "15.0"))
# Consecutive-failure threshold that trips the summarizer circuit breaker.
SUMMARIZE_BREAKER_THRESHOLD: int = int(os.environ.get("CTXGATE_SUMMARIZE_BREAKER_THRESHOLD", "15"))
# Cooldown (seconds) before the summarizer circuit breaker closes again.
SUMMARIZE_BREAKER_COOLDOWN_S: float = float(os.environ.get("CTXGATE_SUMMARIZE_BREAKER_COOLDOWN_S", "30.0"))
# Sustained requests-per-second limit for the LM client.
LM_RPS_LIMIT: float = float(os.environ.get("CTXGATE_LM_RPS_LIMIT", "16.67"))
# Burst allowance for the LM rate limiter.
LM_RPS_BURST: int = int(os.environ.get("CTXGATE_LM_RPS_BURST", "5"))
# Tokens-per-minute limit for the LM client.
LM_TPM_LIMIT: int = int(os.environ.get("CTXGATE_LM_TPM_LIMIT", "500000"))
# Maximum TPM allocation per single request.
LM_MAX_TPM_REQUEST: int = int(os.environ.get("CTXGATE_LM_MAX_TPM_REQUEST", "125000"))
# Sliding window (seconds) for 429-rate adaptation.
LM_429_WINDOW_S: float = float(os.environ.get("CTXGATE_LM_429_WINDOW_S", "30.0"))
# 429 ratio above which the adaptive rate decreases.
LM_429_DECREASE_THRESHOLD: float = float(os.environ.get("CTXGATE_LM_429_DECREASE_THRESHOLD", "0.10"))
# 429 ratio below which the adaptive rate increases.
LM_429_INCREASE_THRESHOLD: float = float(os.environ.get("CTXGATE_LM_429_INCREASE_THRESHOLD", "0.02"))
# Floor for concurrent LM requests during 429 recovery.
LM_429_MIN_CONCURRENT: int = int(os.environ.get("CTXGATE_LM_429_MIN_CONCURRENT", "4"))
# Interval (seconds) between 429-adaptive recovery probes.
LM_429_RECOVERY_INTERVAL_S: float = float(os.environ.get("CTXGATE_LM_429_RECOVERY_INTERVAL_S", "60.0"))
# TCP connect timeout (seconds) for the LM client pool.
LM_CONNECT_TIMEOUT_S: int = int(os.environ.get("CTXGATE_LM_CONNECT_TIMEOUT_S", "30"))
# Maximum pooled connections for the LM client.
LM_MAX_CONNECTIONS: int = int(os.environ.get("CTXGATE_LM_MAX_CONNECTIONS", "20"))
# Maximum keep-alive connections retained in the LM client pool.
LM_MAX_KEEPALIVE: int = int(os.environ.get("CTXGATE_LM_MAX_KEEPALIVE", "10"))
# Vibe CLI transport (always active; the REST path is kept as dead code for reference)
# VIBE_BIN and VIBE_TIMEOUT control the vibe subprocess.
VIBE_BIN: str = os.environ.get("CTXGATE_VIBE_BIN", "/home/pawelw/.local/bin/vibe")
VIBE_TIMEOUT: int = int(os.environ.get("CTXGATE_VIBE_TIMEOUT", "120"))
VIBE_MAX_RETRIES: int = int(os.environ.get("CTXGATE_VIBE_MAX_RETRIES", "3"))
# Minimum size of the PostgreSQL connection pool.
DB_POOL_MIN: int = int(os.environ.get("CTXGATE_DB_POOL_MIN", "2"))
# Maximum size of the PostgreSQL connection pool.
DB_POOL_MAX: int = int(os.environ.get("CTXGATE_DB_POOL_MAX", "10"))

# --- misc singletons ---
# Tolerance ratio for cut-point alignment (cut.py).
CUT_TOLERANCE_RATIO: float = float(os.environ.get("CTXGATE_CUT_TOLERANCE_RATIO", "0.05"))
# Fraction of budget reserved for tool outputs (tool_guard.py).
TOOL_OUTPUT_RATIO: float = float(os.environ.get("CTXGATE_TOOL_OUTPUT_RATIO", "0.02"))
# --- Stage-1 tool-call pruning (cut.py / server.py) ---
# Number of NEWEST tool-call groups (an assistant-with-tool_calls + its
# contiguous role=tool responses) to KEEP. All OLDER tool-call groups are
# pruned in stage 1 of the cut phase (before the middle cut). Pure-assistant
# conclusions, system, and user messages are always kept. Set to 0 to disable
# pruning by count (the master switch below is the primary on/off).
TOOL_CALL_KEEP_NEWEST: int = int(os.environ.get("CTXGATE_TOOL_CALL_KEEP_NEWEST", "9"))
# Master switch for the stage-1 tool-call pruner. When false, the pruner is
# skipped entirely and the cut phase behaves exactly as before (pure middle
# cut). Default true.
TOOL_CALL_PRUNE_ENABLED: bool = os.environ.get(
    "CTXGATE_TOOL_CALL_PRUNE_ENABLED", "true"
).strip().lower() in ("1", "true", "yes", "on")
# Recommended maximum message count before validation warns (validate.py).
MAX_RECOMMENDED_MESSAGES: int = int(os.environ.get("CTXGATE_MAX_RECOMMENDED_MESSAGES", "500"))
# Token tolerance around watermark boundaries (watermark.py).
WATERMARK_TOLERANCE: int = int(os.environ.get("CTXGATE_WATERMARK_TOLERANCE", "5"))
# Maximum entries in the L1 watermark-entry cache (async_writer.py).
WATERMARK_L1_CACHE_MAXSIZE: int = int(os.environ.get("CTXGATE_WATERMARK_L1_CACHE_MAXSIZE", "10000"))
# Recency window (hours) for the L1 watermark cache startup preload.
# Only rows with scs_updated_at >= NOW() - this many hours are loaded.
# Default 48h keeps the cache bounded while covering active sessions.
L1_WATERMARK_PRELOAD_HOURS: int = int(os.environ.get("CTXGATE_L1_WATERMARK_PRELOAD_HOURS", "48"))

# --- async_writer.py: batched persistence writer ---
# Maximum rows per flush batch.
ASYNC_WRITER_MAX_BATCH: int = int(os.environ.get("CTXGATE_ASYNC_WRITER_MAX_BATCH", "50"))
# Interval (seconds) between forced flushes.
ASYNC_WRITER_FLUSH_INTERVAL_S: float = float(os.environ.get("CTXGATE_ASYNC_WRITER_FLUSH_INTERVAL_S", "2.0"))
# High-water mark for the writer queue.
ASYNC_WRITER_QUEUE_MAXSIZE: int = int(os.environ.get("CTXGATE_ASYNC_WRITER_QUEUE_MAXSIZE", "1000"))
# Cap (seconds) on exponential backoff after write failures.
ASYNC_WRITER_MAX_BACKOFF_S: float = float(os.environ.get("CTXGATE_ASYNC_WRITER_MAX_BACKOFF_S", "30.0"))
# Elapsed time (seconds) after which the writer is considered degraded.
ASYNC_WRITER_DEGRADED_AFTER_S: float = float(os.environ.get("CTXGATE_ASYNC_WRITER_DEGRADED_AFTER_S", "300.0"))
# Timeout (seconds) for draining the queue on shutdown.
ASYNC_WRITER_DRAIN_TIMEOUT_S: float = float(os.environ.get("CTXGATE_ASYNC_WRITER_DRAIN_TIMEOUT_S", "5.0"))

# --- worker/worker.py: background job runner ---
# Consecutive-failure threshold that declares a worker outage.
WORKER_OUTAGE_THRESHOLD: int = int(os.environ.get("CTXGATE_WORKER_OUTAGE_THRESHOLD", "3"))
# Cap (seconds) on worker retry backoff.
WORKER_BACKOFF_CAP_S: float = float(os.environ.get("CTXGATE_WORKER_BACKOFF_CAP_S", "60.0"))
# Maximum concurrently running workers.
WORKER_MAX_CONCURRENT: int = int(os.environ.get("CTXGATE_WORKER_MAX_CONCURRENT", "4"))
# Default per-job timeout (seconds).
WORKER_DEFAULT_TIMEOUT_S: float = float(os.environ.get("CTXGATE_WORKER_DEFAULT_TIMEOUT_S", "180.0"))

# --- db/: pool resilience and caches ---
# Maximum retries when establishing the DB pool.
DB_POOL_MAX_RETRIES: int = int(os.environ.get("CTXGATE_DB_POOL_MAX_RETRIES", "10"))
# Delay (seconds) between DB pool establishment retries.
DB_POOL_RETRY_DELAY_S: int = int(os.environ.get("CTXGATE_DB_POOL_RETRY_DELAY_S", "2"))
# Maximum entries in the cut-state cache.
CUT_STATE_CACHE_MAX: int = int(os.environ.get("CTXGATE_CUT_STATE_CACHE_MAX", "1000"))
# TTL (seconds) for cut-state cache entries.
CUT_STATE_CACHE_TTL_S: float = float(os.environ.get("CTXGATE_CUT_STATE_CACHE_TTL_S", "300.0"))
# Timeout (seconds) for response-capture writes.
RESPONSE_CAPTURE_WRITE_TIMEOUT_S: float = float(os.environ.get("CTXGATE_RESPONSE_CAPTURE_WRITE_TIMEOUT_S", "10.0"))

# --- loop_breaker.py: content-aware workhorse-safe PHASE 3 loop detector ---
# 20261125_47: feature flags for the 6-layer content-aware loop detector.
# LOOP_CONTENT_AWARE gates the L2 (target fingerprint) + L3 (workhorse
# exemption) layers. When False, the detector falls back to the legacy
# name-only matching (pre-20261125_47 behavior).
LOOP_CONTENT_AWARE: bool = os.environ.get("CTXGATE_LOOP_CONTENT_AWARE", "1") == "1"
# WORKHORSE_MIN_STREAK: effective min_streak floor for workhorse-dominated
# streaks (L3). Legitimate multi-target work (reading many different files,
# running many different commands) must not fire at the plain min_streak.
WORKHORSE_MIN_STREAK: int = int(os.environ.get("CTXGATE_WORKHORSE_MIN_STREAK", "4"))
# LOOP_REDACT_SECRETS gates the L5 secret redactor (regex replacement of
# Bearer/ghp_/sk-/AKIA/user:pass/password= patterns with <REDACTED> before
# fingerprinting). When False, arg strings are hashed without redaction.
LOOP_REDACT_SECRETS: bool = os.environ.get("CTXGATE_LOOP_REDACT_SECRETS", "1") == "1"
# 20261128_12 (loopfix): no-progress dimension. Same manage_todo_list content
# re-emitted across N consecutive turns with no new tool progress = break
# signal. Default 3 (matches the real stuck pattern: 3+ turns of unchanged
# TODO list).
NO_PROGRESS_TURNS: int = int(os.environ.get("CTXGATE_NO_PROGRESS_TURNS", "3"))
# 20261128_12 (loopfix): grace turns for a repeated-target workhorse/polling
# fingerprint before the streak is allowed to fire. 0 = grace is a single
# turn (streak resets to 1 on any distinct turn). Kept for future tuning.
WORKHORSE_GRACE_TURNS: int = int(os.environ.get("CTXGATE_WORKHORSE_GRACE_TURNS", "0"))
