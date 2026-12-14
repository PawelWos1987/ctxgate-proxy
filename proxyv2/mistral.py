"""proxyv2 Mistral API pipeline.

Self-contained Mistral API call pipeline adapted from v1's proxy/lm/ module.
No logging. No priority queue. Direct async call.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import random
import re
import time
from dataclasses import dataclass

import httpx

from proxyv2.config import (
    DB_POOL_MAX,
    DB_POOL_MIN,
    ETL_MAX_OUTPUT,
    LM_402_BACKOFF_BASE_DELAY_S,
    LM_402_BACKOFF_CAP_S,
    LM_402_BACKOFF_MAX_RETRIES,
    LM_BREAKER_COOLDOWN_S,
    LM_BREAKER_THRESHOLD,
    LM_CONNECT_TIMEOUT_S,
    LM_MAX_CONNECTIONS,
    LM_MAX_KEEPALIVE,
    MISTRAL_SUMMARY_MAX_TOKENS,

    SUMMARIZE_BREAKER_COOLDOWN_S,
    SUMMARIZE_BREAKER_THRESHOLD,
    VIBE_BIN,
    VIBE_MAX_RETRIES,
    VIBE_TIMEOUT,
)
from proxyv2.config import (
    LM_429_BASE_DELAY as _CFG_LM_429_BASE_DELAY,
)
from proxyv2.config import (
    LM_429_DECREASE_THRESHOLD as _CFG_LM_429_DECREASE_THRESHOLD,
)
from proxyv2.config import (
    LM_429_INCREASE_THRESHOLD as _CFG_LM_429_INCREASE_THRESHOLD,
)
from proxyv2.config import (
    LM_429_MAX_RETRIES as _CFG_LM_429_MAX_RETRIES,
)
from proxyv2.config import (
    LM_429_MIN_CONCURRENT as _CFG_LM_429_MIN_CONCURRENT,
)
from proxyv2.config import (
    LM_429_RECOVERY_INTERVAL_S as _CFG_LM_429_RECOVERY_INTERVAL_S,
)
from proxyv2.config import (
    LM_429_RETRY_AFTER_CAP as _CFG_LM_429_RETRY_AFTER_CAP,
)
from proxyv2.config import (
    LM_429_WINDOW_S as _CFG_LM_429_WINDOW_S,
)
from proxyv2.config import (
    LM_MAX_TPM_REQUEST as _CFG_LM_MAX_TPM_REQUEST,
)
from proxyv2.config import (
    LM_RPS_BURST as _CFG_LM_RPS_BURST,
)
from proxyv2.config import (
    LM_RPS_LIMIT as _CFG_LM_RPS_LIMIT,
)
from proxyv2.config import (
    LM_TPM_LIMIT as _CFG_LM_TPM_LIMIT,
)

logger = logging.getLogger("proxyv2.mistral")

# ---------------------------------------------------------------------------
# Configuration (same env var names as v1)
# ---------------------------------------------------------------------------
MISTRAL_URL: str = os.environ.get("CTXGATE_LM_URL", "https://api.mistral.ai/v1").removesuffix("/chat/completions")
MISTRAL_MODEL: str = os.environ.get("CTXGATE_LM_MODEL", "mistral-small-latest")
# Per-HTTP-call timeout (applies to read/write/pool; connect set separately in
# _make_lm_client). Raised 120 -> 180 so slow-but-valid Mistral responses are not
# killed mid-stream.
MISTRAL_TIMEOUT: int = int(os.environ.get("CTXGATE_LM_TIMEOUT", "180"))
MISTRAL_API_KEY: str = os.environ.get("CTXGATE_LM_API_KEY", "")


@dataclass
class VibeResult:
    """Parsed result from a vibe CLI invocation."""
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0
    cost_usd: float = 0.0
    exit_code: int = 0

# ---------------------------------------------------------------------------
# 429 retry constants (from v1 proxy/lm/retry.py)
# ---------------------------------------------------------------------------
LM_429_MAX_RETRIES: int = _CFG_LM_429_MAX_RETRIES
LM_429_RETRY_AFTER_CAP: float = _CFG_LM_429_RETRY_AFTER_CAP
LM_429_BASE_DELAY: float = _CFG_LM_429_BASE_DELAY


def _parse_retry_after(resp: object) -> float | None:
    """Extract Retry-After header from response, capped."""
    try:
        headers = getattr(resp, "headers", {})
        val = headers.get("retry-after")
        if val is None:
            return None
        return min(float(val), LM_429_RETRY_AFTER_CAP)
    except (ValueError, AttributeError, TypeError):
        return None


def _jitter(delay: float) -> float:
    """Apply +/-25% randomization to a backoff delay."""
    return delay * (0.75 + random.random() * 0.5)


# ---------------------------------------------------------------------------
# Token bucket (from v1 proxy/resilience/rate_limit.py)
# ---------------------------------------------------------------------------
class _TokenBucket:
    """Classic token bucket rate limiter. Single event loop = no locking needed."""

    def __init__(self, rate: float, burst: int):
        self.rate = rate
        self.burst = burst
        self.tokens = float(burst)
        self.last_refill = time.monotonic()

    def _refill(self) -> None:
        now = time.monotonic()
        elapsed = now - self.last_refill
        self.tokens = min(self.burst, self.tokens + elapsed * self.rate)
        self.last_refill = now

    async def acquire(self, amount: int = 1, max_wait: float | None = None) -> None:
        """Acquire *amount* tokens, optionally bounded by *max_wait* seconds.

        Raises RateLimitWaitExceeded if the wait would exceed the deadline.
        """
        if self.rate <= 0:
            return
        t0 = time.monotonic()
        while True:
            self._refill()
            if self.tokens >= amount:
                self.tokens -= amount
                return
            deficit = amount - self.tokens
            sleep_time = deficit / self.rate
            if max_wait is not None:
                elapsed = time.monotonic() - t0
                remaining = max_wait - elapsed
                if remaining <= 0:
                    raise RateLimitWaitExceeded(elapsed, max_wait, amount)
                sleep_time = min(sleep_time, remaining)
            await asyncio.sleep(sleep_time)
            if max_wait is not None and (time.monotonic() - t0) >= max_wait:
                raise RateLimitWaitExceeded(time.monotonic() - t0, max_wait, amount)


class RateLimitWaitExceeded(Exception):
    """Raised when a rate-limiter wait would exceed the caller's deadline.

    Carries timing context so the caller can log a concise diagnostic
    without dumping a multi-frame asyncio traceback.
    """

    def __init__(self, waited: float, deadline: float, amount: int):
        self.waited = waited
        self.deadline = deadline
        self.amount = amount
        super().__init__(
            f"Rate-limit wait exceeded deadline: waited={waited:.2f}s, "
            f"deadline={deadline:.2f}s, requested={amount} tokens"
        )


# ---------------------------------------------------------------------------
# Circuit breaker (from v1 proxy/resilience/breaker.py)
# ---------------------------------------------------------------------------
class _CircuitBreaker:
    """Opens after N consecutive failures, half-open probes after T seconds.

    Uses exponential backoff: 15s -> 30s -> 60s -> 120s -> 300s cap.
    """

    def __init__(self, name: str, threshold: int = 5, cooldown: float = 30.0):
        self.name = name
        self.threshold = threshold
        self.cooldown = cooldown
        self._failures = 0
        self._open_at = 0.0
        self._backoff_factor = 1.0

    @property
    def _effective_cooldown(self) -> float:
        return self.cooldown * self._backoff_factor



    def record_success(self, session_key: str = "") -> None:
        self._failures = 0
        self._open_at = 0.0
        self._backoff_factor = 1.0


    def record_failure(self) -> None:
        self._failures += 1
        if self._failures >= self.threshold:
            self._open_at = time.monotonic()
            # Exponential backoff: 1x -> 2x -> 4x -> 8x -> ... -> 20x cap
            if self._failures > self.threshold:
                self._backoff_factor = min(self._backoff_factor * 2, 20.0)

    def allow(self) -> bool:
        if self._failures < self.threshold:
            return True
        return (time.monotonic() - self._open_at) >= self._effective_cooldown

class _BreakerOpen(Exception):
    """Raised when a circuit breaker is open (fail-fast)."""
    pass


_lm_breaker = _CircuitBreaker("lm", threshold=LM_BREAKER_THRESHOLD, cooldown=LM_BREAKER_COOLDOWN_S)
_summarize_breaker = _CircuitBreaker("summarize", threshold=SUMMARIZE_BREAKER_THRESHOLD, cooldown=SUMMARIZE_BREAKER_COOLDOWN_S)


def _check_lm_breaker() -> None:
    """Raise _BreakerOpen if the LM breaker is open."""
    if not _lm_breaker.allow():
        logger.warning("LM circuit breaker OPEN: %d failures, cooldown %.0fs", _lm_breaker._failures, _lm_breaker._effective_cooldown)
        raise _BreakerOpen(
            f"LM breaker open ({_lm_breaker._failures} consecutive failures, "
            f"cooldown {_lm_breaker._effective_cooldown:.0f}s)"
        )

def _get_active_breaker(is_summarization: bool = False) -> _CircuitBreaker:
    """Return the appropriate circuit breaker based on call type."""
    return _summarize_breaker if is_summarization else _lm_breaker


def _check_summarize_breaker() -> None:
    """Raise _BreakerOpen if the summarization breaker is open."""
    if not _summarize_breaker.allow():
        logger.warning(
            "Summarize circuit breaker OPEN: %d failures, cooldown %.0fs",
            _summarize_breaker._failures, _summarize_breaker._effective_cooldown,
        )
        raise _BreakerOpen(
            f"Summarize breaker open ({_summarize_breaker._failures} consecutive failures, "
            f"cooldown {_summarize_breaker._effective_cooldown:.0f}s)"
        )

class MistralRateLimiter:
    """Enforces Mistral API limits with adaptive concurrency and token calibration."""

    RPS_LIMIT = _CFG_LM_RPS_LIMIT
    RPS_BURST = _CFG_LM_RPS_BURST
    TPM_LIMIT = _CFG_LM_TPM_LIMIT
    TPM_RATE = TPM_LIMIT / 60.0
    TPM_BURST = 500_000
    MAX_TPM_REQUEST = _CFG_LM_MAX_TPM_REQUEST  # 125_000 — per-call TPM cap (prevents one large prompt from monopolising the bucket)
    MAX_CONCURRENT = int(os.environ.get("CTXGATE_LM_MAX_CONCURRENT", "10"))
    _429_WINDOW_S = _CFG_LM_429_WINDOW_S
    _429_DECREASE_THRESHOLD = _CFG_LM_429_DECREASE_THRESHOLD
    _429_INCREASE_THRESHOLD = _CFG_LM_429_INCREASE_THRESHOLD
    _429_MIN_CONCURRENT = _CFG_LM_429_MIN_CONCURRENT
    _429_RECOVERY_INTERVAL_S = _CFG_LM_429_RECOVERY_INTERVAL_S

    def __init__(self):
        self._rps = _TokenBucket(self.RPS_LIMIT, self.RPS_BURST)
        self._tpm = _TokenBucket(self.TPM_RATE, self.TPM_BURST)
        self._active = 0
        self._cond = asyncio.Condition()
        self._total_acquired = 0
        self._total_waited = 0.0
        self._scale_factor = 1.0
        self._effective_concurrent = self.MAX_CONCURRENT
        self._last_decrease_time = 0.0
        self._recent_events: list[tuple[float, bool]] = []
        self._token_pairs: list[tuple[int, int]] = []
        self._token_calibration_max = 10
        self._correction_factor = 1.0

    async def acquire(self, estimated_tokens: int = 2000, max_wait: float | None = None) -> float:
        """Acquire RPS + TPM slots, optionally bounded by *max_wait* seconds.

        Raises RateLimitWaitExceeded if any stage would exceed the deadline.
        On abort, _active is rolled back and no tokens are deducted.
        """
        t0 = time.monotonic()
        # --- Concurrency gate ---
        async with self._cond:
            while self._active >= self._effective_concurrent:
                if max_wait is not None and (time.monotonic() - t0) >= max_wait:
                    raise RateLimitWaitExceeded(time.monotonic() - t0, max_wait, estimated_tokens)
                await self._cond.wait()
            self._active += 1
        # --- RPS bucket ---
        effective_rps_rate = self.RPS_LIMIT * self._scale_factor
        old_rate = self._rps.rate
        self._rps.rate = effective_rps_rate
        try:
            await self._rps.acquire(1, max_wait=max_wait)
        except RateLimitWaitExceeded:
            self._active -= 1
            async with self._cond:
                self._cond.notify_all()
            raise
        finally:
            self._rps.rate = old_rate
        # --- TPM bucket ---
        try:
            await self._tpm.acquire(estimated_tokens, max_wait=max_wait)
        except RateLimitWaitExceeded:
            self._active -= 1
            async with self._cond:
                self._cond.notify_all()
            raise
        self._total_acquired += 1
        wait = time.monotonic() - t0
        self._total_waited += wait
        return wait

    async def release(self, actual_tokens: int = 0, estimated_tokens: int = 2000) -> None:
        self._active -= 1
        async with self._cond:
            self._cond.notify_all()
        if actual_tokens == 0:
            self._tpm.tokens = min(self._tpm.burst, self._tpm.tokens + estimated_tokens)
        elif actual_tokens < estimated_tokens:
            self._tpm.tokens = min(self._tpm.burst, self._tpm.tokens + (estimated_tokens - actual_tokens))
        if actual_tokens > 0:
            self._record_token_pair(estimated_tokens, actual_tokens)

    def update_from_headers(self, headers) -> None:
        try:
            remaining_raw = headers.get("ratelimitbysize-remaining")
            limit_raw = headers.get("ratelimitbysize-limit")
            if remaining_raw is None or limit_raw is None:
                return
            remaining, limit = float(remaining_raw), float(limit_raw)
            if limit <= 0:
                return
            ratio = remaining / limit
            new_scale = 0.5 if ratio < 0.2 else (1.0 if ratio > 0.8 else 0.5 + (ratio - 0.2) / 0.6 * 0.5)
            self._scale_factor = max(0.5, min(1.0, new_scale))
        except (ValueError, TypeError, AttributeError):
            pass

    async def record_429(self) -> None:
        now = time.monotonic()
        self._recent_events.append((now, True))
        await self._adjust_concurrency(now)

    async def record_success_response(self) -> None:
        now = time.monotonic()
        self._recent_events.append((now, False))
        await self._adjust_concurrency(now)

    async def _adjust_concurrency(self, now: float) -> None:
        window_start = now - self._429_WINDOW_S
        self._recent_events = [(t, f) for t, f in self._recent_events if t >= window_start]
        total = len(self._recent_events)
        if total < 5:
            return
        count_429 = sum(1 for _, f in self._recent_events if f)
        ratio_429 = count_429 / total
        if ratio_429 > self._429_DECREASE_THRESHOLD:
            if self._effective_concurrent > self._429_MIN_CONCURRENT:
                self._effective_concurrent = max(self._429_MIN_CONCURRENT, self._effective_concurrent - 2)
                async with self._cond:
                    self._cond.notify_all()
                self._last_decrease_time = now
        elif (ratio_429 < self._429_INCREASE_THRESHOLD
              and self._effective_concurrent < self.MAX_CONCURRENT
              and (now - self._last_decrease_time) >= self._429_RECOVERY_INTERVAL_S):
            self._effective_concurrent = min(self.MAX_CONCURRENT, self._effective_concurrent + 1)
            async with self._cond:
                self._cond.notify_all()

    def _record_token_pair(self, estimated: int, actual: int) -> None:
        self._token_pairs.append((estimated, actual))
        if len(self._token_pairs) > self._token_calibration_max:
            self._token_pairs.pop(0)
        n = len(self._token_pairs)
        if n >= 3:
            avg_est = sum(e for e, _ in self._token_pairs) / n
            avg_act = sum(a for _, a in self._token_pairs) / n
            if avg_est > 0:
                self._correction_factor = max(0.5, min(2.0, avg_act / avg_est))

    def calibrated_estimate(self, estimated: int) -> int:
        raw = max(1, int(estimated * self._correction_factor))
        return min(raw, self.MAX_TPM_REQUEST)

    @property
    def stats(self) -> dict:
        return {
            "active": self._active,
            "rps_available": round(self._rps.tokens, 1),
            "tpm_available": int(self._tpm.tokens),
            "total_acquired": self._total_acquired,
            "avg_wait_s": round(self._total_waited / max(1, self._total_acquired), 3),
            "scale_factor": round(self._scale_factor, 3),
            "effective_concurrent": self._effective_concurrent,
            "correction_factor": round(self._correction_factor, 3),
        }


_lm_rate_limiter = MistralRateLimiter()


# ---------------------------------------------------------------------------
# JSON repair (from v1 proxy/lm/json_repair.py)
# ---------------------------------------------------------------------------
def _coerce(result: object) -> dict | None:
    """Extract a dict from a parsed result (handles list-wrapped dicts)."""
    if isinstance(result, dict):
        return result
    if isinstance(result, list) and result and isinstance(result[0], dict):
        return result[0]
    return None


def _repair_json(raw: str) -> dict | None:
    """Repair malformed JSON from LLM output using json-repair library."""
    if not raw:
        return None
    s = raw.strip()

    try:
        r = _coerce(json.loads(s))
        if r is not None:
            return r
    except (json.JSONDecodeError, ValueError):
        pass

    t = re.sub(r'/\*[\s\S]*?\*/', '', s)
    t = re.sub(r'(?<=\s)//[^\n]*', '', t)
    t = re.sub(r'"([^"]*)"\s+(?=[^:,}\]\[\s])', r'\1:', t)
    t = t.strip()
    if t != s:
        try:
            r = _coerce(json.loads(t))
            if r is not None:
                return r
        except (json.JSONDecodeError, ValueError):
            pass

    try:
        import json_repair
        r = _coerce(json_repair.loads(t))
        if r is not None:
            return r
    except Exception:
        pass

    return None


def _empty_diag(finish_reason: str, usage: dict, msg: dict, content: str) -> dict:
    """Build a diagnostic dict for empty/unparseable LM responses."""
    return {
        "__empty": True,
        "finish_reason": finish_reason,
        "prompt_tokens": usage.get("prompt_tokens", 0),
        "completion_tokens": usage.get("completion_tokens", 0),
        "total_tokens": usage.get("total_tokens", 0),
        "raw_content": content,
        "has_tool_calls": bool(msg.get("tool_calls")),
    }


# ---------------------------------------------------------------------------
# Response parsing (from v1 proxy/lm/response.py)
# ---------------------------------------------------------------------------
def parse_lm_response(data: dict, json_mode: bool) -> dict | str:
    """Parse the response data from a successful LM API call."""
    first_choice: dict = data.get("choices", [{}])[0]
    msg: dict = first_choice.get("message", {})
    content: str = msg.get("content", "")

    if not content:
        return {} if json_mode else ""
    if not json_mode:
        return content.strip()

    content = content.strip()
    if content.startswith("```"):
        segs = content.split("\n")
        content = "\n".join(segs[1:])
        if content.endswith("```"):
            content = content[:-3]
        content = content.strip()

    try:
        return json.loads(content)
    except (json.JSONDecodeError, ValueError):
        repaired = _repair_json(content)
        if repaired is not None:
            return repaired
        usage = data.get("usage", {}) if isinstance(data.get("usage"), dict) else {}
        finish_reason = first_choice.get("finish_reason") or "unknown"
        diag = _empty_diag(finish_reason, usage, msg, content)
        diag["parse_error"] = "unreparable_json"
        diag["raw_content"] = content
        diag["content_len"] = len(content)
        return diag


def record_lm_metrics(metrics: dict, task: dict, data: dict) -> int:
    """Record token metrics for a successful LM call. Returns actual tokens used."""
    actual_tokens = 0
    try:
        actual_tokens = data.get("usage", {}).get("total_tokens", 0)
        kind = task.get("kind", "other")
        if kind not in metrics["lm_tokens_by_kind"]:
            metrics["lm_tokens_by_kind"][kind] = {"prompt": 0, "completion": 0}
            metrics["lm_calls_by_kind"][kind] = 0
        metrics["lm_calls_by_kind"][kind] += 1
        usage = data.get("usage", {})
        metrics["lm_tokens_by_kind"][kind]["prompt"] += usage.get("prompt_tokens", 0)
        metrics["lm_tokens_by_kind"][kind]["completion"] += usage.get("completion_tokens", 0)
    except Exception:
        pass
    return actual_tokens


# ---------------------------------------------------------------------------
# HTTP client management (from v1 proxy/lm/client.py)
# ---------------------------------------------------------------------------
def _make_lm_client() -> httpx.AsyncClient:
    """Build a fresh LM/Mistral httpx client with bounded pool."""
    # connect raised 10 -> 30: a slow TLS handshake to api.mistral.ai can exceed
    # 10s; read/write/pool all inherit MISTRAL_TIMEOUT (180s).
    t = httpx.Timeout(MISTRAL_TIMEOUT, connect=LM_CONNECT_TIMEOUT_S)
    return httpx.AsyncClient(
        timeout=t,
        limits=httpx.Limits(max_connections=LM_MAX_CONNECTIONS, max_keepalive_connections=LM_MAX_KEEPALIVE),
        headers={"Authorization": f"Bearer {MISTRAL_API_KEY}"} if MISTRAL_API_KEY else {},
    )


# ---------------------------------------------------------------------------
# Main call function (adapted from v1 proxy/lm/call.py)
# ---------------------------------------------------------------------------
async def _post_with_429_retry(
    client: httpx.AsyncClient,
    body: dict,
    calibrated: float,
) -> httpx.Response:
    """POST to Mistral with 429 retry logic."""
    for attempt in range(LM_429_MAX_RETRIES + 1):
        try:
            resp = await client.post(MISTRAL_URL + "/chat/completions", json=body)
        except (httpx.ConnectError, httpx.TransportError):
            _lm_breaker.record_failure()
            # Slot release is owned by the caller (mistral_call) finally block.
            raise

        if resp.status_code == 429 and attempt < LM_429_MAX_RETRIES:
            await _lm_rate_limiter.record_429()
            _lm_rate_limiter.update_from_headers(resp.headers)
            ra = _parse_retry_after(resp)
            delay = ra if ra is not None else LM_429_BASE_DELAY
            delay = _jitter(delay)
            await _lm_rate_limiter.release(0, calibrated)
            await asyncio.sleep(delay)
            await _lm_rate_limiter.acquire(calibrated)
            continue
        return resp

    raise RuntimeError("Unreachable: 429 retry loop exited without returning")


async def _post_with_402_backoff(
    client: httpx.AsyncClient,
    body: dict,
    calibrated: float,
    session_key: str = "",
) -> httpx.Response:
    """POST to Mistral with bounded exponential backoff for 402/503.

    Wraps _post_with_429_retry (which handles 429 rate limits). On a 402
    (billing / invalid key) or 503 (overloaded) response, sleeps with
    exponential backoff (base * 2**(attempt-1), capped at the cap) and
    retries, up to LM_402_BACKOFF_MAX_RETRIES times. Previously a 402
    triggered an immediate re-attempt upstream — the #1 retry waste. The
    backoff is deterministic (no jitter) and bounded. After the bounded
    retries are exhausted the final response is returned as-is (a persistent
    402 then fast-fails to the deterministic-4xx path in mistral_call).
    """
    resp = await _post_with_429_retry(client, body, calibrated)
    attempt = 0
    while resp.status_code in (402, 503) and attempt < LM_402_BACKOFF_MAX_RETRIES:
        attempt += 1
        delay = min(
            LM_402_BACKOFF_BASE_DELAY_S * (2 ** (attempt - 1)),
            LM_402_BACKOFF_CAP_S,
        )
        logger.warning(
            "[%s] PHASE 1.2: 402/503 backoff | status=%d | attempt=%d/%d | delay=%.1fs",
            session_key, resp.status_code, attempt,
            LM_402_BACKOFF_MAX_RETRIES, delay,
        )
        await asyncio.sleep(delay)
        resp = await _post_with_429_retry(client, body, calibrated)
    # P1#5: expose the 402/503 backoff attempt count for V2 metrics.
    resp.retry_count = attempt
    return resp


# ---------------------------------------------------------------------------
# Mistral exchange logging (fire-and-forget)
# ---------------------------------------------------------------------------
async def _log_mistral_exchange(
    session_key: str,
    direction: str,
    payload: str,
    *,
    model: str | None = None,
    input_tokens: int | None = None,
    output_tokens: int | None = None,
    status_code: int | None = None,
) -> None:
    """Async fire-and-forget insert of exact Mistral request/response into proxyv2.mistral table."""
    try:
        from proxyv2.db.pool import get_pool
        pool = get_pool()
        await pool.execute(
            "INSERT INTO proxyv2.mistral (session_key, direction, payload, model, input_tokens, output_tokens, status_code) "
            "VALUES ($1, $2, $3, $4, $5, $6, $7)",
            session_key, direction, payload, model, input_tokens, output_tokens, status_code,
        )
    except Exception as e:
        logger.warning("Failed to log Mistral %s for session %s: %s", direction, session_key, e)


def _schedule_mistral_log(session_key: str, direction: str, payload: str, **kwargs) -> None:
    """Schedule a fire-and-forget Mistral exchange log insert (never blocks the caller)."""
    try:
        asyncio.get_running_loop().create_task(_log_mistral_exchange(session_key, direction, payload, **kwargs))
    except Exception as e:
        logger.warning("Failed to schedule Mistral %s log for session %s: %s", direction, session_key, e)


# ---------------------------------------------------------------------------
# Vibe CLI transport (session 20261204_22).
#
# MISTRAL_TRANSPORT="vibe" bypasses the REST API entirely: the prompt is
# written to temp files and the vibe CLI is invoked via
# asyncio.create_subprocess_exec. The REST path below is untouched.
# ---------------------------------------------------------------------------


async def _vibe_dispatch(prompt_text: str, system_prompt: str | None = None) -> VibeResult:
    """Run the vibe CLI and parse its JSON session output into a VibeResult.

    Writes prompt/system to temp files, runs VIBE_BIN with all agent tools
    disabled, parses the --output json session array (last assistant
    message) and reads usage from export.json in the output dir.
    """
    import tempfile
    import shutil

    # 20261204_22 (Defect A): under the systemd user service ~/.local/bin is
    # NOT on PATH, so a bare "vibe" fails with a cryptic FileNotFoundError
    # (Errno 2). Validate the binary up front and raise an actionable error.
    if not (os.path.isabs(VIBE_BIN) and os.path.exists(VIBE_BIN)):
        raise RuntimeError(
            f"VIBE_BIN not found: {VIBE_BIN!r} (set CTXGATE_VIBE_BIN to the "
            "absolute path of the vibe binary, e.g. ~/.local/bin/vibe)"
        )

    tmp_dir = tempfile.mkdtemp(prefix="vibe_")
    try:
        prompt_path = os.path.join(tmp_dir, "prompt.txt")
        with open(prompt_path, "w", encoding="utf-8") as f:
            f.write(prompt_text)

        cmd = [VIBE_BIN, "--prompt-file", prompt_path,
               "--model", "mistral-small",
               "--thinking", "off",
               "--max-turns", "3",
               "--output", "json",
               "--output-dir", tmp_dir,
               "--disabled-tools", "bash",
               "--disabled-tools", "read_file",
               "--disabled-tools", "write_file",
               "--disabled-tools", "edit_file",
               "--disabled-tools", "skill",
               "--time-limit", str(VIBE_TIMEOUT)]
        if system_prompt:
            system_path = os.path.join(tmp_dir, "system.txt")
            with open(system_path, "w", encoding="utf-8") as f:
                f.write(system_prompt)
            cmd[1:1] = ["--system-prompt-file", system_path]

        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout_b, stderr_b = await asyncio.wait_for(
                proc.communicate(), timeout=VIBE_TIMEOUT + 30
            )
        except asyncio.TimeoutError:
            logger.warning("vibe dispatch: timeout after %ds, killing process", VIBE_TIMEOUT + 30)
            try:
                proc.kill()
            except ProcessLookupError:
                pass
            await proc.wait()
            return VibeResult(text="", exit_code=-1)

        exit_code = proc.returncode if proc.returncode is not None else -1
        stdout = stdout_b.decode("utf-8", errors="replace") if stdout_b else ""
        stderr = stderr_b.decode("utf-8", errors="replace") if stderr_b else ""
        if exit_code != 0:
            logger.warning("vibe dispatch: exit_code=%d stderr=%.300s", exit_code, stderr)
            return VibeResult(text="", exit_code=exit_code)

        text = ""
        try:
            session = json.loads(stdout)
            if isinstance(session, list):
                for msg in reversed(session):
                    if not isinstance(msg, dict):
                        continue
                    if msg.get("role") == "assistant" and msg.get("type") == "message":
                        content = msg.get("content")
                        if isinstance(content, list) and content:
                            first = content[0]
                            if isinstance(first, dict) and "text" in first:
                                text = first["text"]
                                break
                        elif isinstance(content, str):
                            text = content
                            break
        except (json.JSONDecodeError, ValueError) as e:
            logger.warning("vibe dispatch: failed to parse session JSON: %s", e)
            return VibeResult(text="", exit_code=exit_code)

        input_tokens = output_tokens = total_tokens = 0
        cost_usd = 0.0
        export_path = os.path.join(tmp_dir, "export.json")
        if os.path.exists(export_path):
            try:
                with open(export_path, "r", encoding="utf-8") as f:
                    export = json.load(f)
                usage = export.get("usage") if isinstance(export, dict) else None
                if isinstance(usage, dict):
                    input_tokens = int(usage.get("input_tokens", 0) or 0)
                    output_tokens = int(usage.get("output_tokens", 0) or 0)
                    total_tokens = int(usage.get("total_tokens", 0) or 0)
                    cost_usd = float(usage.get("cost_usd", 0.0) or 0.0)
            except (json.JSONDecodeError, ValueError, OSError) as e:
                logger.warning("vibe dispatch: failed to read export.json: %s", e)

        return VibeResult(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            cost_usd=cost_usd,
            exit_code=exit_code,
        )
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


async def _vibe_mistral_call(
    messages: list[dict],
    etl_max_output: int = ETL_MAX_OUTPUT,
    temperature: float = 0.3,
    system: str | None = None,
    json_mode: bool = False,
    is_summarization: bool = False,
    return_usage: bool = False,
    session_key: str = "",
    schema: dict | None = None,
    reject_truncated: bool = False,
    max_wait: float | None = None,
    max_tokens: int | None = None,
) -> dict | str | tuple[dict | str, dict] | None:
    """Vibe CLI transport for mistral_call (same signature, no REST).

    Swaps the verbose V2 system prompt for V2_SYSTEM_PROMPT_VIBE, checks
    the circuit breaker, runs _vibe_dispatch, and parses the result the
    same way the REST path does (json fence stripping + _repair_json).
    """
    from proxyv2.summary_prompts import V2_SYSTEM_PROMPT_VIBE
    if is_summarization and (system is None or not system.startswith("You are a semantic delta extractor")):
        system = V2_SYSTEM_PROMPT_VIBE
    elif system and system.startswith("You are a semantic delta extractor"):
        system = V2_SYSTEM_PROMPT_VIBE

    _check_summarize_breaker() if is_summarization else _check_lm_breaker()

    # Build prompt text from user messages only (system goes in --system-prompt-file)
    prompt_text = "\n".join(
        m.get("content", "") if isinstance(m.get("content", ""), str) else str(m.get("content", ""))
        for m in messages
    )

    _schedule_mistral_log(
        session_key, "request", json.dumps({"transport": "vibe", "model": "mistral-small", "messages_count": len(messages)}),
        model="vibe", input_tokens=0, output_tokens=0, status_code=0,
    )

    t0 = time.monotonic()
    result = None
    last_stderr = ""
    for attempt in range(1, VIBE_MAX_RETRIES + 1):
        result = await _vibe_dispatch(prompt_text, system)
        if result.exit_code == 0 and result.text:
            break  # success
        # Failed attempt — log and retry
        if attempt < VIBE_MAX_RETRIES:
            backoff = attempt  # 1s, 2s, ...
            logger.warning(
                "[%s] PHASE 1.2: vibe_retry | attempt=%d/%d | exit_code=%d | backing_off=%ds",
                session_key, attempt, VIBE_MAX_RETRIES, result.exit_code, backoff,
            )
            await asyncio.sleep(backoff)
        else:
            # All retries exhausted
            logger.critical(
                "[%s] PHASE 1.2: VIBE_TRANSPORT_FAILED | all %d attempts exhausted | "
                "last_exit_code=%d | total_latency=%.1fms | "
                "falling_back_to_local | action=check_vibe_service_or_use_bigger_model",
                session_key, VIBE_MAX_RETRIES, result.exit_code,
                (time.monotonic() - t0) * 1000.0,
            )
    latency_ms = (time.monotonic() - t0) * 1000.0

    usage_info = {
        "prompt_tokens": result.input_tokens,
        "completion_tokens": result.output_tokens,
        "total_tokens": result.total_tokens,
        "cost_usd": result.cost_usd,
        "transport": "vibe",
    }

    _schedule_mistral_log(
        session_key, "response", result.text,
        model="vibe",
        input_tokens=result.input_tokens, output_tokens=result.output_tokens,
        status_code=result.exit_code,
    )

    if result.exit_code != 0 or not result.text:
        _get_active_breaker(is_summarization).record_failure()
        logger.error(
            "[%s] PHASE 1.2: vibe_transport_failure | exit_code=%d | latency=%.1fms",
            session_key, result.exit_code, latency_ms,
        )
        if return_usage:
            return {}, usage_info
        return {} if json_mode else ""

    _get_active_breaker(is_summarization).record_success(session_key)
    logger.info(
        "[%s] PHASE 1.2: vibe_transport_ok | prompt_tokens=%d | completion_tokens=%d | latency=%.1fms",
        session_key, result.input_tokens, result.output_tokens, latency_ms,
    )

    text = result.text.strip()
    if json_mode:
        if text.startswith("```"):
            text = text.strip("`")
            first_nl = text.find("\n")
            if first_nl != -1 and ":" not in text[:first_nl] and "{" not in text[:first_nl]:
                text = text[first_nl + 1:]
            text = text.strip()
        if text.endswith("```"):
            text = text[:-3].strip()
        try:
            parsed = _coerce(json.loads(text))
        except (json.JSONDecodeError, ValueError):
            parsed = _repair_json(text)
        if parsed is None:
            logger.warning(
                "[%s] PHASE 1.2: vibe_json_unparseable | raw=%.200s",
                session_key, text,
            )
            if return_usage:
                return {}, usage_info
            return {}
        if return_usage:
            return parsed, usage_info
        return parsed

    if return_usage:
        return text, usage_info
    return text

async def mistral_call(
    messages: list[dict],
    etl_max_output: int = ETL_MAX_OUTPUT,
    temperature: float = 0.3,
    system: str | None = None,
    json_mode: bool = False,
    client: httpx.AsyncClient | None = None,
    is_summarization: bool = False,
    return_usage: bool = False,
    session_key: str = "",
    schema: dict | None = None,
    reject_truncated: bool = False,
    max_wait: float | None = None,
    max_tokens: int | None = None,
) -> dict | str | tuple[dict | str, dict] | None:
    """Execute a single Mistral API call with rate limiting and 429 retry.

    Args:
        messages: List of OpenAI-format message dicts.
        etl_max_output: Maximum tokens in the ETL response (default:
            ETL_MAX_OUTPUT). Used ONLY for rate-limit estimation
            (estimated_chars = len(prompt) + etl_max_output * 4).
            The request payload always sends the fixed
            MISTRAL_SUMMARY_MAX_TOKENS (default 12000) as max_tokens.
        temperature: Sampling temperature.
        system: Optional system prompt (prepended to messages).
        json_mode: If True, expect and parse JSON response.
        client: Optional httpx.AsyncClient. If None, creates a temporary one.
        schema: Optional JSON schema dict. When provided, sets response_format
            to json_schema mode (supersedes json_mode for the request body).
        reject_truncated: If True, reject truncated responses. For
            finish_reason in (length, model_length) the parsed content is
            still returned (str or dict) with finish_reason added to
            usage_info (return_usage=True), so callers can attempt local
            repair (see the V2 delta-layer fallback). For finish_reason='error' the
            response is rejected and None is returned (genuine failure).

    Returns:
        Parsed response (dict for json_mode, str for text mode).
        Empty dict/str on failure.
        (None, usage_info) if reject_truncated and finish_reason='error'.
        (content, usage_info) with finish_reason in usage_info if
        reject_truncated and finish_reason in (length, model_length).
    """
    # Vibe CLI transport (always active; REST path is dead code below)
    return await _vibe_mistral_call(
        messages, etl_max_output, temperature, system,
        json_mode, is_summarization, return_usage, session_key,
        schema, reject_truncated, max_wait, max_tokens,
    )
    own_client = client is None
    if own_client:
        client = _make_lm_client()

    try:
        msgs: list[dict] = list(messages)
        if system:
            msgs.insert(0, {"role": "system", "content": system})

        prompt_text = " ".join(
            m.get("content", "") if isinstance(m.get("content", ""), str) else str(m.get("content", ""))
            for m in msgs
        )
        estimated_chars = len(prompt_text) + etl_max_output * 4
        calibrated = _lm_rate_limiter.calibrated_estimate(estimated_chars)

        _check_summarize_breaker() if is_summarization else _check_lm_breaker()
        _released = False
        try:
            await _lm_rate_limiter.acquire(calibrated, max_wait=max_wait)
        except RateLimitWaitExceeded as e:
            logger.warning(
                "[%s] PHASE 1.2: ratelimit_wait_exceeded | waited=%.1fs | deadline=%.1fs | requested=%d",
                session_key, e.waited, e.deadline, e.amount,
            )
            _released = True  # slot was NOT acquired; nothing to release
            if return_usage:
                return {}, {}
            return {} if json_mode else ""

        # Always send a fixed, always-valid max_tokens, decoupled from the
        # dynamic output-budget math. This avoids the max_tokens=0 case (a
        # prefill-only request that Mistral rejects with a deterministic
        # HTTP 400). The legacy path uses MISTRAL_SUMMARY_MAX_TOKENS (12000);
        # the V2 delta path passes SUMMARY_V2_MAX_TOKENS (14000) explicitly.
        _effective_max_tokens = max_tokens if max_tokens is not None else MISTRAL_SUMMARY_MAX_TOKENS
        body: dict = {
            "model": MISTRAL_MODEL,
            "messages": msgs,
            "max_tokens": _effective_max_tokens,
            "temperature": temperature,
        }
        if schema is not None:
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "cut_summary", "schema": schema},
            }

        # Log exact request body (fire-and-forget)
        _schedule_mistral_log(session_key, "request", json.dumps(body), model=MISTRAL_MODEL)

        t0 = time.monotonic()
        # Bounded exponential backoff for 402/503 (previously these triggered
        # an immediate re-attempt upstream — the #1 retry waste). The 429
        # retry is handled inside _post_with_429_retry (unchanged).
        resp = await _post_with_402_backoff(client, body, calibrated, session_key)
        latency_ms = (time.monotonic() - t0) * 1000.0
        # P1#5: capture the 402/503 backoff attempt count (0 if no backoff).
        _retry_count = int(getattr(resp, "retry_count", 0) or 0)

        # Log exact response body (fire-and-forget)
        _resp_in_tok: int | None = None
        _resp_out_tok: int | None = None
        try:
            _rj = json.loads(resp.text)
            _ru = _rj.get("usage", {})
            if isinstance(_ru, dict):
                _resp_in_tok = _ru.get("prompt_tokens")
                _resp_out_tok = _ru.get("completion_tokens")
        except Exception:
            pass
        _schedule_mistral_log(
            session_key, "response", resp.text,
            input_tokens=_resp_in_tok, output_tokens=_resp_out_tok,
            status_code=resp.status_code,
        )

        if resp.status_code == 200:
            _get_active_breaker(is_summarization).record_success(session_key)
        elif resp.status_code == 429:
            _get_active_breaker(is_summarization).record_failure()

        _lm_rate_limiter.update_from_headers(resp.headers)
        if resp.status_code != 429:
            await _lm_rate_limiter.record_success_response()

        if resp.status_code != 200:
            await _lm_rate_limiter.release(0, calibrated)
            _released = True
            if 400 <= resp.status_code < 500:
                # Deterministic client error (e.g. 400 invalid_request).
                # The payload is structurally wrong; retrying with the same
                # payload will 400 every time. Return a marker dict so the
                # self-heal caller can fail fast to the local fallback
                # WITHOUT burning exponential-backoff retries.
                _body_preview = resp.text[:500] if resp.text else ""
                logger.warning(
                    "[%s] PHASE 1.2: deterministic_4xx | status=%d | body=%.300s",
                    session_key, resp.status_code, _body_preview,
                )
                if return_usage:
                    return {"__deterministic_4xx": True, "status_code": resp.status_code, "body": _body_preview}, {}
                return {"__deterministic_4xx": True, "status_code": resp.status_code, "body": _body_preview}
            # 5xx / 429 / other: genuinely transient. Keep existing behaviour
            # (empty dict/str) so the self-heal caller retries with backoff.
            if return_usage:
                return {}, {}
            return {} if json_mode else ""

        data = resp.json()
        usage_info = data.get("usage", {}) if isinstance(data.get("usage"), dict) else {}
        # P1#5: surface the 402/503 backoff attempt count to callers.
        usage_info["retry_count"] = _retry_count
        first_choice = data.get("choices", [{}])[0]
        finish_reason = first_choice.get("finish_reason", "unknown")
        prompt_tokens = usage_info.get("prompt_tokens", 0)
        completion_tokens = usage_info.get("completion_tokens", 0)
        logger.info(
            "[%s] PHASE 1.2: LM circuit breaker CLOSED | model=%s | prompt_tokens=%d | completion_tokens=%d | finish_reason=%s | latency=%.1fms",
            session_key, data.get("model", "?"), prompt_tokens, completion_tokens, finish_reason, latency_ms,
        )

        if reject_truncated and finish_reason == "error":
            logger.warning(
                "mistral_call: truncated response rejected (finish_reason=%s, max_tokens=%d, usage=%s)",
                finish_reason, etl_max_output, usage_info,
            )
            return (None, usage_info) if return_usage else None

        if reject_truncated and finish_reason in ("length", "model_length"):
            # Fix 5 (session 20261113_21): return the truncated content instead of
            # None so the caller can attempt local repair. The
            # finish_reason is added to usage_info so the caller can detect that
            # this response was truncated and must be repaired/validated.
            usage_info = dict(usage_info)
            usage_info["finish_reason"] = finish_reason
            logger.warning(
                "mistral_call: truncated_response_returned (finish_reason=%s, max_tokens=%d, usage=%s)",
                finish_reason, etl_max_output, usage_info,
            )

        actual_tokens = usage_info.get("total_tokens", 0)
        await _lm_rate_limiter.release(actual_tokens, calibrated)
        _released = True

        parsed = parse_lm_response(data, json_mode)
        if return_usage:
            return parsed, usage_info
        return parsed
    finally:
        if not _released:
            await _lm_rate_limiter.release(0, calibrated)
        if own_client:
            await client.aclose()


# ---------------------------------------------------------------------------
# Database loading (adapted from v1 proxy/db/events.py)
# ---------------------------------------------------------------------------
async def load_to_database(
    pool,
    task_uuid,
    messages: list[dict],
    response_data: dict | str,
) -> None:
    """Insert events into proxy.events table.

    Inserts one row per message plus one row for the assistant response.
    Uses the same race-safe per-task seq pattern as v1.
    """
    if pool is None:
        return

    try:
        # Insert each message
        for msg in messages:
            role = msg.get("role", "user")
            content = msg.get("content", "")
            if not isinstance(content, str):
                content = json.dumps(content)
            await _insert_event_row(pool, task_uuid, role, content)

        # Insert the assistant response
        if isinstance(response_data, str):
            resp_content = response_data
        elif isinstance(response_data, dict):
            resp_content = json.dumps(response_data)
        else:
            resp_content = str(response_data)
        await _insert_event_row(pool, task_uuid, "assistant", resp_content)
    except Exception:
        pass  # DB errors are non-fatal


async def _insert_event_row(pool, task_uuid, role: str, content: str, meta=None) -> tuple:
    """Insert one proxy.events row with a race-safe per-task seq."""
    async with pool.acquire() as conn:
        async with conn.transaction():
            await conn.execute(
                'SELECT 1 FROM proxy.tasks WHERE id=$1 FOR UPDATE',
                task_uuid,
            )
            ns = await conn.fetchval(
                'SELECT COALESCE(MAX(seq), -1) + 1 FROM proxy.events WHERE task_id=$1',
                task_uuid,
            )
            if meta is None:
                eid = await conn.fetchval(
                    'INSERT INTO proxy.events (task_id, seq, role, content) '
                    'VALUES ($1,$2,$3,$4) RETURNING id',
                    task_uuid, ns, role, content,
                )
            else:
                eid = await conn.fetchval(
                    'INSERT INTO proxy.events (task_id, seq, role, content, meta) '
                    'VALUES ($1,$2,$3,$4,$5) RETURNING id',
                    task_uuid, ns, role, content, meta,
                )
            return eid, ns


# ---------------------------------------------------------------------------
# Lifespan helpers
# ---------------------------------------------------------------------------
async def create_mistral_client() -> httpx.AsyncClient:
    """Create the shared Mistral httpx client."""
    return _make_lm_client()


async def create_db_pool(dsn: str):
    """Create an asyncpg connection pool with retry logic."""
    import asyncpg
    last_err = None
    for attempt in range(5):
        try:
            return await asyncpg.create_pool(dsn, min_size=DB_POOL_MIN, max_size=DB_POOL_MAX)
        except (OSError, asyncpg.PostgresError) as e:
            last_err = e
            await asyncio.sleep(min(2 ** attempt, 30))
    if last_err:
        raise last_err
    return None


async def close_mistral_client(client: httpx.AsyncClient) -> None:
    """Close the Mistral httpx client."""
    if client is not None:
        await client.aclose()


__all__ = [
    "MISTRAL_URL", "MISTRAL_MODEL", "MISTRAL_TIMEOUT", "MISTRAL_API_KEY",
    "MistralRateLimiter", "_lm_rate_limiter",
    "_CircuitBreaker", "_summarize_breaker", "_check_summarize_breaker", "_get_active_breaker", "_lm_breaker", "_check_lm_breaker", "_BreakerOpen",
    "_TokenBucket",
    "_parse_retry_after", "_jitter",
    "LM_429_MAX_RETRIES", "LM_429_RETRY_AFTER_CAP", "LM_429_BASE_DELAY",
    "_repair_json", "_empty_diag", "_coerce",
    "parse_lm_response", "record_lm_metrics",
    "_make_lm_client", "mistral_call",
    "VibeResult", "_vibe_dispatch", "_vibe_mistral_call",
    "_log_mistral_exchange", "_schedule_mistral_log",
    "load_to_database",
    "create_mistral_client", "create_db_pool", "close_mistral_client",
]

