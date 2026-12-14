"""proxyv2 worker module.

Priority-based async task scheduler for Mistral API calls.
Handles cut-triggered summarization as top-priority (CRITICAL) tasks.

The worker is in-process (not a separate process). It's an async task
scheduler within the same event loop. "Workers" here means concurrent
async tasks, not OS threads.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import IntEnum

from proxyv2.config import (
    WORKER_BACKOFF_CAP_S,
    WORKER_DEFAULT_TIMEOUT_S,
    WORKER_MAX_CONCURRENT,
    WORKER_OUTAGE_THRESHOLD,
)
from proxyv2.summarize import (
    MISTRAL_MODEL,
    CutSummary,
    summarize_all_parallel,
)

logger = logging.getLogger("proxyv2.worker")


class Priority(IntEnum):
    CRITICAL = 0   # cut==true summarization — highest priority
    NORMAL = 1     # background tasks


@dataclass
class WorkerMetrics:
    """Accumulated metrics for the summarization worker."""

    calls_total: int = 0
    calls_failed: int = 0
    latency_ms_total: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0


class OutageTracker:
    """Tracks consecutive failures and manages outage/backoff state.

    After 3+ consecutive failures the tracker enters "outage" mode.
    While in outage mode, should_skip() returns True and callers
    should skip the upstream call entirely.

    Backoff formula: min(cap, 2 ** min(failures, 6)) seconds (cap=60).
    A single success resets the failure count and exits outage mode.
    Outage mode auto-expires after backoff_seconds() elapse, allowing
    a probe attempt to break the outage cycle.
    """

    OUTAGE_THRESHOLD = WORKER_OUTAGE_THRESHOLD
    BACKOFF_CAP = WORKER_BACKOFF_CAP_S

    def __init__(self) -> None:
        self._consecutive_failures = 0
        self._outage_since: float = 0.0

    @property
    def consecutive_failures(self) -> int:
        return self._consecutive_failures

    @property
    def in_outage(self) -> bool:
        if self._consecutive_failures < self.OUTAGE_THRESHOLD:
            return False
        # Auto-recover after backoff period elapses
        if self._outage_since > 0:
            elapsed = time.monotonic() - self._outage_since
            if elapsed >= self.backoff_seconds():
                return False
        return True

    def record_failure(self) -> None:
        was_in_outage = self.in_outage
        self._consecutive_failures += 1
        if self._consecutive_failures >= self.OUTAGE_THRESHOLD and not was_in_outage:
            self._outage_since = time.monotonic()
        elif self._consecutive_failures > self.OUTAGE_THRESHOLD:
            # Reset timer on each additional failure to extend backoff
            self._outage_since = time.monotonic()

    def record_success(self) -> None:
        self._consecutive_failures = 0
        self._outage_since = 0.0

    def should_skip(self) -> bool:
        return self.in_outage

    def backoff_seconds(self) -> float:
        return min(self.BACKOFF_CAP, 2 ** min(self._consecutive_failures, 6))

def _empty_summary() -> CutSummary:
    """Create an empty (degraded) CutSummary."""
    return CutSummary(
        tokens_used=0,
        model=MISTRAL_MODEL,
        timestamp=datetime.now(timezone.utc).isoformat(),
        success_count=0,
        degraded=True,
    )


class SummarizationWorker:
    """Async worker that processes Mistral summarization tasks by priority.

    Uses a semaphore to limit concurrent Mistral calls to MAX_CONCURRENT.
    CRITICAL tasks are processed before NORMAL tasks.

    The worker is a singleton created at server startup and stopped at shutdown.
    """

    MAX_CONCURRENT = WORKER_MAX_CONCURRENT  # Max parallel Mistral calls
    # Overall summarization window: 180s comfortably covers a
    # slow-but-valid Mistral delta call with headroom for retries.
    DEFAULT_TIMEOUT = WORKER_DEFAULT_TIMEOUT_S  # Seconds

    def __init__(self):
        self._queue: asyncio.PriorityQueue = asyncio.PriorityQueue()
        self._semaphore = asyncio.Semaphore(self.MAX_CONCURRENT)
        self._counter = 0  # tiebreaker for same-priority tasks
        self._workers: list[asyncio.Task] = []
        self._running = False
        self._outage_tracker = OutageTracker()
        self._metrics = WorkerMetrics()

    @property
    def running(self) -> bool:
        return self._running


    async def start(self, num_workers: int = 4) -> None:
        """Start the worker pool.

        Args:
            num_workers: Number of concurrent async worker coroutines.
        """
        if self._running:
            logger.warning("SummarizationWorker already running")
            return

        self._running = True
        self._workers = []
        for i in range(num_workers):
            task = asyncio.create_task(
                self._worker_loop(i),
                name=f"summarization-worker-{i}",
            )
            self._workers.append(task)

        logger.info("worker started")

    async def stop(self) -> None:
        """Gracefully stop the worker pool.

        Sends None sentinels to each worker to signal shutdown,
        then awaits their completion.
        """
        if not self._running:
            return

        self._running = False

        # Send sentinel to each worker
        for _ in self._workers:
            await self._queue.put((Priority.NORMAL, self._counter, None))
            self._counter += 1

        # Await all workers to finish
        if self._workers:
            await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()

        logger.info("worker stopped")

    async def _worker_loop(self, worker_id: int) -> None:
        """Main loop for a single worker coroutine.

        Pulls tasks from the priority queue and executes them.
        Exits when a None sentinel is received.
        """
        while True:
            try:
                item = await self._queue.get()
            except asyncio.CancelledError:
                break

            priority, _, task_fn = item

            if task_fn is None:
                # Sentinel: shutdown signal
                self._queue.task_done()
                break

            try:
                await self._semaphore.acquire()
                try:
                    await task_fn()
                finally:
                    self._semaphore.release()
            except asyncio.CancelledError:
                break
            except Exception as e:
                logger.error(
                    "Worker %d: task failed: %s", worker_id, e, exc_info=True
                )
            finally:
                self._queue.task_done()

    async def submit_and_await(
        self,
        messages: list[dict],
        client=None,
        timeout: float | None = None,
        session_key: str = "",
    ) -> CutSummary:
        """Submit the V2 delta summarization task and await the result.

        This is the main entry point called from server.py when cut==true.
        Blocks until the Mistral delta call completes (or timeout).

        The success_count field on the CutSummary indicates whether the
        V2 state write succeeded (1) or fell back to local (0).

        Args:
            messages: The dropped messages from the Phase-1 cut.
            client: Optional shared httpx.AsyncClient.
            timeout: Maximum seconds to wait (default 30s).
            session_key: Session identifier for DB persistence.

        Returns:
            CutSummary with success_count=1 on a successful state write,
            0 on local fallback.
        """
        if not messages:
            return _empty_summary()

        # Skip if in outage mode
        if self._outage_tracker.should_skip():
            return _empty_summary()

        effective_timeout = timeout or self.DEFAULT_TIMEOUT

        # Create a future that will be resolved when all 4 calls complete
        loop = asyncio.get_event_loop()
        result_future: asyncio.Future = loop.create_future()

        async def _run_all() -> None:
            """Execute the V2 delta summarization call and resolve the future."""
            self._metrics.calls_total += 1
            start = time.monotonic()
            try:
                summary = await summarize_all_parallel(
                    messages, client=client, timeout=effective_timeout,
                    session_key=session_key,
                )
                elapsed_ms = (time.monotonic() - start) * 1000.0
                self._metrics.latency_ms_total += elapsed_ms

                # Partial success is still success
                if summary.success_count >= 1:
                    was_in_outage = self._outage_tracker.in_outage
                    self._outage_tracker.record_success()
                    if was_in_outage:
                        logger.info("outage cleared")
                else:
                    # Total failure
                    self._metrics.calls_failed += 1
                    self._outage_tracker.record_failure()
                    if self._outage_tracker.consecutive_failures == OutageTracker.OUTAGE_THRESHOLD:
                        logger.warning(
                            "outage entered after %d consecutive failures",
                            self._outage_tracker.consecutive_failures,
                        )

                if not result_future.done():
                    result_future.set_result(summary)
            except asyncio.TimeoutError:
                elapsed_ms = (time.monotonic() - start) * 1000.0
                self._metrics.latency_ms_total += elapsed_ms
                self._metrics.calls_failed += 1
                self._outage_tracker.record_failure()
                if self._outage_tracker.consecutive_failures == OutageTracker.OUTAGE_THRESHOLD:
                    logger.warning(
                        "outage entered after %d consecutive failures",
                        self._outage_tracker.consecutive_failures,
                    )
                logger.warning(
                    "summarization call timed out after %.1fs", effective_timeout
                )
                if not result_future.done():
                    result_future.set_result(_empty_summary())
            except Exception as e:
                elapsed_ms = (time.monotonic() - start) * 1000.0
                self._metrics.latency_ms_total += elapsed_ms
                self._metrics.calls_failed += 1
                self._outage_tracker.record_failure()
                if self._outage_tracker.consecutive_failures == OutageTracker.OUTAGE_THRESHOLD:
                    logger.warning(
                        "outage entered after %d consecutive failures",
                        self._outage_tracker.consecutive_failures,
                    )
                logger.warning("summarization call failed: %s", e)
                if not result_future.done():
                    result_future.set_result(_empty_summary())

        # Submit as a CRITICAL priority task
        self._counter += 1
        await self._queue.put((Priority.CRITICAL, self._counter, _run_all))

        # Await the result with an outer timeout as safety net
        try:
            result = await asyncio.wait_for(
                result_future, timeout=effective_timeout + 5.0
            )
            return result
        except asyncio.TimeoutError:
            logger.warning(
                "summarization call timed out after %.1fs", effective_timeout + 5.0
            )
            return _empty_summary()
        except Exception as e:
            logger.warning("summarization call failed: %s", e)
            return _empty_summary()

