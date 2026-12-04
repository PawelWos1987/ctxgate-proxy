"""Exact token counting powered by Gigatoken (the sole counter).

Public API: exact_count_messages, exact_count_string, exact_count_payload,
and their async counterparts. Internals live in proxy.token.gt_core."""
from __future__ import annotations

import asyncio
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor

from proxyv2.tok.gt_core import (
    _fast_encode,
    _get_tokenizer,
    _sanitize_for_template,
)

log = logging.getLogger("ctxgate-proxy")

# Re-export internals for backward compatibility
__all__ = [
    "exact_count_messages", "exact_count_string", "exact_count_payload",
    "async_exact_count_messages", "async_exact_count_string", "async_exact_count_payload",
    "_get_tokenizer", "_fast_encode",
]


def exact_count_messages(messages: list[dict], model_name: str) -> int:
    """Count EXACT tokens for a list of chat messages using the model tokenizer.

    Applies the chat template to get the true prompt that will be sent.
    If the template fails, falls back to direct gigatoken encoding per message.
    """
    if not messages:
        return 0
    tok = _get_tokenizer(model_name)
    cleaned = _sanitize_for_template(messages)
    try:
        rendered = tok.apply_chat_template(cleaned, tokenize=False, add_generation_prompt=True)
        ids = _fast_encode(rendered, add_special_tokens=False)
        return len(ids)
    except Exception as e:
        log.debug("Chat template failed (%s); using direct per-message encode", e)
        total = 0
        for m in cleaned:
            c = m.get('content', '')
            if isinstance(c, str) and c:
                total += len(_fast_encode(c, add_special_tokens=False))
            tcs = m.get('tool_calls')
            if isinstance(tcs, list):
                for tc in tcs:
                    if isinstance(tc, dict):
                        fn = tc.get('function', {})
                        if isinstance(fn, dict):
                            args = fn.get('arguments', '')
                            if isinstance(args, str) and args:
                                total += len(_fast_encode(args, add_special_tokens=False))
                            elif isinstance(args, dict):
                                total += len(_fast_encode(json.dumps(args), add_special_tokens=False))
        return total


def exact_count_string(text: str, model_name: str) -> int:
    """Count exact tokens for a plain string."""
    _get_tokenizer(model_name)
    return len(_fast_encode(text, add_special_tokens=False))


def exact_count_payload(body: dict, model_name: str) -> int:
    """Count exact tokens for the FULL vLLM request payload."""
    total = 0
    msgs = body.get("messages", [])
    if msgs:
        total += exact_count_messages(msgs, model_name)
    tools = body.get("tools")
    if tools:
        total += exact_count_string(json.dumps(tools), model_name)
    tc = body.get("tool_choice")
    if tc:
        total += exact_count_string(str(tc), model_name)
    return total


# ---------------------------------------------------------------------------
# Async wrappers — offload CPU-bound gigatoken encoding to a dedicated thread pool
# ---------------------------------------------------------------------------

_gt_executor: ThreadPoolExecutor | None = None


def _get_gt_executor() -> ThreadPoolExecutor:
    """Lazily create a dedicated thread pool for gigatoken operations."""
    global _gt_executor
    if _gt_executor is None:
        max_workers = int(os.environ.get("CTXGATE_GT_MAX_WORKERS", "128"))
        _gt_executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="gigatoken")
    return _gt_executor


async def async_exact_count_messages(messages: list[dict], model_name: str) -> int:
    """Non-blocking exact token count for messages via gigatoken thread pool."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_get_gt_executor(), lambda: exact_count_messages(messages, model_name))


async def async_exact_count_string(text: str, model_name: str) -> int:
    """Non-blocking exact token count for a string via gigatoken thread pool."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_get_gt_executor(), lambda: exact_count_string(text, model_name))


async def async_exact_count_payload(body: dict, model_name: str) -> int:
    """Non-blocking exact token count for full payload via gigatoken thread pool."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(_get_gt_executor(), lambda: exact_count_payload(body, model_name))
