"""Gigatoken core: tokenizer loading, fast encoding, content flattening, template sanitization."""
from __future__ import annotations

import json
import logging
import os
import threading

log = logging.getLogger("ctxgate-proxy")

_tokenizer = None
_tokenizer_model: str | None = None
_gt_tokenizer = None
_gt_local = threading.local()


def _get_tokenizer(model_name: str):
    """Load the model tokenizer config and initialize Gigatoken as the sole counter.

    Resolution order:
    1. CTXGATE_QWEN_TOKENIZER env var → use its parent directory
    2. model_name as a local directory path (if it exists on disk)
    3. model_name as a model hub identifier (config source)
    """
    global _tokenizer, _tokenizer_model, _gt_tokenizer
    if _tokenizer is not None and _tokenizer_model == model_name:
        return _tokenizer

    from transformers import AutoTokenizer

    local_path = None
    tok_env = os.environ.get("CTXGATE_QWEN_TOKENIZER", "")
    if tok_env:
        if os.path.isfile(tok_env):
            local_path = os.path.dirname(tok_env)
        elif os.path.isdir(tok_env):
            local_path = tok_env
    if local_path is None and os.path.isdir(model_name):
        local_path = model_name

    if local_path:
        _tokenizer = AutoTokenizer.from_pretrained(local_path)
    else:
        _tokenizer = AutoTokenizer.from_pretrained(model_name)

    try:
        import gigatoken as gt
        _gt_tokenizer = gt.Tokenizer(_tokenizer).as_hf()
    except ImportError:
        log.critical(
            "gigatoken is required as the sole token counter but could not be imported. "
            "Install it with: pip install gigatoken")
        raise RuntimeError(
            "gigatoken is required as the sole token counter but could not be imported. "
            "There is no HF fallback. Install it with: pip install gigatoken")

    _tokenizer_model = model_name
    return _tokenizer


def _fast_encode(text: str, add_special_tokens: bool = False) -> list:
    """Encode text using Gigatoken (the sole token counter).

    Uses a thread-local tokenizer instance to avoid serialization while
    keeping the non-thread-safe Rust backend isolated per thread.
    """
    tok = getattr(_gt_local, "tokenizer", None)
    if tok is None:
        import gigatoken as gt
        tok = gt.Tokenizer(_tokenizer).as_hf()
        _gt_local.tokenizer = tok
    return tok.encode(text, add_special_tokens=add_special_tokens)


def _flatten_content(content) -> str:
    """Flatten multimodal content (list of parts) into a plain string."""
    if content is None:
        return ''
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                ptype = p.get('type', '')
                if ptype == 'text':
                    parts.append(str(p.get('text', '')))
                elif 'text' in p:
                    parts.append(str(p['text']))
            elif isinstance(p, str):
                parts.append(p)
        return ' '.join(parts)
    return str(content)


def _sanitize_for_template(messages: list[dict]) -> list[dict]:
    """Strip non-standard keys and normalize values before applying chat template."""
    allowed = {'role', 'content', 'tool_calls', 'name', 'tool_call_id'}
    cleaned = []
    for m in messages:
        if not isinstance(m, dict):
            continue
        entry = {k: v for k, v in m.items() if k in allowed}
        entry['content'] = _flatten_content(entry.get('content'))
        tcs = entry.get('tool_calls')
        if isinstance(tcs, list):
            normalized_tcs = []
            for tc in tcs:
                if not isinstance(tc, dict):
                    continue
                nc = dict(tc)
                fn = nc.get('function')
                if isinstance(fn, dict):
                    args = fn.get('arguments')
                    if isinstance(args, str):
                        try:
                            fn_args_parsed = json.loads(args)
                            if isinstance(fn_args_parsed, dict):
                                nc['function'] = {**fn, 'arguments': fn_args_parsed}
                            else:
                                nc['function'] = {**fn, 'arguments': {'value': fn_args_parsed}}
                        except (json.JSONDecodeError, TypeError):
                            pass
                normalized_tcs.append(nc)
            entry['tool_calls'] = normalized_tcs
        cleaned.append(entry)
    return cleaned


__all__ = ["_get_tokenizer", "_fast_encode", "_flatten_content", "_sanitize_for_template"]
