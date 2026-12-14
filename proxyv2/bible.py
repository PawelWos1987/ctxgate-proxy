"""Phase 0 - the Bible: single source of truth for an incoming message set.

When a message arrives from goose to the proxy, build_bible produces a
complete, self-describing object capturing EVERYTHING the rest of the pipeline
needs to know about that message:

* the full message structure (list of dicts with role / content / tools),
* a stable per-message identity (SHA256) for every message,
* a per-message token count (via gigatoken exclusively),
* the total token count (via gigatoken on the rendered chat template),
* the rolling-hash state describing the uncut tail (O(1) comparison),
* the cut-history buffer state (chunkedbuffer) carried across requests.

The Bible is immutable-by-convention: build it once per request and read from
it. Phase 1 (the precise cut) consumes a Bible and returns a new one.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from proxyv2.config import CutConfig
from proxyv2.rolling_hash import RollingHash, message_sha256

# The ONLY allowed token counter is gigatoken, reached through the reference
# implementation in proxy.token (gt_core + exact). We import it here so that
# proxyv2 never touches tiktoken/transformers directly.
from proxyv2.tok.exact import exact_count_messages, exact_count_string
from proxyv2.tok.gt_core import _flatten_content


@dataclass
class MessageRecord:
    """Per-message facts captured by the Bible."""
    index: int
    role: str
    identity: str            # 16-hex SHA256 identity
    token_count: int         # gigatoken count for this message's content
    content_chars: int       # normalized content length (debug aid)


@dataclass
class Bible:
    """Complete knowledge about an incoming message set.

    Attributes
    ----------
    messages : list[dict]
        The full OpenAI-format message list (role / content / tool_calls ...).
    identities : list[str]
        Per-message SHA256 identities, aligned with messages.
    per_message_tokens : list[int]
        Per-message gigatoken counts, aligned with messages.
    total_tokens : int
        Gigatoken count of the full rendered prompt (chat template applied).
    rolling_hash : RollingHash
        Rolling-hash state over the per-message identities (uncut tail).
    tail_hash : tuple[int, int]
        The (h1, h2) double-modulus fingerprint of the full sequence.
    cut_history : Buffer
        The chunkedbuffer holding prior cut-history entries for this session.
    config : CutConfig
        Threshold / budget configuration used by the cut.
    session_key : str
        Logical session identifier (for the cut-history buffer keying).
    task_id : str
        Optional task identifier.
    model : str
        Model name / local path used for tokenizer resolution.
    records : list[MessageRecord]
        Convenience per-message records.
    """
    messages: list[dict]
    identities: list[str]
    per_message_tokens: list[int]
    total_tokens: int
    rolling_hash: RollingHash
    tail_hash: tuple[int, int]
    cut_history: object          # chunkedbuffer.Buffer (kept as object for typing)
    config: CutConfig
    session_key: str = ""
    task_id: str = ""
    model: str = "default"
    records: list[MessageRecord] = field(default_factory=list)

    @property
    def threshold(self) -> int:
        """Effective input threshold the cut must land at-or-under."""
        return self.config.threshold

    @property
    def post_cut_floor(self) -> int:
        """The post-cut ceiling: int(MAX_INPUT * POST_CUT_FLOOR_RATIO).

        After a cut, the remaining tokens must be <= this value.
        """
        return self.config.post_cut_floor

    def is_over_threshold(self) -> bool:
        """True if the total token count exceeds the configured threshold."""
        return self.total_tokens > self.threshold



def _per_message_token_count(msg: dict, model: str) -> int:
    """Gigatoken count for a single message (content + tool-call arguments)."""
    content = _flatten_content(msg.get("content"))
    total = exact_count_string(content, model) if content else 0
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list):
        import json
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function", {})
            if isinstance(fn, dict):
                args = fn.get("arguments", "")
                if isinstance(args, str) and args:
                    total += exact_count_string(args, model)
                elif isinstance(args, dict):
                    total += exact_count_string(json.dumps(args), model)
    return total


def build_bible(
    messages: list[dict],
    config: CutConfig | None = None,
    *,
    session_key: str = "",
    task_id: str = "",
    model: str | None = None,
    cut_history: object | None = None,
) -> Bible:
    """Build the Phase-0 Bible for an incoming message set.

    Parameters
    ----------
    messages : list[dict]
        The full OpenAI-format message list from goose.
    config : CutConfig, optional
        Threshold configuration. Defaults to CutConfig.
    session_key, task_id : str
        Session / task identifiers for cut-history keying.
    model : str, optional
        Model name / local path for tokenizer resolution. Falls back to
        config.model.
    cut_history : Buffer, optional
        An existing chunkedbuffer to carry forward (e.g. from a prior request).
        If None, a fresh empty Buffer is created.

    Returns
    -------
    Bible
        The complete, self-describing object for this message set.
    """
    from proxyv2.vendor.chunkedbuffer import Buffer

    config = config or CutConfig()
    model = model or config.model
    msgs = list(messages)

    identities = [message_sha256(m) for m in msgs]
    per_msg = [_per_message_token_count(m, model) for m in msgs]
    total = exact_count_messages(msgs, model)

    rh = RollingHash.from_messages(msgs)

    if cut_history is None:
        cut_history = Buffer()

    records = [
        MessageRecord(
            index=i,
            role=m.get("role", ""),
            identity=identities[i],
            token_count=per_msg[i],
            content_chars=len(_flatten_content(m.get("content"))),
        )
        for i, m in enumerate(msgs)
    ]

    return Bible(
        messages=msgs,
        identities=identities,
        per_message_tokens=per_msg,
        total_tokens=total,
        rolling_hash=rh,
        tail_hash=rh.fingerprint(),
        cut_history=cut_history,
        config=config,
        session_key=session_key,
        task_id=task_id,
        model=model,
        records=records,
    )
