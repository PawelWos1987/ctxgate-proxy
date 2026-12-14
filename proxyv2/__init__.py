"""proxyv2 - standalone context-window management package.

Phase 0: Bible construction (single source of truth for an incoming message set).
Phase 1: Precise surgical cut (one cut per request, lands as close to the
         threshold as achievable, recorded in the chunkedbuffer cut-history).
Phase 2: State-card enrichment (render the CurrentState into a compact
         state card, insert at the addendum index, prepare vLLM body).
Phase 3: Response validation + SSE streaming (validate vLLM response, repair,
         stream back to Goose via Server-Sent Events).

Token counting is delegated exclusively to gigatoken (via proxy.token.gt_core).
The cut algorithm is delegated exclusively to agent-message-trim.
Cut history is stored in chunkedbuffer.
"""
from proxyv2.bible import Bible, build_bible
from proxyv2.config import CutConfig
from proxyv2.cut import CutResult, precise_cut
from proxyv2.enrich import build_state_card, prepare_for_vllm
from proxyv2.phase3 import phase3_handler, stream_sse_response, validate_response
from proxyv2.rolling_hash import RollingHash, message_sha256
from proxyv2.summarize import CutSummary
from proxyv2.validate import ValidationResult, validate_openai_conformance

__all__ = [
    "Bible", "build_bible",
    "RollingHash", "message_sha256",
    "precise_cut", "CutResult",
    "CutConfig",
    "ValidationResult", "validate_openai_conformance",
    "CutSummary",
    "build_state_card", "prepare_for_vllm",
    "phase3_handler", "validate_response", "stream_sse_response",
]
