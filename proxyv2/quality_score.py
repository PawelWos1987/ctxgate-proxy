"""proxyv2 deterministic state-card quality score (PHASE 1.2).

A PURE, deterministic 0-100 data-quality score for the Mistral state-card
(delta) output. No LLM-as-judge, no extra API call, no randomness, no I/O.
It is a pure function of the parsed delta + the merged CurrentState, so it is
fast and reproducible. The score tells the operator, from the logs, whether
the Mistral output is high-quality and WHICH dimension is weak (so they know
what to improve in the prompt).

Dimensions (weighted sum -> 0-100):
  core        40%  objective / execution_position / next_action present & sized
  specificity 30%  ratio of chars that are concrete identifiers (paths, symbols,
                         commit hashes, URLs, test names, numbers/line refs)
  work        20%  active_work item completeness (id/desc/status/evidence)
  concision   10%  rendered state-digest length (compact = good)

Gate: degraded=True (Mistral failed -> local fallback) OR state is None ->
score 0, verdict "FALLBACK", weakness "mistral_unavailable_or_invalid_output".

Leaf module: imports only stdlib `re` plus proxyv2.session_state_model (for
TaskStatus / validate_state) and proxyv2.summary_prompts (for
render_state_digest). No circular imports, no I/O.
"""
from __future__ import annotations

import re
from typing import Any

from proxyv2.session_state_model import TaskStatus, validate_state
from proxyv2.summary_prompts import render_state_digest

# ---------------------------------------------------------------------------
# Specific-token patterns (deterministic). A "specific token" is a concrete
# identifier, not vague prose. Every character covered by ANY match is counted
# as "specific".
# ---------------------------------------------------------------------------
_SPECIFIC_PATTERNS = [
    # URL
    re.compile(r"https?://[^\s\"\"]+"),
    # file path (contains a slash; at least one segment on each side)
    re.compile(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_./-]+"),
    # commit hash (7-40 hex)
    re.compile(r"\b[0-9a-f]{7,40}\b"),
    # test name (contains "test", case-insensitive)
    re.compile(r"\b\w*test\w*\b", re.IGNORECASE),
    # code symbol: word of length >= 4 (filtered further by _is_specific_symbol)
    re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b"),
    # number (>= 2 digits) / line ref (:123)
    re.compile(r"\b\d{2,}\b"),
    re.compile(r":\d{2,5}\b"),
]

# The generic symbol pattern; only words that are genuinely camelCase/snake_case
# count as specific (a plain long English word does not).
_SYMBOL_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]{3,}\b")

_VALID_STATUSES = frozenset(s.value for s in TaskStatus)
_TERMINAL_STATUSES = frozenset({TaskStatus.DONE.value, TaskStatus.SHIPPED.value})


def _is_specific_symbol(tok: str) -> bool:
    """True if a word token is a concrete code symbol (camelCase/snake_case).

    A plain long English word (no underscore, no lower->upper transition) is
    NOT a specific token. Deterministic.
    """
    if "_" in tok:
        return True
    for i in range(1, len(tok)):
        if tok[i].isupper() and tok[i - 1].islower():
            return True
    return False


def _specific_char_mask(text: str) -> tuple:
    """Return (set of char indices that are part of a specific token, total
    non-space char count) for `text`. Deterministic.
    """
    marked = set()
    for pat in _SPECIFIC_PATTERNS:
        for m in pat.finditer(text):
            if pat is _SYMBOL_RE and not _is_specific_symbol(m.group(0)):
                continue
            for i in range(m.start(), m.end()):
                marked.add(i)
    non_space = sum(1 for c in text if not c.isspace())
    return marked, non_space


def _specificity(text: str) -> int:
    """0-100: ratio of chars that are concrete identifiers, clamped 0..1.

    If the text has fewer than 20 non-space chars there is too little to
    judge -> 0.
    """
    marked, non_space = _specific_char_mask(text)
    if non_space < 20:
        return 0
    specific_chars = sum(1 for i in marked if i < len(text) and not text[i].isspace())
    ratio = specific_chars / non_space
    ratio = max(0.0, min(1.0, ratio))
    return int(round(100 * ratio))


def _core(state: Any) -> int:
    """0-100: the three core fields the agent most needs."""
    if hasattr(state, "objective"):
        obj = (state.objective or "").strip()
        pos = (state.execution_position or "").strip()
        na = (state.next_action or "").strip()
    else:
        obj = str(state.get("objective") or "").strip()
        pos = str(state.get("execution_position") or "").strip()
        na = str(state.get("next_action") or "").strip()

    def _score(s, full, half, min_len):
        if not s:
            return 0
        return full if len(s) >= min_len else half

    return (_score(obj, 40, 20, 10)
            + _score(pos, 30, 15, 10)
            + _score(na, 30, 15, 8))


def _work(state: Any) -> int:
    """0-100: active_work item completeness. Empty -> 50 (neutral)."""
    if hasattr(state, "active_work"):
        work = state.active_work
    else:
        work = (state.get("active_work") or [])
    if not work:
        return 50
    total = 0
    for w in work:
        if hasattr(w, "id"):
            wid = w.id or ""
            desc = w.description or ""
            st = w.status
            st_val = st.value if hasattr(st, "value") else str(st)
            ev = w.evidence
        else:
            wid = str(w.get("id") or "")
            desc = str(w.get("description") or "")
            st_val = str(w.get("status") or "")
            ev = w.get("evidence")
        pts = 0
        if wid.strip():
            pts += 25
        if desc.strip():
            pts += 25
        if st_val in _VALID_STATUSES:
            pts += 25
        if st_val in _TERMINAL_STATUSES:
            if ev and str(ev).strip():
                pts += 25
        else:
            pts += 25
        total += pts
    score = total // len(work)
    if hasattr(state, "objective") and validate_state(state):
        score = min(score, 40)
    return max(0, min(100, score))


def _concision(state: Any) -> int:
    """0-100: compactness of the rendered state digest."""
    try:
        total_chars = len(render_state_digest(state))
    except Exception:
        parts = []
        for attr in ("objective", "execution_position", "next_action"):
            v = getattr(state, attr, None) if hasattr(state, attr) else (state.get(attr) if isinstance(state, dict) else None)
            parts.append(str(v or ""))
        for w in (state.active_work if hasattr(state, "active_work") else (state.get("active_work") or [])):
            parts.append(str(w))
        total_chars = sum(len(x) for x in parts)
    if total_chars <= 1500:
        return 100
    if total_chars >= 6000:
        return 0
    frac = (6000 - total_chars) / (6000 - 1500)
    return int(max(0, min(100, round(100 * frac))))


def _verdict(score: int) -> str:
    if score >= 85:
        return "EXCELLENT"
    if score >= 70:
        return "GOOD"
    if score >= 50:
        return "FAIR"
    if score >= 30:
        return "WEAK"
    return "POOR"


def _weakness(breakdown: dict) -> str:
    """The biggest drag: lowest sub-score among dimensions < 60."""
    order = ["core", "specificity", "work", "concision"]
    below = [(name, breakdown.get(name, 0)) for name in order if breakdown.get(name, 0) < 60]
    if not below:
        return "none"
    below.sort(key=lambda kv: (kv[1], order.index(kv[0])))
    return below[0][0]


def score_state_card(delta, state, *, degraded: bool = False) -> dict:
    """Deterministic 0-100 data-quality score for a state-card (delta) output.

    Args:
        delta: the parsed Mistral delta dict (or None).
        state: the merged CurrentState (or a plain dict), or None.
        degraded: True when Mistral failed and the local fallback was used.

    Returns:
        {"score": int, "verdict": str, "breakdown": {core, specificity, work,
         concision}, "weakness": str}
    """
    if degraded or state is None:
        return {
            "score": 0,
            "verdict": "FALLBACK",
            "breakdown": {},
            "weakness": "mistral_unavailable_or_invalid_output",
        }

    core = _core(state)

    if hasattr(state, "objective"):
        obj = state.objective or ""
        pos = state.execution_position or ""
        na = state.next_action or ""
        descs = [w.description for w in state.active_work if w.description]
        refs = list(state.evidence_refs)
        decs = list(state.decisions)
    else:
        obj = str(state.get("objective") or "")
        pos = str(state.get("execution_position") or "")
        na = str(state.get("next_action") or "")
        descs = [str(w.get("description") or "") for w in (state.get("active_work") or [])]
        refs = [str(x) for x in (state.get("evidence_refs") or [])]
        decs = [str(x) for x in (state.get("decisions") or [])]
    text = " ".join([obj, pos, na] + descs + refs + decs)
    specificity = _specificity(text)

    work = _work(state)
    concision = _concision(state)

    breakdown = {
        "core": core,
        "specificity": specificity,
        "work": work,
        "concision": concision,
    }
    final = int(round(0.40 * core + 0.30 * specificity + 0.20 * work + 0.10 * concision))
    final = max(0, min(100, final))
    return {
        "score": final,
        "verdict": _verdict(final),
        "breakdown": breakdown,
        "weakness": _weakness(breakdown),
    }
