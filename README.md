# ctxgate-proxy

**Give your local LLM an effectively unlimited context window — a transparent, drop-in, OpenAI-compatible proxy for vLLM that extends any model's context with rolling-window cuts, external-LLM summarization, and stable prefix caching.**

Want to **extend the context window** of a local model — or give an agent **infinite / unbounded context** — without retraining, fine-tuning, or rewriting your agent? That's what ctxgate-proxy is. The other projects in this space (Mem0, Zep, Letta/MemGPT) give your agent a *memory*. ctxgate-proxy gives your agent an **unbounded context window** — without changing a line of your agent's code.

- **Drop-in proxy, not a framework.** Point any OpenAI-compatible agent at it. No SDK, no agent rewrite, no lock-in.
- **Virtual context via paging + summarization.** A rolling window keeps your model's real context full of the most relevant recent state; an external LLM compresses the dropped history into a compact *state card* that is re-injected.
- **BYO model, BYO keys, 100% self-hosted.** Your conversations never leave your infrastructure.
- **Built by vibe-coding, 100%.** ctxgate-proxy was developed entirely with AI agents — no hand-written code. It dogfoods the very stack it ships: Goose agents, working through ctxgate-proxy.

---

## The Problem

Context windows are finite. A local model served by vLLM has a hard token ceiling, and long-running agents — the kind that research, code, and iterate for hours — hit it in minutes. When the window fills up, the agent starts forgetting: the task, the decisions, the state.

The established open-source solutions — Mem0, Zep (Graphiti), Letta (MemGPT) — treat this as a *memory* problem and solve it by handing you a framework: their SDK, their agent runtime, their memory blocks. Powerful, but you pay for it by rewriting your agent around them.

ctxgate-proxy takes a different view: instead of making the window bigger, *use the window you have*. Keep your agent. Keep your model. Just route the traffic through a proxy that manages context for you.

## How It Works: Virtual Context

The design borrows an idea straight from operating systems: **virtual memory paging**. An OS gives a process the illusion of far more RAM than it physically has, by paging data in and out of main memory to disk. ctxgate-proxy does the same for context: it gives your agent the illusion of an unbounded conversation, by paging history in and out of your model's fixed context window.

The mechanism has four parts:

1. **Stage-1 tool-call prune.** Before any middle cut, the proxy surgically removes the *oldest* tool-call groups (an assistant message carrying `tool_calls` plus its `role=tool` responses) while keeping the **N newest** (default 7) and *all* pure-assistant conclusions, user messages, and system prompts. Tool responses are the #1 token consumer (≈56% of a typical agent conversation), so this single step removes most of the bloat — often enough that no middle cut is needed at all. The pruning is **stateless and complementary**: it only *removes* whole groups (never edits content), so the stable leading prefix is preserved for KV-cache reuse.
2. **Rolling window (middle cut).** If the pruned list still exceeds the model's budget, a precise middle cut trims the oldest remaining messages down to a safe floor — the window always fits the real hardware. Because the tool-call bloat is already gone, the middle cut removes far fewer messages (and fewer user messages) than it would have without the prune.
3. **External-LLM summarization.** The dropped history — both the pruned tool calls and any middle-cut removals — is not thrown away. A separate summarizer LLM (Mistral API by default — or any OpenAI-compatible model you connect) compresses it into a compact **state card**: a dense digest of what happened, what was decided, what is pending.
4. **State-card re-injection.** The state card rides along at the front of the next request, so the model keeps full conversational continuity — at a tiny fraction of the token cost of the raw history.

The main model (e.g. Qwen3.8-27B via vLLM) never sees more than its true context window. The *conversation*, on the other hand, is effectively unbounded.

```text
your agent                     ctxgate-proxy                       your local LLM
(Goose, Copilot Chat,      ┌──────────────────────────┐          (vLLM, e.g.
 any OpenAI client)        │  1. count tokens         │            Qwen3.8-27B)
      │                   │  2. stage-1: prune old   │
      │  POST              │     tool-call groups     │
      │  /v1/chat/         │  3. stage-2: middle cut  │
      │  completions       │     (if still over)      │
      │                   │  4. summarize dropped →  │
      │                   │     state card (ext. LLM) │
      │                   │  5. re-inject state card │
      │                   │  6. forward (≤ window)   │
      └───────────────────▶└────────────┬─────────────┘
                                        │  OpenAI-compatible
                                        ▼
                                 http://localhost:8000/v1
```

## Proven in the Field

Don't take our word for it — here's a **real** Goose Desktop work session running through ctxgate-proxy, pulled straight from the databases. One main agent, **68 delegated sub-agents**, a single **142K-context local model** — and **3.5 straight days** of continuous work.

> **A 142K-window model. A conversation that grew to ~2.5 million tokens — 17× its window. A swarm of 69 agents. ~682M input tokens. Zero context ceiling hit.**

### The swarm, at a glance

| Metric (main agent + 68 delegates) | Value |
|---|---|
| Model context window | **142,000** tokens |
| Agents working in parallel | **1 main + 68 sub-agents** |
| Peak conversation size (main agent, raw) | **~2.46M** tokens — **≈ 17× the window** |
| Post-cut working context (main agent) | **~123,000** tokens — held stable the whole run |
| Tokens processed (in / out, all agents) | **~682M / 8.2M** |
| LLM calls (all agents) | **9,581** |
| Messages (all agents) | **29,830** |
| External-LLM summarization passes (main agent) | **36** |
| Continuous runtime | **~84 hours (3.5 days)** |

### How a small window ran a huge job

Each agent — the main orchestrator **and** every one of the 68 delegates — was bound to the same **142K-token window**. Individually that's a small context. But ctxgate-proxy gave the *whole swarm* an effectively **unbounded rolling window**:

- The **main agent** grew to a **~2.5M-token conversation — more than 17× its window** — over three and a half days. Every time it filled up, the proxy cut it back to a stable **~123K working set**, had the summarizer compress the dropped history into a dense **state card**, and re-injected it. The orchestrator kept the task, the decisions, and the plan across the entire run and never lost the thread. **456 individual requests exceeded 2 million tokens** — far beyond anything a 142K model can process — and the proxy absorbed every one of them.
- The **68 delegates** each ran their own scoped task on the same small window. The proxy kept each one in line with cuts so none of them ever overflowed; smaller delegates finished within their window and never needed a cut at all.

The result: **one local model, a 142K window, and a 69-agent swarm that processed ~682M input tokens in three and a half days** — with the main agent's raw context reaching **~2.5 million tokens, 17× the window**, and the proxy keeping it inside the real limit the entire time.

That's the whole product in one picture: **small windows, unlimited work.** Goose Desktop orchestrates the agents; ctxgate-proxy makes sure none of them ever run out of room to think.

And fittingly, ctxgate-proxy itself is **100% built by vibe-coding** — written end-to-end by the same kind of Goose agents and the same proxy this section describes. The tool that gives your agents an unbounded context was born from an unbounded context.

---
### Stable prefix caching — the hidden win

Prefix caching is the quiet superpower of a local LLM: if the *start* of your prompt is byte-for-byte identical to a previous request, vLLM reuses the already-computed KV blocks instead of re-prefilling them. That's the difference between a snappy agent and one that re-reads its whole history on every turn.

The catch: **most agent clients break the prefix.** Codex, ChatGPT, and GitHub Copilot constantly reformat the leading context for custom models — timestamps, shifting system prompts, reordered tool schemas — so the prefix hash changes on *every* request. The cache misses, and you pay full prefill cost every single turn.

**This isn't just our opinion — it's documented in the research.**

- **Huang & Liu, "Bursts That Outlast Themselves: Persistent Degradation in Prefix-Cached Agent Serving"** ([arXiv:2611.13412](https://arxiv.org/abs/2611.13412)) — shows prefix-cached agent serving is *metastable* and reports **KV-cache hit ratios averaging ~90% in production coding-agent traces** — the same regime our 89.4% sits in. It's the quantitative backbone for why a stable prefix is the whole game for agents.
- **Zhang et al., "Silent and Costly: Characterizing and Detecting Prompt-Caching Mis-Integration in LLM Agents"** ([arXiv:2610.34817](https://arxiv.org/abs/2610.34817)) — the first empirical study of 120 prompt-caching PRs across 10 popular open-source agent systems. It finds mis-integrations arise in both request-side misconfiguration and read-side miscounting, and that **most fail silently with no observable runtime error** — so you just get slower, costlier turns and never know why.
- **"Don't Break the Cache: An Evaluation of Prompt Caching for Long-Horizon Agentic Tasks"** ([arXiv:2601.06007](https://arxiv.org/abs/2601.06007)) — evaluates caching across OpenAI, Anthropic, and Google over 500+ agentic sessions. It shows **strategic placement of stable content (and excluding dynamic tool results) beats naive full-context caching**, which can *paradoxically increase* latency — exactly the failure mode a reformatting client triggers.
- **Real-world bug reports** confirm it in the wild: [LiteLLM #42104](https://github.com/BerriAI/litellm/issues/42104) — *"Mid-conversation system messages break Gemini/Vertex prompt caching (prefix changes every turn)"* — and [openclaw #40256](https://github.com/openclaw/openclaw/issues/40256) — *"System prompt section ordering breaks LLM prefix caching for local models,"* causing **8–16× slower follow-up turns**.

ctxgate-proxy does the opposite. By keeping a **stable state card and a fixed rolling window**, the leading portion of every request stays byte-identical across the whole session — so the KV cache stays hot.

Measured straight from the vLLM metrics of a real 27-hour session:

| Prefix-cache metric | Value |
|---|---|
| **Local prefix-cache hit rate** | **89.4%** |
| **Overall cache hit rate** (local + cross-instance) | **93.9%** |
| Fresh prefill (actual compute) | **just 6.1%** |
| Prompt tokens processed | **82.8M** |
| KV-cache headroom | **36% used** — plenty of room |

**~94% of every prompt was served from cache** — meaning the model spent almost none of its time re-reading context it had already seen. That stability is what makes long, multi-agent sessions feel fast and cheap, and it's something the mainstream agent clients simply can't give you on a custom model.

---

## Why It's Different


Mem0, Zep, and Letta are **memory frameworks you adopt**. ctxgate-proxy is a **proxy you point at**.

| | Mem0 | Zep (Graphiti) | Letta (MemGPT) | **ctxgate-proxy** |
|---|---|---|---|---|
| What it is | Memory-layer SDK | Temporal knowledge-graph memory | Agent runtime + memory blocks | Transparent OpenAI-compatible proxy |
| Do you change your agent? | Yes — adopt their client | Yes — adopt their SDK | Yes — become a Letta agent | **No — change the base URL** |
| Self-hosted | Yes | Yes | Yes | **Yes** |
| BYO local model | Via their SDK | Via their SDK | Via their runtime | **Native (vLLM)** |
| Goose / Copilot Chat | DIY integration | DIY integration | DIY integration | **Verified working** |

The headline: **no framework lock-in, no code changes to your agent.** Your agent stays yours; ctxgate-proxy just makes sure it never runs out of room to think.

## Works With

- **[Goose](https://github.com/aaif-goose/goose)** and **[Goose Desktop](https://goose-docs.ai/)** — the best pairing. Goose keeps a stable `session_key` across the entire session, so ctxgate-proxy maintains one clean, continuous state card from the first message to the last. (Goose is part of the Agentic AI Foundation at the Linux Foundation: [aaif.io](https://aaif.io/).)
- **VS Code GitHub Copilot Chat** — verified working. Point the OpenAI-compatible endpoint at the proxy and long Copilot conversations stop hitting the ceiling.
- **Anything else** that speaks OpenAI chat completions — the proxy is agent-agnostic by design.

## Installation

**Prerequisites**

- Python 3.10+
- PostgreSQL 16 (Docker is fine)
- A local LLM served by vLLM (OpenAI-compatible — e.g. Qwen3.8-27B on `http://localhost:8000`)
- A Mistral API key — or any other OpenAI-compatible summarizer you have

**1. Clone**

```bash
git clone https://github.com/PawelWos1987/ctxgate-proxy.git
cd ctxgate-proxy
```

**2. Create a virtualenv and install**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install .            # or: pip install -r requirements.txt
```

**3. Start PostgreSQL**

```bash
docker run -d --name postgres \ 
  -e POSTGRES_USER=ctxproxy \ 
  -e POSTGRES_PASSWORD=ctxproxy \ 
  -e POSTGRES_DB=ctxproxyv2 \ 
  -p 5432:5432 postgres:16
```

**4. Create the schema** — all 9 tables, idempotent, safe to re-run:

```bash
psql "postgresql://ctxproxy:ctxproxy@127.0.0.1:5432/ctxproxyv2" -f proxyv2/db/schema.sql
```

**5. Configure**

```bash
cp .env.example .env
```

Edit `.env` (place it next to `proxyv2/config.py` — see the header of `.env.example`; real environment variables take precedence over `.env` values). At minimum set `CTXGATE_VLLM_URL`, `CTXGATE_VLLM_MODEL`, your summarizer key (`CTXGATE_LM_API_KEY`), and `CTXGATE_DB_DSN`.

**6. Run**

```bash
python -m proxyv2.server
```

The proxy listens on `http://localhost:9299` by default.

**7. Point your agent at it** — set your agent's OpenAI-compatible base URL to `http://localhost:9299/v1`:

- **Goose / Goose Desktop** — set the custom-provider base URL to `http://localhost:9299/v1`. The stable `session_key` gives you the cleanest continuity.
- **VS Code GitHub Copilot Chat** — point the OpenAI-compatible endpoint at `http://localhost:9299/v1`.

That's it. Your agent now has an effectively unbounded context window.

## Configuration

All configuration lives in environment variables, or in a `.env` file next to `proxyv2/config.py` (real environment variables take precedence over `.env` values). The full list, with comments, is in [`.env.example`](.env.example). The essentials:

| Variable | Default | What it does |
|---|---|---|
| `CTXPROXY_V2_HOST` / `CTXPROXY_V2_PORT` | `127.0.0.1` / `9299` | Where the proxy listens |
| `CTXPROXY_V2_WORKERS` | `1` | Keep at 1 — single-worker by design |
| `CTXGATE_VLLM_URL` | `http://localhost:8000` | Your vLLM server |
| `CTXGATE_VLLM_MODEL` | `Qwen3.8-27B` | Model name as served by vLLM |
| `GIGATOKEN_MODEL` | — | Local tokenizer dir matching your vLLM model (exact token counts) |
| `PROVIDER_JSON_PATH` | — | Goose custom-provider JSON (context_limit / max_tokens) |
| `CTXGATE_DB_DSN` | `postgresql://ctxproxy:ctxproxy@127.0.0.1:5432/ctxproxyv2` | PostgreSQL for durable session state |
| `CTXGATE_LM_URL` | `https://api.mistral.ai/v1` | Summarizer endpoint — any OpenAI-compatible LLM works |
| `CTXGATE_LM_MODEL` | `mistral-small-latest` | Summarizer model |
| `CTXGATE_LM_API_KEY` | — | Your summarizer API key |
| `CTXGATE_TOOL_CALL_KEEP_NEWEST` | `7` | Stage-1 prune: how many newest tool-call groups to keep (older groups are removed) |
| `CTXGATE_TOOL_CALL_PRUNE_ENABLED` | `true` | Master switch for the stage-1 tool-call pruner (set `false` to disable) |

The rest of `.env.example` covers tunables (summarization budgets, rate limits, circuit breakers, session TTL). Sensible defaults are built in — you do not need to touch them to get started.

## Running

```bash
python -m proxyv2.server
```

- Listens on `http://localhost:9299` and exposes `/v1/chat/completions` and `/v1/models`.
- Single worker by design: session state lives in-process and is persisted to PostgreSQL, so continuity survives restarts.
- Using it: set your agent's OpenAI-compatible base URL to `http://localhost:9299/v1` and chat as usual. Context management happens transparently on every request.

## Architecture & Repo Layout

```
proxyv2/
├── server.py                # FastAPI/uvicorn entry point (OpenAI-compatible API)
├── config.py                # All configuration (env + .env)
├── cut.py                   # The precise rolling-window cut
├── summarize.py             # External-LLM summarization → state card
├── mistral.py               # Summarizer client (Mistral default; any OpenAI-compatible)
├── session_state_model.py   # Session state + state-card model
├── db/                      # PostgreSQL persistence (schema.sql = 9-table bootstrap)
├── tok/                     # Exact token counting (gigatoken)
├── vendor/                  # agent-message-trim, chunkedbuffer
└── worker/                  # Async background worker (summarization off the request path)
```

Per-request pipeline: parse → token-count → **stage-1 tool-call prune** → stage-2 middle cut (if needed) → validate/repair → enrich with the state card → forward to vLLM → validate the response → stream back via SSE. Session state persists in PostgreSQL (schema `proxyv2`, 9 tables).

## Privacy & Self-Hosting

- **BYO model.** Your main model runs on your hardware (vLLM). Your prompts and completions never leave your machine.
- **BYO keys.** The only external call is the summarizer (Mistral by default) — and it is any OpenAI-compatible endpoint you choose, including a local one.
- **Self-hosted, open source.** The proxy, the schema, the pipeline — all on your infrastructure, all inspectable.

## License & Status

ctxgate-proxy is **open source** and in **early stage (v0.1.0)**: the core pipeline is stable and in daily use with Goose and Copilot Chat, and the API surface is still evolving. A formal `LICENSE` file is forthcoming.

## Find this project

Searching for any of these will lead you here:

`unlimited context` · `unbounded context` · `extend context window` · `long context LLM` · `infinite context memory` · `LLM context window extension` · `vLLM context` · `local LLM long context` · `prefix caching agent` · `KV cache hit rate` · `OpenAI-compatible proxy` · `drop-in LLM proxy` · `Goose agent context` · `MemGPT / Letta / Mem0 / Zep alternative`
