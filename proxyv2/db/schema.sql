-- ============================================================================
-- proxyv2 / ctxgate-proxy  —  full bootstrap schema (idempotent)
--
-- Creates the proxyv2 schema, all 9 tables, 5 sequences, and 10 indexes.
-- Safe to re-run: every object uses IF NOT EXISTS.
--
-- HOW TO USE (fresh database):
--   1. createdb ctxproxyv2
--   2. Create the app role (DML-only) — optional but matches production:
--        CREATE ROLE ctxproxy LOGIN;
--   3. Run this file as a SUPERUSER (the schema is owned by the superuser):
--        psql -U postgres -d ctxproxyv2 -f schema.sql
--
-- The GRANTs at the end are wrapped so they only apply if the ctxproxy role
-- exists (so this file also works for a single-user setup).
-- ============================================================================

CREATE SCHEMA IF NOT EXISTS proxyv2;

-- ----------------------------------------------------------------------------
-- session_state : per-session watermark + cut/summary state (PK session_key)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS proxyv2.session_state (
    session_key             TEXT PRIMARY KEY,
    state                   JSONB NOT NULL DEFAULT '{}',
    updated_at              TIMESTAMPTZ NOT NULL DEFAULT now(),
    buffer_data             JSONB,
    scs_last_cut_offset     INTEGER DEFAULT 0,
    scs_last_cut_tokens     INTEGER DEFAULT 0,
    scs_summary_offset      INTEGER DEFAULT 0,
    scs_updated_at          TIMESTAMPTZ,
    scs_watermark_total_msgs INTEGER NOT NULL DEFAULT 0,
    scs_watermark_head_hash  TEXT,
    scs_watermark_seq        BIGINT NOT NULL DEFAULT 0,
    scs_restore_epoch        TIMESTAMPTZ,
    scs_total_tokens         INTEGER NOT NULL DEFAULT 0,
    scs_effective_tokens     INTEGER NOT NULL DEFAULT 0,
    scs_restored             BOOLEAN NOT NULL DEFAULT FALSE,
    scs_addendum_tokens      INTEGER NOT NULL DEFAULT 0,
    scs_conversation_key     TEXT,
    scs_conv_fingerprint     JSONB,
    scope_kind               TEXT,
    parent_session_key       TEXT,
    scope_last_n             INTEGER,
    active_scope_key         TEXT,
    scope_runsubagent_total  INTEGER DEFAULT 0,
    scope_opening_anchor     TEXT
);

-- ----------------------------------------------------------------------------
-- current_state : state-v2 structured current-state (PK session_key)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS proxyv2.current_state (
    session_key   TEXT PRIMARY KEY,
    content       JSONB NOT NULL DEFAULT '{}',
    state_version INTEGER NOT NULL DEFAULT 0,
    updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- ----------------------------------------------------------------------------
-- request_capture : raw inbound request telemetry (PK id)
-- ----------------------------------------------------------------------------
CREATE SEQUENCE IF NOT EXISTS proxyv2.request_capture_id_seq;
CREATE TABLE IF NOT EXISTS proxyv2.request_capture (
    id           BIGINT PRIMARY KEY DEFAULT nextval('proxyv2.request_capture_id_seq'),
    captured_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    session_key  TEXT,
    is_goose     BOOLEAN,
    method       TEXT,
    path         TEXT,
    model        TEXT,
    user_agent   TEXT,
    msg_count    INTEGER,
    msg_tokens   INTEGER,
    tools_tokens INTEGER,
    headers      JSONB,
    body         JSONB,
    head_hash    TEXT,
    prefix_fp    TEXT
);
ALTER SEQUENCE IF EXISTS proxyv2.request_capture_id_seq OWNED BY proxyv2.request_capture.id;

-- ----------------------------------------------------------------------------
-- response_capture : raw outbound response telemetry (PK id)
-- ----------------------------------------------------------------------------
CREATE SEQUENCE IF NOT EXISTS proxyv2.response_capture_id_seq;
CREATE TABLE IF NOT EXISTS proxyv2.response_capture (
    id             BIGINT PRIMARY KEY DEFAULT nextval('proxyv2.response_capture_id_seq'),
    captured_at    TIMESTAMPTZ NOT NULL DEFAULT now(),
    session_key    TEXT,
    request_id     BIGINT,
    model          TEXT,
    status_code    INTEGER,
    finish_reason  TEXT,
    content        TEXT,
    tool_calls     JSONB,
    usage          JSONB,
    output_tokens  INTEGER,
    latency_ms     INTEGER,
    raw_response   JSONB
);
ALTER SEQUENCE IF EXISTS proxyv2.response_capture_id_seq OWNED BY proxyv2.response_capture.id;

-- ----------------------------------------------------------------------------
-- mistral : LM request/response log (PK id)
-- ----------------------------------------------------------------------------
CREATE SEQUENCE IF NOT EXISTS proxyv2.mistral_id_seq;
CREATE TABLE IF NOT EXISTS proxyv2.mistral (
    id             BIGINT PRIMARY KEY DEFAULT nextval('proxyv2.mistral_id_seq'),
    session_key    TEXT NOT NULL,
    direction      TEXT NOT NULL,
    payload        TEXT NOT NULL,
    model          TEXT,
    input_tokens   INTEGER,
    output_tokens  INTEGER,
    status_code    INTEGER,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    CONSTRAINT mistral_direction_check CHECK (direction IN ('request', 'response'))
);
ALTER SEQUENCE IF EXISTS proxyv2.mistral_id_seq OWNED BY proxyv2.mistral.id;

-- ----------------------------------------------------------------------------
-- phase_summaries : per-phase summary content (PK id, unique per session+phase)
-- ----------------------------------------------------------------------------
CREATE SEQUENCE IF NOT EXISTS proxyv2.phase_summaries_id_seq;
CREATE TABLE IF NOT EXISTS proxyv2.phase_summaries (
    id             BIGINT PRIMARY KEY DEFAULT nextval('proxyv2.phase_summaries_id_seq'),
    session_key    TEXT NOT NULL,
    phase_number   INTEGER NOT NULL,
    content        TEXT,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    size_in_tokens INTEGER DEFAULT 0,
    CONSTRAINT phase_summaries_session_key_phase_number_key UNIQUE (session_key, phase_number)
);
ALTER SEQUENCE IF EXISTS proxyv2.phase_summaries_id_seq OWNED BY proxyv2.phase_summaries.id;

-- ----------------------------------------------------------------------------
-- session_ledger : deduped work-item ledger (PK id, unique per session+hash)
-- ----------------------------------------------------------------------------
CREATE SEQUENCE IF NOT EXISTS proxyv2.session_ledger_id_seq;
CREATE TABLE IF NOT EXISTS proxyv2.session_ledger (
    id             BIGINT PRIMARY KEY DEFAULT nextval('proxyv2.session_ledger_id_seq'),
    session_key    TEXT NOT NULL,
    kind           TEXT NOT NULL,
    title          TEXT,
    detail         TEXT,
    dedupe_hash    TEXT,
    status         TEXT NOT NULL DEFAULT 'active',
    created_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    size_in_tokens INTEGER DEFAULT 0,
    CONSTRAINT session_ledger_session_key_dedupe_hash_key UNIQUE (session_key, dedupe_hash)
);
ALTER SEQUENCE IF EXISTS proxyv2.session_ledger_id_seq OWNED BY proxyv2.session_ledger.id;

-- ----------------------------------------------------------------------------
-- rolling_summary : rolling summary text (PK session_key)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS proxyv2.rolling_summary (
    session_key    TEXT PRIMARY KEY,
    content        TEXT NOT NULL DEFAULT '',
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    size_in_tokens INTEGER DEFAULT 0
);

-- ----------------------------------------------------------------------------
-- working_memory : working-memory text (PK session_key)
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS proxyv2.working_memory (
    session_key    TEXT PRIMARY KEY,
    content        TEXT NOT NULL DEFAULT '',
    updated_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
    size_in_tokens INTEGER DEFAULT 0
);

-- ----------------------------------------------------------------------------
-- Indexes
-- ----------------------------------------------------------------------------
CREATE INDEX IF NOT EXISTS idx_rc_captured_at        ON proxyv2.request_capture (captured_at);
CREATE INDEX IF NOT EXISTS idx_rc_session_key        ON proxyv2.request_capture (session_key);
CREATE INDEX IF NOT EXISTS idx_rc_resp_captured_at   ON proxyv2.response_capture (captured_at);
CREATE INDEX IF NOT EXISTS idx_rc_resp_session_key   ON proxyv2.response_capture (session_key);
CREATE INDEX IF NOT EXISTS idx_rc_resp_request_id    ON proxyv2.response_capture (request_id);
CREATE INDEX IF NOT EXISTS idx_mistral_session_created ON proxyv2.mistral (session_key, created_at);
CREATE INDEX IF NOT EXISTS idx_v2_phase_summaries    ON proxyv2.phase_summaries (session_key, phase_number);
CREATE INDEX IF NOT EXISTS idx_v2_ledger             ON proxyv2.session_ledger (session_key, status);
CREATE INDEX IF NOT EXISTS idx_v2_session_state_conv_key ON proxyv2.session_state (scs_conversation_key);
CREATE INDEX IF NOT EXISTS idx_v2_session_state_parent   ON proxyv2.session_state (parent_session_key);

-- ----------------------------------------------------------------------------
-- Grants to the DML-only app role (only if the role exists).
-- ----------------------------------------------------------------------------
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = 'ctxproxy') THEN
    GRANT USAGE ON SCHEMA proxyv2 TO ctxproxy;
    GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA proxyv2 TO ctxproxy;
    GRANT USAGE, SELECT ON ALL SEQUENCES IN SCHEMA proxyv2 TO ctxproxy;
    ALTER DEFAULT PRIVILEGES IN SCHEMA proxyv2
      GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO ctxproxy;
    ALTER DEFAULT PRIVILEGES IN SCHEMA proxyv2
      GRANT USAGE, SELECT ON SEQUENCES TO ctxproxy;
  END IF;
END
$$;
