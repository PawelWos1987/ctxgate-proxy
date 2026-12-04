"""Database migrations for proxyv2 schema."""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from proxyv2.db.pool import get_pool

logger = logging.getLogger("proxyv2.migrations")

MIGRATIONS: list[str] = [
    """
    CREATE SCHEMA IF NOT EXISTS proxyv2;
    """,
    """
    ALTER TABLE proxyv2.session_state
      ADD COLUMN IF NOT EXISTS scs_watermark_total_msgs INTEGER NOT NULL DEFAULT 0,
      ADD COLUMN IF NOT EXISTS scs_watermark_head_hash  TEXT,
      ADD COLUMN IF NOT EXISTS scs_watermark_seq        BIGINT NOT NULL DEFAULT 0,
      ADD COLUMN IF NOT EXISTS scs_restore_epoch        TIMESTAMPTZ;
    """,
    """
    ALTER TABLE proxyv2.session_state
      ADD COLUMN IF NOT EXISTS scs_total_tokens     INTEGER NOT NULL DEFAULT 0,
      ADD COLUMN IF NOT EXISTS scs_effective_tokens INTEGER NOT NULL DEFAULT 0;
    """,
    """
    ALTER TABLE proxyv2.session_state
      ADD COLUMN IF NOT EXISTS scs_restored BOOLEAN NOT NULL DEFAULT FALSE;
    """,
    """
    ALTER TABLE proxyv2.session_state
      ADD COLUMN IF NOT EXISTS scs_addendum_tokens INTEGER NOT NULL DEFAULT 0;
    """,
    """
    CREATE SEQUENCE IF NOT EXISTS proxyv2.response_capture_id_seq;
    """,
    """
    CREATE TABLE IF NOT EXISTS proxyv2.response_capture (
        id              BIGINT PRIMARY KEY DEFAULT nextval('proxyv2.response_capture_id_seq'),
        captured_at     TIMESTAMPTZ NOT NULL DEFAULT now(),
        session_key     TEXT,
        request_id      BIGINT,
        model           TEXT,
        status_code     INTEGER,
        finish_reason   TEXT,
        content         TEXT,
        tool_calls      JSONB,
        usage           JSONB,
        output_tokens   INTEGER,
        latency_ms      INTEGER,
        raw_response    JSONB
    );
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_rc_resp_captured_at ON proxyv2.response_capture(captured_at);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_rc_resp_session_key ON proxyv2.response_capture(session_key);
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_rc_resp_request_id  ON proxyv2.response_capture(request_id);
    """,
    """
    GRANT USAGE ON SEQUENCE proxyv2.response_capture_id_seq TO ctxproxy;
    GRANT ALL PRIVILEGES ON TABLE proxyv2.response_capture TO ctxproxy;
    """,
    # ---------------------------------------------------------------------
    # Stable conversation identity (continuity registry). Persists the stable
    # conversation_key alongside the per-session watermark so cuts/addenda key
    # off ONE id per real conversation. Nullable/optional: existing rows are
    # unaffected; a JSONB fingerprint mirror enables <=TTL cross-restart restore.
    # ---------------------------------------------------------------------
    """
    ALTER TABLE proxyv2.session_state
      ADD COLUMN IF NOT EXISTS scs_conversation_key   TEXT,
      ADD COLUMN IF NOT EXISTS scs_conv_fingerprint   JSONB;
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_v2_session_state_conv_key
      ON proxyv2.session_state (scs_conversation_key);
    """,
    # ---------------------------------------------------------------------
    # Subagent scope isolation (VSC_-gated). Additive + nullable + idempotent:
    # existing rows (goose AND VSC) are untouched — they simply gain NULLs.
    # The scope columns are only ever WRITTEN for VSC keys (see C7); goose rows
    # keep them NULL forever.
    #
    # scope_runsubagent_total (G2) is the PERSISTED source of truth for
    # pending_forks. It is a CUMULATIVE count of runSubagent tool calls observed
    # for the conversation, stored on the ROOT row. Only VSC roots get a
    # non-null value (C2/C7 VSC_-guard). It only ever increases.
    # ---------------------------------------------------------------------
    """
    ALTER TABLE proxyv2.session_state
      ADD COLUMN IF NOT EXISTS scope_kind              TEXT,
      ADD COLUMN IF NOT EXISTS parent_session_key      TEXT,
      ADD COLUMN IF NOT EXISTS scope_last_n           INTEGER,
      ADD COLUMN IF NOT EXISTS active_scope_key       TEXT,
      ADD COLUMN IF NOT EXISTS scope_runsubagent_total INTEGER DEFAULT 0;
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_v2_session_state_parent
      ON proxyv2.session_state (parent_session_key);
    """,
    # ---------------------------------------------------------------------
    # State-v2 structured current-state (20261122_11). One row per session_key
    # holding the versioned CurrentState as JSONB. Additive + idempotent
    # (CREATE TABLE IF NOT EXISTS); existing tables/rows are untouched. Gated by
    # CTXGATE_STATE_V2 (default OFF) at the application layer; the table is
    # created eagerly so a flag flip needs no further DDL.
    # ---------------------------------------------------------------------
    """
    CREATE TABLE IF NOT EXISTS proxyv2.current_state (
        session_key   TEXT PRIMARY KEY,
        content       JSONB NOT NULL DEFAULT '{}',
        state_version INTEGER NOT NULL DEFAULT 0,
        updated_at    TIMESTAMPTZ NOT NULL DEFAULT now()
    );
    """,
    """
    GRANT ALL PRIVILEGES ON TABLE proxyv2.current_state TO ctxproxy;
    """
]


# ---------------------------------------------------------------------------
# Migration application + SQLSTATE classification (layered).
#
# Deployment topology (BY DESIGN):
#   * The proxyv2 schema AND every table/index/sequence in it is owned by the
#     SUPERUSER role `postgres`.
#   * The application DB pool connects as user `ctxproxy`, a NON-superuser with
#     DML-only rights on proxyv2. The app is NOT permitted to run DDL.
#
# PostgreSQL evaluates OBJECT OWNERSHIP / PRIVILEGES BEFORE the IF NOT EXISTS
# no-op short-circuit. So a non-owner running
#     CREATE TABLE IF NOT EXISTS ... / ALTER TABLE ... ADD COLUMN IF NOT EXISTS
#     / CREATE INDEX IF NOT EXISTS ...
# against an object that ALREADY EXISTS receives SQLSTATE 42501
# (insufficient_privilege / "must be owner") — NOT a silent no-op.
#
# On a fully-provisioned production DB this means ~15 of the 18 statements in
# MIGRATIONS deterministically fail with 42501 (only the GRANTs succeed).
# Treating those as scary ERRORs produced a false-alarm flood on every boot.
#
# The layered fix:
#   Layer A — PROBE-FIRST short-circuit: a catalog READ (which the DML-only
#             user CAN perform) detects an already-provisioned schema and skips
#             the DDL loop entirely -> a single quiet INFO, zero 42501 noise.
#   Layer B — refined classification: 42501 => EXPECTED_PERMISSION (benign in
#             this topology, NOT an error); 42P04/42701/42P07/42703 => benign
#             no-op; anything else => REAL (logged at ERROR).
#   Layer C — caller (server.py) emits exactly ONE tiered line based on the
#             MigrationResult.
#
# apply_migrations() NEVER raises for a per-statement DDL failure; it only
# propagates if the pool itself is unavailable.
# ---------------------------------------------------------------------------

#: Schema we manage.
_SCHEMA_NAME = "proxyv2"

#: Core tables whose presence (together with the schema) proves the schema is
#: already provisioned. Chosen to cover the load-bearing tables the app reads
#: and writes. If ALL of these exist, the DDL is a no-op and can be skipped.
_CORE_TABLES = (
    "session_state",
    "current_state",
    "response_capture",
)

#: Single catalog READ that the DML-only user can perform (pg_catalog is
#: world-readable). Returns one row: (schema_exists, tables_found). We use
#: pg_class + pg_namespace (not information_schema.tables) because catalog
#: visibility is NOT gated by per-object privileges — a DML-only user can still
#: SEE that an object exists even though it cannot DDL it.
_PROBE_SQL = """
SELECT
    (SELECT count(*)
       FROM pg_namespace
      WHERE nspname = $1) AS schema_exists,
    (SELECT count(*)
       FROM pg_class c
       JOIN pg_namespace n ON n.oid = c.relnamespace
      WHERE n.nspname = $1
        AND c.relkind = 'r'
        AND c.relname = ANY($2)) AS tables_found
"""

#: Classification categories for a per-statement DDL failure.
BENIGN_NOOP = "BENIGN_NOOP"
EXPECTED_PERMISSION = "EXPECTED_PERMISSION"
REAL = "REAL"

#: SQLSTATE codes that represent a harmless "already exists / missing object"
#: no-op for our idempotent IF NOT EXISTS statements.
_BENIGN_SQLSTATES = frozenset({
    "42P04",  # duplicate_table
    "42701",  # duplicate_column
    "42P07",  # undefined_table
    "42703",  # undefined_column
})

#: SQLSTATE codes that are EXPECTED (and benign) in this deployment because the
#: app pool user (ctxproxy) is a non-owner/non-superuser and cannot DDL on the
#: postgres-owned proxyv2 schema.
_PERMISSION_SQLSTATES = frozenset({
    "42501",  # insufficient_privilege ("must be owner")
})


def _classify_failure(sqlstate: Optional[str]) -> str:
    """Classify a DDL failure into BENIGN_NOOP / EXPECTED_PERMISSION / REAL.

    * 42501 (insufficient_privilege / "must be owner") => EXPECTED_PERMISSION.
      In this topology this is the GUARANTEED outcome for a non-owner running
      IF NOT EXISTS DDL on an already-existing object — benign, not an error.
    * 42P04/42701/42P07/42703 (duplicate/undefined object & column) =>
      BENIGN_NOOP (harmless idempotency no-op).
    * anything else (syntax 42601, connection loss, etc.) => REAL.
    """
    if sqlstate in _PERMISSION_SQLSTATES:
        return EXPECTED_PERMISSION
    if sqlstate in _BENIGN_SQLSTATES:
        return BENIGN_NOOP
    return REAL


def _is_benign_failure(sqlstate: Optional[str]) -> bool:
    """Backward-compatible helper: True for any non-REAL (benign) failure."""
    return _classify_failure(sqlstate) != REAL


@dataclass
class MigrationStatementResult:
    index: int
    sql: str
    ok: bool
    sqlstate: Optional[str] = None
    message: str = ""
    category: str = REAL


@dataclass
class MigrationResult:
    applied: int = 0
    failed: list[MigrationStatementResult] = field(default_factory=list)
    #: Count of statements that failed ONLY due to expected permissions
    #: (42501) — benign in this topology, NOT real failures.
    permission_only: int = 0
    #: True when the schema was detected as already provisioned and the DDL
    #: loop was skipped entirely (the common production path).
    skipped: bool = False
    #: Human-readable reason when skipped (e.g. "already_provisioned").
    reason: str = ""

    @property
    def had_errors(self) -> bool:
        """True only if there are REAL (non-benign) failures."""
        return bool(self.failed)

    def summary(self) -> str:
        if self.skipped:
            if self.reason == "already_provisioned":
                return "already provisioned; DDL skipped"
            if self.reason == "schema_absent_cannot_bootstrap":
                return "schema absent; app user cannot bootstrap (DDL skipped)"
            return f"DDL skipped ({self.reason})"
        parts = []
        if self.applied:
            parts.append(f"{self.applied} applied")
        if self.permission_only:
            parts.append(f"{self.permission_only} permission-only no-op")
        if self.failed:
            detail = "; ".join(
                f"[{r.index}]{(' ' + r.sqlstate) if r.sqlstate else ''}: {r.message}"
                for r in self.failed
            )
            parts.append(f"{len(self.failed)} FAILED -> {detail}")
        if not parts:
            return "no statements applied"
        return ", ".join(parts)


async def _probe_schema_state(conn) -> str:
    """Layer A: probe the catalog to classify the schema's provisioning state.

    Uses a READ-ONLY catalog query (pg_namespace + pg_class) that the DML-only
    app user CAN execute (pg_catalog is world-readable; object visibility is
    NOT gated by per-object privileges, so a DML-only user can still SEE that
    an object exists even though it cannot DDL it). Returns one of:

      * "provisioned" — the schema exists AND all core tables exist.
      * "absent"      — the schema does not exist at all.
      * "partial"     — the schema exists but some core tables are missing.

    Fail-open: if the probe itself errors (catalog unreadable, pool hiccup),
    we return "partial" so the caller falls through to the per-statement DDL
    loop rather than silently skipping a genuinely-unprovisioned schema. This
    never raises.
    """
    try:
        rows = await conn.fetch(_PROBE_SQL, _SCHEMA_NAME, list(_CORE_TABLES))
        if not rows:
            return "partial"
        row = rows[0]
        schema_exists = int(row["schema_exists"])
        tables_found = int(row["tables_found"])
        if schema_exists == 0:
            return "absent"
        if tables_found == len(_CORE_TABLES):
            return "provisioned"
        return "partial"
    except Exception as e:
        logger.debug("schema probe failed (fail-open to partial): %s", e)
        return "partial"


async def _schema_already_provisioned(conn) -> bool:
    """Backward-compatible predicate: True iff the schema is fully provisioned."""
    return await _probe_schema_state(conn) == "provisioned"


async def apply_migrations() -> MigrationResult:
    """Apply DDL migrations to the database.

    Layer A (probe-first, tri-state): a catalog READ (which the DML-only user
    CAN perform) classifies the schema as:
      * "provisioned" -> skip the DDL loop entirely (skipped=True,
        reason="already_provisioned"). Common production path; NO 42501 noise.
      * "absent"      -> attempt CREATE SCHEMA once. If the DML-only user CANNOT
        create it (42501), bail out with skipped=True,
        reason="schema_absent_cannot_bootstrap" (ONE actionable signal, no
        downstream 3F000 flood). If it succeeds, fall through to bootstrap.
      * "partial"     -> fall through to the per-statement loop.

    Layer B (per-statement, for absent-then-bootstrapped / partial): 42501 =>
    EXPECTED_PERMISSION (benign, not an error), duplicate/undefined =>
    BENIGN_NOOP, anything else => REAL (recorded in result.failed so the
    caller can surface it).

    Returns a MigrationResult. This function does NOT raise for per-statement
    DDL failures; it only propagates if the pool itself is unavailable (e.g.
    get_pool() raises before the pool is initialised), which the caller handles.
    """
    pool = get_pool()
    result = MigrationResult()
    async with pool.acquire() as conn:
        # ---- Layer A: probe-first classification ------------------------
        state = await _probe_schema_state(conn)

        if state == "provisioned":
            # Common production path: schema + all core tables already exist
            # (owned by superuser postgres). Skip the DDL loop entirely ->
            # zero 42501 noise; the caller emits one quiet INFO.
            result.skipped = True
            result.reason = "already_provisioned"
            return result

        if state == "absent":
            # The schema does not exist. The DML-only app user typically CANNOT
            # create it (CREATE SCHEMA needs superuser / schema-owner rights).
            # Attempt it ONCE:
            #   * success  -> the user CAN bootstrap -> fall through to the
            #                full per-statement loop below.
            #   * 42501    -> the user CANNOT bootstrap -> bail out with a
            #                single actionable signal (NO per-statement flood).
            #   * other    -> record ONE real failure and bail (avoids a
            #                downstream 3F000 "schema does not exist" flood).
            create_schema_sql = f"CREATE SCHEMA IF NOT EXISTS {_SCHEMA_NAME};"
            try:
                await conn.execute(create_schema_sql)
            except Exception as e:
                sqlstate = getattr(e, "sqlstate", None)
                if _classify_failure(sqlstate) == EXPECTED_PERMISSION:
                    result.skipped = True
                    result.reason = "schema_absent_cannot_bootstrap"
                    return result
                result.failed.append(MigrationStatementResult(
                    index=0, sql=create_schema_sql, ok=False,
                    sqlstate=sqlstate, message=str(e), category=REAL,
                ))
                return result

        # ---- Layer B: per-statement application + classification --------
        # Reached for: a freshly-created schema we are now bootstrapping, or a
        # partially-provisioned schema (schema exists, some tables missing).
        for i, sql in enumerate(MIGRATIONS):
            try:
                await conn.execute(sql)
                result.applied += 1
            except Exception as e:
                sqlstate = getattr(e, "sqlstate", None)
                msg = str(e)
                snippet = " ".join(sql.strip().split())
                category = _classify_failure(sqlstate)

                if category == EXPECTED_PERMISSION:
                    # Benign in this topology: non-owner cannot DDL on the
                    # postgres-owned schema. NOT an error.
                    result.permission_only += 1
                    logger.debug(
                        "migration[%d] permission-only no-op (sqlstate=%s, "
                        "expected for DML-only user): %s | stmt=%.80s",
                        i, sqlstate, msg, snippet,
                    )
                elif category == BENIGN_NOOP:
                    # Harmless idempotency no-op (already exists / missing obj).
                    result.applied += 1
                    logger.debug(
                        "migration[%d] benign no-op (sqlstate=%s): %s",
                        i, sqlstate, msg,
                    )
                else:
                    # REAL failure: surface it loudly.
                    logger.error(
                        "migration[%d] FAILED (sqlstate=%s): %s | stmt=%.120s",
                        i, sqlstate, msg, snippet,
                    )
                    result.failed.append(MigrationStatementResult(
                        index=i, sql=sql, ok=False,
                        sqlstate=sqlstate, message=msg, category=REAL,
                    ))
    return result
