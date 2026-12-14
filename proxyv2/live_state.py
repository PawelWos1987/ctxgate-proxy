"""Live (verified-at-cut-time) environment state for the state card (R1).

Leaf module: imports only the standard library (asyncio, datetime, logging)
plus proxyv2.config for the operator-configured repo/DB/container settings.
It NEVER raises: every probe is failure-safe (a missing repo, a missing
docker, a timeout all degrade to None / "unavailable" and a collected error
string) so a cut is never blocked or broken by the environment gather.

Design (retrospection CORRECTION 1): the proxy stays GENERIC. The git repo
roots come from config.PROXYV2_GIT_REPOS (comma-separated; empty => the git
section is omitted gracefully). The DB-version and container probes are
OPTIONAL and OFF by default (PROXYV2_LIVE_DB / PROXYV2_LIVE_CONTAINERS),
because most deployments do not run the client DB/docker on the proxy
host. An operator who wants the verified-environment section sets their own
repos (and optionally enables the DB/container probes) via env vars.

The gather runs ONLY on the cut path (server.py PHASE 2) - never on the
no-cut / restore hot path - so it adds zero queries to the steady state
(restore-once invariant).
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone

from proxyv2.config import (
    PROXYV2_GIT_REPOS,
    PROXYV2_LIVE_CONTAINERS,
    PROXYV2_LIVE_DB,
    PROXYV2_LIVE_DBS,
    PROXYV2_LIVE_STATE_TIMEOUT_S,
)

logger = logging.getLogger("proxyv2.live_state")

_SHA_INDEX_LOG_N = 200
_SESSION_COMMITS_N = 20

_DB_VERSION_SQL = "SELECT max(version)::text FROM flyway_schema_history"


async def _run_shell(cmd: str, timeout: float) -> tuple[str, str] | None:
    """Run a shell command, returning (stdout, stderr) or None on failure.

    Failure-safe: a timeout, a non-zero exit, or any exception returns None
    (never raises). The subprocess is always cleaned up (kill on timeout).
    """
    proc = None
    try:
        proc = await asyncio.create_subprocess_shell(
            cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        if proc.returncode != 0:
            return None
        return stdout.decode("utf-8", "replace"), stderr.decode("utf-8", "replace")
    except asyncio.TimeoutError:
        return None
    except Exception:
        return None
    finally:
        if proc is not None and proc.returncode is None:
            try:
                proc.kill()
            except Exception:
                pass


async def _probe_git_repo(repo: str, session_key: str, timeout: float) -> dict:
    """Gather verified git state for ONE repo. Concurrent sub-probes; each
    failure-safe. Returns a dict with None / [] for any unreadable field.
    """
    head_p = _run_shell("git -C " + repo + " rev-parse --short HEAD", timeout)
    branch_p = _run_shell("git -C " + repo + " rev-parse --abbrev-ref HEAD", timeout)
    grep_pat = "^" + session_key + ":"
    session_p = _run_shell(
        "git -C " + repo + " log --oneline --grep=" + "'" + grep_pat + "'" + " -n " + str(_SESSION_COMMITS_N),
        timeout,
    )
    log_p = _run_shell(
        "git -C " + repo + " log --format=" + "'%h %H %s'" + " -n " + str(_SHA_INDEX_LOG_N),
        timeout,
    )
    head_r, branch_r, session_r, log_r = await asyncio.gather(
        head_p, branch_p, session_p, log_p
    )

    head = head_r[0].strip() if head_r else None
    branch = branch_r[0].strip() if branch_r else None

    session_commits: list[str] = []
    if session_r:
        for line in session_r[0].splitlines():
            line = line.strip()
            if line:
                session_commits.append(line)

    sha_index: dict[str, str] = {}
    if log_r:
        for line in log_r[0].splitlines():
            line = line.strip()
            if not line:
                continue
            parts = line.split(" ", 2)
            if len(parts) != 3:
                continue
            short, full, subject = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if short:
                sha_index[short] = subject
            if full:
                sha_index[full] = subject

    return {
        "head": head,
        "branch": branch,
        "session_commits": session_commits,
        "sha_index": sha_index,
    }


async def _probe_db(dbs: list[str], timeout: float) -> dict:
    """Probe the Flyway schema version of each configured DB (OPTIONAL).
    Returns {db: max_version_str_or_None}. Failure-safe.
    """
    async def _one(db: str):
        cmd = ("docker exec postgres psql -U postgres -d " + db
               + " -t -A -c " + "'" + _DB_VERSION_SQL + "'")
        r = await _run_shell(cmd, timeout)
        return db, (r[0].strip() if r and r[0].strip() else None)
    results = await asyncio.gather(*[_one(db) for db in dbs])
    out: dict[str, str | None] = {}
    for db, ver in results:
        out[db] = ver
    return out


async def _probe_containers(timeout: float) -> list[str]:
    """List running docker containers (OPTIONAL). Failure-safe.
    """
    r = await _run_shell("docker ps --format " + "'{{.Names}} {{.Image}}'", timeout)
    if not r:
        return []
    return [line.strip() for line in r[0].splitlines() if line.strip()]


async def gather_live_state(
    session_key: str,
    repo_roots: list[str],
    timeout: float | None = None,
) -> dict:
    """Gather verified-at-cut-time environment state for the state card.

    Returns a dict with keys: git, db, containers, gathered_at, errors.
    * repo_roots empty => git={} (no-op, no subprocess spawned).
    * DB probes run ONLY when config.PROXYV2_LIVE_DB is true.
    * Container probes run ONLY when config.PROXYV2_LIVE_CONTAINERS is true.
    * Every probe is failure-safe; the whole gather is bounded by timeout.
      NEVER raises.
    """
    if timeout is None:
        timeout = PROXYV2_LIVE_STATE_TIMEOUT_S
    errors: list[str] = []
    git: dict = {}
    db: dict = {}
    containers: list[str] = []

    try:
        if repo_roots:
            async def _one_repo(repo: str):
                try:
                    return repo, await _probe_git_repo(repo, session_key, timeout)
                except Exception as e:
                    errors.append("git " + repo + ": " + repr(e))
                    return repo, {"head": None, "branch": None, "session_commits": [], "sha_index": {}}
            results = await asyncio.wait_for(
                asyncio.gather(*[_one_repo(r) for r in repo_roots]),
                timeout=timeout,
            )
            for repo, data in results:
                git[repo] = data
                if data["head"] is None and data["branch"] is None:
                    errors.append("git " + repo + ": unavailable (not a repo or probe failed)")

        if PROXYV2_LIVE_DB:
            dbs = [d.strip() for d in PROXYV2_LIVE_DBS.split(",") if d.strip()]
            if dbs:
                db = await asyncio.wait_for(_probe_db(dbs, timeout), timeout=timeout)
                for d, v in db.items():
                    if v is None:
                        errors.append("db " + d + ": unavailable")

        if PROXYV2_LIVE_CONTAINERS:
            containers = await asyncio.wait_for(_probe_containers(timeout), timeout=timeout)
    except asyncio.TimeoutError:
        errors.append("gather_live_state: overall timeout")
    except Exception as e:
        errors.append("gather_live_state: " + repr(e))

    return {
        "git": git,
        "db": db,
        "containers": containers,
        "gathered_at": datetime.now(timezone.utc).isoformat(),
        "errors": errors,
    }