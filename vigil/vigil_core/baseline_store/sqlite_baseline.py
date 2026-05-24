"""V-CODE-205 — SQLite-backed BaselineStore.

Persistent rate manager for Vigil's three-tier baseline lookup:
``workspace`` → ``faers_prior`` → ``literature_meta``. Backed by a single
SQLite database keyed on ``stratum_hash`` × ``source``.

The store is the canonical read/write path for ``BaselineEntry`` rows
(see ``vigil.vigil_core.types``). Every ``get`` walks the precedence ladder
so the scan engine always surfaces a baseline ``source`` on the returned
``Signal`` — satisfying the statistical-primitives hard guardrail that
each baseline read must declare its provenance.

Design choices:

* SQLite's stdlib ``sqlite3`` driver is used — no external deps. WAL mode
  is enabled at schema-init time so concurrent readers don't block (and
  don't block a single writer either).
* ``source`` is enforced by a DB-level ``CHECK`` constraint so a stray
  side-loader can't poison the table with an unknown enum value.
* ``put`` is an UPSERT keyed on ``(stratum_hash, source)``: on conflict
  the rate is replaced (so newer observations supersede older ones) and
  ``n_observations`` is accumulated (so rolling-window math is correct
  across scans). ``last_updated`` is refreshed to the incoming timestamp.
* Each call opens a short-lived connection. SQLite connections are not
  thread-safe by default; opening per-call avoids the ``check_same_thread``
  trap and keeps the surface tiny.

V-CODE-301 (FAERS seed) will reuse this store via ``put`` with
``source='faers_prior'``. The seed loader is not in scope here.
"""

from __future__ import annotations

import os
import sqlite3
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Final

from vigil.vigil_core.types import BaselineEntry, BaselineSource, Stratum

__all__ = ["BaselineStore"]


# Ordered precedence — the leftmost match wins in ``get``.
_SOURCE_PRECEDENCE: Final[tuple[BaselineSource, ...]] = (
    "workspace",
    "faers_prior",
    "literature_meta",
)

# Default DB location, relative to vigil/data/. Resolved at instance level so
# the env var can be flipped per-test.
_DEFAULT_RELATIVE: Final[Path] = Path("vigil") / "data" / "baselines.sqlite"
_ENV_VAR: Final[str] = "VIGIL_BASELINE_DB"


_SCHEMA_SQL: Final[str] = """
CREATE TABLE IF NOT EXISTS baselines (
    stratum_hash                       TEXT    NOT NULL,
    drug_combination_json              TEXT    NOT NULL,
    event_condition                    TEXT    NOT NULL,
    expected_rate_per_1000_patient_days REAL   NOT NULL CHECK (
        expected_rate_per_1000_patient_days >= 0.0
    ),
    source                             TEXT    NOT NULL CHECK (
        source IN ('workspace','faers_prior','literature_meta')
    ),
    last_updated                       TEXT    NOT NULL,
    n_observations                     INTEGER NOT NULL CHECK (n_observations >= 0),
    baseline_version                   TEXT    NOT NULL,
    PRIMARY KEY (stratum_hash, source)
)
"""

_INDEX_SQL: Final[str] = (
    "CREATE INDEX IF NOT EXISTS idx_baselines_event_source "
    "ON baselines (event_condition, source)"
)

_UPSERT_SQL: Final[str] = """
INSERT INTO baselines (
    stratum_hash, drug_combination_json, event_condition,
    expected_rate_per_1000_patient_days, source, last_updated,
    n_observations, baseline_version
) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(stratum_hash, source) DO UPDATE SET
    drug_combination_json               = excluded.drug_combination_json,
    event_condition                     = excluded.event_condition,
    expected_rate_per_1000_patient_days = excluded.expected_rate_per_1000_patient_days,
    last_updated                        = excluded.last_updated,
    n_observations                      = baselines.n_observations + excluded.n_observations,
    baseline_version                    = excluded.baseline_version
"""

_GET_BY_STRATUM_SQL: Final[str] = """
SELECT stratum_hash, drug_combination_json, event_condition,
       expected_rate_per_1000_patient_days, source, last_updated,
       n_observations, baseline_version
FROM baselines
WHERE stratum_hash = ? AND event_condition = ? AND source = ?
LIMIT 1
"""

_ITER_BY_SOURCE_SQL: Final[str] = """
SELECT stratum_hash, drug_combination_json, event_condition,
       expected_rate_per_1000_patient_days, source, last_updated,
       n_observations, baseline_version
FROM baselines
WHERE source = ?
"""


class BaselineStore:
    """SQLite-backed persistent baseline rate table.

    See module docstring. Instances are cheap; share or recreate freely.
    """

    def __init__(self, db_path: Path | None = None) -> None:
        if db_path is None:
            env_value = os.environ.get(_ENV_VAR)
            if env_value:
                db_path = Path(env_value)
            else:
                db_path = self._default_db_path()
        self.db_path: Path = Path(db_path)

    @staticmethod
    def _default_db_path() -> Path:
        # Resolve to <repo-root>/vigil/data/baselines.sqlite. This file lives
        # at vigil/vigil_core/baseline_store/sqlite_baseline.py, so the repo
        # root is three parents up.
        here = Path(__file__).resolve()
        repo_root = here.parent.parent.parent.parent
        return repo_root / _DEFAULT_RELATIVE

    # ------------------------------------------------------------------ #
    # Connection management
    # ------------------------------------------------------------------ #

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        conn.row_factory = sqlite3.Row
        # WAL keeps concurrent readers non-blocking and allows a single writer
        # to proceed in parallel. Set per-connection; SQLite persists the
        # journal mode in the file header after the first writer commits.
        conn.execute("PRAGMA journal_mode=WAL")
        return conn

    # ------------------------------------------------------------------ #
    # Schema
    # ------------------------------------------------------------------ #

    def init_schema(self) -> None:
        """Idempotent CREATE TABLE + index. Safe to call repeatedly."""
        conn = self._connect()
        try:
            conn.execute(_SCHEMA_SQL)
            conn.execute(_INDEX_SQL)
            conn.commit()
        finally:
            conn.close()

    # ------------------------------------------------------------------ #
    # Read path
    # ------------------------------------------------------------------ #

    def get(
        self,
        stratum: Stratum,
        event_condition: str | None = None,
    ) -> BaselineEntry | None:
        """Three-tier lookup: workspace → faers_prior → literature_meta.

        ``event_condition`` defaults to ``stratum.event_condition``. Returns
        the first row found, with ``BaselineEntry.source`` set to whichever
        tier matched. Returns ``None`` if no row exists for any tier.
        """
        target_event = event_condition or stratum.event_condition
        target_hash = stratum.stratum_hash

        conn = self._connect()
        try:
            for source in _SOURCE_PRECEDENCE:
                row = conn.execute(
                    _GET_BY_STRATUM_SQL,
                    (target_hash, target_event, source),
                ).fetchone()
                if row is not None:
                    return _row_to_entry(row)
        finally:
            conn.close()
        return None

    def iter_by_source(self, source: BaselineSource) -> Iterator[BaselineEntry]:
        """Yield every entry stored under ``source``. Debug / sanity-check.

        Materialises the result set inside this method so the underlying
        connection lifetime is bounded; the returned iterator is a plain
        in-memory generator over decoded ``BaselineEntry`` objects.
        """
        conn = self._connect()
        try:
            rows = conn.execute(_ITER_BY_SOURCE_SQL, (source,)).fetchall()
        finally:
            conn.close()
        return (_row_to_entry(row) for row in rows)

    # ------------------------------------------------------------------ #
    # Write path
    # ------------------------------------------------------------------ #

    def put(self, entry: BaselineEntry) -> None:
        """UPSERT a baseline row keyed on ``(stratum_hash, source)``.

        On conflict the rate, event_condition, drug_combination_json,
        last_updated, and baseline_version are replaced; ``n_observations``
        is accumulated (added to the existing value). This matches the
        rolling-window contract from the implementation plan.
        """
        conn = self._connect()
        try:
            conn.execute(
                _UPSERT_SQL,
                (
                    entry.stratum_hash,
                    entry.drug_combination_json,
                    entry.event_condition,
                    entry.expected_rate_per_1000_patient_days,
                    entry.source,
                    entry.last_updated.isoformat(),
                    entry.n_observations,
                    entry.baseline_version,
                ),
            )
            conn.commit()
        finally:
            conn.close()


# ---------------------------------------------------------------------------- #
# Row decoding
# ---------------------------------------------------------------------------- #


def _row_to_entry(row: sqlite3.Row) -> BaselineEntry:
    return BaselineEntry(
        stratum_hash=row["stratum_hash"],
        drug_combination_json=row["drug_combination_json"],
        event_condition=row["event_condition"],
        expected_rate_per_1000_patient_days=float(
            row["expected_rate_per_1000_patient_days"]
        ),
        source=row["source"],
        last_updated=datetime.fromisoformat(row["last_updated"]),
        n_observations=int(row["n_observations"]),
        baseline_version=row["baseline_version"],
    )
