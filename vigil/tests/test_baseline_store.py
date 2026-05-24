"""V-CODE-205 — Tests for vigil/vigil_core/baseline_store/sqlite_baseline.py.

TDD spec for the SQLite-backed BaselineStore. Written before implementation;
every test below encodes one acceptance-criterion clause from
VIGIL_IMPLEMENTATION_PLAN.md V-CODE-205 (and the hard guardrails from the
Vigil orchestrator):

  - Schema migration is idempotent and runs cleanly on a fresh tmp DB.
  - put / get round-trip preserves the BaselineEntry contract.
  - Three-tier lookup precedence (workspace → faers_prior → literature_meta)
    is enforced regardless of insertion order.
  - UPSERT semantics on stratum_hash conflict (increments n_observations,
    refreshes last_updated, replaces rate).
  - Concurrent reads do not deadlock — 5 threads × 100 reads each.
  - iter_by_source yields exactly the entries with the requested source.
  - source CHECK constraint rejects unknown source strings at the DB layer.
"""

from __future__ import annotations

import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from vigil.vigil_core.baseline_store.sqlite_baseline import BaselineStore
from vigil.vigil_core.types import BaselineEntry, BaselineSource, Stratum

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _ts(offset_minutes: int = 0) -> datetime:
    return datetime(2026, 5, 11, 12, 0, 0, tzinfo=timezone.utc) + timedelta(
        minutes=offset_minutes
    )


def _stratum(event: str = "major_bleeding") -> Stratum:
    return Stratum(
        drug_combination=["warfarin", "amiodarone"],
        condition_combination=None,
        age_band="65-74",
        sex="female",
        event_condition=event,
    )


def _entry(
    stratum: Stratum,
    source: BaselineSource,
    rate: float = 1.5,
    n: int = 10,
    version: str = "v1",
    ts: datetime | None = None,
) -> BaselineEntry:
    return BaselineEntry(
        stratum_hash=stratum.stratum_hash,
        drug_combination_json='["warfarin","amiodarone"]',
        event_condition=stratum.event_condition,
        expected_rate_per_1000_patient_days=rate,
        source=source,
        last_updated=ts if ts is not None else _ts(),
        n_observations=n,
        baseline_version=version,
    )


@pytest.fixture
def store(tmp_path: Path) -> BaselineStore:
    s = BaselineStore(db_path=tmp_path / "baselines.sqlite")
    s.init_schema()
    return s


# --------------------------------------------------------------------------- #
# Schema migration
# --------------------------------------------------------------------------- #


def test_init_schema_creates_table_on_fresh_db(tmp_path: Path) -> None:
    db = tmp_path / "fresh.sqlite"
    assert not db.exists()
    s = BaselineStore(db_path=db)
    s.init_schema()
    assert db.exists()

    with sqlite3.connect(db) as conn:
        names = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert "baselines" in names


def test_init_schema_is_idempotent(tmp_path: Path) -> None:
    s = BaselineStore(db_path=tmp_path / "idem.sqlite")
    s.init_schema()
    s.init_schema()
    s.init_schema()
    # Inserting after re-running schema still works
    stratum = _stratum()
    s.put(_entry(stratum, "workspace"))
    assert s.get(stratum) is not None


def test_init_schema_creates_index_on_event_and_source(tmp_path: Path) -> None:
    db = tmp_path / "idx.sqlite"
    s = BaselineStore(db_path=db)
    s.init_schema()
    with sqlite3.connect(db) as conn:
        idx = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='index'"
            ).fetchall()
        }
    # Auto PK index plus our explicit composite index
    assert any("event" in name and "source" in name for name in idx)


def test_db_path_parent_directory_is_created(tmp_path: Path) -> None:
    nested = tmp_path / "nested" / "subdir" / "baselines.sqlite"
    s = BaselineStore(db_path=nested)
    s.init_schema()
    assert nested.exists()


# --------------------------------------------------------------------------- #
# put / get round-trip
# --------------------------------------------------------------------------- #


def test_put_then_get_round_trips_entry(store: BaselineStore) -> None:
    stratum = _stratum()
    original = _entry(stratum, "workspace", rate=2.7, n=42, version="v3")
    store.put(original)

    fetched = store.get(stratum)
    assert fetched is not None
    assert fetched.stratum_hash == original.stratum_hash
    assert fetched.drug_combination_json == original.drug_combination_json
    assert fetched.event_condition == original.event_condition
    assert (
        fetched.expected_rate_per_1000_patient_days
        == pytest.approx(original.expected_rate_per_1000_patient_days)
    )
    assert fetched.source == original.source
    assert fetched.n_observations == original.n_observations
    assert fetched.baseline_version == original.baseline_version
    # Timestamps preserved to at least ms precision via ISO-8601 round-trip
    drift = abs((fetched.last_updated - original.last_updated).total_seconds())
    assert drift < 0.001


def test_get_returns_none_when_stratum_absent(store: BaselineStore) -> None:
    assert store.get(_stratum()) is None


def test_get_filters_by_event_condition(store: BaselineStore) -> None:
    # Same drug combo, two different events — must not collide.
    s_bleed = _stratum(event="major_bleeding")
    s_thrombo = _stratum(event="thrombocytopenia")
    store.put(_entry(s_bleed, "workspace", rate=1.0))
    store.put(_entry(s_thrombo, "workspace", rate=5.0))

    bleed = store.get(s_bleed)
    thrombo = store.get(s_thrombo)
    assert bleed is not None and bleed.expected_rate_per_1000_patient_days == 1.0
    assert thrombo is not None and thrombo.expected_rate_per_1000_patient_days == 5.0


# --------------------------------------------------------------------------- #
# Three-tier source precedence
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "insert_order",
    [
        ("workspace", "faers_prior", "literature_meta"),
        ("literature_meta", "faers_prior", "workspace"),
        ("faers_prior", "literature_meta", "workspace"),
    ],
)
def test_three_tier_lookup_workspace_wins(
    store: BaselineStore,
    insert_order: tuple[BaselineSource, ...],
) -> None:
    stratum = _stratum()
    rate_by_source: dict[BaselineSource, float] = {
        "workspace": 1.1,
        "faers_prior": 2.2,
        "literature_meta": 3.3,
    }
    for src in insert_order:
        store.put(
            _entry(stratum, src, rate=rate_by_source[src], version=f"v-{src}")
        )

    fetched = store.get(stratum)
    assert fetched is not None
    assert fetched.source == "workspace"
    assert fetched.expected_rate_per_1000_patient_days == pytest.approx(1.1)


def test_three_tier_lookup_faers_when_workspace_absent(
    store: BaselineStore,
) -> None:
    stratum = _stratum()
    store.put(_entry(stratum, "faers_prior", rate=2.2))
    store.put(_entry(stratum, "literature_meta", rate=3.3))

    fetched = store.get(stratum)
    assert fetched is not None
    assert fetched.source == "faers_prior"


def test_three_tier_lookup_literature_when_only_one(
    store: BaselineStore,
) -> None:
    stratum = _stratum()
    store.put(_entry(stratum, "literature_meta", rate=3.3))

    fetched = store.get(stratum)
    assert fetched is not None
    assert fetched.source == "literature_meta"


# --------------------------------------------------------------------------- #
# UPSERT semantics
# --------------------------------------------------------------------------- #


def test_put_upserts_on_same_stratum_and_source(store: BaselineStore) -> None:
    stratum = _stratum()
    first = _entry(stratum, "workspace", rate=1.0, n=10, ts=_ts(0))
    store.put(first)

    second = _entry(stratum, "workspace", rate=2.0, n=5, ts=_ts(60))
    store.put(second)

    fetched = store.get(stratum)
    assert fetched is not None
    # Rate replaced
    assert fetched.expected_rate_per_1000_patient_days == pytest.approx(2.0)
    # n_observations accumulated
    assert fetched.n_observations == 15
    # last_updated refreshed to the newer timestamp
    drift = abs((fetched.last_updated - _ts(60)).total_seconds())
    assert drift < 0.001


def test_put_distinct_sources_for_same_stratum_coexist(
    store: BaselineStore,
) -> None:
    stratum = _stratum()
    store.put(_entry(stratum, "workspace", rate=1.0))
    store.put(_entry(stratum, "faers_prior", rate=2.0))
    store.put(_entry(stratum, "literature_meta", rate=3.0))

    workspace_rows = list(store.iter_by_source("workspace"))
    faers_rows = list(store.iter_by_source("faers_prior"))
    lit_rows = list(store.iter_by_source("literature_meta"))
    assert len(workspace_rows) == 1
    assert len(faers_rows) == 1
    assert len(lit_rows) == 1


# --------------------------------------------------------------------------- #
# iter_by_source
# --------------------------------------------------------------------------- #


def test_iter_by_source_returns_only_matching_rows(store: BaselineStore) -> None:
    s1 = _stratum(event="major_bleeding")
    s2 = _stratum(event="thrombocytopenia")
    store.put(_entry(s1, "workspace", rate=1.0))
    store.put(_entry(s2, "workspace", rate=2.0))
    store.put(_entry(s1, "faers_prior", rate=9.0))

    workspace = list(store.iter_by_source("workspace"))
    assert len(workspace) == 2
    events = {e.event_condition for e in workspace}
    assert events == {"major_bleeding", "thrombocytopenia"}

    faers = list(store.iter_by_source("faers_prior"))
    assert len(faers) == 1
    assert faers[0].event_condition == "major_bleeding"


def test_iter_by_source_empty_when_no_rows(store: BaselineStore) -> None:
    assert list(store.iter_by_source("workspace")) == []


# --------------------------------------------------------------------------- #
# Concurrency — 5 threads × 100 reads
# --------------------------------------------------------------------------- #


def test_concurrent_reads_do_not_deadlock(store: BaselineStore) -> None:
    stratum = _stratum()
    store.put(_entry(stratum, "workspace", rate=1.5))
    store.put(_entry(stratum, "faers_prior", rate=2.5))

    errors: list[BaseException] = []
    errors_lock = threading.Lock()

    def worker() -> int:
        hits = 0
        try:
            for _ in range(100):
                got = store.get(stratum)
                assert got is not None
                assert got.source == "workspace"
                hits += 1
        except BaseException as exc:  # noqa: BLE001 — capture everything
            with errors_lock:
                errors.append(exc)
        return hits

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(pool.map(lambda _i: worker(), range(5)))

    assert not errors, f"Concurrent reads raised: {errors}"
    assert sum(results) == 500


# --------------------------------------------------------------------------- #
# Source CHECK constraint
# --------------------------------------------------------------------------- #


def test_unknown_source_rejected_at_db_layer(store: BaselineStore) -> None:
    # Bypass pydantic by writing the row directly with sqlite3 — confirms the
    # CHECK constraint catches drift if a future caller tries to side-load
    # rows.
    with sqlite3.connect(store.db_path) as conn:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                """
                INSERT INTO baselines (
                    stratum_hash, drug_combination_json, event_condition,
                    expected_rate_per_1000_patient_days, source, last_updated,
                    n_observations, baseline_version
                ) VALUES (?,?,?,?,?,?,?,?)
                """,
                (
                    "deadbeef",
                    "[]",
                    "x",
                    1.0,
                    "imaginary",
                    "2026-05-11T00:00:00+00:00",
                    0,
                    "v0",
                ),
            )


# --------------------------------------------------------------------------- #
# Default db path resolution
# --------------------------------------------------------------------------- #


def test_default_db_path_from_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    target = tmp_path / "from_env.sqlite"
    monkeypatch.setenv("VIGIL_BASELINE_DB", str(target))
    s = BaselineStore()
    s.init_schema()
    assert s.db_path == target
    assert target.exists()


def test_default_db_path_when_env_unset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("VIGIL_BASELINE_DB", raising=False)
    s = BaselineStore()
    # Default is vigil/data/baselines.sqlite under the package tree
    assert s.db_path.name == "baselines.sqlite"
    assert s.db_path.parent.name == "data"


def test_runtime_baselines_seed_demo_combo_priors(tmp_path: Path) -> None:
    from vigil.vigil_core.baseline_store.runtime import ensure_runtime_baselines

    store = BaselineStore(db_path=tmp_path / "runtime.sqlite")
    ensure_runtime_baselines(store)

    stratum = Stratum(
        drug_combination=["11289", "703"],
        condition_combination=None,
        age_band=None,
        sex=None,
        event_condition="131148009",
    )
    entry = store.get(stratum)
    assert entry is not None
    assert entry.source == "faers_prior"
    assert entry.baseline_version.endswith("+demo-combo-v1")
    assert entry.expected_rate_per_1000_patient_days == pytest.approx(
        0.8 * 1000.0 / (15 * 30)
    )

    ensure_runtime_baselines(store)
    again = store.get(stratum)
    assert again is not None
    assert again.n_observations == entry.n_observations
