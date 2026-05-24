"""V-CODE-301 — Tests for the FAERS prior seed loader.

Acceptance clauses encoded one-test-per-clause:
  - Full-parquet load writes >=500 BaselineEntry rows under source='faers_prior'.
  - Rate derivation matches the V-EVAL-B20 contract:
        expected_rate_per_1000_patient_days == report_count / 5000.0
    The loader's Stratum hash MUST equal the hash produced by a B20 case's
    stratum (RxNorm drug_combination + SNOMED event_condition), proving the
    eval-runner can query the loaded store with B20 strata.
  - Idempotent re-run: second load returns 0 and does not change row count
    or stored n_observations (no double-counting against the SQLite UPSERT
    accumulator).
  - Hero-cluster spot checks: warfarin/bleeding, warfarin/haemorrhage,
    amiodarone/thyroid disorder, methotrexate/hepatic enzyme increased
    each resolve via BaselineStore.get.
  - normalize_rxnorm / normalize_event map known names and pass unknowns
    through unchanged.
  - CLI exit codes: 0 on success, 1 on parquet-not-found, 2 on db-write-error.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any, Iterator

import polars as pl
import pytest

from vigil.vigil_core.baseline_store.seed import (
    RATE_DIVISOR,
    load_faers_seed,
    main,
    normalize_event,
    normalize_rxnorm,
)
from vigil.vigil_core.baseline_store.sqlite_baseline import BaselineStore
from vigil.vigil_core.types import BaselineEntry, Stratum

REPO_ROOT = Path(__file__).resolve().parents[2]
SEED_PARQUET = REPO_ROOT / "vigil" / "data" / "faers_seed.parquet"
B20_CASES = REPO_ROOT / "vigil" / "evals" / "cases" / "baseline_calibration"
BASELINE_VERSION = "2026-05-10-test"


# --------------------------------------------------------------------------- #
# Fixtures / helpers
# --------------------------------------------------------------------------- #


@pytest.fixture
def store(tmp_path: Path) -> BaselineStore:
    return BaselineStore(db_path=tmp_path / "baselines.sqlite")


@pytest.fixture
def b001_case() -> dict[str, Any]:
    return json.loads((B20_CASES / "b_001_warfarin_haemorrhage.json").read_text())


def _curated_row(drug: str, event: str) -> dict[str, Any]:
    df = pl.read_parquet(SEED_PARQUET).filter(
        (pl.col("source") == "openfda_curated_pair")
        & (pl.col("drug") == drug)
        & (pl.col("event") == event)
    )
    return next(df.iter_rows(named=True))


def _make_stratum(drug: str, event: str) -> Stratum:
    return Stratum(
        drug_combination=[normalize_rxnorm(drug)],
        condition_combination=None,
        age_band=None,
        sex=None,
        event_condition=normalize_event(event),
    )


# --------------------------------------------------------------------------- #
# Constants and normalizers
# --------------------------------------------------------------------------- #


def test_rate_divisor_matches_b20_contract() -> None:
    """V-EVAL-B20 hard contract: divisor must be 5000.0."""
    assert RATE_DIVISOR == 5000.0


def test_normalize_rxnorm_maps_b20_drugs() -> None:
    assert normalize_rxnorm("warfarin") == "11289"
    assert normalize_rxnorm("AMIODARONE") == "703"  # case-insensitive
    assert normalize_rxnorm("methotrexate") == "6851"
    assert normalize_rxnorm("ibuprofen") == "5640"
    assert normalize_rxnorm("lisinopril") == "29046"


def test_normalize_rxnorm_passthrough_for_unmapped() -> None:
    assert normalize_rxnorm("novel-drug-x") == "novel-drug-x"


def test_normalize_event_maps_b20_events() -> None:
    assert normalize_event("haemorrhage") == "131148009"
    assert normalize_event("Acute Kidney Injury") == "14669001"
    assert normalize_event("hepatic enzyme increased") == "166603001"
    assert normalize_event("hypoglycaemia") == "302866003"


def test_normalize_event_passthrough_for_unmapped() -> None:
    assert normalize_event("blah-event") == "blah-event"


# --------------------------------------------------------------------------- #
# Full-parquet load
# --------------------------------------------------------------------------- #


def test_load_full_parquet_writes_at_least_500_rows(store: BaselineStore) -> None:
    n = load_faers_seed(SEED_PARQUET, store, baseline_version=BASELINE_VERSION)
    assert n >= 500
    stored = list(store.iter_by_source("faers_prior"))
    assert len(stored) >= 500
    for entry in stored:
        assert entry.source == "faers_prior"
        assert entry.baseline_version == BASELINE_VERSION


# --------------------------------------------------------------------------- #
# B20 derivation contract
# --------------------------------------------------------------------------- #


def test_b20_rate_derivation_matches_seed(
    store: BaselineStore, b001_case: dict[str, Any]
) -> None:
    """The loader's stratum_hash for warfarin/haemorrhage equals the B20
    case's stratum_hash, and the stored rate equals report_count/5000.0."""
    load_faers_seed(SEED_PARQUET, store, baseline_version=BASELINE_VERSION)
    row = _curated_row("warfarin", "haemorrhage")

    loader_stratum = _make_stratum("warfarin", "haemorrhage")
    b20_stratum = Stratum(
        drug_combination=b001_case["stratum"]["drug_combination"],
        condition_combination=None,
        age_band=None,
        sex=None,
        event_condition=b001_case["stratum"]["event_condition"],
    )
    assert loader_stratum.stratum_hash == b20_stratum.stratum_hash, (
        "loader stratum must hash to the same key as the B20 case stratum"
    )

    entry = store.get(loader_stratum, event_condition=row["event"])
    assert entry is not None
    assert entry.expected_rate_per_1000_patient_days == row["report_count"] / 5000.0
    assert entry.n_observations == int(row["report_count"])
    assert entry.source == "faers_prior"


# --------------------------------------------------------------------------- #
# Idempotent re-run
# --------------------------------------------------------------------------- #


def test_reload_is_idempotent(store: BaselineStore) -> None:
    first = load_faers_seed(SEED_PARQUET, store, baseline_version=BASELINE_VERSION)
    assert first > 0
    rows_after_first = list(store.iter_by_source("faers_prior"))
    assert len(rows_after_first) == first

    second = load_faers_seed(SEED_PARQUET, store, baseline_version=BASELINE_VERSION)
    assert second == 0, "re-running with identical input must put 0 rows"

    rows_after_second = list(store.iter_by_source("faers_prior"))
    assert len(rows_after_second) == len(rows_after_first)

    # n_observations must NOT have doubled — UPSERT accumulator would have
    # added them otherwise.
    row = _curated_row("warfarin", "haemorrhage")
    stratum = _make_stratum("warfarin", "haemorrhage")
    entry = store.get(stratum, event_condition=row["event"])
    assert entry is not None
    assert entry.n_observations == int(row["report_count"])


# --------------------------------------------------------------------------- #
# Hero-cluster spot checks
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    "drug,event",
    [
        ("warfarin", "bleeding"),
        ("warfarin", "haemorrhage"),
        ("amiodarone", "thyroid disorder"),
        ("methotrexate", "hepatic enzyme increased"),
    ],
)
def test_hero_cluster_present(
    store: BaselineStore, drug: str, event: str
) -> None:
    load_faers_seed(SEED_PARQUET, store, baseline_version=BASELINE_VERSION)
    stratum = _make_stratum(drug, event)
    entry = store.get(stratum, event_condition=event)
    assert entry is not None, f"hero-cluster row missing: {drug} + {event}"


# --------------------------------------------------------------------------- #
# CLI exit codes
# --------------------------------------------------------------------------- #


def test_cli_exit_0_on_success(tmp_path: Path) -> None:
    db = tmp_path / "baselines.sqlite"
    rc = main(
        [
            "--parquet",
            str(SEED_PARQUET),
            "--db",
            str(db),
            "--version",
            BASELINE_VERSION,
        ]
    )
    assert rc == 0
    assert db.exists()


def test_cli_exit_1_on_parquet_missing(tmp_path: Path) -> None:
    rc = main(
        [
            "--parquet",
            str(tmp_path / "does-not-exist.parquet"),
            "--db",
            str(tmp_path / "baselines.sqlite"),
            "--version",
            BASELINE_VERSION,
        ]
    )
    assert rc == 1


def test_cli_exit_2_on_db_write_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class BrokenStore:
        def __init__(self, db_path: Path | None = None) -> None:
            self.db_path = db_path

        def init_schema(self) -> None:
            return None

        def iter_by_source(
            self, source: str
        ) -> Iterator[BaselineEntry]:  # pragma: no cover - trivial
            return iter([])

        def put(self, entry: BaselineEntry) -> None:
            raise sqlite3.OperationalError("simulated disk-full")

    monkeypatch.setattr(
        "vigil.vigil_core.baseline_store.seed.BaselineStore", BrokenStore
    )
    rc = main(
        [
            "--parquet",
            str(SEED_PARQUET),
            "--db",
            str(tmp_path / "baselines.sqlite"),
            "--version",
            BASELINE_VERSION,
        ]
    )
    assert rc == 2
