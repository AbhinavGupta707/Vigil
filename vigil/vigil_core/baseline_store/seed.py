"""V-CODE-301 — FAERS prior seed loader.

Loads ``vigil/data/faers_seed.parquet`` into the SQLite ``BaselineStore``
under ``source='faers_prior'``. The V-EVAL-RUNNER (baseline-vs-FAERS
calibration) queries the resulting store with the strata encoded in the
20 ``vigil/evals/cases/baseline_calibration/b_*.json`` cases, so the
loader's stratum-hashing convention must match those cases exactly.

Rate contract
-------------

``rate_per_1000_patient_days = report_count / RATE_DIVISOR`` where
``RATE_DIVISOR = 5000.0``. The same divisor is used in each B20 case's
``faers_reference.derivation`` (the cases additionally round to 4 dp for
display; the loader stores the unrounded float so the eval-runner can
apply its within-15% tolerance directly). Changing the divisor without
regenerating the B20 cases breaks the calibration target — see
``vigil/evals/cases/baseline_calibration/_validate.py:RATE_DIVISOR``.

Normalization coverage (partial by design)
------------------------------------------

``normalize_rxnorm`` and ``normalize_event`` carry hand-coded lookups for
the 20 B20 drugs/events and the hero-cluster drugs called out in
``VIGIL_SPEC.md §3`` (warfarin/amiodarone/ibuprofen/lisinopril/furosemide/
gliclazide/methotrexate; bleeding/AKI/hypoglycaemia/LFT-elevation).
Unmapped rows pass through with the raw drug or event string; they still
land in the store but won't share a stratum hash with any B20 case. This
is acceptable because the eval-runner queries only the curated B20
strata — a fuller RxNorm/SNOMED mapping is V-CODE-302's scope.

Idempotency
-----------

``BaselineStore.put`` UPSERTs and ACCUMULATES ``n_observations`` on
conflict (rolling-window semantics for workspace sources). Re-running
this seed loader against an unchanged parquet would therefore double-
count n_observations and break the V-EVAL-B20 contract on the second
run. The loader pre-snapshots ``iter_by_source('faers_prior')`` and
skips rows whose stratum + rate + n_observations are already on disk;
the return value reflects only the rows actually written.

CLI
---

::

    python -m vigil.vigil_core.baseline_store.seed \\
        --parquet vigil/data/faers_seed.parquet \\
        --db $VIGIL_BASELINE_DB \\
        --version 2026-05-10

Exit codes
~~~~~~~~~~

* ``0`` — success.
* ``1`` — parquet file not found.
* ``2`` — SQLite write error during seeding.
"""

from __future__ import annotations

import argparse
import json
import logging
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

import polars as pl

from vigil.vigil_core.baseline_store.sqlite_baseline import BaselineStore
from vigil.vigil_core.types import BaselineEntry, BaselineSource, Stratum

__all__ = [
    "RATE_DIVISOR",
    "load_faers_seed",
    "main",
    "normalize_event",
    "normalize_rxnorm",
]

logger = logging.getLogger(__name__)

# V-EVAL-B20 contract: every baseline_calibration/b_*.json case derives its
# rate_per_1000_patient_days from report_count / 5000.0. The loader stores
# the unrounded division so the eval-runner can apply its within-15%
# tolerance directly.
RATE_DIVISOR: Final[float] = 5000.0

_BASELINE_SOURCE: Final[BaselineSource] = "faers_prior"

# RxNorm CUIs — covers the 20 B20 drugs plus the hero-cluster aliases
# (furosemide, gliclazide) called out in VIGIL_SPEC §3. Keys are
# lowercase-stripped FAERS drug names.
_RXNORM_MAP: Final[dict[str, str]] = {
    # B20 anticoagulants
    "warfarin": "11289",
    "apixaban": "1364430",
    "rivaroxaban": "1114195",
    "dabigatran": "1037042",
    # B20 NSAIDs
    "ibuprofen": "5640",
    "naproxen": "7258",
    # B20 cytotoxics
    "methotrexate": "6851",
    # B20 sulfonylureas
    "glipizide": "4821",
    "glyburide": "4815",
    "glimepiride": "25789",
    # B20 statins
    "simvastatin": "36567",
    "atorvastatin": "83367",
    # B20 ACE-i / antiarrhythmic / opioid / quinolone / SSRI
    "lisinopril": "29046",
    "amiodarone": "703",
    "morphine": "7052",
    "ciprofloxacin": "2551",
    "fluoxetine": "4493",
    # Hero-cluster aliases (no B20 case yet — V-CODE-302 picks these up).
    "furosemide": "4603",
    "gliclazide": "25664",
}

# SNOMED CT concept IDs — covers the 20 B20 events. Keys are
# lowercase-stripped FAERS Preferred Terms. NB: we DO NOT alias synonyms
# (e.g. "bleeding" → haemorrhage's SNOMED) here, because the parquet
# carries both PTs as separate curated rows and aliasing would collide
# their stratum_hash under the (stratum_hash, source) primary key — the
# UPSERT accumulator would then double-count n_observations and the
# last-write would silently overwrite the larger row's rate. Each PT
# either has its own canonical SNOMED or passes through unchanged.
_EVENT_MAP: Final[dict[str, str]] = {
    # B20 events (one PT per SNOMED).
    "haemorrhage": "131148009",
    "acute kidney injury": "14669001",
    "renal failure": "42399005",
    "hepatic enzyme increased": "166603001",
    "neutropenia": "165517008",
    "pancytopenia": "127034005",
    "hypoglycaemia": "302866003",
    "myopathy": "95821003",
    "rhabdomyolysis": "240131006",
    "angioedema": "41291007",
    "thyroid disorder": "14304000",
    "respiratory depression": "78544002",
    "tendon rupture": "7301001",
}


def normalize_rxnorm(name: str) -> str:
    """Map a FAERS drug name to an RxNorm CUI; pass through unchanged on miss."""
    return _RXNORM_MAP.get(name.lower().strip(), name)


def normalize_event(name: str) -> str:
    """Map a FAERS MedDRA PT to a SNOMED concept ID; pass through unchanged on miss."""
    return _EVENT_MAP.get(name.lower().strip(), name)


def _build_entry(
    drug: str | None,
    event: str,
    report_count: int,
    baseline_version: str,
    rate_divisor: float,
    now: datetime,
) -> BaselineEntry:
    drug_combination: list[str] | None = (
        [normalize_rxnorm(drug)] if drug is not None else None
    )
    stratum = Stratum(
        drug_combination=drug_combination,
        condition_combination=None,
        age_band=None,
        sex=None,
        event_condition=normalize_event(event),
    )
    raw_drug_payload: list[str] | None = [drug] if drug is not None else None
    return BaselineEntry(
        stratum_hash=stratum.stratum_hash,
        drug_combination_json=json.dumps(raw_drug_payload),
        event_condition=event,
        expected_rate_per_1000_patient_days=report_count / rate_divisor,
        source=_BASELINE_SOURCE,
        last_updated=now,
        n_observations=report_count,
        baseline_version=baseline_version,
    )


def load_faers_seed(
    parquet_path: Path,
    store: BaselineStore,
    *,
    baseline_version: str,
    rate_divisor: float = RATE_DIVISOR,
) -> int:
    """Load curated FAERS pairs from ``parquet_path`` into ``store``.

    Returns the count of ``BaselineEntry`` rows actually written. Rows
    whose ``(stratum_hash, source='faers_prior')`` already exists with
    matching ``n_observations`` and ``expected_rate_per_1000_patient_days``
    are skipped — see the module docstring for the idempotency rationale.

    Drug-null rows in the parquet (the ``openfda_top_events`` tier) are
    ingested as ``drug_combination=None`` strata: event-only prevalence
    baselines useful as a denominator when no drug-specific prior exists.

    Raises
    ------
    FileNotFoundError
        If ``parquet_path`` does not exist.
    """
    if not parquet_path.exists():
        raise FileNotFoundError(parquet_path)

    store.init_schema()

    existing: dict[str, BaselineEntry] = {
        entry.stratum_hash: entry
        for entry in store.iter_by_source(_BASELINE_SOURCE)
    }

    df = pl.read_parquet(parquet_path)
    now = datetime.now(tz=timezone.utc)

    written = 0
    for row in df.iter_rows(named=True):
        drug_raw = row["drug"]
        drug: str | None = str(drug_raw) if drug_raw is not None else None
        event = str(row["event"])
        report_count = int(row["report_count"])
        entry = _build_entry(
            drug, event, report_count, baseline_version, rate_divisor, now
        )
        prior = existing.get(entry.stratum_hash)
        if (
            prior is not None
            and prior.n_observations == entry.n_observations
            and prior.expected_rate_per_1000_patient_days
            == entry.expected_rate_per_1000_patient_days
        ):
            continue
        store.put(entry)
        written += 1
    logger.info(
        "load_faers_seed: wrote %d new/changed rows (skipped %d unchanged)",
        written,
        df.shape[0] - written,
    )
    return written


def _build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vigil-faers-seed",
        description="Load FAERS prior baselines into the SQLite BaselineStore.",
    )
    parser.add_argument(
        "--parquet",
        type=Path,
        required=True,
        help="Path to vigil/data/faers_seed.parquet",
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help=(
            "Path to baseline SQLite DB. Defaults to $VIGIL_BASELINE_DB "
            "or vigil/data/baselines.sqlite (resolved by BaselineStore)."
        ),
    )
    parser.add_argument(
        "--version",
        required=True,
        help="baseline_version string stamped on every row written.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point. Returns process exit code (0/1/2)."""
    args = _build_argparser().parse_args(argv)

    store = BaselineStore(db_path=args.db)
    try:
        written = load_faers_seed(
            args.parquet, store, baseline_version=args.version
        )
    except FileNotFoundError:
        logger.error("parquet not found: %s", args.parquet)
        return 1
    except sqlite3.Error as exc:
        logger.error("sqlite write error: %s", exc)
        return 2
    logger.info(
        "OK: %d FAERS rows written under source=faers_prior", written
    )
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
