"""Runtime baseline bootstrap for deployed Vigil scans.

The committed FAERS parquet is the durable source of prior rows, but the
deployed Fly image starts without a SQLite ``baselines.sqlite`` file. This
helper makes the default runtime path self-initializing: create the schema,
load the FAERS seed once per process/db path, and add the four demo combo
priors used by the live FHIR workspace replay.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Final

from vigil.vigil_core.baseline_store.seed import load_faers_seed
from vigil.vigil_core.baseline_store.sqlite_baseline import BaselineStore
from vigil.vigil_core.types import BaselineEntry, Stratum

_REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
_SEED_PARQUET: Final[Path] = _REPO_ROOT / "vigil" / "data" / "faers_seed.parquet"
_SEED_METADATA: Final[Path] = (
    _REPO_ROOT / "vigil" / "data" / "faers_seed_metadata.json"
)
_WINDOW_DAYS: Final[int] = 30

# (stratum, expected events in the 30-day demo window, patients exposed)
_DEMO_COMBO_PRIORS: Final[tuple[tuple[Stratum, float, int], ...]] = (
    (
        Stratum(
            drug_combination=["11289", "703"],
            condition_combination=None,
            age_band=None,
            sex=None,
            event_condition="131148009",
        ),
        0.8,
        15,
    ),
    (
        Stratum(
            drug_combination=["5640", "29046", "4603"],
            condition_combination=None,
            age_band=None,
            sex=None,
            event_condition="AKI",
        ),
        0.5,
        12,
    ),
    (
        Stratum(
            drug_combination=["25789"],
            condition_combination=None,
            age_band="≥75",
            sex=None,
            event_condition="hypoglycaemia",
        ),
        0.3,
        10,
    ),
    (
        Stratum(
            drug_combination=["6851"],
            condition_combination=None,
            age_band=None,
            sex=None,
            event_condition="LFT_elevation",
        ),
        0.4,
        8,
    ),
)

_BOOTSTRAPPED_DBS: set[Path] = set()


def runtime_baseline_store() -> BaselineStore:
    """Return a BaselineStore ready for live MCP/A2A compose calls."""
    store = BaselineStore()
    ensure_runtime_baselines(store)
    return store


def ensure_runtime_baselines(store: BaselineStore) -> None:
    """Idempotently initialize the runtime baseline DB.

    ``load_faers_seed`` is already row-idempotent; the process-local path
    cache keeps a hot single-worker Fly process from rescanning parquet on
    every workspace invocation.
    """
    db_path = store.db_path.resolve()
    if db_path in _BOOTSTRAPPED_DBS:
        return
    version = _baseline_version()
    if _SEED_PARQUET.exists():
        load_faers_seed(_SEED_PARQUET, store, baseline_version=version)
    else:
        store.init_schema()
    _ensure_demo_combo_priors(store, version)
    _BOOTSTRAPPED_DBS.add(db_path)


def _ensure_demo_combo_priors(store: BaselineStore, version: str) -> None:
    now = datetime.now(tz=timezone.utc)
    for stratum, expected_events, n_patients in _DEMO_COMBO_PRIORS:
        if store.get(stratum) is not None:
            continue
        store.put(
            BaselineEntry(
                stratum_hash=stratum.stratum_hash,
                drug_combination_json=json.dumps(stratum.drug_combination or []),
                event_condition=stratum.event_condition,
                expected_rate_per_1000_patient_days=(
                    expected_events * 1000.0 / (n_patients * _WINDOW_DAYS)
                ),
                source="faers_prior",
                last_updated=now,
                n_observations=1000,
                baseline_version=f"{version}+demo-combo-v1",
            )
        )


def _baseline_version() -> str:
    try:
        blob = json.loads(_SEED_METADATA.read_text(encoding="utf-8"))
        retrieved = str(blob.get("retrieved_at") or "")
        return retrieved.split("T", 1)[0] or "faers-unknown"
    except (OSError, json.JSONDecodeError):
        return "faers-unknown"


__all__ = ["ensure_runtime_baselines", "runtime_baseline_store"]
