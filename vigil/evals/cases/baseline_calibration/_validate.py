"""Schema validator for the V-EVAL-B20 baseline-calibration corpus.

Run as a script::

    python -m vigil.evals.cases.baseline_calibration._validate

Returns 0 if all 20 cases pass, 1 otherwise. The validator is dependency-free
beyond ``polars`` (already locked in pyproject) and is reused by V-CODE-205 to
confirm a freshly loaded baseline still matches the case corpus.

Validation checks:
1. Exactly ``EXPECTED_CASE_COUNT`` files matching ``b_NNN_<slug>.json``.
2. Monotonic IDs ``b_001..b_020`` (no gaps, no duplicates).
3. Required schema keys present at every nesting level.
4. ``faers_reference.{drug_name,event_pt}`` resolves to a curated row in
   ``vigil/data/faers_seed.parquet`` (case-insensitive lookup).
5. ``faers_reference.n_reports`` equals the seed row's ``report_count``.
6. ``faers_reference.rate_per_1000_patient_days`` equals
   ``round(n_reports / RATE_DIVISOR, 4)`` (the published derivation formula).
7. ``faers_reference.snapshot_date`` matches the date portion of
   ``faers_seed_metadata.json#retrieved_at``.
8. ``expected.baseline_source == 'faers_prior'`` and
   ``expected.vigil_baseline_within_pct == 15`` (per VIGIL_SPEC §9.2).
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl

CASE_DIR: Path = Path(__file__).resolve().parent
SEED_PARQUET: Path = Path(__file__).resolve().parents[3] / "data" / "faers_seed.parquet"
SEED_METADATA: Path = Path(__file__).resolve().parents[3] / "data" / "faers_seed_metadata.json"

EXPECTED_CASE_COUNT: int = 20
# FAERS-seed-to-rate normalization: rate_per_1000_patient_days = report_count / RATE_DIVISOR.
# Documented in each case's faers_reference.derivation; V-CODE-205 must adopt the same divisor.
RATE_DIVISOR: float = 5000.0
RATE_FORMULA_TOLERANCE: float = 1e-4
EXPECTED_WITHIN_PCT: int = 15
EXPECTED_BASELINE_SOURCE: str = "faers_prior"

REQUIRED_TOP_KEYS: frozenset[str] = frozenset(
    {"case_id", "description", "drug_class", "stratum", "faers_reference", "expected"}
)
REQUIRED_STRATUM_KEYS: frozenset[str] = frozenset({"drug_combination", "event_condition"})
REQUIRED_FAERS_KEYS: frozenset[str] = frozenset(
    {
        "drug_name",
        "event_pt",
        "rate_per_1000_patient_days",
        "n_reports",
        "openfda_query_url",
        "snapshot_date",
        "derivation",
    }
)
REQUIRED_EXPECTED_KEYS: frozenset[str] = frozenset(
    {"vigil_baseline_within_pct", "baseline_source"}
)


def discover_case_files() -> list[Path]:
    """All ``b_NNN_*.json`` files in CASE_DIR, sorted by filename."""
    return sorted(CASE_DIR.glob("b_[0-9][0-9][0-9]_*.json"))


def load_seed_metadata() -> dict[str, Any]:
    with SEED_METADATA.open() as f:
        data: dict[str, Any] = json.load(f)
    return data


def expected_snapshot_date() -> str:
    """Date portion of faers_seed_metadata.json#retrieved_at (ISO 8601)."""
    iso = load_seed_metadata()["retrieved_at"]
    return datetime.fromisoformat(iso).date().isoformat()


def load_seed_index() -> dict[tuple[str, str], int]:
    """Lowercased (drug, event) -> report_count for curated FAERS pairs."""
    df = pl.read_parquet(SEED_PARQUET).filter(pl.col("source") == "openfda_curated_pair")
    out: dict[tuple[str, str], int] = {}
    for row in df.iter_rows(named=True):
        drug = row["drug"]
        event = row["event"]
        if drug is None or event is None:
            continue
        out[(drug.lower().strip(), event.lower().strip())] = int(row["report_count"])
    return out


def _check_keys(
    case_id: str, label: str, present: dict[str, Any], required: frozenset[str]
) -> list[str]:
    missing = required - present.keys()
    if missing:
        return [f"{case_id}: {label} missing keys {sorted(missing)}"]
    return []


def validate_case(
    case: dict[str, Any],
    idx: int,
    seed: dict[tuple[str, str], int],
    snapshot: str,
) -> list[str]:
    """Validate a single parsed case dict. Returns a list of error strings (empty = OK)."""
    errors: list[str] = []
    case_id = str(case.get("case_id", "<missing>"))

    expected_prefix = f"b_{idx:03d}_"
    if not case_id.startswith(expected_prefix):
        errors.append(f"{case_id}: expected prefix {expected_prefix} for position {idx}")

    top_missing = _check_keys(case_id, "top-level", case, REQUIRED_TOP_KEYS)
    errors.extend(top_missing)
    if top_missing:
        return errors

    stratum = case["stratum"]
    if not isinstance(stratum, dict):
        errors.append(f"{case_id}: stratum must be an object")
    else:
        errors.extend(_check_keys(case_id, "stratum", stratum, REQUIRED_STRATUM_KEYS))
        if "drug_combination" in stratum and not (
            isinstance(stratum["drug_combination"], list) and stratum["drug_combination"]
        ):
            errors.append(f"{case_id}: stratum.drug_combination must be a non-empty list")

    fr = case["faers_reference"]
    if not isinstance(fr, dict):
        errors.append(f"{case_id}: faers_reference must be an object")
        return errors
    fr_missing = _check_keys(case_id, "faers_reference", fr, REQUIRED_FAERS_KEYS)
    errors.extend(fr_missing)
    if fr_missing:
        return errors

    expected = case["expected"]
    if not isinstance(expected, dict):
        errors.append(f"{case_id}: expected must be an object")
        return errors
    errors.extend(_check_keys(case_id, "expected", expected, REQUIRED_EXPECTED_KEYS))

    drug = str(fr["drug_name"]).lower().strip()
    event = str(fr["event_pt"]).lower().strip()
    key = (drug, event)
    if key not in seed:
        errors.append(
            f"{case_id}: ({drug!r}, {event!r}) not in FAERS seed curated pairs"
        )
    else:
        seed_count = seed[key]
        if int(fr["n_reports"]) != seed_count:
            errors.append(
                f"{case_id}: n_reports {fr['n_reports']} != seed report_count {seed_count}"
            )
        expected_rate = round(seed_count / RATE_DIVISOR, 4)
        actual_rate = float(fr["rate_per_1000_patient_days"])
        if abs(actual_rate - expected_rate) > RATE_FORMULA_TOLERANCE:
            errors.append(
                f"{case_id}: rate_per_1000_patient_days {actual_rate} "
                f"!= formula round({seed_count}/{RATE_DIVISOR},4)={expected_rate}"
            )

    if str(fr["snapshot_date"]) != snapshot:
        errors.append(
            f"{case_id}: snapshot_date {fr['snapshot_date']!r} != metadata {snapshot!r}"
        )

    if expected.get("baseline_source") != EXPECTED_BASELINE_SOURCE:
        errors.append(
            f"{case_id}: expected.baseline_source must be {EXPECTED_BASELINE_SOURCE!r}, "
            f"got {expected.get('baseline_source')!r}"
        )
    if expected.get("vigil_baseline_within_pct") != EXPECTED_WITHIN_PCT:
        errors.append(
            f"{case_id}: expected.vigil_baseline_within_pct must be {EXPECTED_WITHIN_PCT}, "
            f"got {expected.get('vigil_baseline_within_pct')}"
        )

    return errors


def validate_all() -> tuple[int, list[str], dict[str, list[str]]]:
    """Validate the whole corpus. Returns (file_count, errors, drug_class -> [case_id]).

    drug_class buckets are populated even if a case has other errors, so the
    diversity report still surfaces the intended class even on a partial failure.
    """
    cases = discover_case_files()
    errors: list[str] = []
    if len(cases) != EXPECTED_CASE_COUNT:
        errors.append(
            f"expected {EXPECTED_CASE_COUNT} case files, found {len(cases)}"
        )

    seed = load_seed_index()
    snapshot = expected_snapshot_date()
    drug_classes: dict[str, list[str]] = {}
    seen_ids: set[str] = set()

    for i, path in enumerate(cases, start=1):
        try:
            with path.open() as f:
                case = json.load(f)
        except json.JSONDecodeError as e:
            errors.append(f"{path.name}: invalid JSON: {e}")
            continue
        cid = str(case.get("case_id", path.stem))
        if cid in seen_ids:
            errors.append(f"duplicate case_id {cid}")
        seen_ids.add(cid)

        cls = str(case.get("drug_class", "<unknown>"))
        drug_classes.setdefault(cls, []).append(cid)

        errors.extend(validate_case(case, i, seed, snapshot))

    return len(cases), errors, drug_classes


def main() -> int:
    count, errors, drug_classes = validate_all()
    print(f"Validated {count} case file(s) in {CASE_DIR}")
    print(f"Drug-class diversity: {len(drug_classes)} class(es)")
    for cls, cids in sorted(drug_classes.items()):
        print(f"  - {cls}: {len(cids)} ({', '.join(cids)})")
    if errors:
        print("\nERRORS:")
        for e in errors:
            print(f"  - {e}")
        return 1
    print("\nAll cases pass.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
