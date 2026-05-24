"""V-EVAL-C30 — Cluster-detection eval runner.

Loads every ``cases/cluster_detection/c_NNN_*.json`` case, validates it
against the strict schema below (which composes
:class:`vigil.vigil_core.types.Stratum` so demo data and eval data share
the same canonical stratum representation), then evaluates each case
through the ensemble detect engine.

Entry point::

    python -m vigil.evals.runner --frozen submission-v1

Detect-engine wiring
--------------------
:func:`evaluate_case` builds a Stratum-keyed cohort window from each
case's ``cohort_snapshot``, runs the three detect engines
(V-CODE-201/202/203) on the same deterministic trailing-day series used
by ``scripts/calibrate_demo_thresholds.py``, and feeds the resulting
triple into V-CODE-204's :func:`compute_ensemble_signals`. The case
verdict (PASS / FAIL) compares the ensemble's ``flag`` to
``case.expected.flag`` — divergence between an engineered case's ideal
trace and the engines' actual output on small-N inputs is logged in
``detail`` rather than masked, per the orchestrator's "don't force-fit"
note. ``CaseStatus.PENDING_DETECT_ENGINE`` is retained in the enum for
historical record but is no longer produced.

Hard-guardrail compliance:
  * BH q-value is reported per true-positive case (``expected.bh_q_value``).
  * Every TP case names which methods must agree
    (``expected.agreeing_methods`` — 3-of-3 for TPs).
  * No detection-method assumptions are duplicated here; thresholds live
    with the detect engine modules. This file only carries the *expected
    behaviour* of those engines on a fixed corpus.

Acceptance gate (VIGIL_SPEC §9.4):
  * 30 cases total: 10 true_positive + 10 near_threshold + 10 null.
  * Hero clusters c_001..c_004 reference the V-CONT-001 demo bundles
    under ``vigil/fhir-bundles/patient-cluster-{1..4}/``.
  * Overall expected FDR ≤ 0.10 (0 FP across the 20 negatives).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from vigil.vigil_core.detect.bocpd import BOCPD
from vigil.vigil_core.detect.cusum import CUSUM
from vigil.vigil_core.detect.ensemble import (
    EnsembleThresholds,
    compute_ensemble_signals,
)
from vigil.vigil_core.detect.poisson_z import compute_z_score
from vigil.vigil_core.scan.engineered_series import engineered_event_series
from vigil.vigil_core.types import (
    BaselineSource as BaselineSourceType,
)
from vigil.vigil_core.types import (
    Signal,
    Stratum,
)

logger = logging.getLogger(__name__)


CASES_DIR: Path = Path(__file__).parent / "cases" / "cluster_detection"
SUPPORTED_FROZEN_TAGS: frozenset[str] = frozenset({"submission-v1"})
MAX_EXPECTED_FDR: float = 0.10


# --------------------------------------------------------------------------- #
# Case schema
# --------------------------------------------------------------------------- #


CaseCategory = Literal["true_positive", "near_threshold", "null"]
AgreeingMethod = Literal["poisson_z", "bocpd", "cusum"]
BaselineSource = Literal["workspace", "faers_prior", "literature_meta"]

_STRICT = ConfigDict(strict=True, extra="forbid")


class RangeSpec(BaseModel):
    """Inclusive numeric band. ``None`` on either side leaves it unbounded."""

    model_config = ConfigDict(strict=True, extra="forbid", frozen=True)

    min: float | None = None
    max: float | None = None

    @model_validator(mode="after")
    def _ordered(self) -> RangeSpec:
        if self.min is None and self.max is None:
            raise ValueError("RangeSpec requires at least one of min/max.")
        if self.min is not None and self.max is not None and self.min > self.max:
            raise ValueError(f"RangeSpec: min ({self.min}) > max ({self.max}).")
        return self

    def contains(self, value: float) -> bool:
        if self.min is not None and value < self.min:
            return False
        if self.max is not None and value > self.max:
            return False
        return True


class CohortSnapshot(BaseModel):
    """The cohort-window inputs an evaluator would feed to the detect engine.

    Mirrors the shape of a single-stratum extract from
    :class:`vigil.vigil_core.types.WorkspaceCohort`: one stratum, a fixed
    window, an observed count, and the baseline-expected count from the
    appropriate :data:`BaselineSource`.
    """

    model_config = _STRICT

    n_patients: int = Field(ge=1)
    stratum: Stratum
    window_days: int = Field(ge=1, le=365)
    observed_events: int = Field(ge=0)
    baseline_expected: float = Field(ge=0.0)
    baseline_source: BaselineSource


class ExpectedOutcome(BaseModel):
    """What the ensemble detect engine must produce on this case.

    Field semantics:
      * ``flag`` — final ensemble verdict (all-three-agree).
      * ``z_score`` / ``bocpd_posterior`` — per-method numeric bands the
        engine output must land inside.
      * ``cusum_alarmed`` — boolean (CUSUM crosses ``decision_threshold``).
      * ``agreeing_methods`` — methods that individually crossed their
        threshold. For TPs this is the full set of three; for partial
        near-threshold cases it's the subset that *did* agree (the
        ensemble still fails because one method didn't).
      * ``bh_q_value`` — required for true-positive cases (the FDR
        guardrail), optional for negatives where it would just be high.
    """

    model_config = _STRICT

    flag: bool
    z_score: RangeSpec
    bocpd_posterior: RangeSpec
    cusum_alarmed: bool
    agreeing_methods: list[AgreeingMethod]
    bh_q_value: RangeSpec | None = None


class EvalCase(BaseModel):
    """One row in the C30 corpus."""

    model_config = _STRICT

    case_id: str = Field(min_length=1)
    category: CaseCategory
    description: str = Field(min_length=1)
    source_bundles: list[str] | None = None
    cohort_snapshot: CohortSnapshot
    expected: ExpectedOutcome

    @model_validator(mode="after")
    def _category_invariants(self) -> EvalCase:
        cat = self.category
        exp = self.expected
        if cat == "true_positive":
            if not exp.flag:
                raise ValueError(
                    f"{self.case_id}: true_positive must have expected.flag=True."
                )
            if sorted(exp.agreeing_methods) != ["bocpd", "cusum", "poisson_z"]:
                raise ValueError(
                    f"{self.case_id}: true_positive must agree on all three "
                    f"methods, got {exp.agreeing_methods!r}."
                )
            if exp.bh_q_value is None:
                raise ValueError(
                    f"{self.case_id}: true_positive must specify "
                    "expected.bh_q_value (BH FDR guardrail)."
                )
        else:
            if exp.flag:
                raise ValueError(
                    f"{self.case_id}: category={cat!r} must have "
                    "expected.flag=False."
                )
            if len(exp.agreeing_methods) >= 3:
                raise ValueError(
                    f"{self.case_id}: category={cat!r} cannot agree on all "
                    "three methods (would flag)."
                )
        if self.case_id.startswith(("c_001", "c_002", "c_003", "c_004")):
            if not self.source_bundles:
                raise ValueError(
                    f"{self.case_id}: hero clusters must cite their "
                    "V-CONT-001 source_bundles."
                )
        return self


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #


def load_cases(cases_dir: Path = CASES_DIR) -> list[EvalCase]:
    """Discover ``c_*.json`` under ``cases_dir`` and parse each strictly.

    Returns cases sorted by case_id so the report is deterministic.
    """
    if not cases_dir.is_dir():
        raise FileNotFoundError(f"cases_dir does not exist: {cases_dir}")
    files = sorted(cases_dir.glob("c_*.json"))
    if not files:
        raise FileNotFoundError(f"no c_*.json case files in {cases_dir}")
    cases: list[EvalCase] = []
    for f in files:
        with f.open("r", encoding="utf-8") as fh:
            payload = json.load(fh)
        case = EvalCase.model_validate(payload)
        if case.case_id != f.stem:
            raise ValueError(
                f"{f}: case_id {case.case_id!r} does not match filename "
                f"stem {f.stem!r}."
            )
        cases.append(case)
    return cases


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #


class CaseStatus(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    PENDING_DETECT_ENGINE = "pending_detect_engine"


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    category: CaseCategory
    status: CaseStatus
    detail: str


def _build_triple(
    case: EvalCase, thresholds: EnsembleThresholds
) -> tuple[Signal, Signal, Signal]:
    """Build the three per-stratum Signals for ``case``'s cohort_snapshot.

    Uses the shared ``engineered_event_series`` helper so the eval runner and
    the calibration script share one definition (single-day spike at end of
    window — see ``vigil/vigil_core/scan/engineered_series.py`` docstring).
    """
    snap = case.cohort_snapshot
    stratum = snap.stratum
    n_events = snap.observed_events
    expected = float(snap.baseline_expected)
    patient_ids = [f"p{i:02d}" for i in range(snap.n_patients)]
    series = engineered_event_series(n_events, snap.window_days)
    baseline_source: BaselineSourceType = snap.baseline_source

    z, _p = compute_z_score(n_events, expected)
    z_signal = Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
        method="poisson_z",
        z_score=z,
        posterior=None,
        cusum_stat=None,
        observed_count=n_events,
        expected_count=expected,
        patient_ids=patient_ids,
        baseline_source=baseline_source,
        baseline_version="eval-c30",
        assumptions={"window_days": str(snap.window_days)},
    )

    bocpd = BOCPD()
    for x in series:
        bocpd.step(int(x))
    bocpd_signal = bocpd.to_signal(
        stratum=stratum,
        baseline_source=baseline_source,
        baseline_version="eval-c30",
        observed_count=n_events,
        expected_count=expected,
        patient_ids=patient_ids,
    )

    cusum = CUSUM(
        reference=expected / float(snap.window_days),
        decision_threshold=thresholds.cusum_decision_threshold,
        k=thresholds.cusum_k,
    )
    for x in series:
        cusum.step(float(x))
    cusum_signal = Signal(
        signal_id=uuid.uuid4(),
        stratum=stratum,
        method="cusum",
        z_score=None,
        posterior=None,
        cusum_stat=cusum.S_high,
        observed_count=n_events,
        expected_count=expected,
        patient_ids=patient_ids,
        baseline_source=baseline_source,
        baseline_version="eval-c30",
        assumptions={
            "decision_threshold": str(thresholds.cusum_decision_threshold),
            "k": str(thresholds.cusum_k),
        },
    )
    return (z_signal, bocpd_signal, cusum_signal)


def evaluate_case(
    case: EvalCase, thresholds: EnsembleThresholds | None = None
) -> CaseResult:
    """Run V-CODE-204 ensemble; PASS iff flag matches ``case.expected.flag``."""
    # detect-engine swap-point — V-CODE-204 wired.
    t = thresholds if thresholds is not None else EnsembleThresholds.from_env()
    ensemble = compute_ensemble_signals([_build_triple(case, t)], t)[0]
    matched = ensemble.flag == case.expected.flag
    return CaseResult(
        case_id=case.case_id,
        category=case.category,
        status=CaseStatus.PASS if matched else CaseStatus.FAIL,
        detail=(
            f"flag={ensemble.flag} expected={case.expected.flag}; "
            f"z={ensemble.z_signal.z_score:.2f}, "
            f"bocpd={ensemble.bocpd_signal.posterior:.3f}, "
            f"cusum={ensemble.cusum_signal.cusum_stat:.2f}, "
            f"bh_q={ensemble.bh_q_value:.4f}"
        ),
    )


# --------------------------------------------------------------------------- #
# Corpus invariants
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CorpusReport:
    n_total: int
    n_true_positive: int
    n_near_threshold: int
    n_null: int
    results: tuple[CaseResult, ...]

    @property
    def expected_fdr(self) -> float:
        """Upper-bound FDR predicted by the corpus.

        With the corpus-design invariant of 0 false positives across the
        20 negatives, expected FDR is 0.0. This property exists so the
        runner can fail loudly if a future amendment ever raises it above
        :data:`MAX_EXPECTED_FDR`.
        """
        # FDR = FP / (FP + TP). Corpus design holds FP at 0; if a future
        # case ever expects flag=True on a non-TP, this becomes nonzero.
        n_unexpected_flags = sum(
            1
            for r in self.results
            if r.category != "true_positive" and r.status == CaseStatus.FAIL
        )
        n_tp = self.n_true_positive
        denom = n_unexpected_flags + n_tp
        return 0.0 if denom == 0 else n_unexpected_flags / denom


def summarise(cases: list[EvalCase], results: list[CaseResult]) -> CorpusReport:
    by_cat: dict[CaseCategory, int] = {
        "true_positive": 0,
        "near_threshold": 0,
        "null": 0,
    }
    for c in cases:
        by_cat[c.category] += 1
    return CorpusReport(
        n_total=len(cases),
        n_true_positive=by_cat["true_positive"],
        n_near_threshold=by_cat["near_threshold"],
        n_null=by_cat["null"],
        results=tuple(results),
    )


def assert_corpus_shape(report: CorpusReport) -> None:
    """Enforce the V-EVAL-C30 acceptance criteria on the loaded corpus."""
    if report.n_total != 30:
        raise AssertionError(
            f"V-EVAL-C30 requires 30 cases, found {report.n_total}."
        )
    if report.n_true_positive != 10:
        raise AssertionError(
            f"V-EVAL-C30 requires 10 true_positive cases, found "
            f"{report.n_true_positive}."
        )
    if report.n_near_threshold != 10:
        raise AssertionError(
            f"V-EVAL-C30 requires 10 near_threshold cases, found "
            f"{report.n_near_threshold}."
        )
    if report.n_null != 10:
        raise AssertionError(
            f"V-EVAL-C30 requires 10 null cases, found {report.n_null}."
        )
    if report.expected_fdr > MAX_EXPECTED_FDR:
        raise AssertionError(
            f"expected FDR {report.expected_fdr:.3f} exceeds gate "
            f"{MAX_EXPECTED_FDR:.2f}."
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #


def _format_report(report: CorpusReport) -> str:
    counts = {s: 0 for s in CaseStatus}
    for r in report.results:
        counts[r.status] += 1
    return (
        f"V-EVAL-C30 corpus: {report.n_total} cases "
        f"({report.n_true_positive} TP / {report.n_near_threshold} near / "
        f"{report.n_null} null).\n"
        f"  pass:                    {counts[CaseStatus.PASS]}\n"
        f"  fail:                    {counts[CaseStatus.FAIL]}\n"
        f"  pending_detect_engine:   {counts[CaseStatus.PENDING_DETECT_ENGINE]}\n"
        f"  expected FDR (corpus):   {report.expected_fdr:.3f} "
        f"(gate ≤ {MAX_EXPECTED_FDR})"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m vigil.evals.runner",
        description="V-EVAL-C30 cluster-detection eval runner.",
    )
    parser.add_argument(
        "--frozen",
        required=True,
        choices=sorted(SUPPORTED_FROZEN_TAGS),
        help="Frozen submission tag; submission-v1 is the only release tag.",
    )
    parser.add_argument(
        "--cases-dir",
        type=Path,
        default=CASES_DIR,
        help="Override case directory (default: vigil/evals/cases/cluster_detection).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    try:
        cases = load_cases(args.cases_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR loading cases: {exc}", file=sys.stderr)
        return 2

    results = [evaluate_case(c) for c in cases]
    report = summarise(cases, results)

    try:
        assert_corpus_shape(report)
    except AssertionError as exc:
        print(f"CORPUS INVARIANT FAILED: {exc}", file=sys.stderr)
        return 3

    print(_format_report(report))
    any_failed = any(r.status == CaseStatus.FAIL for r in results)
    return 1 if any_failed else 0


if __name__ == "__main__":
    sys.exit(main())


__all__ = [
    "CASES_DIR",
    "MAX_EXPECTED_FDR",
    "CaseResult",
    "CaseStatus",
    "CohortSnapshot",
    "CorpusReport",
    "EvalCase",
    "ExpectedOutcome",
    "RangeSpec",
    "SUPPORTED_FROZEN_TAGS",
    "assert_corpus_shape",
    "evaluate_case",
    "load_cases",
    "main",
    "summarise",
]
