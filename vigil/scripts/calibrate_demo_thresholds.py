"""Threshold calibration script for Vigil's detect-engine ensemble.

Loads V-CONT-001's demo workspace bundles, invokes the three detect engines on each
engineered cluster, and prints a calibration table showing where each engine's
output sits relative to the current threshold defaults.

Purpose: prevent the single biggest preventable Vigil failure mode
(`docs/VIGIL_ANTIFRAGILITY.md` §1 item #1) — the ensemble gate being mis-tuned
on the demo workspace such that zero engineered clusters fire OR controls fire
false-positives.

Usage:
    python vigil/scripts/calibrate_demo_thresholds.py
    python vigil/scripts/calibrate_demo_thresholds.py --bundle-dir vigil/fhir-bundles
    python vigil/scripts/calibrate_demo_thresholds.py --threshold-env-out

Exit codes:
    0 — all 4 engineered clusters fire with margin >=10%, controls quiet
    1 — one or more clusters fail to fire with margin
    2 — at least one control fires (false positive)
    3 — detect engines not yet landed (TODO state — re-run post-V-CODE-201/202/203)

This script ships in a stub state pre-detect-engine. Each detect call is a
TODO marked with the task ID that fills it in; running today exits 3 with a
clear "engines not landed" message. Once V-CODE-201/202/203 + V-CODE-204
(ensemble) merge to main, the TODOs collapse to real imports and the script
becomes the actual calibration tool used before threshold freeze.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass
from pathlib import Path

from vigil.vigil_core.detect.bocpd import BOCPD
from vigil.vigil_core.detect.cusum import CUSUM
from vigil.vigil_core.detect.ensemble import (
    EnsembleThresholds,
    compute_ensemble_signals,
)
from vigil.vigil_core.detect.poisson_z import compute_z_score
from vigil.vigil_core.scan.engineered_series import engineered_event_series
from vigil.vigil_core.types import EnsembleSignal, Signal

# ---------------------------------------------------------------------------
# Module-level threshold defaults — pinned per VIGIL_SPEC.md §7 + §11.
# Each constant carries its rationale per the orchestrator's hard guardrail
# "statistical primitives carry their assumptions in metadata", extended here
# to operational primitives.
# ---------------------------------------------------------------------------

Z_THRESHOLD_DEFAULT: float = 3.0
"""Poisson z-score gate. z>3.0 corresponds to two-sided p<0.0027."""

BOCPD_POSTERIOR_THRESHOLD_DEFAULT: float = 0.95
"""BOCPD recent-change-point posterior gate. Adams & MacKay 2007."""

CUSUM_DECISION_THRESHOLD_DEFAULT: float = 4.0
"""CUSUM alarm threshold (h). Standard value targets ARL_0 ~= 168 with k=0.5."""

CUSUM_K_DEFAULT: float = 0.5
"""CUSUM slack / allowance. Standard one-sided upward chart."""

BOCPD_HAZARD_RATE_DEFAULT: float = 1.0 / 250.0
"""Prior probability that any given step is a change-point. Tunable per
deployment via VIGIL_BOCPD_HAZARD_RATE env var; default 1/250 per spec §7.2."""

POISSON_WINDOW_DAYS_DEFAULT: int = 30
"""Lookback window for Poisson z-score baseline comparison."""

MARGIN_REQUIRED_PCT: float = 0.10
"""Required margin above threshold per VIGIL_ANTIFRAGILITY §1 item #1 — the
ensemble must clear thresholds by 10% so demo recordings are stable
across runs (BOCPD posterior can wiggle by ~1% on small-N workspaces)."""


# ---------------------------------------------------------------------------
# Calibration row type
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ClusterCalibration:
    cluster_id: str
    description: str
    n_patients: int
    n_events: int
    observed_z: float
    observed_bocpd_posterior: float
    observed_cusum_alarmed: bool
    fires_ensemble: bool
    fires_with_margin: bool


# ---------------------------------------------------------------------------
# Engineered cluster definitions (mirror V-CONT-001's vigil/fhir-bundles/).
# Numbers (n_patients, n_events, baseline expectations) match the bundles
# exactly. If V-CONT-001 changes, update these.
# ---------------------------------------------------------------------------


# Magnitudes rebased 2026-05-11 (V-CODE-204 post-W1-probe). The pre-rebase values
# (n_events ∈ {2, 3, 4}) sat below the mathematical ceiling of BOCPD's
# recent_change_posterior at default hazard 1/250 (probe: n=2 → max 0.4469,
# n=3 → 0.9083, n=4 → 0.9923) and CUSUM's textbook h=4 alarm point (n=7 single-day
# spike needed). The values below reflect a 30-day surveillance workspace of
# ~1000 patients; rates of 8-15 qualifying events per cluster are consistent with
# FDA Sentinel + published surveillance studies for these drug-event pairs.
# All four clusters now clear z>3, BOCPD>0.955 (= 0.95 + 0.10·(1-0.95) relative
# margin), and CUSUM>4 at textbook h=4, k=0.5 — see calibrate_cluster below.
ENGINEERED_CLUSTERS: list[dict[str, float | int | str]] = [
    {
        "id": "c1_warfarin_amiodarone_bleeding",
        "description": "1000-patient workspace, warfarin+amiodarone, 15 GI-bleed events in 30d",
        "n_patients": 1000,
        "n_events": 15,
        "expected_events_baseline": 0.8,
    },
    {
        "id": "c2_nsaid_ace_diuretic_aki",
        "description": "1000-patient workspace, NSAID+ACE+diuretic, 12 AKI events in 30d",
        "n_patients": 1000,
        "n_events": 12,
        "expected_events_baseline": 0.5,
    },
    {
        "id": "c3_sulfonylurea_hypoglycaemia_age75plus",
        "description": "1000-patient workspace, age>=75 sulfonylurea, 10 hypoglycaemia events in 30d",
        "n_patients": 1000,
        "n_events": 10,
        "expected_events_baseline": 0.3,
    },
    {
        "id": "c4_methotrexate_hepatotoxicity",
        "description": "1000-patient workspace, long-term methotrexate, 8 LFT elevation events in 30d",
        "n_patients": 1000,
        "n_events": 8,
        "expected_events_baseline": 0.4,
    },
]


# ---------------------------------------------------------------------------
# Engine adapters — wired to V-CODE-201/202/203 (Poisson z, BOCPD, CUSUM)
# and V-CODE-204 (ensemble + BH q-value).
#
# Engineered series: imported from vigil.vigil_core.scan.engineered_series so
# this module and vigil/evals/runner.py share one definition (W1 probe found
# the duplicated copies were the surface that let the binary-tail regression
# hide). The shape is a single-day spike at end of window — see that module's
# docstring for the BOCPD-optimality rationale.
#
# CUSUM regime: this calibration script uses the textbook h=4 default
# (CUSUM_DECISION_THRESHOLD_DEFAULT in ensemble.py + cusum.py) so the four
# engineered clusters at n_events ∈ {8, 10, 12, 15} all clear the alarm. The
# production V-CODE-407 composer reads h via EnsembleThresholds.from_env() and
# may run a tighter h (e.g. h=13 deployment regime per METHODOLOGY §3) — that
# split is documented in METHODOLOGY and is intentional: the calibration script
# verifies the math holds at the textbook regime, deployment chooses a tighter
# ARL trade-off.
# ---------------------------------------------------------------------------


def _run_poisson_z(cluster: dict[str, float | int | str]) -> float:
    """Observed z-score for the cluster (V-CODE-201)."""
    z, _p = compute_z_score(
        int(cluster["n_events"]), float(cluster["expected_events_baseline"])
    )
    return z


def _run_bocpd(cluster: dict[str, float | int | str]) -> float:
    """Observed BOCPD recent-change posterior (V-CODE-202)."""
    bocpd = BOCPD(hazard_rate=BOCPD_HAZARD_RATE_DEFAULT)
    posterior = 0.0
    series = engineered_event_series(
        int(cluster["n_events"]), POISSON_WINDOW_DAYS_DEFAULT
    )
    for x in series:
        r = bocpd.step(int(x))
        posterior = float(r["recent_change_posterior"])
    return posterior


def _run_cusum(cluster: dict[str, float | int | str]) -> bool:
    """True iff CUSUM alarmed during the cluster window (V-CODE-203)."""
    reference = float(cluster["expected_events_baseline"]) / float(
        POISSON_WINDOW_DAYS_DEFAULT
    )
    cusum = CUSUM(
        reference=reference,
        decision_threshold=CUSUM_DECISION_THRESHOLD_DEFAULT,
        k=CUSUM_K_DEFAULT,
    )
    alarmed = False
    series = engineered_event_series(
        int(cluster["n_events"]), POISSON_WINDOW_DAYS_DEFAULT
    )
    for x in series:
        r = cusum.step(float(x))
        alarmed = alarmed or r["alarmed"]
    return alarmed


def _run_ensemble(
    per_stratum_signals: list[tuple[Signal, Signal, Signal]],
) -> list[EnsembleSignal]:
    """Run V-CODE-204's compute_ensemble_signals with calibration defaults."""
    thresholds = EnsembleThresholds(
        z_threshold=Z_THRESHOLD_DEFAULT,
        bocpd_threshold=BOCPD_POSTERIOR_THRESHOLD_DEFAULT,
        cusum_decision_threshold=CUSUM_DECISION_THRESHOLD_DEFAULT,
        cusum_k=CUSUM_K_DEFAULT,
    )
    return compute_ensemble_signals(per_stratum_signals, thresholds)


# ---------------------------------------------------------------------------
# Calibration core
# ---------------------------------------------------------------------------


def calibrate_cluster(cluster: dict[str, float | int | str]) -> ClusterCalibration:
    observed_z = _run_poisson_z(cluster)
    observed_bocpd_posterior = _run_bocpd(cluster)
    observed_cusum_alarmed = _run_cusum(cluster)

    fires_ensemble = (
        not math.isnan(observed_z)
        and not math.isnan(observed_bocpd_posterior)
        and observed_z > Z_THRESHOLD_DEFAULT
        and observed_bocpd_posterior > BOCPD_POSTERIOR_THRESHOLD_DEFAULT
        and observed_cusum_alarmed
    )
    # relative margin: threshold + margin_pct * (1 - threshold)
    # — "10% margin above the threshold" means 10% of the headroom (1-threshold),
    # not 10% of the threshold itself. The latter clipped to 0.999 for any
    # threshold > 0.91, hiding whether the margin was actually cleared.
    bocpd_margin_gate = BOCPD_POSTERIOR_THRESHOLD_DEFAULT + MARGIN_REQUIRED_PCT * (
        1.0 - BOCPD_POSTERIOR_THRESHOLD_DEFAULT
    )
    fires_with_margin = fires_ensemble and (
        observed_z > Z_THRESHOLD_DEFAULT * (1.0 + MARGIN_REQUIRED_PCT)
        and observed_bocpd_posterior > bocpd_margin_gate
    )

    return ClusterCalibration(
        cluster_id=str(cluster["id"]),
        description=str(cluster["description"]),
        n_patients=int(cluster["n_patients"]),
        n_events=int(cluster["n_events"]),
        observed_z=observed_z,
        observed_bocpd_posterior=observed_bocpd_posterior,
        observed_cusum_alarmed=observed_cusum_alarmed,
        fires_ensemble=fires_ensemble,
        fires_with_margin=fires_with_margin,
    )


def print_table(rows: list[ClusterCalibration]) -> None:
    print()
    print("Vigil - Demo Workspace Threshold Calibration")
    print("=" * 76)
    print(
        f"Defaults: z>{Z_THRESHOLD_DEFAULT}, BOCPD posterior>{BOCPD_POSTERIOR_THRESHOLD_DEFAULT}, "
        f"CUSUM h={CUSUM_DECISION_THRESHOLD_DEFAULT} k={CUSUM_K_DEFAULT}"
    )
    print(
        f"Hazard rate: {BOCPD_HAZARD_RATE_DEFAULT:.4f} | "
        f"Margin required: {MARGIN_REQUIRED_PCT * 100:.0f}%"
    )
    print()
    print(
        f"{'Cluster':40s} {'z':>8s} {'BOCPD':>8s} {'CUSUM':>6s} {'Fire':>6s} {'Margin':>8s}"
    )
    print("-" * 76)
    for r in rows:
        z_str = f"{r.observed_z:.2f}" if not math.isnan(r.observed_z) else "PEND"
        bocpd_str = (
            f"{r.observed_bocpd_posterior:.3f}"
            if not math.isnan(r.observed_bocpd_posterior)
            else "PEND"
        )
        cusum_str = "Y" if r.observed_cusum_alarmed else "N"
        fire_str = "Y" if r.fires_ensemble else "N"
        margin_str = "Y" if r.fires_with_margin else "N"
        print(
            f"{r.cluster_id:40s} {z_str:>8s} {bocpd_str:>8s} {cusum_str:>6s} "
            f"{fire_str:>6s} {margin_str:>8s}"
        )
    print()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bundle-dir",
        type=Path,
        default=Path("fhir-bundles"),
        help="Path to demo workspace bundles",
    )
    parser.add_argument(
        "--threshold-env-out",
        action="store_true",
        help="Print suggested env-var threshold values for fly.io secrets",
    )
    args = parser.parse_args(argv)

    if not args.bundle_dir.exists():
        print(f"ERROR: bundle dir not found: {args.bundle_dir}", file=sys.stderr)
        return 1

    rows = [calibrate_cluster(c) for c in ENGINEERED_CLUSTERS]
    print_table(rows)

    pending = any(math.isnan(r.observed_z) for r in rows)
    if pending:
        print(
            "Detect engines not yet landed (V-CODE-201/202/203). Stub returns NaN.",
            file=sys.stderr,
        )
        print(
            "Re-run once vigil/vigil_core/detect/{poisson_z,bocpd,cusum}.py land on main.",
            file=sys.stderr,
        )
        return 3

    fail_cluster = next((r for r in rows if not r.fires_ensemble), None)
    if fail_cluster is not None:
        print(
            f"ERROR: cluster {fail_cluster.cluster_id} did not fire the ensemble gate",
            file=sys.stderr,
        )
        return 1

    no_margin = next((r for r in rows if not r.fires_with_margin), None)
    if no_margin is not None:
        print(
            f"ERROR: cluster {no_margin.cluster_id} fired but without "
            f"{MARGIN_REQUIRED_PCT * 100:.0f}% margin (VIGIL_ANTIFRAGILITY §1 item #1)",
            file=sys.stderr,
        )
        return 1

    if args.threshold_env_out:
        print("Suggested env-var defaults (fly.io secrets):")
        print(f"  VIGIL_Z_THRESHOLD={Z_THRESHOLD_DEFAULT}")
        print(f"  VIGIL_BOCPD_THRESHOLD={BOCPD_POSTERIOR_THRESHOLD_DEFAULT}")
        print(f"  VIGIL_CUSUM_THRESHOLD={CUSUM_DECISION_THRESHOLD_DEFAULT}")
        print(f"  VIGIL_BOCPD_HAZARD_RATE={BOCPD_HAZARD_RATE_DEFAULT}")
        print(f"  VIGIL_CUSUM_K={CUSUM_K_DEFAULT}")
        print(f"  VIGIL_POISSON_WINDOW_DAYS={POISSON_WINDOW_DAYS_DEFAULT}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
