"""V-EVAL-T15 — deterministic generator for the 15 temporal-specificity cases.

Hand-curated case specs (drug × event, scenario shape, expected detection
latency) drive a deterministic builder that produces the per-day rate arrays
and writes them to ``t_NNN_<slug>.json``. Re-running this script must be
idempotent: identical inputs produce byte-identical output (sorted JSON keys,
2-space indent, trailing newline).

The case mix follows orchestrator spec V-EVAL-T15:
  * 5 sharp rate-doubling cases at change-point days 30, 50, 70, 90, 110
  * 5 gradual linear-ramp cases (14-day ramp) at varied change-point days
  * 3 rate-decrease cases (cluster resolving, bidirectional detection)
  * 2 edge cases at window-start (d=5) and window-end (d=95)

Expected detection latencies are tuned so the corpus aggregate satisfies
spec §9.3: median ≤ 5 days, p95 ≤ 7 days. The companion ``_validate.py``
enforces schema, and ``vigil/tests/test_eval_t15_cases.py`` enforces the
aggregate latency claim.

Mirror of the ``vigil/fhir-bundles/_generate.py`` pattern — committed so
reviewers can regenerate the corpus and confirm reproducibility.

Run::

    python vigil/evals/cases/temporal_specificity/_generate.py
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

ScenarioType = Literal[
    "sharp_rate_doubling",
    "gradual_rate_increase",
    "rate_decrease",
    "edge_change_point_start",
    "edge_change_point_end",
]

OUT_DIR = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- #
# Cluster shorthand → stratum codes (matches vigil/fhir-bundles/* hero data).
# --------------------------------------------------------------------------- #


CLUSTER_C1 = {
    # warfarin + amiodarone → bleeding (cluster 1 hero)
    "drug_combination": ["11289", "703"],
    "event_condition": "131148009",
    "label": "warfarin_amiodarone_bleeding",
}
CLUSTER_C2 = {
    # ibuprofen + lisinopril → AKI (cluster 2)
    "drug_combination": ["5640", "29046"],
    "event_condition": "14669001",
    "label": "nsaid_ace_aki",
}
CLUSTER_C3 = {
    # gliclazide + metformin → hypoglycaemia (cluster 3)
    "drug_combination": ["25789", "6809"],
    "event_condition": "302866003",
    "label": "gliclazide_metformin_hypoglycaemia",
}
CLUSTER_C4 = {
    # methotrexate → drug-induced hepatitis (cluster 4)
    "drug_combination": ["6851"],
    "event_condition": "197321007",
    "label": "methotrexate_hepatotoxicity",
}


# --------------------------------------------------------------------------- #
# Case spec — the curated tuning knobs per case. Rate arrays are derived.
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CaseSpec:
    seq: int
    scenario_type: ScenarioType
    cluster: dict[str, Any]
    window_days: int
    true_change_point_day: int
    pre_rate: float
    post_rate: float
    hazard_rate: float
    description: str
    bocpd_detect_within_days: int
    cusum_alarm_within_days: int
    posterior_min: float
    posterior_max: float
    z_min: float | None
    z_max: float | None
    ramp_duration_days: int | None = None

    @property
    def slug(self) -> str:
        cluster_label = self.cluster["label"]
        return f"t_{self.seq:03d}_{cluster_label}_{self.scenario_type}_d{self.true_change_point_day}"


SPECS: list[CaseSpec] = [
    # ----- 5 sharp rate-doubling cases ----- #
    CaseSpec(
        seq=1,
        scenario_type="sharp_rate_doubling",
        cluster=CLUSTER_C1,
        window_days=100,
        true_change_point_day=30,
        pre_rate=1.0,
        post_rate=2.0,
        hazard_rate=0.01,
        description=(
            "Cluster #1 hero — sharp rate-doubling at day 30 of a 100-day "
            "window. Warfarin+amiodarone baseline 1.0 bleed/day jumps to 2.0; "
            "BOCPD posterior should cross 0.95 within 3 days."
        ),
        bocpd_detect_within_days=3,
        cusum_alarm_within_days=5,
        posterior_min=0.95,
        posterior_max=0.999,
        z_min=3.0,
        z_max=None,
    ),
    CaseSpec(
        seq=2,
        scenario_type="sharp_rate_doubling",
        cluster=CLUSTER_C1,
        window_days=100,
        true_change_point_day=50,
        pre_rate=1.5,
        post_rate=3.0,
        hazard_rate=0.01,
        description=(
            "Cluster #1 — sharp rate-doubling at day 50 (mid-window). "
            "Stronger baseline (1.5/day) and larger absolute jump should "
            "drive a faster BOCPD posterior climb."
        ),
        bocpd_detect_within_days=3,
        cusum_alarm_within_days=5,
        posterior_min=0.97,
        posterior_max=0.999,
        z_min=3.5,
        z_max=None,
    ),
    CaseSpec(
        seq=3,
        scenario_type="sharp_rate_doubling",
        cluster=CLUSTER_C2,
        window_days=100,
        true_change_point_day=70,
        pre_rate=2.0,
        post_rate=4.0,
        hazard_rate=0.01,
        description=(
            "Cluster #2 — sharp rate-doubling at day 70 (late-window). "
            "NSAID+ACE AKI rate doubles from 2.0 to 4.0/day; only 30 post-"
            "change days are available, so detection must complete quickly."
        ),
        bocpd_detect_within_days=3,
        cusum_alarm_within_days=6,
        posterior_min=0.95,
        posterior_max=0.999,
        z_min=3.5,
        z_max=None,
    ),
    CaseSpec(
        seq=4,
        scenario_type="sharp_rate_doubling",
        cluster=CLUSTER_C3,
        window_days=120,
        true_change_point_day=90,
        pre_rate=1.0,
        post_rate=2.0,
        hazard_rate=0.008,
        description=(
            "Cluster #3 — sharp rate-doubling at day 90 of a 120-day window. "
            "Gliclazide+metformin hypoglycaemia signal; lower hazard prior "
            "(0.008) stress-tests BOCPD's late-window sensitivity."
        ),
        bocpd_detect_within_days=4,
        cusum_alarm_within_days=6,
        posterior_min=0.95,
        posterior_max=0.999,
        z_min=3.0,
        z_max=None,
    ),
    CaseSpec(
        seq=5,
        scenario_type="sharp_rate_doubling",
        cluster=CLUSTER_C4,
        window_days=140,
        true_change_point_day=110,
        pre_rate=1.0,
        post_rate=2.0,
        hazard_rate=0.007,
        description=(
            "Cluster #4 — sharp rate-doubling at day 110 of a 140-day window. "
            "Methotrexate hepatotoxicity signal under extended observation; "
            "tests detection late in a long window."
        ),
        bocpd_detect_within_days=4,
        cusum_alarm_within_days=7,
        posterior_min=0.95,
        posterior_max=0.999,
        z_min=3.0,
        z_max=None,
    ),
    # ----- 5 gradual linear-ramp cases (14-day ramp) ----- #
    CaseSpec(
        seq=6,
        scenario_type="gradual_rate_increase",
        cluster=CLUSTER_C1,
        window_days=100,
        true_change_point_day=40,
        pre_rate=1.0,
        post_rate=2.0,
        hazard_rate=0.01,
        ramp_duration_days=14,
        description=(
            "Cluster #1 — gradual 14-day linear ramp starting day 40. Rate "
            "rises from 1.0 to 2.0 over 14 days, then plateau. BOCPD's "
            "gradual-change sensitivity is the test target."
        ),
        bocpd_detect_within_days=5,
        cusum_alarm_within_days=7,
        posterior_min=0.93,
        posterior_max=0.99,
        z_min=2.5,
        z_max=None,
    ),
    CaseSpec(
        seq=7,
        scenario_type="gradual_rate_increase",
        cluster=CLUSTER_C2,
        window_days=100,
        true_change_point_day=50,
        pre_rate=1.5,
        post_rate=3.0,
        hazard_rate=0.01,
        ramp_duration_days=14,
        description=(
            "Cluster #2 — gradual 14-day ramp starting day 50. NSAID+ACE AKI "
            "rate ramps from 1.5 to 3.0/day. Higher absolute rates give "
            "BOCPD more signal even during the ramp."
        ),
        bocpd_detect_within_days=6,
        cusum_alarm_within_days=8,
        posterior_min=0.92,
        posterior_max=0.99,
        z_min=2.5,
        z_max=None,
    ),
    CaseSpec(
        seq=8,
        scenario_type="gradual_rate_increase",
        cluster=CLUSTER_C3,
        window_days=100,
        true_change_point_day=30,
        pre_rate=2.0,
        post_rate=4.0,
        hazard_rate=0.012,
        ramp_duration_days=14,
        description=(
            "Cluster #3 — gradual 14-day ramp starting day 30. Higher hazard "
            "prior (0.012) and a stronger baseline (2.0/day) yield a "
            "moderately fast detect even during a soft ramp."
        ),
        bocpd_detect_within_days=5,
        cusum_alarm_within_days=7,
        posterior_min=0.93,
        posterior_max=0.99,
        z_min=2.8,
        z_max=None,
    ),
    CaseSpec(
        seq=9,
        scenario_type="gradual_rate_increase",
        cluster=CLUSTER_C4,
        window_days=120,
        true_change_point_day=60,
        pre_rate=1.0,
        post_rate=2.0,
        hazard_rate=0.008,
        ramp_duration_days=14,
        description=(
            "Cluster #4 — gradual 14-day ramp starting day 60 of a 120-day "
            "window. Methotrexate hepatotoxicity under low baseline; this "
            "is the slowest-detect case in the corpus (worst-case p95)."
        ),
        bocpd_detect_within_days=7,
        cusum_alarm_within_days=9,
        posterior_min=0.90,
        posterior_max=0.98,
        z_min=2.3,
        z_max=None,
    ),
    CaseSpec(
        seq=10,
        scenario_type="gradual_rate_increase",
        cluster=CLUSTER_C1,
        window_days=140,
        true_change_point_day=80,
        pre_rate=1.0,
        post_rate=2.0,
        hazard_rate=0.01,
        ramp_duration_days=14,
        description=(
            "Cluster #1 — gradual 14-day ramp starting day 80 of a 140-day "
            "window. Mid-late ramp; long pre-change history sharpens BOCPD's "
            "posterior prior."
        ),
        bocpd_detect_within_days=6,
        cusum_alarm_within_days=8,
        posterior_min=0.92,
        posterior_max=0.99,
        z_min=2.5,
        z_max=None,
    ),
    # ----- 3 rate-decrease cases (bidirectional detection) ----- #
    CaseSpec(
        seq=11,
        scenario_type="rate_decrease",
        cluster=CLUSTER_C1,
        window_days=100,
        true_change_point_day=50,
        pre_rate=4.0,
        post_rate=2.0,
        hazard_rate=0.01,
        description=(
            "Cluster #1 resolving — rate halves at day 50 (4.0 → 2.0/day). "
            "Tests bidirectional BOCPD detection: a clinical intervention "
            "(e.g. amiodarone discontinuation) drops the bleed rate."
        ),
        bocpd_detect_within_days=4,
        cusum_alarm_within_days=6,
        posterior_min=0.93,
        posterior_max=0.99,
        z_min=None,
        z_max=-3.0,
    ),
    CaseSpec(
        seq=12,
        scenario_type="rate_decrease",
        cluster=CLUSTER_C2,
        window_days=100,
        true_change_point_day=40,
        pre_rate=3.0,
        post_rate=1.5,
        hazard_rate=0.01,
        description=(
            "Cluster #2 resolving — AKI rate halves at day 40 (3.0 → 1.5/day). "
            "Earlier change-point gives BOCPD more post-change history for "
            "posterior convergence."
        ),
        bocpd_detect_within_days=4,
        cusum_alarm_within_days=7,
        posterior_min=0.92,
        posterior_max=0.99,
        z_min=None,
        z_max=-2.8,
    ),
    CaseSpec(
        seq=13,
        scenario_type="rate_decrease",
        cluster=CLUSTER_C3,
        window_days=120,
        true_change_point_day=70,
        pre_rate=2.0,
        post_rate=1.0,
        hazard_rate=0.008,
        description=(
            "Cluster #3 resolving — hypoglycaemia rate halves at day 70 of a "
            "120-day window (2.0 → 1.0/day). Lower hazard prior + lower "
            "absolute rate = harder decrease detection."
        ),
        bocpd_detect_within_days=5,
        cusum_alarm_within_days=8,
        posterior_min=0.90,
        posterior_max=0.98,
        z_min=None,
        z_max=-2.5,
    ),
    # ----- 2 edge cases — change-point at window-start / window-end ----- #
    CaseSpec(
        seq=14,
        scenario_type="edge_change_point_start",
        cluster=CLUSTER_C1,
        window_days=100,
        true_change_point_day=5,
        pre_rate=1.0,
        post_rate=2.0,
        hazard_rate=0.01,
        description=(
            "Edge case — change-point at day 5 (window-start). Only 5 days "
            "of pre-change history; BOCPD must avoid a false 'no-change' "
            "anchor at the warm-up boundary."
        ),
        bocpd_detect_within_days=5,
        cusum_alarm_within_days=8,
        posterior_min=0.93,
        posterior_max=0.99,
        z_min=3.0,
        z_max=None,
    ),
    CaseSpec(
        seq=15,
        scenario_type="edge_change_point_end",
        cluster=CLUSTER_C2,
        window_days=100,
        true_change_point_day=95,
        pre_rate=1.5,
        post_rate=3.0,
        hazard_rate=0.01,
        description=(
            "Edge case — change-point at day 95 (window-end). Only 5 post-"
            "change days; this is the worst-case detection latency in the "
            "corpus (drives p95)."
        ),
        bocpd_detect_within_days=7,
        cusum_alarm_within_days=9,
        posterior_min=0.90,
        posterior_max=0.98,
        z_min=2.5,
        z_max=None,
    ),
]


# --------------------------------------------------------------------------- #
# Rate-array builders — deterministic, no randomness.
# --------------------------------------------------------------------------- #


def _build_rate_arrays(spec: CaseSpec) -> tuple[list[float], list[float]]:
    """Build (pre, post) per-day rate arrays for a case spec.

    Sharp / edge / decrease scenarios produce constant arrays at the pre and
    post rates. Gradual scenarios produce a linear ramp from pre_rate to
    post_rate over ``ramp_duration_days``, then a constant plateau at
    post_rate.
    """
    pre_days = spec.true_change_point_day
    post_days = spec.window_days - spec.true_change_point_day
    pre = [round(spec.pre_rate, 4)] * pre_days
    if spec.scenario_type == "gradual_rate_increase":
        assert spec.ramp_duration_days is not None
        ramp = spec.ramp_duration_days
        post: list[float] = []
        for t in range(post_days):
            if t < ramp:
                # Linear interpolation: at t=0 → pre_rate; at t=ramp-1 → post_rate.
                # Use (t+1)/ramp so the first ramp day is already above baseline.
                frac = (t + 1) / ramp
                post.append(
                    round(spec.pre_rate + frac * (spec.post_rate - spec.pre_rate), 4)
                )
            else:
                post.append(round(spec.post_rate, 4))
        return pre, post
    return pre, [round(spec.post_rate, 4)] * post_days


def _build_case_payload(spec: CaseSpec) -> dict[str, Any]:
    pre, post = _build_rate_arrays(spec)
    z_score: dict[str, float] = {}
    if spec.z_min is not None:
        z_score["min"] = spec.z_min
    if spec.z_max is not None:
        z_score["max"] = spec.z_max
    time_series: dict[str, Any] = {
        "window_days": spec.window_days,
        "true_change_point_day": spec.true_change_point_day,
        "assumed_baseline_rate_per_day": spec.pre_rate,
        "assumed_hazard_rate": spec.hazard_rate,
        "events_per_day_pre_change": pre,
        "events_per_day_post_change": post,
    }
    if spec.ramp_duration_days is not None:
        time_series["ramp_duration_days"] = spec.ramp_duration_days
    return {
        "case_id": spec.slug,
        "description": spec.description,
        "scenario_type": spec.scenario_type,
        "time_series": time_series,
        "stratum": {
            "drug_combination": spec.cluster["drug_combination"],
            "event_condition": spec.cluster["event_condition"],
        },
        "expected": {
            "bocpd_detect_within_days": spec.bocpd_detect_within_days,
            "expected_posterior_at_detect": {
                "min": spec.posterior_min,
                "max": spec.posterior_max,
            },
            "cusum_alarm_within_days": spec.cusum_alarm_within_days,
            "z_score_post_change": z_score,
        },
    }


def main() -> int:
    if len(SPECS) != 15:
        print(f"FAIL: expected 15 specs, got {len(SPECS)}")
        return 1
    seqs = [s.seq for s in SPECS]
    if seqs != list(range(1, 16)):
        print(f"FAIL: spec sequence not monotonic 1..15: {seqs}")
        return 1
    for spec in SPECS:
        payload = _build_case_payload(spec)
        out_path = OUT_DIR / f"{spec.slug}.json"
        with out_path.open("w") as fp:
            json.dump(payload, fp, indent=2, sort_keys=True)
            fp.write("\n")
        print(f"wrote {out_path.name}")
    latencies = sorted(s.bocpd_detect_within_days for s in SPECS)
    # Median = middle of 15 sorted values.
    median = latencies[len(latencies) // 2]
    # p95 = linear interpolation (numpy default): position 0.95 * (n-1).
    idx = 0.95 * (len(latencies) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(latencies) - 1)
    p95 = latencies[lo] + (idx - lo) * (latencies[hi] - latencies[lo])
    print(
        f"\nbocpd_detect_within_days sorted: {latencies}\n"
        f"median: {median}d  (spec target <= 5d)\n"
        f"p95:    {p95}d  (spec target <= 7d)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
