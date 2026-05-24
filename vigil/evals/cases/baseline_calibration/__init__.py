"""B20 — baseline calibration corpus.

Each ``b_NNN_<slug>.json`` case asserts a FAERS reference rate for a specific
drug-event stratum. After V-CODE-205 / V-CODE-301 land, the stored Vigil
baseline must be within ``expected.vigil_baseline_within_pct`` of
``faers_reference.rate_per_1000_patient_days``.

Authoring/refresh contract:
    rate_per_1000_patient_days = round(report_count / RATE_DIVISOR, 4)
where ``RATE_DIVISOR`` is the FAERS-seed-to-rate normalization constant defined
in ``_validate.RATE_DIVISOR``. ``faers_reference.derivation`` records the
formula in each case file so V-CODE-205 can adopt the same normalization.
"""
