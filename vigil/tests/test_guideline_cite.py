"""V-CODE-303 — Tests for vigil/vigil_core/explain/guideline_cite.py.

TDD spec for the deterministic guideline-citation linker (no LLM). Every
assertion encodes one acceptance clause from VIGIL_IMPLEMENTATION_PLAN
V-CODE-303 and the four hero-cluster requirements from the P3-explain-B
task brief:

  - warfarin+amiodarone → bleeding ⇒ Beers 2023 + FDA black-box warfarin label.
  - NSAID+ACE+diuretic → AKI       ⇒ NICE NG203 §1.4.7 "triple whammy".
  - sulfonylurea + age≥75 → hypoglycaemia ⇒ Beers 2023 hypoglycemia §.
  - methotrexate → LFT elevation   ⇒ FDA black-box methotrexate label + STOPP/START.

Unknown drug-event pair returns []; never raises. Citations JSON round-trip.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from vigil.vigil_core.explain.guideline_cite import GuidelineCitation, link_guideline
from vigil.vigil_core.types import Stratum

# --------------------------------------------------------------------------- #
# Fixtures
# --------------------------------------------------------------------------- #


def _stratum(
    *,
    drugs: list[str] | None,
    age_band: str | None = None,
    event: str = "x",
    conditions: list[str] | None = None,
    sex: str | None = None,
) -> Stratum:
    return Stratum(
        drug_combination=drugs,
        condition_combination=conditions,
        age_band=age_band,
        sex=sex,  # type: ignore[arg-type]
        event_condition=event,
    )


# --------------------------------------------------------------------------- #
# GuidelineCitation model
# --------------------------------------------------------------------------- #


class TestGuidelineCitation:
    def _kwargs(self) -> dict:
        return {
            "source": "Beers",
            "section": "Anticoagulants with high bleeding risk in older adults",
            "url": "https://example.org/beers",
            "summary": "Avoid combination in patients ≥65.",
        }

    def test_construct_valid(self) -> None:
        c = GuidelineCitation(**self._kwargs())
        assert c.source == "Beers"

    def test_invalid_source_rejected(self) -> None:
        kw = self._kwargs()
        kw["source"] = "BlogPost"  # not in Literal
        with pytest.raises(ValidationError):
            GuidelineCitation(**kw)

    def test_extra_field_rejected(self) -> None:
        kw = self._kwargs()
        kw["unexpected"] = "boom"
        with pytest.raises(ValidationError):
            GuidelineCitation(**kw)

    def test_url_optional_none(self) -> None:
        kw = self._kwargs()
        kw["url"] = None
        c = GuidelineCitation(**kw)
        assert c.url is None

    def test_json_round_trip(self) -> None:
        c = GuidelineCitation(**self._kwargs())
        recovered = GuidelineCitation.model_validate_json(c.model_dump_json())
        assert recovered == c


# --------------------------------------------------------------------------- #
# Hero cluster #1 — warfarin+amiodarone → bleeding
# --------------------------------------------------------------------------- #


class TestWarfarinAmiodaroneBleeding:
    def test_returns_at_least_one_citation(self) -> None:
        s = _stratum(
            drugs=["RxNorm:11289", "RxNorm:703"],  # warfarin, amiodarone
            event="SNOMED:131148009",  # major bleeding
        )
        cites = link_guideline(s, event_condition="SNOMED:131148009")
        assert len(cites) >= 1

    def test_returns_beers_anticoagulant_section(self) -> None:
        s = _stratum(
            drugs=["RxNorm:11289", "RxNorm:703"],
            event="SNOMED:131148009",
        )
        cites = link_guideline(s, event_condition="SNOMED:131148009")
        beers = [c for c in cites if c.source == "Beers"]
        assert beers, "Beers Criteria citation expected"
        assert any("Anticoagulant" in c.section for c in beers)

    def test_returns_fda_warfarin_label(self) -> None:
        s = _stratum(
            drugs=["RxNorm:11289", "RxNorm:703"],
            event="SNOMED:131148009",
        )
        cites = link_guideline(s, event_condition="SNOMED:131148009")
        fda = [c for c in cites if c.source == "FDA_label"]
        assert fda, "FDA black-box warfarin label expected"
        assert any("warfarin" in c.section.lower() for c in fda)

    def test_drug_order_does_not_matter(self) -> None:
        s_a = _stratum(drugs=["RxNorm:703", "RxNorm:11289"], event="SNOMED:131148009")
        s_b = _stratum(drugs=["RxNorm:11289", "RxNorm:703"], event="SNOMED:131148009")
        a = link_guideline(s_a, event_condition="SNOMED:131148009")
        b = link_guideline(s_b, event_condition="SNOMED:131148009")
        assert {(c.source, c.section) for c in a} == {(c.source, c.section) for c in b}


# --------------------------------------------------------------------------- #
# Hero cluster #2 — NSAID + ACE + diuretic → AKI ("triple whammy")
# --------------------------------------------------------------------------- #


class TestTripleWhammyAKI:
    def test_returns_nice_ng203(self) -> None:
        s = _stratum(
            drugs=["RxNorm:5640", "RxNorm:29046", "RxNorm:4603"],
            event="SNOMED:14669001",
        )
        cites = link_guideline(s, event_condition="SNOMED:14669001")
        nice = [c for c in cites if c.source == "NICE"]
        assert nice, "NICE NG203 citation expected"
        assert any("NG203" in c.section for c in nice)
        assert any("triple" in c.section.lower() for c in nice)

    def test_drug_order_does_not_matter(self) -> None:
        s_a = _stratum(
            drugs=["RxNorm:4603", "RxNorm:5640", "RxNorm:29046"],
            event="SNOMED:14669001",
        )
        s_b = _stratum(
            drugs=["RxNorm:5640", "RxNorm:4603", "RxNorm:29046"],
            event="SNOMED:14669001",
        )
        a = link_guideline(s_a, event_condition="SNOMED:14669001")
        b = link_guideline(s_b, event_condition="SNOMED:14669001")
        assert {(c.source, c.section) for c in a} == {(c.source, c.section) for c in b}


# --------------------------------------------------------------------------- #
# Hero cluster #3 — sulfonylurea + age≥75 → hypoglycaemia
# --------------------------------------------------------------------------- #


class TestSulfonylureaElderlyHypo:
    def test_returns_beers_hypoglycemia_section(self) -> None:
        s = _stratum(
            drugs=["RxNorm:25789"],
            event="SNOMED:302866003",
            age_band="75-84",
        )
        cites = link_guideline(s, event_condition="SNOMED:302866003")
        beers = [c for c in cites if c.source == "Beers"]
        assert beers
        assert any("Hypoglycemia" in c.section for c in beers)

    def test_returns_empty_for_younger_age_band(self) -> None:
        s = _stratum(
            drugs=["RxNorm:25789"],
            event="SNOMED:302866003",
            age_band="45-54",
        )
        cites = link_guideline(s, event_condition="SNOMED:302866003")
        # The hypoglycaemia rule is age-gated; a 45–54 band should not match.
        assert all("Hypoglycemia" not in c.section for c in cites)


# --------------------------------------------------------------------------- #
# Hero cluster #4 — methotrexate → LFT elevation
# --------------------------------------------------------------------------- #


class TestMethotrexateLFT:
    def test_returns_fda_methotrexate_label(self) -> None:
        s = _stratum(
            drugs=["RxNorm:6851"],
            event="LOINC:1742-6",
        )
        cites = link_guideline(s, event_condition="LOINC:1742-6")
        fda = [c for c in cites if c.source == "FDA_label"]
        assert fda
        assert any("methotrexate" in c.section.lower() for c in fda)

    def test_returns_stopp_start(self) -> None:
        s = _stratum(
            drugs=["RxNorm:6851"],
            event="LOINC:1742-6",
        )
        cites = link_guideline(s, event_condition="LOINC:1742-6")
        stopp = [c for c in cites if c.source == "STOPP-START"]
        assert stopp


# --------------------------------------------------------------------------- #
# Negative paths
# --------------------------------------------------------------------------- #


class TestUnknownPair:
    def test_unknown_returns_empty(self) -> None:
        s = _stratum(
            drugs=["RxNorm:99999"],
            event="SNOMED:00000000",
        )
        assert link_guideline(s, event_condition="SNOMED:00000000") == []

    def test_no_drug_combination_returns_empty(self) -> None:
        s = _stratum(drugs=None, event="SNOMED:131148009")
        assert link_guideline(s, event_condition="SNOMED:131148009") == []

    def test_partial_drug_match_does_not_fire(self) -> None:
        # Only warfarin (no amiodarone) → not the triple-rule trigger.
        s = _stratum(drugs=["RxNorm:11289"], event="SNOMED:131148009")
        cites = link_guideline(s, event_condition="SNOMED:131148009")
        assert not any(
            c.source == "Beers" and "Anticoagulant" in c.section for c in cites
        )

    def test_event_mismatch_returns_empty(self) -> None:
        s = _stratum(
            drugs=["RxNorm:11289", "RxNorm:703"],
            event="SNOMED:9999999",
        )
        assert link_guideline(s, event_condition="SNOMED:9999999") == []

    def test_does_not_raise_on_pathological_input(self) -> None:
        # Adversarial: empty drug list, empty event string.
        s = _stratum(drugs=[], event="")
        # Empty event is allowed by Stratum (str type, not constrained); the
        # linker just returns [].
        assert link_guideline(s, event_condition="") == []


# --------------------------------------------------------------------------- #
# Citation JSON round-trip across the linker output
# --------------------------------------------------------------------------- #


def test_all_returned_citations_round_trip() -> None:
    s = _stratum(
        drugs=["RxNorm:11289", "RxNorm:703"],
        event="SNOMED:131148009",
    )
    for c in link_guideline(s, event_condition="SNOMED:131148009"):
        recovered = GuidelineCitation.model_validate_json(c.model_dump_json())
        assert recovered == c
