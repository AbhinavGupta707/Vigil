"""V-CODE-303 — Deterministic guideline-citation linker.

PURE CODE, NO LLM. Maps a (drug-combination × event-condition × demographic)
stratum to one or more `GuidelineCitation` rows pulled from a small
in-module rule table that covers the four hero clusters required by
P3-explain-B's task brief and VIGIL_IMPLEMENTATION_PLAN V-CODE-303:

  1. warfarin + amiodarone → bleeding
       → Beers Criteria 2023 §"Anticoagulants with high bleeding risk
         in older adults" + FDA black-box warfarin label.
  2. NSAID + ACE-inhibitor + diuretic → AKI
       → NICE NG203 §1.4.7 "triple whammy".
  3. sulfonylurea + age ≥ 75 → hypoglycaemia
       → Beers Criteria 2023 §"Hypoglycemia-prone medications in
         older adults".
  4. methotrexate → LFT elevation (LOINC 1742-6 ALT > 3× ULN)
       → FDA black-box methotrexate label + STOPP/START.

Unknown drug-event pair returns []. The function never raises on
recognised-shape input — adversarial inputs (empty drug list, empty
event string) just yield [].

Drug matching is set-based so the warfarin+amiodarone rule fires
regardless of which order the codes arrive in (matches Stratum's
drug-set canonicalisation).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, ConfigDict

from vigil.vigil_core.types import Stratum

# --------------------------------------------------------------------------- #
# Citation model
# --------------------------------------------------------------------------- #

CitationSource = Literal[
    "NICE", "Beers", "STOPP-START", "KDIGO", "FDA_label"
]


class GuidelineCitation(BaseModel):
    """One pinned reference to clinical guidance for a confirmed signal.

    `url` may be None for sources we don't have a stable public URL for
    (e.g. FDA black-box label sections, where we cite the section itself
    rather than a webpage).
    """

    model_config = ConfigDict(strict=True, extra="forbid")

    source: CitationSource
    section: str
    url: str | None
    summary: str


# --------------------------------------------------------------------------- #
# Rule table — single source of truth for the hero-cluster mappings
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class _Rule:
    """One declarative cluster→citations rule.

    `drug_codes` is a frozenset so order doesn't matter and a Stratum
    matches iff the rule's set is a SUBSET of the stratum's drugs (we
    require all rule drugs to be present; extra drugs in the stratum
    don't disqualify it).
    """

    drug_codes: frozenset[str]
    event_codes: frozenset[str]
    require_age_band_starts_with: tuple[str, ...] | None
    citations: tuple[GuidelineCitation, ...]


_RULES: tuple[_Rule, ...] = (
    # Hero #1 — warfarin + amiodarone → bleeding
    _Rule(
        drug_codes=frozenset({"RxNorm:11289", "RxNorm:703"}),
        event_codes=frozenset({"SNOMED:131148009"}),
        require_age_band_starts_with=None,
        citations=(
            GuidelineCitation(
                source="Beers",
                section=(
                    "Anticoagulants with high bleeding risk in older adults"
                ),
                url=(
                    "https://www.americangeriatrics.org/publications-tools/"
                    "clinical-practice-guidelines/beers-criteria"
                ),
                summary=(
                    "Combination of warfarin + amiodarone increases bleeding "
                    "risk via CYP2C9 inhibition; Beers 2023 flags as high-risk "
                    "in adults ≥65."
                ),
            ),
            GuidelineCitation(
                source="FDA_label",
                section="Warfarin black-box warning — bleeding risk",
                url=None,
                summary=(
                    "FDA label warns that amiodarone potentiates warfarin "
                    "anticoagulant effect; INR monitoring + dose reduction "
                    "required when initiating amiodarone."
                ),
            ),
        ),
    ),
    # Hero #2 — NSAID + ACE-i + diuretic → AKI
    _Rule(
        drug_codes=frozenset(
            {"RxNorm:5640", "RxNorm:29046", "RxNorm:4603"}
        ),
        event_codes=frozenset({"SNOMED:14669001"}),
        require_age_band_starts_with=None,
        citations=(
            GuidelineCitation(
                source="NICE",
                section="NG203 §1.4.7 — triple-whammy AKI risk",
                url="https://www.nice.org.uk/guidance/ng203",
                summary=(
                    "NICE NG203 §1.4.7 — concomitant NSAID + ACE-inhibitor + "
                    "diuretic carries a clinically significant AKI risk. "
                    "Recheck eGFR + electrolytes within 7 days of starting "
                    "the third agent."
                ),
            ),
        ),
    ),
    # Hero #3 — sulfonylurea + age ≥ 75 → hypoglycaemia
    _Rule(
        drug_codes=frozenset({"RxNorm:25789"}),
        event_codes=frozenset({"SNOMED:302866003"}),
        require_age_band_starts_with=("75", "85", "95"),
        citations=(
            GuidelineCitation(
                source="Beers",
                section="Hypoglycemia-prone medications in older adults",
                url=(
                    "https://www.americangeriatrics.org/publications-tools/"
                    "clinical-practice-guidelines/beers-criteria"
                ),
                summary=(
                    "Beers 2023 — long-acting sulfonylureas (e.g. "
                    "glibenclamide) carry a high risk of prolonged "
                    "hypoglycaemia in adults ≥75; consider safer alternatives."
                ),
            ),
        ),
    ),
    # Hero #4 — methotrexate → LFT elevation (LOINC 1742-6)
    _Rule(
        drug_codes=frozenset({"RxNorm:6851"}),
        event_codes=frozenset({"LOINC:1742-6"}),
        require_age_band_starts_with=None,
        citations=(
            GuidelineCitation(
                source="FDA_label",
                section="Methotrexate black-box warning — hepatotoxicity",
                url=None,
                summary=(
                    "FDA label requires baseline + periodic LFT monitoring "
                    "for patients on methotrexate; ALT > 3× ULN warrants "
                    "dose reduction or discontinuation."
                ),
            ),
            GuidelineCitation(
                source="STOPP-START",
                section=(
                    "STOPP — methotrexate without baseline + interval LFT "
                    "monitoring"
                ),
                url=None,
                summary=(
                    "STOPP/START flags methotrexate prescribed without "
                    "monitoring as a potentially inappropriate prescription."
                ),
            ),
        ),
    ),
)


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #


def link_guideline(
    stratum: Stratum, event_condition: str
) -> list[GuidelineCitation]:
    """Return the deterministic list of guideline citations for a stratum.

    Args:
      stratum: The (drug × condition × demographic × event) bucket from
        the scan. Matched against rule drug-sets as subsets so order does
        not matter and any extra drugs in the stratum do not block a hit.
      event_condition: The terminology code for the event we're explaining.
        Passed explicitly (rather than read from `stratum.event_condition`)
        so callers can disambiguate when a stratum carries a generic event
        and the cluster narrative needs a specific code.

    Returns:
      All matching citations across all rules (one stratum can satisfy
      more than one rule if its drug-set is a superset of multiple rule
      drug-sets). Empty list when no rule matches; never raises.
    """
    drugs = stratum.drug_combination or []
    drug_set = frozenset(drugs)

    matches: list[GuidelineCitation] = []
    for rule in _RULES:
        if not rule.drug_codes.issubset(drug_set):
            continue
        if event_condition not in rule.event_codes:
            continue
        if rule.require_age_band_starts_with is not None:
            band = stratum.age_band or ""
            if not any(
                band.startswith(prefix)
                for prefix in rule.require_age_band_starts_with
            ):
                continue
        matches.extend(rule.citations)
    return matches


__all__ = [
    "CitationSource",
    "GuidelineCitation",
    "link_guideline",
]
