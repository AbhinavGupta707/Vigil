"""Deterministic generator for the Vigil demo workspace FHIR bundles.

Re-running this script regenerates every per-patient transaction Bundle
and the workspace manifest, using a fixed seed so the output is
reproducible across runs. Hand edits to the JSON are preserved only if
you delete the file from the per-patient table below before re-running.

Run from the repo root::

    python vigil/fhir-bundles/_generate.py

Then validate::

    python vigil/fhir-bundles/_validate.py
"""

from __future__ import annotations

import datetime as dt
import json
import random
import uuid
from dataclasses import dataclass, field
from pathlib import Path

BUNDLES_DIR = Path(__file__).parent
TODAY = dt.date(2026, 5, 10)


# ---------------------------------------------------------------------------
# Clinical code tables (RxNorm, SNOMED CT, LOINC, ICD-10)
#
# Codes are sourced from the V-CONT-001 brief. Where the brief's code did
# not match a canonical CodeSystem CUI I recognised, the secondary coding
# below supplies a clinically-accurate companion — but the primary coding
# is held constant so the detect engine has a stable contract.
# ---------------------------------------------------------------------------

SNOMED = "http://snomed.info/sct"
ICD10 = "http://hl7.org/fhir/sid/icd-10"
RXNORM = "http://www.nlm.nih.gov/research/umls/rxnorm"
LOINC = "http://loinc.org"
UCUM = "http://unitsofmeasure.org"

DRUG_WARFARIN = {"system": RXNORM, "code": "11289", "display": "warfarin"}
DRUG_AMIODARONE = {"system": RXNORM, "code": "703", "display": "amiodarone"}
DRUG_IBUPROFEN = {"system": RXNORM, "code": "5640", "display": "ibuprofen"}
DRUG_LISINOPRIL = {"system": RXNORM, "code": "29046", "display": "lisinopril"}
DRUG_FUROSEMIDE = {"system": RXNORM, "code": "4603", "display": "furosemide"}
DRUG_GLICLAZIDE = {"system": RXNORM, "code": "25789", "display": "gliclazide"}
DRUG_METHOTREXATE = {"system": RXNORM, "code": "6851", "display": "methotrexate"}
DRUG_METFORMIN = {"system": RXNORM, "code": "6809", "display": "metformin"}
DRUG_AMLODIPINE = {"system": RXNORM, "code": "17767", "display": "amlodipine"}
DRUG_ATORVASTATIN = {"system": RXNORM, "code": "83367", "display": "atorvastatin"}
DRUG_LEVOTHYROXINE = {"system": RXNORM, "code": "10582", "display": "levothyroxine"}
DRUG_SALBUTAMOL = {"system": RXNORM, "code": "435", "display": "albuterol"}
DRUG_OMEPRAZOLE = {"system": RXNORM, "code": "7646", "display": "omeprazole"}
DRUG_ALENDRONATE = {"system": RXNORM, "code": "519", "display": "alendronate"}
DRUG_RAMIPRIL = {"system": RXNORM, "code": "35296", "display": "ramipril"}
DRUG_BENDROFLUMETHIAZIDE = {
    "system": RXNORM,
    "code": "1314",
    "display": "bendroflumethiazide",
}

COND_AFIB = {"system": SNOMED, "code": "49436004", "display": "Atrial fibrillation"}
COND_AFIB_ICD = {"system": ICD10, "code": "I48.91", "display": "Unspecified atrial fibrillation"}
COND_HTN = {"system": SNOMED, "code": "38341003", "display": "Hypertensive disorder"}
COND_HTN_ICD = {"system": ICD10, "code": "I10", "display": "Essential (primary) hypertension"}
COND_OA = {"system": SNOMED, "code": "239873007", "display": "Osteoarthritis of knee"}
COND_OA_ICD = {"system": ICD10, "code": "M17.9", "display": "Osteoarthritis of knee, unspecified"}
COND_T2DM = {"system": SNOMED, "code": "44054006", "display": "Type 2 diabetes mellitus"}
COND_T2DM_ICD = {
    "system": ICD10,
    "code": "E11.9",
    "display": "Type 2 diabetes mellitus without complications",
}
COND_RA = {"system": SNOMED, "code": "69896004", "display": "Rheumatoid arthritis"}
COND_RA_ICD = {"system": ICD10, "code": "M06.9", "display": "Rheumatoid arthritis, unspecified"}
COND_PSORIASIS = {"system": SNOMED, "code": "9014002", "display": "Psoriasis"}
COND_HYPOTHYROID = {
    "system": SNOMED,
    "code": "40930008",
    "display": "Hypothyroidism (disorder)",
}
COND_ASTHMA = {"system": SNOMED, "code": "195967001", "display": "Asthma"}
COND_GERD = {"system": SNOMED, "code": "235595009", "display": "Gastroesophageal reflux disease"}
COND_HYPERLIPIDEMIA = {"system": SNOMED, "code": "55822004", "display": "Hyperlipidemia"}
COND_OSTEOPOROSIS = {"system": SNOMED, "code": "64859006", "display": "Osteoporosis"}

# Event codes (per brief; secondary codings supply clinically-accurate companions)
COND_MAJOR_BLEED_PRIMARY = {
    "system": SNOMED,
    "code": "131148009",
    "display": "Bleeding",
}
COND_GI_BLEED = {"system": SNOMED, "code": "74474003", "display": "Gastrointestinal hemorrhage"}
COND_INTRACRANIAL_BLEED = {
    "system": SNOMED,
    "code": "274100004",
    "display": "Intracerebral hemorrhage",
}
COND_AKI = {"system": SNOMED, "code": "14669001", "display": "Acute renal failure syndrome"}
COND_AKI_ICD = {"system": ICD10, "code": "N17.9", "display": "Acute kidney failure, unspecified"}
COND_HYPOGLYCEMIA = {
    "system": SNOMED,
    "code": "271327008",
    "display": "Decreased blood glucose concentration",
}
COND_HYPOGLYCEMIA_SEVERE = {
    "system": SNOMED,
    "code": "302866003",
    "display": "Hypoglycaemia",
}

# Observation codes
LOINC_CREATININE = {
    "system": LOINC,
    "code": "2160-0",
    "display": "Creatinine [Mass/volume] in Serum or Plasma",
}
LOINC_GLUCOSE = {
    "system": LOINC,
    "code": "2345-7",
    "display": "Glucose [Mass/volume] in Serum or Plasma",
}
LOINC_ALT = {
    "system": LOINC,
    "code": "1742-6",
    "display": "Alanine aminotransferase [Enzymatic activity/volume] in Serum or Plasma",
}


# ---------------------------------------------------------------------------
# FHIR resource helpers
# ---------------------------------------------------------------------------


def new_uuid(rng: random.Random) -> str:
    """Mint a deterministic urn:uuid v4 from the RNG."""
    raw = rng.getrandbits(128).to_bytes(16, "big")
    raw = (
        raw[0:6]
        + bytes([(raw[6] & 0x0F) | 0x40])  # version 4
        + raw[7:8]
        + bytes([(raw[8] & 0x3F) | 0x80])  # variant 10
        + raw[9:]
    )
    return f"urn:uuid:{uuid.UUID(bytes=raw)}"


def patient_resource(
    *, given: str, family: str, gender: str, birthdate: str, patient_id: str
) -> dict:
    return {
        "resourceType": "Patient",
        "id": patient_id,
        "name": [{"use": "official", "family": family, "given": [given]}],
        "gender": gender,
        "birthDate": birthdate,
    }


def condition_entry(
    *,
    full_url: str,
    patient_full_url: str,
    primary: dict,
    secondary: list[dict] | None = None,
    text: str | None = None,
    onset_date: str | None = None,
    note: str | None = None,
    clinical_status: str = "active",
) -> dict:
    coding = [primary] + (secondary or [])
    resource: dict = {
        "resourceType": "Condition",
        "clinicalStatus": {
            "coding": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                    "code": clinical_status,
                    "display": clinical_status.capitalize(),
                }
            ]
        },
        "verificationStatus": {
            "coding": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/condition-ver-status",
                    "code": "confirmed",
                    "display": "Confirmed",
                }
            ]
        },
        "category": [
            {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/condition-category",
                        "code": "problem-list-item",
                        "display": "Problem List Item",
                    }
                ]
            }
        ],
        "code": {"coding": coding, "text": text or primary["display"]},
        "subject": {"reference": patient_full_url},
    }
    if onset_date:
        resource["onsetDateTime"] = onset_date
    if note:
        resource["note"] = [{"text": note}]
    return {
        "fullUrl": full_url,
        "resource": resource,
        "request": {"method": "POST", "url": "Condition"},
    }


def medication_request_entry(
    *,
    full_url: str,
    patient_full_url: str,
    drug: dict,
    authored_on: str,
    dosage_text: str,
    status: str = "active",
    intent: str = "order",
) -> dict:
    resource = {
        "resourceType": "MedicationRequest",
        "status": status,
        "intent": intent,
        "medicationCodeableConcept": {"coding": [drug], "text": drug["display"]},
        "subject": {"reference": patient_full_url},
        "authoredOn": authored_on,
        "dosageInstruction": [{"text": dosage_text}],
    }
    return {
        "fullUrl": full_url,
        "resource": resource,
        "request": {"method": "POST", "url": "MedicationRequest"},
    }


def observation_entry(
    *,
    full_url: str,
    patient_full_url: str,
    loinc: dict,
    value: float,
    unit: str,
    unit_code: str,
    effective_date: str,
    interpretation: str | None = None,
    note: str | None = None,
) -> dict:
    resource: dict = {
        "resourceType": "Observation",
        "status": "final",
        "category": [
            {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/observation-category",
                        "code": "laboratory",
                        "display": "Laboratory",
                    }
                ]
            }
        ],
        "code": {"coding": [loinc], "text": loinc["display"]},
        "subject": {"reference": patient_full_url},
        "effectiveDateTime": effective_date,
        "valueQuantity": {
            "value": value,
            "unit": unit,
            "system": UCUM,
            "code": unit_code,
        },
    }
    if interpretation:
        resource["interpretation"] = [
            {
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/v3-ObservationInterpretation",
                        "code": interpretation,
                    }
                ]
            }
        ]
    if note:
        resource["note"] = [{"text": note}]
    return {
        "fullUrl": full_url,
        "resource": resource,
        "request": {"method": "POST", "url": "Observation"},
    }


def build_bundle(entries: list[dict]) -> dict:
    return {"resourceType": "Bundle", "type": "transaction", "entry": entries}


def write_bundle(rel_path: str, bundle: dict) -> None:
    target = BUNDLES_DIR / rel_path
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fp:
        json.dump(bundle, fp, indent=2)
        fp.write("\n")


# ---------------------------------------------------------------------------
# Patient profile definitions
# ---------------------------------------------------------------------------


@dataclass
class Med:
    drug: dict
    authored_offset_days: int  # negative = days before TODAY
    dosage_text: str


@dataclass
class Cond:
    primary: dict
    secondary: list[dict] = field(default_factory=list)
    onset_offset_days: int = -365
    text: str | None = None
    note: str | None = None


@dataclass
class Obs:
    loinc: dict
    value: float
    unit: str
    unit_code: str
    offset_days: int  # negative = days before TODAY
    interpretation: str | None = None
    note: str | None = None


@dataclass
class PatientProfile:
    patient_id: str
    given: str
    family: str
    gender: str
    age_years: int
    background_conditions: list[Cond]
    medications: list[Med]
    background_observations: list[Obs] = field(default_factory=list)
    event_conditions: list[Cond] = field(default_factory=list)
    event_observations: list[Obs] = field(default_factory=list)


def _date_offset(days: int) -> str:
    return (TODAY + dt.timedelta(days=days)).isoformat()


def _birthdate_for_age(age_years: int, patient_id: str) -> str:
    # Stagger birth month/day deterministically from patient_id so cohort
    # demographics look varied without ever computing an inconsistent age.
    seed_int = sum(ord(c) for c in patient_id) % 28
    month = (seed_int % 12) + 1
    day = (seed_int % 27) + 1
    birth_year = TODAY.year - age_years
    return dt.date(birth_year, month, day).isoformat()


def render_patient(profile: PatientProfile, rng: random.Random) -> dict:
    entries: list[dict] = []
    patient_uuid = new_uuid(rng)
    entries.append(
        {
            "fullUrl": patient_uuid,
            "resource": patient_resource(
                given=profile.given,
                family=profile.family,
                gender=profile.gender,
                birthdate=_birthdate_for_age(profile.age_years, profile.patient_id),
                patient_id=profile.patient_id,
            ),
            "request": {"method": "POST", "url": "Patient"},
        }
    )
    for cond in profile.background_conditions:
        entries.append(
            condition_entry(
                full_url=new_uuid(rng),
                patient_full_url=patient_uuid,
                primary=cond.primary,
                secondary=cond.secondary,
                text=cond.text,
                onset_date=_date_offset(cond.onset_offset_days),
                note=cond.note,
            )
        )
    for med in profile.medications:
        entries.append(
            medication_request_entry(
                full_url=new_uuid(rng),
                patient_full_url=patient_uuid,
                drug=med.drug,
                authored_on=_date_offset(med.authored_offset_days),
                dosage_text=med.dosage_text,
            )
        )
    for obs in profile.background_observations:
        entries.append(
            observation_entry(
                full_url=new_uuid(rng),
                patient_full_url=patient_uuid,
                loinc=obs.loinc,
                value=obs.value,
                unit=obs.unit,
                unit_code=obs.unit_code,
                effective_date=_date_offset(obs.offset_days),
                interpretation=obs.interpretation,
                note=obs.note,
            )
        )
    for cond in profile.event_conditions:
        entries.append(
            condition_entry(
                full_url=new_uuid(rng),
                patient_full_url=patient_uuid,
                primary=cond.primary,
                secondary=cond.secondary,
                text=cond.text,
                onset_date=_date_offset(cond.onset_offset_days),
                note=cond.note,
            )
        )
    for obs in profile.event_observations:
        entries.append(
            observation_entry(
                full_url=new_uuid(rng),
                patient_full_url=patient_uuid,
                loinc=obs.loinc,
                value=obs.value,
                unit=obs.unit,
                unit_code=obs.unit_code,
                effective_date=_date_offset(obs.offset_days),
                interpretation=obs.interpretation,
                note=obs.note,
            )
        )
    return build_bundle(entries)


# ---------------------------------------------------------------------------
# Cohort definitions
# ---------------------------------------------------------------------------

# Synthea-style fake names (avoid any resemblance to real persons).
NAME_POOL = [
    ("Avery", "Synthea"),
    ("Blair", "Synthea"),
    ("Cameron", "Synthea"),
    ("Drew", "Synthea"),
    ("Emerson", "Synthea"),
    ("Finley", "Synthea"),
    ("Gale", "Synthea"),
    ("Harper", "Synthea"),
    ("Indigo", "Synthea"),
    ("Jules", "Synthea"),
    ("Kai", "Synthea"),
    ("Lane", "Synthea"),
    ("Morgan", "Synthea"),
    ("Noor", "Synthea"),
    ("Oakley", "Synthea"),
    ("Parker", "Synthea"),
    ("Quinn", "Synthea"),
    ("Reese", "Synthea"),
    ("Sage", "Synthea"),
    ("Tatum", "Synthea"),
    ("Umi", "Synthea"),
    ("Vesper", "Synthea"),
    ("Wren", "Synthea"),
    ("Xan", "Synthea"),
    ("Yael", "Synthea"),
    ("Zane", "Synthea"),
    ("Ash", "Synthea"),
    ("Brook", "Synthea"),
    ("Coda", "Synthea"),
    ("Dale", "Synthea"),
    ("Eden", "Synthea"),
    ("Frey", "Synthea"),
    ("Gray", "Synthea"),
    ("Hale", "Synthea"),
    ("Ira", "Synthea"),
    ("Joss", "Synthea"),
    ("Kit", "Synthea"),
    ("Linden", "Synthea"),
    ("Marlow", "Synthea"),
    ("Nox", "Synthea"),
    ("Onyx", "Synthea"),
    ("Pax", "Synthea"),
    ("Ren", "Synthea"),
    ("Saxon", "Synthea"),
    ("Tao", "Synthea"),
    ("Vale", "Synthea"),
    ("West", "Synthea"),
    ("Yuri", "Synthea"),
    ("Zephyr", "Synthea"),
    ("Skye", "Synthea"),
    ("Bay", "Synthea"),
    ("Cleo", "Synthea"),
    ("Devon", "Synthea"),
    ("Echo", "Synthea"),
    ("Florian", "Synthea"),
    ("Greer", "Synthea"),
    ("Hollis", "Synthea"),
    ("Isley", "Synthea"),
    ("Jory", "Synthea"),
    ("Keir", "Synthea"),
    ("Lior", "Synthea"),
    ("Mika", "Synthea"),
    ("Niall", "Synthea"),
    ("Orin", "Synthea"),
    ("Perrin", "Synthea"),
    ("Romy", "Synthea"),
    ("Soren", "Synthea"),
    ("Teal", "Synthea"),
    ("Uma", "Synthea"),
    ("Vail", "Synthea"),
    ("Wynn", "Synthea"),
    ("Xeni", "Synthea"),
    ("Yara", "Synthea"),
    ("Zuri", "Synthea"),
]


def _take_name(name_iter) -> tuple[str, str]:
    return next(name_iter)


def cluster_1_profiles(name_iter) -> list[PatientProfile]:
    """Cluster #1: 15 patients on warfarin + amiodarone. All 15 have major
    bleeding within the last 30 days. Ages 60-85, atrial fibrillation."""
    profiles: list[PatientProfile] = []
    # Rebased 2026-05-11 to match V-CODE-204's clinically realistic
    # engineered magnitude. One event per synthetic patient keeps the FHIR
    # fixture simple while preserving the live observed_count=15 invariant.
    # (age, gender, bleed_type, bleed_offset_days, bleed_note)
    spec = [
        (72, "female", "gi", -8, "Hospital admission with melaena, Hb 78 g/L. Endoscopy: bleeding duodenal ulcer."),
        (68, "male", "gi", -15, "Acute upper GI bleed, transfused 3 units PRBC. Warfarin held; INR 4.8 on admission."),
        (81, "male", "intracranial", -3, "Minor head injury at home; CT shows small subdural haematoma. INR 3.6."),
        (76, "female", "gi", -22, "Episode of haematochezia; colonoscopy unremarkable; presumed diverticular bleed."),
        (65, "male", "gi", -2, "Coffee-ground emesis and symptomatic anaemia; INR 4.1 after amiodarone co-prescription."),
        (70, "female", "gi", -5, "Melaena with Hb drop from 126 to 91 g/L; warfarin paused and vitamin K given."),
        (78, "male", "gi", -9, "Emergency attendance for rectal bleeding; anticoagulation reviewed."),
        (74, "female", "gi", -12, "Positive faecal occult blood with acute anaemia; suspected warfarin-associated GI bleed."),
        (66, "male", "gi", -16, "Haematemesis after supratherapeutic INR; amiodarone interaction noted."),
        (83, "female", "gi", -18, "Lower GI bleed requiring observation admission and warfarin dose reduction."),
        (69, "male", "gi", -20, "Melena and dizziness; INR 3.9, no alternate bleeding trigger found."),
        (77, "female", "gi", -23, "Bleeding diverticular disease while on warfarin plus amiodarone."),
        (73, "male", "gi", -25, "Acute symptomatic anaemia with endoscopic evidence of gastritis bleed."),
        (79, "female", "gi", -27, "Recurrent epistaxis and occult GI blood loss; anticoagulation clinic escalated."),
        (67, "male", "gi", -29, "Warfarin-associated GI bleeding during amiodarone maintenance therapy."),
    ]
    for idx, (age, gender, btype, boff, bnote) in enumerate(spec, start=1):
        given, family = _take_name(name_iter)
        pid = f"vigil-c1-{idx:03d}"
        background_conds = [
            Cond(
                primary=COND_AFIB,
                secondary=[COND_AFIB_ICD],
                onset_offset_days=-365 * 3,
                note="Paroxysmal atrial fibrillation, CHA2DS2-VASc 4. On rate + rhythm control + anticoagulation.",
            ),
            Cond(
                primary=COND_HTN,
                secondary=[COND_HTN_ICD],
                onset_offset_days=-365 * 8,
                note="Long-standing essential hypertension. BP usually 135-145 / 80-90.",
            ),
        ]
        meds = [
            Med(
                drug=DRUG_WARFARIN,
                authored_offset_days=-60,
                dosage_text="3 mg PO daily, dose-adjusted to INR target 2.0-3.0.",
            ),
            Med(
                drug=DRUG_AMIODARONE,
                authored_offset_days=-60,
                dosage_text="200 mg PO daily (post-load) for AF rhythm control.",
            ),
        ]
        if btype == "intracranial":
            primary_event = COND_INTRACRANIAL_BLEED
            secondary_event = [COND_MAJOR_BLEED_PRIMARY]
        else:
            primary_event = COND_GI_BLEED
            secondary_event = [COND_MAJOR_BLEED_PRIMARY]
        event_conds = [
            Cond(
                primary=primary_event,
                secondary=secondary_event,
                onset_offset_days=boff,
                note=bnote,
            )
        ]
        profiles.append(
            PatientProfile(
                patient_id=pid,
                given=given,
                family=family,
                gender=gender,
                age_years=age,
                background_conditions=background_conds,
                medications=meds,
                event_conditions=event_conds,
            )
        )
    return profiles


def cluster_2_profiles(name_iter) -> list[PatientProfile]:
    """Cluster #2: 12 patients on NSAID + ACE-I + diuretic
    (triple-whammy). All 12 develop AKI within last 30 days."""
    profiles: list[PatientProfile] = []
    # (age, gender, creatinine_value (umol/L), aki_offset_days, aki_note)
    spec = [
        (74, "female", 198.0, -6, "Malaise + reduced UO after vomiting illness. Creatinine 198 µmol/L (baseline 92)."),
        (69, "male", 224.0, -12, "Inpatient AKI, creatinine peaked at 224 µmol/L. Triple-whammy precipitated by dehydration."),
        (78, "female", 176.0, -19, "Outpatient bloods: creatinine 176 (baseline 88). Ibuprofen stopped, ACE-I held."),
        (62, "male", 184.0, -2, "Acute creatinine rise while taking ibuprofen, lisinopril, and furosemide."),
        (70, "female", 206.0, -4, "AKI after intercurrent diarrhoea; triple-whammy medicines suspended."),
        (66, "male", 191.0, -8, "Creatinine doubled from baseline after NSAID escalation for knee pain."),
        (73, "female", 212.0, -10, "Community AKI alert triggered; ACE-I and diuretic paused."),
        (68, "male", 188.0, -14, "Pre-renal AKI with reduced oral intake and ongoing NSAID use."),
        (75, "female", 231.0, -16, "Creatinine peak 231 µmol/L; no obstruction on renal ultrasound."),
        (64, "male", 179.0, -21, "AKI stage 1 on triple-whammy combination."),
        (72, "female", 203.0, -24, "Routine bloods showed AKI; ibuprofen removed from repeat prescribing."),
        (67, "male", 195.0, -28, "AKI safety alert after ACE-I, loop diuretic, and NSAID overlap."),
    ]
    for idx, (age, gender, cval, aoff, anote) in enumerate(spec, start=1):
        given, family = _take_name(name_iter)
        pid = f"vigil-c2-{idx:03d}"
        background_conds = [
            Cond(
                primary=COND_HTN,
                secondary=[COND_HTN_ICD],
                onset_offset_days=-365 * 6,
                note="Essential hypertension on ACE-I + thiazide-type loop combo.",
            ),
            Cond(
                primary=COND_OA,
                secondary=[COND_OA_ICD],
                onset_offset_days=-365 * 4,
                note="Bilateral knee osteoarthritis; long-term NSAID use for analgesia.",
            ),
        ]
        meds = [
            Med(
                drug=DRUG_IBUPROFEN,
                authored_offset_days=-180,
                dosage_text="400 mg PO three times daily PRN; long-term use.",
            ),
            Med(
                drug=DRUG_LISINOPRIL,
                authored_offset_days=-365,
                dosage_text="20 mg PO once daily for hypertension.",
            ),
            Med(
                drug=DRUG_FUROSEMIDE,
                authored_offset_days=-120,
                dosage_text="40 mg PO once daily for ankle oedema / volume control.",
            ),
        ]
        background_obs = [
            Obs(
                loinc=LOINC_CREATININE,
                value=90.0 + (idx * 3 % 15),
                unit="umol/L",
                unit_code="umol/L",
                offset_days=-180,
                note="Stable baseline renal function approximately 6 months prior.",
            ),
        ]
        event_obs = [
            Obs(
                loinc=LOINC_CREATININE,
                value=cval,
                unit="umol/L",
                unit_code="umol/L",
                offset_days=aoff,
                interpretation="H",
                note=anote,
            )
        ]
        event_conds = [
            Cond(
                primary=COND_AKI,
                secondary=[COND_AKI_ICD],
                onset_offset_days=aoff,
                note="AKI on triple-whammy combination (NSAID + ACE-I + diuretic).",
            )
        ]
        profiles.append(
            PatientProfile(
                patient_id=pid,
                given=given,
                family=family,
                gender=gender,
                age_years=age,
                background_conditions=background_conds,
                medications=meds,
                background_observations=background_obs,
                event_conditions=event_conds,
                event_observations=event_obs,
            )
        )
    return profiles


def cluster_3_profiles(name_iter) -> list[PatientProfile]:
    """Cluster #3: 10 patients age ≥75 on sulfonylurea. All 10 develop
    severe hypoglycaemia in last 30 days. T2DM background."""
    profiles: list[PatientProfile] = []
    # (age, gender, glucose_mmol_per_L, hypo_offset_days, hypo_note)
    spec = [
        (82, "female", 2.4, -11, "Symptomatic hypoglycaemia at home; capillary glucose 2.4 mmol/L."),
        (78, "male", 2.7, -25, "Recurrent overnight hypoglycaemia; CGM nadir 2.7 mmol/L."),
        (76, "female", 2.5, -3, "Morning confusion with confirmed hypoglycaemia after missed meal."),
        (84, "male", 2.2, -5, "Paramedic-attended severe hypoglycaemia; gliclazide reviewed."),
        (79, "female", 2.8, -7, "Falls clinic noted recurrent low capillary glucose readings."),
        (81, "male", 2.6, -9, "Nocturnal sweating and confusion; plasma glucose 2.6 mmol/L."),
        (77, "female", 2.3, -13, "Carer found patient drowsy; glucose gel administered."),
        (85, "male", 2.4, -17, "Hypoglycaemic episode after reduced oral intake."),
        (80, "female", 2.1, -21, "Severe hypoglycaemia requiring ambulance attendance."),
        (83, "male", 2.5, -27, "Recurrent low glucose alarms on sulfonylurea therapy."),
    ]
    for idx, (age, gender, gval, hoff, hnote) in enumerate(spec, start=1):
        given, family = _take_name(name_iter)
        pid = f"vigil-c3-{idx:03d}"
        background_conds = [
            Cond(
                primary=COND_T2DM,
                secondary=[COND_T2DM_ICD],
                onset_offset_days=-365 * 12,
                note="Long-standing T2DM; eGFR 55. Recent HbA1c 58 mmol/mol.",
            ),
        ]
        meds = [
            Med(
                drug=DRUG_GLICLAZIDE,
                authored_offset_days=-60,
                dosage_text="80 mg PO twice daily for glycaemic control.",
            ),
            Med(
                drug=DRUG_METFORMIN,
                authored_offset_days=-60,
                dosage_text="500 mg PO twice daily.",
            ),
        ]
        event_obs = [
            Obs(
                loinc=LOINC_GLUCOSE,
                value=gval,
                unit="mmol/L",
                unit_code="mmol/L",
                offset_days=hoff,
                interpretation="LL",
                note=hnote,
            )
        ]
        event_conds = [
            Cond(
                primary=COND_HYPOGLYCEMIA,
                secondary=[COND_HYPOGLYCEMIA_SEVERE],
                onset_offset_days=hoff,
                note="Severe hypoglycaemia on sulfonylurea in patient ≥75y.",
            )
        ]
        profiles.append(
            PatientProfile(
                patient_id=pid,
                given=given,
                family=family,
                gender=gender,
                age_years=age,
                background_conditions=background_conds,
                medications=meds,
                event_conditions=event_conds,
                event_observations=event_obs,
            )
        )
    return profiles


def cluster_4_profiles(name_iter) -> list[PatientProfile]:
    """Cluster #4: 8 patients on long-term methotrexate. All 8 develop ALT
    >3× ULN in last 30 days. RA / psoriasis background."""
    profiles: list[PatientProfile] = []
    # (age, gender, indication, alt_value_U_per_L, lft_offset_days, lft_note)
    spec = [
        (54, "female", "ra", 168.0, -14, "Routine 3-monthly LFTs: ALT 168 U/L. MTX held; alcohol intake reviewed."),
        (61, "male", "psoriasis", 142.0, -7, "ALT 142 U/L, AST 98 U/L. MTX dose reduced and folate adherence reinforced."),
        (47, "female", "ra", 154.0, -2, "ALT rose above 3x ULN on long-term methotrexate."),
        (58, "male", "ra", 177.0, -5, "Safety monitoring detected hepatotoxicity signal; MTX paused."),
        (66, "female", "psoriasis", 149.0, -9, "Elevated ALT during psoriasis DMARD monitoring."),
        (52, "male", "ra", 161.0, -12, "ALT elevation prompted repeat LFTs and dose review."),
        (59, "female", "ra", 186.0, -18, "Hepatotoxicity concern after persistently abnormal ALT."),
        (63, "male", "psoriasis", 158.0, -24, "LFT alert: ALT 158 U/L while receiving weekly methotrexate."),
    ]
    for idx, (age, gender, indication, alt_val, loff, lnote) in enumerate(spec, start=1):
        given, family = _take_name(name_iter)
        pid = f"vigil-c4-{idx:03d}"
        indication_cond = (
            Cond(
                primary=COND_RA,
                secondary=[COND_RA_ICD],
                onset_offset_days=-365 * 6,
                note="Seropositive rheumatoid arthritis on conventional DMARD therapy.",
            )
            if indication == "ra"
            else Cond(
                primary=COND_PSORIASIS,
                onset_offset_days=-365 * 10,
                note="Plaque psoriasis with >10% BSA; failed topical therapy, on MTX.",
            )
        )
        background_conds = [indication_cond]
        meds = [
            Med(
                drug=DRUG_METHOTREXATE,
                authored_offset_days=-60,
                dosage_text="15 mg PO once weekly with folic acid 5 mg the day after.",
            ),
        ]
        background_obs = [
            Obs(
                loinc=LOINC_ALT,
                value=28.0 + (idx * 3 % 10),
                unit="U/L",
                unit_code="U/L",
                offset_days=-150,
                note="Stable baseline ALT prior to current concern.",
            ),
        ]
        event_obs = [
            Obs(
                loinc=LOINC_ALT,
                value=alt_val,
                unit="U/L",
                unit_code="U/L",
                offset_days=loff,
                interpretation="H",
                note=lnote,
            )
        ]
        profiles.append(
            PatientProfile(
                patient_id=pid,
                given=given,
                family=family,
                gender=gender,
                age_years=age,
                background_conditions=background_conds,
                medications=meds,
                background_observations=background_obs,
                event_observations=event_obs,
            )
        )
    return profiles


def control_profiles(name_iter) -> list[PatientProfile]:
    """20 controls. Mix of common chronic conditions but none on any
    signal-drug combination. Demonstrates Vigil's specificity."""
    # (age, gender, condition, drug, dosage_text, condition_onset_years_ago)
    bg_specs = [
        (45, "female", COND_HTN, DRUG_AMLODIPINE, "5 mg PO once daily.", 5),
        (52, "male", COND_HTN, DRUG_AMLODIPINE, "10 mg PO once daily.", 7),
        (60, "female", COND_HYPERLIPIDEMIA, DRUG_ATORVASTATIN, "20 mg PO once nightly.", 4),
        (44, "male", COND_HYPERLIPIDEMIA, DRUG_ATORVASTATIN, "40 mg PO once nightly.", 3),
        (58, "female", COND_T2DM, DRUG_METFORMIN, "1000 mg PO twice daily; no sulfonylurea.", 6),
        (51, "male", COND_T2DM, DRUG_METFORMIN, "500 mg PO twice daily; metformin monotherapy.", 4),
        (39, "female", COND_HYPOTHYROID, DRUG_LEVOTHYROXINE, "75 mcg PO once daily.", 8),
        (47, "male", COND_HYPOTHYROID, DRUG_LEVOTHYROXINE, "100 mcg PO once daily.", 6),
        (34, "female", COND_ASTHMA, DRUG_SALBUTAMOL, "100 mcg inhaled PRN; mild persistent asthma.", 12),
        (28, "male", COND_ASTHMA, DRUG_SALBUTAMOL, "100 mcg inhaled PRN.", 15),
        (55, "female", COND_GERD, DRUG_OMEPRAZOLE, "20 mg PO once daily.", 3),
        (49, "male", COND_GERD, DRUG_OMEPRAZOLE, "40 mg PO once daily.", 2),
        (62, "female", COND_OSTEOPOROSIS, DRUG_ALENDRONATE, "70 mg PO once weekly.", 4),
        (71, "female", COND_OSTEOPOROSIS, DRUG_ALENDRONATE, "70 mg PO once weekly.", 6),
        (33, "male", COND_ASTHMA, DRUG_SALBUTAMOL, "100 mcg inhaled PRN.", 10),
        (41, "female", COND_HYPERLIPIDEMIA, DRUG_ATORVASTATIN, "10 mg PO once nightly.", 2),
        (67, "male", COND_HTN, DRUG_RAMIPRIL, "5 mg PO once daily; no diuretic, no NSAID.", 5),
        (53, "female", COND_HTN, DRUG_RAMIPRIL, "2.5 mg PO once daily.", 3),
        (38, "male", COND_GERD, DRUG_OMEPRAZOLE, "20 mg PO once daily.", 1),
        (44, "female", COND_HYPOTHYROID, DRUG_LEVOTHYROXINE, "50 mcg PO once daily.", 7),
    ]
    profiles: list[PatientProfile] = []
    for idx, (age, gender, cond, drug, dosage, years_ago) in enumerate(bg_specs, start=1):
        given, family = _take_name(name_iter)
        pid = f"vigil-ctrl-{idx:03d}"
        secondary = []
        text = None
        if cond is COND_HTN:
            secondary = [COND_HTN_ICD]
        elif cond is COND_T2DM:
            secondary = [COND_T2DM_ICD]
        profiles.append(
            PatientProfile(
                patient_id=pid,
                given=given,
                family=family,
                gender=gender,
                age_years=age,
                background_conditions=[
                    Cond(
                        primary=cond,
                        secondary=secondary,
                        text=text,
                        onset_offset_days=-365 * years_ago,
                        note="Background chronic condition, stable on current therapy.",
                    )
                ],
                medications=[
                    Med(
                        drug=drug,
                        authored_offset_days=-365 * years_ago,
                        dosage_text=dosage,
                    )
                ],
            )
        )
    return profiles


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> None:
    rng = random.Random(0xC0FFEE_C047_0001)  # deterministic seed (V-CONT-001)
    names = iter(NAME_POOL)

    cluster_outputs = [
        ("patient-cluster-1", "Warfarin + Amiodarone bleeding cluster",
         cluster_1_profiles(names), 15),
        ("patient-cluster-2", "NSAID + ACE-I + Diuretic AKI cluster",
         cluster_2_profiles(names), 12),
        ("patient-cluster-3", "Sulfonylurea hypoglycaemia in elderly cluster",
         cluster_3_profiles(names), 10),
        ("patient-cluster-4", "Methotrexate hepatotoxicity cluster",
         cluster_4_profiles(names), 8),
    ]
    controls = control_profiles(names)

    manifest = {
        "name": "Vigil demo workspace",
        "version": "v1.0",
        "description": (
            "65 synthetic patients used as Vigil's demo workspace. Four "
            "engineered live-FHIR clusters drive the signal-bearing hero "
            "scenarios from VIGIL_SPEC.md §8; the controls demonstrate "
            "specificity (Scenario 5). Event counts match the V-CODE-204 "
            "rebased calibration magnitudes."
        ),
        "generated_by": "vigil/fhir-bundles/_generate.py",
        "today_anchor": TODAY.isoformat(),
        "clusters": [],
        "controls": {"count": 0, "files": []},
    }

    for cluster_dir, label, profiles, expected_events in cluster_outputs:
        files: list[str] = []
        for profile in profiles:
            bundle = render_patient(profile, rng)
            rel = f"{cluster_dir}/patient-{profile.patient_id}.json"
            write_bundle(rel, bundle)
            files.append(rel)
        manifest["clusters"].append(
            {
                "id": cluster_dir,
                "label": label,
                "patient_count": len(profiles),
                "event_count": expected_events,
                "files": sorted(files),
            }
        )

    control_files: list[str] = []
    for profile in controls:
        bundle = render_patient(profile, rng)
        rel = f"controls/patient-{profile.patient_id}.json"
        write_bundle(rel, bundle)
        control_files.append(rel)
    manifest["controls"] = {"count": len(controls), "files": sorted(control_files)}

    with (BUNDLES_DIR / "workspace-demo.json").open("w", encoding="utf-8") as fp:
        json.dump(manifest, fp, indent=2)
        fp.write("\n")

    total = sum(c["patient_count"] for c in manifest["clusters"]) + manifest["controls"]["count"]
    print(f"OK: generated {total} patient bundles + workspace-demo.json manifest")


if __name__ == "__main__":
    main()
