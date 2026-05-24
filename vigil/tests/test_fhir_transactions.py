"""shared/fhir/transactions.py — TransactionBundle composer tests.

The composer ships a Pydantic-backed builder that yields a HAPI-compliant
transaction Bundle. Every entry's fullUrl is a `urn:uuid:<v4>` — this is
the memory-locked invariant that HAPI 502s on otherwise.

Intra-bundle references must resolve to a fullUrl that exists in the same
bundle (per tests/test_fhir_bundles_resolve.py — cross-bundle urn:uuid
references do not resolve in HAPI).
"""

from __future__ import annotations

import json
import re
import uuid
from typing import Any

import pytest

from shared.fhir import TransactionBundle

UUID_V4_RE = re.compile(
    r"^urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)


def test_empty_bundle_is_valid_transaction() -> None:
    bundle = TransactionBundle().to_dict()
    assert bundle["resourceType"] == "Bundle"
    assert bundle["type"] == "transaction"
    assert bundle["entry"] == []


def test_add_returns_uuidv4() -> None:
    tb = TransactionBundle()
    full_url = tb.add("Patient", {"resourceType": "Patient", "name": [{"family": "Henderson"}]})
    assert UUID_V4_RE.match(full_url), f"expected urn:uuid:<v4>, got {full_url!r}"
    raw = full_url[len("urn:uuid:") :]
    parsed = uuid.UUID(raw)
    assert parsed.version == 4


def test_add_populates_fullurl_and_resource() -> None:
    tb = TransactionBundle()
    full_url = tb.add(
        "Patient",
        {"resourceType": "Patient", "name": [{"family": "Henderson"}]},
    )
    bundle = tb.to_dict()
    assert len(bundle["entry"]) == 1
    entry = bundle["entry"][0]
    assert entry["fullUrl"] == full_url
    assert entry["resource"]["resourceType"] == "Patient"
    # request.method + url are required for transaction entries.
    assert entry["request"]["method"] == "POST"
    assert entry["request"]["url"] == "Patient"


def test_add_with_resource_type_in_dict_uses_explicit_arg() -> None:
    """If resource_dict already includes a resourceType, the explicit arg wins
    (the explicit arg is the authoritative POST URL key)."""
    tb = TransactionBundle()
    tb.add("Patient", {"resourceType": "Patient", "id": "ignored"})
    bundle = tb.to_dict()
    entry = bundle["entry"][0]
    assert entry["request"]["url"] == "Patient"
    # Server assigns ID on POST; client-provided "id" is preserved in the
    # resource body but the transaction's url is the type, not the typed path.


def test_multiple_entries_have_distinct_fullurls() -> None:
    tb = TransactionBundle()
    u1 = tb.add("Patient", {"resourceType": "Patient"})
    u2 = tb.add("Condition", {"resourceType": "Condition"})
    u3 = tb.add("Observation", {"resourceType": "Observation"})
    assert len({u1, u2, u3}) == 3


def test_intra_bundle_reference_resolves() -> None:
    """A Condition.subject.reference pointing at the Patient's fullUrl must
    appear unchanged in the emitted bundle and resolve to an entry that is
    present in the same bundle.
    """
    tb = TransactionBundle()
    patient_url = tb.add("Patient", {"resourceType": "Patient"})
    tb.add(
        "Condition",
        {
            "resourceType": "Condition",
            "subject": {"reference": patient_url},
            "code": {"text": "Hypertension"},
        },
    )
    bundle = tb.to_dict()
    full_urls = {entry["fullUrl"] for entry in bundle["entry"]}
    assert patient_url in full_urls

    # Walk references; ensure each urn:uuid points at a known fullUrl.
    def walk(node: Any) -> list[str]:
        out: list[str] = []
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "reference" and isinstance(v, str):
                    out.append(v)
                else:
                    out.extend(walk(v))
        elif isinstance(node, list):
            for item in node:
                out.extend(walk(item))
        return out

    unresolved = [r for r in walk(bundle) if r.startswith("urn:uuid:") and r not in full_urls]
    assert not unresolved


def test_every_fullurl_passes_existing_uuid_v4_regex() -> None:
    """Re-uses the same regex as tests/test_fhir_bundles_urn_uuid.py — the
    composer must emit bundles that pass the global invariant test.
    """
    tb = TransactionBundle()
    tb.add("Patient", {"resourceType": "Patient"})
    tb.add("Condition", {"resourceType": "Condition"})
    bundle = tb.to_dict()
    for entry in bundle["entry"]:
        assert UUID_V4_RE.match(entry["fullUrl"]), (
            f"composer emitted non-UUIDv4 fullUrl (HAPI will 502): {entry['fullUrl']!r}"
        )


def test_to_dict_is_json_serializable() -> None:
    tb = TransactionBundle()
    tb.add("Patient", {"resourceType": "Patient"})
    serialized = json.dumps(tb.to_dict())
    parsed = json.loads(serialized)
    assert parsed["resourceType"] == "Bundle"


def test_add_with_method_put_uses_typed_url() -> None:
    """A `PUT` entry targets a typed URL (`Patient/<id>`), not just the type."""
    tb = TransactionBundle()
    tb.add(
        "Patient",
        {"resourceType": "Patient", "id": "p1"},
        method="PUT",
    )
    entry = tb.to_dict()["entry"][0]
    assert entry["request"]["method"] == "PUT"
    assert entry["request"]["url"] == "Patient/p1"


def test_add_with_method_put_requires_id_in_resource() -> None:
    tb = TransactionBundle()
    with pytest.raises(ValueError, match=r"id"):
        tb.add("Patient", {"resourceType": "Patient"}, method="PUT")


def test_add_rejects_unknown_method() -> None:
    tb = TransactionBundle()
    with pytest.raises(ValueError):
        tb.add("Patient", {"resourceType": "Patient"}, method="PATCH")
