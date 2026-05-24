"""FHIR transaction Bundle composer (LUMEN_SPEC §8).

Produces a HAPI-compliant transaction Bundle one entry at a time. Every
entry's `fullUrl` is generated as `urn:uuid:<v4>` — the memory-locked
invariant enforced by `tests/test_fhir_bundles_urn_uuid.py` (HAPI 502s on
anything else).

Usage:
    tb = TransactionBundle()
    patient_url = tb.add("Patient", patient_resource)
    tb.add(
        "Condition",
        {
            "resourceType": "Condition",
            "subject": {"reference": patient_url},
            "code": {"text": "Hypertension"},
        },
    )
    bundle = tb.to_dict()  # POST to FHIR server

Intra-bundle references resolve when the reference string equals another
entry's `fullUrl` (per `tests/test_fhir_bundles_resolve.py`). Cross-bundle
`urn:uuid:` references do **not** resolve in HAPI; if a reference points
outside this bundle, use a typed `Patient/<id>` style reference instead.
"""

from __future__ import annotations

import uuid
from typing import Any, Literal

from pydantic import BaseModel, Field

# FHIR transaction methods that we expose. PATCH is not supported here
# because the Lumen / Vigil write paths don't need it and PATCH semantics
# are non-trivial.
TransactionMethod = Literal["POST", "PUT", "DELETE"]
_VALID_METHODS: frozenset[str] = frozenset({"POST", "PUT", "DELETE"})


class _BundleEntry(BaseModel):
    """One entry in a FHIR transaction Bundle."""

    fullUrl: str
    resource: dict[str, Any]
    request: dict[str, str]


class TransactionBundle:
    """Builder for a FHIR transaction Bundle.

    Pydantic models drive entry construction (`_BundleEntry`) so that the
    emitted JSON shape is consistent and well-typed. The top-level
    `Bundle` shape is hand-rolled because it carries a free-form
    `link`/`meta` later and we don't need full FHIR-server-side validation
    here.
    """

    def __init__(self) -> None:
        self._entries: list[_BundleEntry] = []

    def __len__(self) -> int:
        return len(self._entries)

    def add(
        self,
        resource_type: str,
        resource: dict[str, Any],
        *,
        method: TransactionMethod = "POST",
    ) -> str:
        """Add a resource to the bundle. Returns its `fullUrl` for cross-
        references inside the same bundle.

        - `method="POST"` (default): server assigns the ID; request URL is
          the resource type.
        - `method="PUT"`: client-assigned ID; `resource["id"]` is required,
          and the request URL is `<type>/<id>`.
        - `method="DELETE"`: requires `resource["id"]`; request URL is
          `<type>/<id>`. The resource body is still emitted (HAPI ignores
          it for DELETE) — most callers should just pass `{"resourceType":
          ..., "id": ...}`.

        The `urn:uuid:<v4>` fullUrl is generated server-side from
        `uuid.uuid4()` — never derived from user input, never reused.
        """
        if method not in _VALID_METHODS:
            raise ValueError(
                f"Unsupported transaction method: {method!r}. "
                f"Allowed: {sorted(_VALID_METHODS)}"
            )

        if method in ("PUT", "DELETE") and not resource.get("id"):
            raise ValueError(
                f"Method {method} requires resource['id'] to build a typed URL"
            )

        full_url = f"urn:uuid:{uuid.uuid4()}"
        # Stamp the resourceType on the resource dict for HAPI safety —
        # transaction entries are required to carry resourceType.
        body = {**resource, "resourceType": resource_type}

        url = (
            resource_type
            if method == "POST"
            else f"{resource_type}/{resource['id']}"
        )

        self._entries.append(
            _BundleEntry(
                fullUrl=full_url,
                resource=body,
                request={"method": method, "url": url},
            )
        )
        return full_url

    def to_dict(self) -> dict[str, Any]:
        """Emit the transaction Bundle JSON shape."""
        return {
            "resourceType": "Bundle",
            "type": "transaction",
            "entry": [entry.model_dump() for entry in self._entries],
        }


class TransactionBundleModel(BaseModel):
    """Optional Pydantic view of an emitted Bundle — handy for callers
    that want to validate a Bundle (e.g. a fixture or a server response)
    rather than building one. Not load-bearing for the composer itself.
    """

    resourceType: Literal["Bundle"]
    type: Literal["transaction"]
    entry: list[_BundleEntry] = Field(default_factory=list)


__all__ = [
    "TransactionBundle",
    "TransactionBundleModel",
    "TransactionMethod",
]
