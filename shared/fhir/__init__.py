"""Cross-product FHIR surface — read/write client, request context, and
transaction Bundle composer.

The v0.1 read surface (pinned by Vigil's V-CODE-101 stub) is preserved
byte-equivalent under v0.2; v0.2 adds the write surface, `FHIRContext`
ContextVar + FastAPI middleware, and the `TransactionBundle` composer.

See `shared/INTERFACE_CONTRACTS.md` for the load-bearing contract.
"""

from shared.fhir.client import (
    DEFAULT_MAX_RETRIES,
    DEFAULT_MIN_REQUEST_DELAY_S,
    DEFAULT_TIMEOUT_S,
    DEFAULT_USER_AGENT,
    FhirClient,
)
from shared.fhir.context import (
    FHIR_CONTEXT,
    FHIRContext,
    FHIRContextMiddleware,
    has_fhir_context,
    require_fhir_context,
)
from shared.fhir.transactions import TransactionBundle, TransactionMethod

__all__ = [
    # v0.1 pinned constants
    "DEFAULT_MAX_RETRIES",
    "DEFAULT_MIN_REQUEST_DELAY_S",
    "DEFAULT_TIMEOUT_S",
    "DEFAULT_USER_AGENT",
    # v0.1 client
    "FhirClient",
    # v0.2 context (ContextVar + middleware)
    "FHIRContext",
    "FHIRContextMiddleware",
    "FHIR_CONTEXT",
    "has_fhir_context",
    "require_fhir_context",
    # v0.2 transaction composer
    "TransactionBundle",
    "TransactionMethod",
]
