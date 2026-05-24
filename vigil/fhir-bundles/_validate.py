"""Local validator for the Vigil demo workspace FHIR bundles.

Walks every per-patient transaction Bundle in ``vigil/fhir-bundles/`` and
enforces the contract that HAPI / the cohort builder relies on:

* ``resourceType == "Bundle"`` and ``type == "transaction"``.
* Every ``entry`` has a ``fullUrl`` that is a real ``urn:uuid:<v4>``.
* Every ``entry`` has a ``request.method == "POST"`` and a relative ``url``.
* Every reference inside the bundle that uses the ``urn:uuid:`` form
  resolves to a ``fullUrl`` declared in the SAME bundle (cross-bundle
  ``urn:uuid:`` refs do not resolve on HAPI — see hackathon memory note).
* ``workspace-demo.json`` is a manifest, not a Bundle; its own schema is
  validated separately.

Run from the repo root::

    python vigil/fhir-bundles/_validate.py

Exits 0 on success, non-zero on the first validation error.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

UUID_V4_RE = re.compile(
    r"^urn:uuid:[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$"
)

BUNDLES_DIR = Path(__file__).parent
MANIFEST_NAME = "workspace-demo.json"
CLUSTER_DIRS = (
    "patient-cluster-1",
    "patient-cluster-2",
    "patient-cluster-3",
    "patient-cluster-4",
    "controls",
)


class ValidationError(Exception):
    """Raised when a bundle violates the demo-workspace contract."""


def _iter_bundle_paths() -> list[Path]:
    paths: list[Path] = []
    for cluster in CLUSTER_DIRS:
        cluster_dir = BUNDLES_DIR / cluster
        if not cluster_dir.is_dir():
            continue
        paths.extend(sorted(cluster_dir.glob("patient-*.json")))
    return paths


def _collect_urn_refs(node: Any, sink: list[str]) -> None:
    """Recursively walk a JSON-decoded resource and collect every reference
    string that starts with ``urn:uuid:``."""
    if isinstance(node, dict):
        ref = node.get("reference")
        if isinstance(ref, str) and ref.startswith("urn:uuid:"):
            sink.append(ref)
        for value in node.values():
            _collect_urn_refs(value, sink)
    elif isinstance(node, list):
        for item in node:
            _collect_urn_refs(item, sink)


def validate_bundle(path: Path) -> int:
    """Validate a single per-patient transaction Bundle. Returns the count
    of validated ``fullUrl`` UUIDs in the bundle."""
    with path.open("r", encoding="utf-8") as fp:
        try:
            bundle = json.load(fp)
        except json.JSONDecodeError as exc:
            raise ValidationError(f"{path}: invalid JSON ({exc})") from exc

    if bundle.get("resourceType") != "Bundle":
        raise ValidationError(f"{path}: resourceType must be 'Bundle'")
    if bundle.get("type") != "transaction":
        raise ValidationError(f"{path}: Bundle.type must be 'transaction'")

    entries = bundle.get("entry")
    if not isinstance(entries, list) or not entries:
        raise ValidationError(f"{path}: Bundle.entry must be a non-empty list")

    full_urls: set[str] = set()
    for idx, entry in enumerate(entries):
        full_url = entry.get("fullUrl", "")
        if not UUID_V4_RE.match(full_url):
            raise ValidationError(
                f"{path}: entry[{idx}].fullUrl='{full_url}' is not a valid urn:uuid:<v4>"
            )
        if full_url in full_urls:
            raise ValidationError(
                f"{path}: entry[{idx}].fullUrl='{full_url}' duplicated within bundle"
            )
        full_urls.add(full_url)

        request = entry.get("request")
        if not isinstance(request, dict):
            raise ValidationError(f"{path}: entry[{idx}].request block missing")
        method = request.get("method")
        url = request.get("url")
        if method != "POST":
            raise ValidationError(
                f"{path}: entry[{idx}].request.method must be POST, got {method!r}"
            )
        if not isinstance(url, str) or not url or url.startswith("/"):
            raise ValidationError(
                f"{path}: entry[{idx}].request.url must be a relative resource path"
            )

        if "resource" not in entry:
            raise ValidationError(f"{path}: entry[{idx}] missing 'resource'")

    refs: list[str] = []
    _collect_urn_refs(bundle, refs)
    for ref in refs:
        if ref not in full_urls:
            raise ValidationError(
                f"{path}: reference '{ref}' does not resolve within this bundle "
                "(cross-bundle urn:uuid refs do not work on HAPI)"
            )

    return len(full_urls)


def validate_manifest(path: Path) -> int:
    """Validate the workspace-demo.json manifest. Returns the total
    declared patient count across clusters + controls."""
    if not path.is_file():
        return 0
    with path.open("r", encoding="utf-8") as fp:
        manifest = json.load(fp)

    required = {"name", "version", "clusters", "controls"}
    missing = required - manifest.keys()
    if missing:
        raise ValidationError(f"{path}: manifest missing keys: {sorted(missing)}")

    total = 0
    for cluster in manifest["clusters"]:
        if not {"id", "label", "patient_count", "event_count", "files"} <= cluster.keys():
            raise ValidationError(f"{path}: cluster entry malformed: {cluster}")
        if cluster["patient_count"] != len(cluster["files"]):
            raise ValidationError(
                f"{path}: cluster '{cluster['id']}' patient_count "
                f"({cluster['patient_count']}) != len(files) ({len(cluster['files'])})"
            )
        for rel in cluster["files"]:
            target = BUNDLES_DIR / rel
            if not target.is_file():
                raise ValidationError(f"{path}: cluster file missing: {rel}")
        total += cluster["patient_count"]

    controls = manifest["controls"]
    if not {"count", "files"} <= controls.keys():
        raise ValidationError(f"{path}: controls block malformed")
    if controls["count"] != len(controls["files"]):
        raise ValidationError(
            f"{path}: controls count ({controls['count']}) != "
            f"len(files) ({len(controls['files'])})"
        )
    for rel in controls["files"]:
        target = BUNDLES_DIR / rel
        if not target.is_file():
            raise ValidationError(f"{path}: control file missing: {rel}")
    total += controls["count"]

    return total


def main() -> int:
    bundle_paths = _iter_bundle_paths()
    total_uuids = 0
    for path in bundle_paths:
        total_uuids += validate_bundle(path)

    manifest_path = BUNDLES_DIR / MANIFEST_NAME
    declared_total = validate_manifest(manifest_path)

    print(f"OK: validated {len(bundle_paths)} per-patient bundles, {total_uuids} urn:uuid entries")
    if manifest_path.is_file():
        print(f"OK: workspace-demo.json declares {declared_total} patients across clusters+controls")
        if declared_total != len(bundle_paths):
            raise ValidationError(
                f"manifest patient count ({declared_total}) "
                f"does not match bundle file count ({len(bundle_paths)})"
            )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except ValidationError as err:
        print(f"FAIL: {err}", file=sys.stderr)
        sys.exit(1)
