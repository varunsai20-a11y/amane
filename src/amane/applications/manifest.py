"""Deterministic canonical manifest serialization and SHA-256 cryptographic binding (Milestone 5E / 5E.1).

Serialization Contract:
- Deterministic key ordering: Uses recursive lexicographical key sorting (sort_keys=True) across all dict objects.
- Punctuation & Whitespace: Uses compact separators=(',', ':') to eliminate non-canonical whitespace.
- Unicode: Uses ensure_ascii=False for accurate UTF-8 representation without escaping.
- Hash cycle prevention: Strictly excludes the self-referential 'manifest_hash' field from serialization and digest computation.
- Standard notice: This provides deterministic canonical JSON for Amane package manifests. It does not claim full RFC 8785
  (JSON Canonicalization Scheme) compliance for arbitrary IEEE 754 floating-point numbers.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from amane.applications.models import ApplicationPackageManifest


def serialize_canonical_manifest(manifest_data: dict[str, Any]) -> str:
    """Serialize a manifest dictionary into a canonical, deterministic JSON string.

    Rules:
    - Excludes 'manifest_hash' field to prevent self-referential hash cycles.
    - Uses sort_keys=True for strict alphabetical key ordering at all dictionary levels.
    - Uses separators=(',', ':') to eliminate non-canonical whitespace.
    - Uses ensure_ascii=False for accurate UTF-8 representation.
    """
    clean_dict = {k: v for k, v in manifest_data.items() if k != "manifest_hash"}
    return json.dumps(clean_dict, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def compute_canonical_manifest_hash(
    manifest_or_dict: ApplicationPackageManifest | dict[str, Any],
) -> str:
    """Compute the deterministic SHA-256 cryptographic digest of a canonical manifest.

    Returns the lowercase 64-character hex digest.
    """
    if isinstance(manifest_or_dict, ApplicationPackageManifest):
        data = manifest_or_dict.to_dict()
    else:
        data = dict(manifest_or_dict)

    canonical_json = serialize_canonical_manifest(data)
    return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()
