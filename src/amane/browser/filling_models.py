"""Amane Browser Filling Models - Session authorization, consent records, and fill audit logs."""

from __future__ import annotations

import asyncio
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import urllib.parse
from typing import Any

from playwright.async_api import Page


def get_utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def classify_origin(url: str) -> tuple[str, bool]:
    """Classifies a URL into normalized origin and whether it is external.

    Rules (Gate 5 Amendment B):
    - Local test fixture schemes: 'file:', 'data:', 'http://127.0.0.1', 'http://localhost'.
    - External application origins must use HTTPS ('https://').
    - Disallowed/unexpected schemes (http for external, javascript:, about:) raise ValueError.
    """
    if not url:
        raise ValueError("URL cannot be empty.")

    if url.startswith("file:"):
        return "file://", False

    if url.startswith("data:"):
        return "data:", False

    parsed = urllib.parse.urlparse(url)
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()

    if scheme not in ("http", "https"):
        raise ValueError(f"Disallowed URL scheme '{scheme}'. Only https, file, and data schemes are permitted.")

    # Local loopback test origins
    is_loopback = (
        netloc.startswith("127.0.0.1")
        or netloc.startswith("localhost")
        or netloc.startswith("[::1]")
    )

    if is_loopback:
        return f"{scheme}://{netloc}", False

    # External origins MUST be HTTPS
    if scheme != "https":
        raise ValueError(f"External application origins must use HTTPS (received: '{scheme}://{netloc}').")

    return f"https://{netloc}", True


def get_target_page_id(page: Page) -> str:
    """Extracts a unique, stable target identifier for a Playwright Page."""
    if hasattr(page, "_amane_page_id") and page._amane_page_id:
        return str(page._amane_page_id)
    impl = getattr(page, "_impl_obj", None)
    guid = getattr(impl, "_guid", None) if impl else None
    if guid:
        return str(guid)
    return f"page_{id(page)}"


@dataclass
class ExternalUploadConsent:
    """Deliberate, single-use consent token for selecting a file on an external origin."""

    consent_id: str
    session_auth_id: str
    target_field_id: str
    attachment_id: str
    file_name: str
    file_sha256: str
    expected_origin: str
    granted_at_utc: str = field(default_factory=get_utc_now_iso)
    is_consumed: bool = False
    status: str = "ACTIVE"  # 'ACTIVE', 'CONSUMED', 'INVALIDATED'
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)

    def _get_lock(self) -> asyncio.Lock:
        if not hasattr(self, "_lock") or self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def consume(self) -> None:
        """Atomically consumes the upload consent token, preventing concurrent reuse."""
        async with self._get_lock():
            if self.status != "ACTIVE" or self.is_consumed:
                raise ValueError(
                    f"External upload consent '{self.consent_id}' has already been consumed or is inactive."
                )
            self.status = "CONSUMED"
            self.is_consumed = True

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("_lock", None)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExternalUploadConsent:
        clean = dict(data)
        clean.pop("_lock", None)
        return cls(**clean)


@dataclass
class FillingSessionAuthorization:
    """Ephemeral, single-session authorization binding all review artifacts and security parameters."""

    auth_id: str
    snapshot_id: str
    form_values_hash: str
    package_id: str
    package_version: int
    package_manifest_hash: str
    form_structure_hash: str
    browser_session_id: str
    target_page_id: str
    expected_origin: str
    is_external_origin: bool
    permitted_field_ids: list[str]
    permitted_attachment_hashes: dict[str, str]  # {attachment_id: file_sha256}
    created_at_utc: str = field(default_factory=get_utc_now_iso)
    expires_at_utc: str = ""
    is_consumed: bool = False
    status: str = "ACTIVE"  # 'ACTIVE', 'IN_PROGRESS', 'CONSUMED', 'INVALIDATED'
    is_invalidated: bool = False
    invalidation_reason: str | None = None
    external_data_entry_consented: bool = False
    external_data_entry_consented_at_utc: str | None = None
    submission_permitted: bool = False  # HARDCODED SAFETY INVARIANT: ALWAYS FALSE
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False, compare=False)

    def _get_lock(self) -> asyncio.Lock:
        if not hasattr(self, "_lock") or self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def reserve(self) -> None:
        """Atomically reserves authorization before DOM mutation, blocking concurrent runners."""
        async with self._get_lock():
            if self.status != "ACTIVE" or self.is_consumed or self.is_invalidated:
                raise ValueError(
                    f"Filling authorization '{self.auth_id}' has already been consumed or is not in ACTIVE state "
                    f"(status={self.status}, consumed={self.is_consumed}, invalidated={self.is_invalidated})."
                )
            self.status = "IN_PROGRESS"

    async def consume(self) -> None:
        """Atomically marks authorization as fully consumed."""
        async with self._get_lock():
            self.status = "CONSUMED"
            self.is_consumed = True

    async def invalidate(self, reason: str = "") -> None:
        """Atomically invalidates authorization due to error, halt, or unexpected navigation."""
        async with self._get_lock():
            self.status = "INVALIDATED"
            self.is_consumed = True
            self.is_invalidated = True
            self.invalidation_reason = reason

    def validate_active(self, page_url: str) -> tuple[bool, str]:
        """Validates that the authorization is unexpired, unconsumed, active, and origin matches."""
        if self.is_consumed or self.is_invalidated or self.status not in ("ACTIVE", "IN_PROGRESS"):
            reason = self.invalidation_reason or f"status is {self.status}"
            return False, f"Filling authorization has already been consumed or invalidated ({reason})."

        if self.expires_at_utc:
            now_iso = get_utc_now_iso()
            if now_iso > self.expires_at_utc:
                return False, f"Filling authorization expired at {self.expires_at_utc}."

        try:
            current_origin, is_ext = classify_origin(page_url)
        except Exception as e:
            return False, f"Failed to classify current page origin: {e}"

        if current_origin != self.expected_origin:
            return (
                False,
                f"Origin mismatch: authorization bound to '{self.expected_origin}', but page is '{current_origin}'.",
            )

        if is_ext != self.is_external_origin:
            return False, "Origin classification drift detected."

        if self.is_external_origin and not self.external_data_entry_consented:
            return (
                False,
                f"External data-entry consent has not been granted for external origin '{self.expected_origin}'.",
            )

        return True, "Authorization active and valid."

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("_lock", None)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FillingSessionAuthorization:
        clean = dict(data)
        clean.pop("_lock", None)
        return cls(**clean)


@dataclass
class FieldFillResult:
    """Audit record for a single field filling attempt (contains ZERO personal data values)."""

    field_id: str
    dom_selector: str
    element_tag: str
    input_type: str
    status: str  # 'FILLED', 'SKIPPED', 'VALIDATION_FAILED', 'DOM_MISMATCH', 'CONSENT_REQUIRED', 'FAILED'
    verification_matched: bool
    error_message: str | None = None
    action_duration_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FieldFillResult:
        return cls(**data)


@dataclass
class FormFillingLog:
    """Session-level audit record for form filling (redacted, zero plaintext PII)."""

    session_id: str
    snapshot_id: str
    form_values_hash: str
    target_origin: str
    is_external: bool
    started_at_utc: str
    completed_at_utc: str
    total_fields_attempted: int
    successful_fields_count: int
    failed_fields_count: int
    skipped_fields_count: int
    field_results: list[FieldFillResult] = field(default_factory=list)
    abort_reason: str | None = None
    submission_attempted: bool = False  # Always False under Gate 5 invariants

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["field_results"] = [r.to_dict() for r in self.field_results]
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FormFillingLog:
        data_copy = dict(data)
        results = [FieldFillResult.from_dict(r) for r in data_copy.pop("field_results", [])]
        return cls(field_results=results, **data_copy)
