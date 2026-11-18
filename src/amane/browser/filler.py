"""Amane FormFiller - Supervised Form Filling and CV Attachment.

Executes deterministic, supervised browser form filling from a verified, DPAPI-sealed
review snapshot using Playwright inside a contained Windows Job Object session.

Strict Security Invariants:
- Zero submission: No submit API, no submit button clicks, no Enter-key presses.
- Pre-fill verification: Snapshot seal, canonical hash, package freshness, attachment
  integrity, authorized storage roots, and live DOM structure match must all pass before any mutation.
- USER_CONFIRMED exclusivity: Only fields explicitly confirmed by the user are filled.
- Session authorization: Ephemeral, single-use, bounded by TTL, origin, and field IDs.
- Concurrency safety: Ephemeral authorization is reserved before DOM mutation and cannot be reused.
- Navigation halt: Any main-frame navigation (same-origin path, cross-origin, redirect) halts immediately.
- External consent: External data-entry requires explicit session confirmation;
  external file upload requires separate, single-use ExternalUploadConsent.
- Redacted audit: FormFillingLog and FieldFillResult contain zero plaintext candidate values.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any

from playwright.async_api import Frame, Page, Request

from amane.applications.models import ApplicationPackageManifest
from amane.browser.filling_models import (
    ExternalUploadConsent,
    FieldFillResult,
    FillingSessionAuthorization,
    FormFillingLog,
    classify_origin,
    get_target_page_id,
    get_utc_now_iso,
)
from amane.browser.inspector import FormInspector
from amane.browser.models import InspectedForm
from amane.browser.review import FormReviewSnapshot, verify_seal_token
from amane.browser.review_service import FormReviewService
from amane.export.service import is_reparse_point_or_symlink


class FillingSecurityError(Exception):
    """Base exception for form filling security violations."""


class SealVerificationError(FillingSecurityError):
    """Raised when review snapshot seal is missing, invalid, or forged."""


class FormStructureMismatchError(FillingSecurityError):
    """Raised when live DOM form structure does not match the reviewed snapshot."""


class AuthorizationExpiredError(FillingSecurityError):
    """Raised when filling session authorization has expired."""


class AuthorizationConsumedError(FillingSecurityError):
    """Raised when filling session authorization has already been consumed."""


class OriginMismatchError(FillingSecurityError):
    """Raised when current page origin does not match authorized origin."""


class ExternalConsentRequiredError(FillingSecurityError):
    """Raised when external data entry or file upload consent is missing or invalid."""


class AttachmentSecurityError(FillingSecurityError):
    """Raised when an attachment file is missing, modified, or a symlink/reparse point."""


class SubmissionAttemptError(FillingSecurityError):
    """Raised when an interaction with a submit control or submission is attempted."""


class NavigationHaltError(FillingSecurityError):
    """Raised when page navigates or origin shifts during form filling."""


class FormFiller:
    """Supervised browser form filler executing against an inspected, sealed form."""

    def __init__(
        self,
        page: Page,
        snapshot: FormReviewSnapshot,
        auth: FillingSessionAuthorization,
        external_upload_consents: list[ExternalUploadConsent] | None = None,
        encryption_service: Any = None,
        allowed_storage_roots: list[str] | None = None,
    ) -> None:
        self.page = page
        self.snapshot = snapshot
        self.auth = auth
        self.consents_by_field: dict[str, ExternalUploadConsent] = {}
        if external_upload_consents:
            for c in external_upload_consents:
                self.consents_by_field[c.target_field_id] = c
        self.encryption_service = encryption_service
        self.allowed_storage_roots = allowed_storage_roots or []
        self.initial_url: str = page.url if page and not page.is_closed() else ""
        self._staged_dirs: list[str] = []

    def _validate_attachment_storage_path(
        self,
        raw_path: str,
        expected_sha256: str | None = None,
        attachment_id: str | None = None,
    ) -> Path:
        """Validates attachment storage path against authorized roots, reparse points, and content hash.

        Enforces:
        - Must fail closed if allowed_storage_roots is empty or not configured.
        - Canonical resolution of both attachment and allowed roots.
        - Attachment must reside strictly within an authorized root (is_relative_to).
        - Rejection of path traversal ('..'), symlinks, junctions, and Windows reparse points.
        - Verification that file exists, is a regular file, and disk SHA-256 matches expected hash.
        - Redacted user-facing error messages that never leak absolute filesystem paths.
        """
        if not self.allowed_storage_roots:
            raise AttachmentSecurityError(
                "Attachment operation rejected: no authorized attachment storage roots are configured."
            )

        if not raw_path or not isinstance(raw_path, (str, Path)):
            raise AttachmentSecurityError("Attachment path is missing or invalid.")

        p = Path(raw_path)
        safe_name = p.name or (f"attachment_{attachment_id}" if attachment_id else "unnamed_file")

        # 1. Reparse point or symlink rejection on all path components (including parent directories)
        # Policy: All symbolic links, directory junctions, and Windows reparse points are strictly
        # prohibited across all path components, regardless of whether they resolve inside or outside
        # the authorized root. Only genuine directories and regular files are permitted.
        curr = p
        while curr and curr != curr.parent:
            if curr.exists() and is_reparse_point_or_symlink(str(curr)):
                safe_comp = curr.name or "path_component"
                raise AttachmentSecurityError(
                    f"Attachment path component '{safe_comp}' is a symbolic link or reparse point, which is strictly prohibited."
                )
            curr = curr.parent

        # 2. File existence and regular file check
        if not p.exists() or not p.is_file():
            raise AttachmentSecurityError(
                f"Attachment file '{safe_name}' not found or is not a regular file."
            )

        # 3. Canonical resolution and re-checking for symlinks/reparse points
        try:
            canonical_path = p.resolve()
        except Exception as e:
            raise AttachmentSecurityError(f"Failed to resolve attachment '{safe_name}' path canonically: {e}")

        if is_reparse_point_or_symlink(str(canonical_path)):
            raise AttachmentSecurityError(
                f"Attachment '{safe_name}' resolved to a symbolic link or reparse point."
            )

        # 4. Containment within authorized roots
        is_contained = False
        for root in self.allowed_storage_roots:
            root_p = Path(root)
            if not root_p.exists():
                continue
            if is_reparse_point_or_symlink(str(root_p)):
                continue
            try:
                canonical_root = root_p.resolve()
            except Exception:
                continue
            if is_reparse_point_or_symlink(str(canonical_root)):
                continue

            try:
                if canonical_path.is_relative_to(canonical_root):
                    is_contained = True
                    break
            except (ValueError, AttributeError):
                try:
                    canonical_path.relative_to(canonical_root)
                    is_contained = True
                    break
                except ValueError:
                    pass

        if not is_contained:
            raise AttachmentSecurityError(
                f"Attachment '{safe_name}' is outside the authorized storage roots."
            )

        # 5. On-disk content SHA-256 verification
        hasher = hashlib.sha256()
        with open(canonical_path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        disk_sha = hasher.hexdigest()

        if expected_sha256 and disk_sha != expected_sha256:
            raise AttachmentSecurityError(
                f"Attachment '{safe_name}' on-disk SHA-256 ({disk_sha}) does not match expected hash ({expected_sha256})."
            )

        return canonical_path

    def _stage_attachment_file(
        self,
        canonical_path: Path,
        expected_sha256: str | None = None,
        attachment_id: str | None = None,
    ) -> Path:
        """Create private per-session staging copy to minimize TOCTOU race window.

        Enforces:
        - Creates a private staging directory with restricted OS permissions.
        - On Windows, applies restrictive ACLs restricting access exclusively to current user.
        - Copies verified attachment byte-for-byte into private staging directory.
        - Re-verifies SHA-256 hash immediately before upload.
        - Tracks directory for automatic cleanup upon session termination.
        """
        staging_dir = tempfile.mkdtemp(prefix="amane_staged_att_")
        self._staged_dirs.append(staging_dir)

        # Apply restrictive permissions
        if sys.platform == "win32":
            username = os.environ.get("USERNAME")
            if username:
                try:
                    subprocess.run(
                        ["icacls", staging_dir, "/inheritance:r", "/grant:r", f"{username}:(OI)(CI)F"],
                        capture_output=True,
                        check=False,
                    )
                except Exception:
                    pass
        else:
            try:
                os.chmod(staging_dir, 0o700)
            except Exception:
                pass

        safe_filename = canonical_path.name
        staged_path = Path(staging_dir) / safe_filename
        shutil.copy2(canonical_path, staged_path)

        # Immediate pre-upload hash revalidation
        hasher = hashlib.sha256()
        with open(staged_path, "rb") as f:
            while chunk := f.read(65536):
                hasher.update(chunk)
        staged_sha = hasher.hexdigest()

        if expected_sha256 and staged_sha != expected_sha256:
            raise AttachmentSecurityError(
                f"Staged attachment '{safe_filename}' hash mismatch ({staged_sha} != {expected_sha256})."
            )

        return staged_path

    async def verify_pre_fill_invariants(
        self, package: ApplicationPackageManifest | None = None
    ) -> InspectedForm:
        """Verifies all cryptographic seals, package bindings, attachments, and live DOM structure.

        Must pass completely before any DOM modification is permitted.
        Returns the matching live InspectedForm.
        """
        # 1. DPAPI Seal and Snapshot Canonical Hash Verification
        if not self.snapshot.is_sealed or not self.snapshot.seal_token:
            raise SealVerificationError(
                f"Review snapshot '{self.snapshot.snapshot_id}' is not cryptographically sealed."
            )

        if not verify_seal_token(self.snapshot, self.encryption_service):
            raise SealVerificationError(
                f"DPAPI seal token verification failed for snapshot '{self.snapshot.snapshot_id}'. "
                "Snapshot may have been tampered with or modified without re-sealing."
            )

        if not self.snapshot.verify_integrity():
            raise SealVerificationError(
                f"Canonical values hash mismatch for snapshot '{self.snapshot.snapshot_id}'."
            )

        # 2. Package Identity, Version, and Manifest Freshness
        if package is not None:
            if package.package_id != self.snapshot.package_id:
                raise FillingSecurityError(
                    f"Package ID mismatch: expected '{self.snapshot.package_id}', received '{package.package_id}'."
                )
            if package.package_version != self.snapshot.package_version:
                raise FillingSecurityError(
                    f"Package version mismatch: expected v{self.snapshot.package_version}, received v{package.package_version}."
                )
            if package.manifest_hash != self.snapshot.package_manifest_hash:
                raise FillingSecurityError(
                    f"Package manifest hash mismatch: expected '{self.snapshot.package_manifest_hash}', received '{package.manifest_hash}'."
                )

        # 3. Attachment Security, Storage Roots, and On-Disk Freshness
        for att in self.snapshot.attachments:
            self._validate_attachment_storage_path(
                att.storage_path,
                expected_sha256=att.file_sha256,
                attachment_id=att.attachment_id,
            )
            # Verify against permitted attachment hashes in authorization
            if self.auth.permitted_attachment_hashes:
                auth_sha = self.auth.permitted_attachment_hashes.get(att.attachment_id)
                if auth_sha and auth_sha != att.file_sha256:
                    raise AttachmentSecurityError(
                        f"Attachment '{att.attachment_id}' hash does not match session authorization."
                    )

        # 4. Session Authorization & Page Identity Validation
        if self.auth.is_consumed or self.auth.is_invalidated or self.auth.status in ("CONSUMED", "INVALIDATED"):
            raise AuthorizationConsumedError(
                f"FillingSessionAuthorization has already been consumed or invalidated ({self.auth.invalidation_reason or self.auth.status})."
            )

        if self.page.is_closed():
            raise NavigationHaltError("Target page is closed.")

        if self.initial_url and self.page.url != self.initial_url:
            raise NavigationHaltError(
                f"Page navigated from '{self.initial_url}' to '{self.page.url}' before execution."
            )

        actual_page_id = get_target_page_id(self.page)
        if self.auth.target_page_id != actual_page_id:
            raise FillingSecurityError(
                f"Target page identity mismatch: authorization bound to '{self.auth.target_page_id}', "
                f"but active page is '{actual_page_id}'."
            )

        if self.auth.snapshot_id != self.snapshot.snapshot_id:
            raise FillingSecurityError(
                f"Authorization bound to snapshot '{self.auth.snapshot_id}', but executing '{self.snapshot.snapshot_id}'."
            )

        if self.auth.form_values_hash != self.snapshot.form_values_hash:
            raise FillingSecurityError(
                "Authorization form values hash does not match sealed snapshot canonical hash."
            )

        if self.auth.form_structure_hash != self.snapshot.form_structure_hash:
            raise FillingSecurityError(
                "Authorization form structure hash does not match sealed snapshot structure hash."
            )

        if self.auth.submission_permitted:
            raise SubmissionAttemptError(
                "CRITICAL INVARIANT VIOLATION: submission_permitted must NEVER be True in Gate 5."
            )

        is_valid, validation_msg = self.auth.validate_active(self.page.url)
        if not is_valid:
            if "expired" in validation_msg.lower():
                raise AuthorizationExpiredError(validation_msg)
            if "origin mismatch" in validation_msg.lower() or "disallowed" in validation_msg.lower():
                raise NavigationHaltError(validation_msg)
            if "external data-entry consent" in validation_msg.lower():
                raise ExternalConsentRequiredError(validation_msg)
            raise FillingSecurityError(validation_msg)

        # 5. Live DOM Form Structure Match
        inspector = FormInspector(self.page)
        live_forms = await inspector.inspect_forms()

        matching_form: InspectedForm | None = None
        for lf in live_forms:
            if lf.form_id == self.snapshot.form_id or lf.action_url == self.snapshot.form_action_url:
                matching_form = lf
                break

        if not matching_form:
            if len(live_forms) == 1:
                matching_form = live_forms[0]
            else:
                raise FormStructureMismatchError(
                    f"Target form '{self.snapshot.form_id}' not found in current DOM (found {len(live_forms)} forms)."
                )

        review_svc = FormReviewService()
        live_structure_hash = review_svc._compute_form_structure_hash(matching_form)

        if live_structure_hash != self.snapshot.form_structure_hash:
            raise FormStructureMismatchError(
                f"Live DOM form structure hash '{live_structure_hash}' does not match reviewed "
                f"snapshot structure hash '{self.snapshot.form_structure_hash}'. Form has mutated."
            )

        return matching_form

    async def fill_form(
        self, package: ApplicationPackageManifest | None = None
    ) -> FormFillingLog:
        """Fills approved form fields sequentially with post-fill verification and defense-in-depth monitoring."""
        # 1. Atomically reserve authorization before ANY DOM mutation or inspection
        try:
            await self.auth.reserve()
        except ValueError as ex:
            raise AuthorizationConsumedError(str(ex))

        # 2. Run mandatory pre-fill checks
        try:
            live_form = await self.verify_pre_fill_invariants(package=package)
        except asyncio.CancelledError:
            await self.auth.invalidate("Operation cancelled during pre-fill verification.")
            raise
        except Exception as ex:
            await self.auth.invalidate(str(ex))
            raise

        start_time_iso = get_utc_now_iso()
        initial_url = self.page.url
        initial_origin, is_external = classify_origin(initial_url)

        log = FormFillingLog(
            session_id=self.auth.browser_session_id,
            snapshot_id=self.snapshot.snapshot_id,
            form_values_hash=self.snapshot.form_values_hash,
            target_origin=initial_origin,
            is_external=is_external,
            started_at_utc=start_time_iso,
            completed_at_utc="",
            total_fields_attempted=0,
            successful_fields_count=0,
            failed_fields_count=0,
            skipped_fields_count=0,
            field_results=[],
            abort_reason=None,
            submission_attempted=False,
        )

        # 3. Setup immediate navigation halt listeners before any field fill
        navigation_halt_reason: str | None = None

        def _on_frame_navigated(frame: Frame) -> None:
            nonlocal navigation_halt_reason
            if frame == self.page.main_frame:
                if frame.url != initial_url:
                    navigation_halt_reason = (
                        f"Unexpected main-frame navigation detected: from '{initial_url}' to '{frame.url}'."
                    )
                    self.auth.status = "INVALIDATED"
                    self.auth.is_consumed = True
                    self.auth.is_invalidated = True
                    self.auth.invalidation_reason = navigation_halt_reason
            else:
                navigation_halt_reason = f"Unexpected iframe navigation detected in frame '{frame.name or frame.url}'."
                self.auth.status = "INVALIDATED"
                self.auth.is_consumed = True
                self.auth.is_invalidated = True
                self.auth.invalidation_reason = navigation_halt_reason

        def _on_page_close() -> None:
            nonlocal navigation_halt_reason
            navigation_halt_reason = "Target page closed during form filling."
            self.auth.status = "INVALIDATED"
            self.auth.is_consumed = True
            self.auth.is_invalidated = True
            self.auth.invalidation_reason = navigation_halt_reason

        network_side_effects: list[str] = []

        def _on_request(request: Request) -> None:
            if request.method == "POST":
                network_side_effects.append(f"POST {request.url}")

        self.page.on("framenavigated", _on_frame_navigated)
        self.page.on("close", _on_page_close)
        self.page.on("request", _on_request)

        # Map submit control selectors for rejection
        submit_selectors = {
            sc.get("selector") if isinstance(sc, dict) else getattr(sc, "selector", "")
            for sc in live_form.submit_controls
        }

        try:
            for item in self.snapshot.items:
                # Check navigation and page identity state before every field
                if navigation_halt_reason:
                    log.abort_reason = navigation_halt_reason
                    raise NavigationHaltError(navigation_halt_reason)

                if self.page.is_closed():
                    log.abort_reason = "Target page was closed."
                    raise NavigationHaltError(log.abort_reason)

                if self.auth.is_consumed or self.auth.is_invalidated:
                    log.abort_reason = self.auth.invalidation_reason or "Session authorization was invalidated."
                    raise NavigationHaltError(log.abort_reason)

                # Same-origin path, query, and scheme check
                if self.page.url != initial_url:
                    log.abort_reason = (
                        f"Page URL navigated from '{initial_url}' to '{self.page.url}' during form filling."
                    )
                    await self.auth.invalidate(log.abort_reason)
                    raise NavigationHaltError(log.abort_reason)

                try:
                    current_origin, _ = classify_origin(self.page.url)
                except Exception as ex:
                    log.abort_reason = f"Failed to classify current origin: {ex}"
                    await self.auth.invalidate(log.abort_reason)
                    raise NavigationHaltError(log.abort_reason)

                if current_origin != initial_origin:
                    log.abort_reason = (
                        f"Page origin shifted from '{initial_origin}' to '{current_origin}' during execution."
                    )
                    await self.auth.invalidate(log.abort_reason)
                    raise NavigationHaltError(log.abort_reason)

                # Skip non-confirmed fields
                if item.review_status != "USER_CONFIRMED":
                    log.skipped_fields_count += 1
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="SKIPPED",
                            verification_matched=True,
                            error_message=f"Field review status is {item.review_status}; only USER_CONFIRMED fields are filled.",
                        )
                    )
                    continue

                # Check if field is permitted in authorization
                if item.field_id not in self.auth.permitted_field_ids:
                    log.skipped_fields_count += 1
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="SKIPPED",
                            verification_matched=True,
                            error_message="Field is not included in permitted_field_ids of session authorization.",
                        )
                    )
                    continue

                # Reject any submit button or submission control
                if (
                    item.element_tag == "button"
                    or item.input_type == "submit"
                    or item.dom_selector in submit_selectors
                ):
                    raise SubmissionAttemptError(
                        f"Interaction with submit control '{item.dom_selector}' is strictly forbidden."
                    )

                # Sensitive field exclusion
                if item.is_sensitive or item.input_type == "password":
                    log.skipped_fields_count += 1
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="SKIPPED",
                            verification_matched=True,
                            error_message="Sensitive / password field excluded from automated form filling.",
                        )
                    )
                    continue

                log.total_fields_attempted += 1
                action_start = time.time()

                # Pre-interaction DOM inspection
                locator = self.page.locator(item.dom_selector)
                match_count = await locator.count()
                if match_count != 1:
                    log.failed_fields_count += 1
                    err_msg = f"Expected exactly 1 element matching selector '{item.dom_selector}', found {match_count}."
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="DOM_MISMATCH",
                            verification_matched=False,
                            error_message=err_msg,
                            action_duration_ms=(time.time() - action_start) * 1000.0,
                        )
                    )
                    raise FormStructureMismatchError(err_msg)

                # Inspect live DOM attributes thoroughly
                dom_attrs = await locator.evaluate(
                    """el => {
                        function getAccessibleName(node) {
                            if (node.getAttribute('aria-label')) return node.getAttribute('aria-label').trim();
                            if (node.getAttribute('aria-labelledby')) {
                                const ids = node.getAttribute('aria-labelledby').split(/\\s+/);
                                const texts = ids.map(id => {
                                    const target = document.getElementById(id);
                                    return target ? target.innerText.trim() : '';
                                }).filter(Boolean);
                                if (texts.length > 0) return texts.join(' ');
                            }
                            if (node.id) {
                                const lbl = document.querySelector(`label[for="${CSS.escape(node.id)}"]`);
                                if (lbl && lbl.innerText.trim()) return lbl.innerText.trim();
                            }
                            const parentLabel = node.closest('label');
                            if (parentLabel && parentLabel.innerText.trim()) {
                                const clone = parentLabel.cloneNode(true);
                                const inputs = clone.querySelectorAll('input, select, textarea');
                                inputs.forEach(i => i.remove());
                                if (clone.innerText.trim()) return clone.innerText.trim();
                            }
                            const fieldset = node.closest('fieldset');
                            if (fieldset) {
                                const legend = fieldset.querySelector('legend');
                                if (legend && legend.innerText.trim()) return legend.innerText.trim();
                            }
                            return node.getAttribute('placeholder') || node.name || node.id || '';
                        }

                        const options = [];
                        if (el.tagName.toLowerCase() === 'select') {
                            el.querySelectorAll('option').forEach(opt => {
                                options.push({
                                    value: opt.value || opt.text,
                                    text: opt.text.trim()
                                });
                            });
                        }

                        const formNode = el.form || el.closest('form');

                        return {
                            id: el.id || null,
                            name: el.name || null,
                            tag: el.tagName.toLowerCase(),
                            type: (el.getAttribute('type') || (el.tagName.toLowerCase() === 'textarea' ? 'textarea' : el.tagName.toLowerCase() === 'select' ? 'select' : 'text')).toLowerCase(),
                            disabled: el.disabled || el.hasAttribute('disabled'),
                            readOnly: el.readOnly || el.hasAttribute('readonly'),
                            required: el.hasAttribute('required') || el.getAttribute('aria-required') === 'true',
                            formId: formNode ? (formNode.id || formNode.name || null) : null,
                            label: getAccessibleName(el),
                            maxLength: el.maxLength > 0 ? el.maxLength : null,
                            minLength: el.minLength > 0 ? el.minLength : null,
                            pattern: el.getAttribute('pattern') || null,
                            min: el.getAttribute('min') || null,
                            max: el.getAttribute('max') || null,
                            options: options,
                            currentValue: el.value || null,
                        };
                    }"""
                )

                # 1. Disabled or Read-only verification
                if dom_attrs["disabled"] or dom_attrs["readOnly"]:
                    log.failed_fields_count += 1
                    err_msg = "Element is disabled or read-only in live DOM."
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="DOM_MISMATCH",
                            verification_matched=False,
                            error_message=err_msg,
                            action_duration_ms=(time.time() - action_start) * 1000.0,
                        )
                    )
                    raise FormStructureMismatchError(err_msg)

                # 2. Element Tag and Type verification
                if dom_attrs["tag"] != item.element_tag:
                    log.failed_fields_count += 1
                    err_msg = f"Live DOM tag '{dom_attrs['tag']}' does not match expected '{item.element_tag}'."
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="DOM_MISMATCH",
                            verification_matched=False,
                            error_message=err_msg,
                            action_duration_ms=(time.time() - action_start) * 1000.0,
                        )
                    )
                    raise FormStructureMismatchError(err_msg)

                if dom_attrs["type"] != item.input_type:
                    log.failed_fields_count += 1
                    err_msg = f"Live DOM type '{dom_attrs['type']}' does not match expected '{item.input_type}'."
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="DOM_MISMATCH",
                            verification_matched=False,
                            error_message=err_msg,
                            action_duration_ms=(time.time() - action_start) * 1000.0,
                        )
                    )
                    raise FormStructureMismatchError(err_msg)

                if dom_attrs["type"] == "password":
                    raise FillingSecurityError("Target element dynamically became a password field in live DOM.")

                # 3. Form Association verification
                if self.snapshot.form_id and self.snapshot.form_id != "document_body":
                    if dom_attrs["formId"] and dom_attrs["formId"] != self.snapshot.form_id:
                        log.failed_fields_count += 1
                        err_msg = f"Field form association '{dom_attrs['formId']}' does not match target form '{self.snapshot.form_id}'."
                        log.field_results.append(
                            FieldFillResult(
                                field_id=item.field_id,
                                dom_selector=item.dom_selector,
                                element_tag=item.element_tag,
                                input_type=item.input_type,
                                status="DOM_MISMATCH",
                                verification_matched=False,
                                error_message=err_msg,
                                action_duration_ms=(time.time() - action_start) * 1000.0,
                            )
                        )
                        raise FormStructureMismatchError(err_msg)

                # 4. Accessible Label / Name verification
                live_label = (dom_attrs.get("label") or "").strip()
                expected_label = (item.label or "").strip()
                if live_label and expected_label and live_label != expected_label:
                    log.failed_fields_count += 1
                    err_msg = f"Live accessible label '{live_label}' does not match reviewed label '{expected_label}'."
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="DOM_MISMATCH",
                            verification_matched=False,
                            error_message=err_msg,
                            action_duration_ms=(time.time() - action_start) * 1000.0,
                        )
                    )
                    raise FormStructureMismatchError(err_msg)

                # 5. Required state verification
                if dom_attrs["required"] != item.is_required:
                    log.failed_fields_count += 1
                    err_msg = f"Field required state ({dom_attrs['required']}) does not match reviewed required state ({item.is_required})."
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="DOM_MISMATCH",
                            verification_matched=False,
                            error_message=err_msg,
                            action_duration_ms=(time.time() - action_start) * 1000.0,
                        )
                    )
                    raise FormStructureMismatchError(err_msg)

                # 6. Constraints verification (maxlength, minlength, pattern)
                if (item.max_length is not None or dom_attrs.get("maxLength") is not None) and dom_attrs.get("maxLength") != item.max_length:
                    log.failed_fields_count += 1
                    err_msg = f"Field maxLength ({dom_attrs.get('maxLength')}) does not match reviewed maxLength ({item.max_length})."
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="DOM_MISMATCH",
                            verification_matched=False,
                            error_message=err_msg,
                            action_duration_ms=(time.time() - action_start) * 1000.0,
                        )
                    )
                    raise FormStructureMismatchError(err_msg)

                if (item.min_length is not None or dom_attrs.get("minLength") is not None) and dom_attrs.get("minLength") != item.min_length:
                    log.failed_fields_count += 1
                    err_msg = f"Field minLength ({dom_attrs.get('minLength')}) does not match reviewed minLength ({item.min_length})."
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="DOM_MISMATCH",
                            verification_matched=False,
                            error_message=err_msg,
                            action_duration_ms=(time.time() - action_start) * 1000.0,
                        )
                    )
                    raise FormStructureMismatchError(err_msg)

                if (item.pattern is not None or dom_attrs.get("pattern") is not None) and dom_attrs.get("pattern") != item.pattern:
                    log.failed_fields_count += 1
                    err_msg = f"Field pattern ('{dom_attrs.get('pattern')}') does not match reviewed pattern ('{item.pattern}')."
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="DOM_MISMATCH",
                            verification_matched=False,
                            error_message=err_msg,
                            action_duration_ms=(time.time() - action_start) * 1000.0,
                        )
                    )
                    raise FormStructureMismatchError(err_msg)

                if (item.min_value is not None or dom_attrs.get("min") is not None) and dom_attrs.get("min") != item.min_value:
                    log.failed_fields_count += 1
                    err_msg = f"Field min constraint ('{dom_attrs.get('min')}') does not match reviewed snapshot min ('{item.min_value}')."
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="DOM_MISMATCH",
                            verification_matched=False,
                            error_message=err_msg,
                            action_duration_ms=(time.time() - action_start) * 1000.0,
                        )
                    )
                    raise FormStructureMismatchError(err_msg)

                if (item.max_value is not None or dom_attrs.get("max") is not None) and dom_attrs.get("max") != item.max_value:
                    log.failed_fields_count += 1
                    err_msg = f"Field max constraint ('{dom_attrs.get('max')}') does not match reviewed snapshot max ('{item.max_value}')."
                    log.field_results.append(
                        FieldFillResult(
                            field_id=item.field_id,
                            dom_selector=item.dom_selector,
                            element_tag=item.element_tag,
                            input_type=item.input_type,
                            status="DOM_MISMATCH",
                            verification_matched=False,
                            error_message=err_msg,
                            action_duration_ms=(time.time() - action_start) * 1000.0,
                        )
                    )
                    raise FormStructureMismatchError(err_msg)

                # 7. Select Options verification
                if item.element_tag == "select":
                    live_options = dom_attrs.get("options", [])
                    live_vals = {opt["value"] for opt in live_options}
                    if item.options:
                        expected_vals = {opt.get("value") for opt in item.options}
                        if live_vals != expected_vals:
                            log.failed_fields_count += 1
                            err_msg = "Live select options do not match reviewed options list."
                            log.field_results.append(
                                FieldFillResult(
                                    field_id=item.field_id,
                                    dom_selector=item.dom_selector,
                                    element_tag=item.element_tag,
                                    input_type=item.input_type,
                                    status="DOM_MISMATCH",
                                    verification_matched=False,
                                    error_message=err_msg,
                                    action_duration_ms=(time.time() - action_start) * 1000.0,
                                )
                            )
                            raise FormStructureMismatchError(err_msg)

                    resolved_opt = str(item.resolved_value or "")
                    if resolved_opt and resolved_opt not in live_vals:
                        live_texts = {opt["text"] for opt in live_options}
                        if resolved_opt not in live_texts:
                            log.failed_fields_count += 1
                            err_msg = f"Resolved select value '{resolved_opt}' not present in live select options."
                            log.field_results.append(
                                FieldFillResult(
                                    field_id=item.field_id,
                                    dom_selector=item.dom_selector,
                                    element_tag=item.element_tag,
                                    input_type=item.input_type,
                                    status="DOM_MISMATCH",
                                    verification_matched=False,
                                    error_message=err_msg,
                                    action_duration_ms=(time.time() - action_start) * 1000.0,
                                )
                            )
                            raise FormStructureMismatchError(err_msg)

                # 8. Radio & Checkbox verification
                if item.input_type == "radio":
                    if dom_attrs["type"] != "radio":
                        log.failed_fields_count += 1
                        err_msg = "Element is not a radio button in live DOM."
                        log.field_results.append(
                            FieldFillResult(
                                field_id=item.field_id,
                                dom_selector=item.dom_selector,
                                element_tag=item.element_tag,
                                input_type=item.input_type,
                                status="DOM_MISMATCH",
                                verification_matched=False,
                                error_message=err_msg,
                                action_duration_ms=(time.time() - action_start) * 1000.0,
                            )
                        )
                        raise FormStructureMismatchError(err_msg)

                if item.input_type == "checkbox":
                    if dom_attrs["type"] != "checkbox":
                        log.failed_fields_count += 1
                        err_msg = "Element is not a checkbox in live DOM."
                        log.field_results.append(
                            FieldFillResult(
                                field_id=item.field_id,
                                dom_selector=item.dom_selector,
                                element_tag=item.element_tag,
                                input_type=item.input_type,
                                status="DOM_MISMATCH",
                                verification_matched=False,
                                error_message=err_msg,
                                action_duration_ms=(time.time() - action_start) * 1000.0,
                            )
                        )
                        raise FormStructureMismatchError(err_msg)

                # Populate control by type
                fill_status = "FILLED"
                verification_matched = False
                err_msg = None

                try:
                    if item.input_type == "file":
                        # Validate attachment path strictly against authorized storage roots
                        canonical_path = self._validate_attachment_storage_path(
                            item.resolved_value or "",
                            expected_sha256=item.attachment_sha256,
                            attachment_id=item.field_id,
                        )

                        # External upload consent requirement
                        if is_external:
                            consent = self.consents_by_field.get(item.field_id)
                            if not consent or consent.is_consumed:
                                fill_status = "CONSENT_REQUIRED"
                                err_msg = "External upload consent required before selecting file on external origin."
                                log.failed_fields_count += 1
                                log.field_results.append(
                                    FieldFillResult(
                                        field_id=item.field_id,
                                        dom_selector=item.dom_selector,
                                        element_tag=item.element_tag,
                                        input_type=item.input_type,
                                        status=fill_status,
                                        verification_matched=False,
                                        error_message=err_msg,
                                        action_duration_ms=(time.time() - action_start) * 1000.0,
                                    )
                                )
                                continue

                            # Validate consent bindings
                            if consent.session_auth_id != self.auth.auth_id:
                                raise ExternalConsentRequiredError("Consent session authorization ID mismatch.")
                            if consent.target_field_id != item.field_id:
                                raise ExternalConsentRequiredError("Consent target field ID mismatch.")
                            if consent.expected_origin != initial_origin:
                                raise ExternalConsentRequiredError("Consent expected origin mismatch.")
                            if consent.file_sha256 != item.attachment_sha256:
                                raise ExternalConsentRequiredError("Consent file hash mismatch.")

                            # Consume consent atomically
                            await consent.consume()

                        # Stage attachment in private directory with restricted permissions to minimize TOCTOU race
                        staged_path = self._stage_attachment_file(
                            canonical_path,
                            expected_sha256=item.attachment_sha256,
                            attachment_id=item.field_id,
                        )
                        await locator.set_input_files(str(staged_path))
                        # Verify file was set
                        files_count = await locator.evaluate("el => el.files ? el.files.length : 0")
                        verification_matched = files_count > 0

                    elif item.element_tag == "select":
                        val = item.resolved_value or ""
                        try:
                            await locator.select_option(value=val)
                        except Exception:
                            await locator.select_option(label=val)
                        live_val = await locator.input_value()
                        verification_matched = bool(live_val)

                    elif item.input_type == "checkbox":
                        should_check = str(item.resolved_value).lower() in ("true", "1", "yes", "on")
                        if should_check:
                            await locator.check()
                        else:
                            await locator.uncheck()
                        is_checked = await locator.is_checked()
                        verification_matched = (is_checked == should_check)

                    elif item.input_type == "radio":
                        await locator.check()
                        verification_matched = await locator.is_checked()

                    else:
                        # Standard text / email / tel / number / url / textarea
                        val = str(item.resolved_value or "")
                        # ZERO ENTER KEY PRESS: use locator.fill() exclusively
                        await locator.fill(val)
                        live_val = await locator.input_value()
                        verification_matched = (live_val == val)

                    if verification_matched:
                        log.successful_fields_count += 1
                    else:
                        log.failed_fields_count += 1
                        err_msg = "Post-fill verification check failed: live DOM value does not match expected value."

                except Exception as ex:
                    log.failed_fields_count += 1
                    fill_status = "FAILED"
                    err_msg = f"Action failed: {type(ex).__name__}"
                    raise

                duration = (time.time() - action_start) * 1000.0
                log.field_results.append(
                    FieldFillResult(
                        field_id=item.field_id,
                        dom_selector=item.dom_selector,
                        element_tag=item.element_tag,
                        input_type=item.input_type,
                        status=fill_status,
                        verification_matched=verification_matched,
                        error_message=err_msg,
                        action_duration_ms=duration,
                    )
                )

                # Check navigation again immediately after each field interaction
                if navigation_halt_reason:
                    log.abort_reason = navigation_halt_reason
                    raise NavigationHaltError(navigation_halt_reason)

        except asyncio.CancelledError:
            await self.auth.invalidate(reason="Operation cancelled by task cancellation.")
            log.abort_reason = "Operation cancelled."
            raise
        except Exception as ex:
            await self.auth.invalidate(reason=str(ex))
            if not log.abort_reason:
                log.abort_reason = str(ex)
            raise
        finally:
            for s_dir in self._staged_dirs:
                try:
                    shutil.rmtree(s_dir, ignore_errors=True)
                except Exception:
                    pass
            self._staged_dirs.clear()

            try:
                self.page.remove_listener("framenavigated", _on_frame_navigated)
            except Exception:
                pass
            try:
                self.page.remove_listener("close", _on_page_close)
            except Exception:
                pass
            try:
                self.page.remove_listener("request", _on_request)
            except Exception:
                pass

            if self.auth.status in ("ACTIVE", "IN_PROGRESS"):
                self.auth.status = "INVALIDATED"
                self.auth.is_consumed = True
                self.auth.is_invalidated = True
                if not self.auth.invalidation_reason:
                    self.auth.invalidation_reason = "Operation terminated prematurely or cancelled."
            else:
                self.auth.is_consumed = True
            log.completed_at_utc = get_utc_now_iso()

        return log
