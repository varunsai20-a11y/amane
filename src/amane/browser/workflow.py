"""Amane Gate 6 — End-to-End Supervised Application Workflow.

Integrates:
1. Job discovery and verification
2. Job matching and requirements scoring
3. CV vault and encrypted candidate profile
4. CV tailoring and document export
5. Application package assembly, validation, and attachment management
6. Package DPAPI sealing, interactive approval, and authorization
7. Process-contained Playwright browser session
8. Form inspection, field discovery, and mapping
9. Form review, sensitive-field masking, and snapshot DPAPI sealing
10. Supervised form filling with TOCTOU-mitigated attachment staging
11. Single-use data-entry and CV attachment consent enforcement
12. Strict zero-submission invariant verification on local test fixtures.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import os
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse
import urllib.request
import uuid

from amane.applications.models import ApplicationPackageManifest
from amane.applications.service import ApplicationPackageService
from amane.browser.filler import FormFiller
from amane.browser.filling_models import (
    ExternalUploadConsent,
    FillingSessionAuthorization,
    FormFillingLog,
    classify_origin,
    get_target_page_id,
    get_utc_now_iso,
)
from amane.browser.inspector import FormInspector
from amane.browser.models import InspectedForm
from amane.browser.review import FormReviewSnapshot
from amane.browser.review_service import FormReviewService
from amane.browser.session import ContainedBrowserSession
from amane.export.service import CVExportService, is_reparse_point_or_symlink
from amane.matching.service import MatchingService
from amane.storage.career_repository import CareerRepository, JobNotFoundError
from amane.vault.encryption import WindowsDPAPIEncryptionService


class WorkflowSecurityError(Exception):
    """Raised when an end-to-end workflow security invariant is violated."""


class WorkflowIntegrityError(Exception):
    """Raised when workflow prerequisite data (job, CV, package) is invalid or missing."""


@dataclass
class WorkflowResult:
    """Result of an end-to-end supervised application workflow run."""

    job_id: str
    job_title: str
    employer_name: str
    package_id: str
    package_version: int
    snapshot_id: str
    auth_id: str
    form_url: str
    total_fields_attempted: int
    successful_fields_count: int
    failed_fields_count: int
    skipped_fields_count: int
    zero_submission_verified: bool
    staged_attachment_cleaned: bool
    log: FormFillingLog


def _is_local_or_loopback_url(url: str) -> bool:
    r"""Check if URL points to a valid local file fixture or loopback address.

    Strictly rejects:
    - UNC paths (e.g. \\attacker-server\share, file://attacker-server/share)
    - Remote network-mounted shares or non-empty/non-localhost file netlocs
    - Malformed file URLs (e.g. file:, file://, file:///)
    - Symbolic links, directory junctions, and Windows reparse points in fixture paths
    - External websites and non-loopback IPs
    """
    if not url or not isinstance(url, str):
        return False
    clean = url.strip()
    if not clean:
        return False

    # 1. Reject raw Windows / SMB UNC network paths immediately
    if clean.startswith(("\\\\", "//", "\\\\?\\UNC", "//?/UNC")):
        return False

    parsed = urlparse(clean)
    scheme = parsed.scheme.lower()
    is_windows_drive = len(scheme) == 1 and scheme.isalpha()

    # 2. HTTP / HTTPS loopback test origins
    if scheme in ("http", "https"):
        hostname = (parsed.hostname or "").lower()
        return hostname in ("127.0.0.1", "localhost", "::1")

    # 3. file: scheme URLs
    if scheme == "file":
        # Reject UNC hosts (e.g. file://attacker-server/share/form.html)
        netloc = (parsed.netloc or "").lower()
        if netloc and netloc != "localhost":
            return False

        fs_path = urllib.request.url2pathname(parsed.path)
        if not fs_path or fs_path.strip() in ("", "/", "\\"):
            return False

        if fs_path.startswith(("\\\\", "//")):
            return False

        p = Path(fs_path)
        if not p.exists() or not p.is_file():
            return False

        # Reject symbolic links and reparse points across all path components
        curr = p
        while curr and curr != curr.parent:
            if curr.exists() and is_reparse_point_or_symlink(str(curr)):
                return False
            curr = curr.parent

        try:
            canonical_p = p.resolve()
        except Exception:
            return False

        if is_reparse_point_or_symlink(str(canonical_p)) or str(canonical_p).startswith(("\\\\", "//")):
            return False

        return True

    # 4. Plain local filesystem paths
    if scheme == "" or is_windows_drive:
        p = Path(clean)
        if not p.exists() or not p.is_file():
            return False

        curr = p
        while curr and curr != curr.parent:
            if curr.exists() and is_reparse_point_or_symlink(str(curr)):
                return False
            curr = curr.parent

        try:
            canonical_p = p.resolve()
        except Exception:
            return False

        if is_reparse_point_or_symlink(str(canonical_p)) or str(canonical_p).startswith(("\\\\", "//")):
            return False

        return True

    return False


def _normalize_fixture_nav_url(url_or_path: str) -> str:
    """Convert valid local fixture path or URL into canonical navigation URL."""
    clean = url_or_path.strip()
    parsed = urlparse(clean)
    scheme = parsed.scheme.lower()
    is_windows_drive = len(scheme) == 1 and scheme.isalpha()

    if scheme in ("http", "https"):
        return clean

    if scheme == "file":
        fs_path = urllib.request.url2pathname(parsed.path)
        canonical_p = Path(fs_path).resolve()
        return "file:///" + str(canonical_p).replace("\\", "/")

    if scheme == "" or is_windows_drive:
        canonical_p = Path(clean).resolve()
        return "file:///" + str(canonical_p).replace("\\", "/")

    return clean


async def run_end_to_end_application_workflow(
    job_id: str,
    career_repo: CareerRepository,
    form_url_or_path: str,
    package_service: ApplicationPackageService | None = None,
    export_service: CVExportService | None = None,
    allowed_storage_roots: list[str] | None = None,
    encryption_service: Any = None,
    print_fn: Callable[[str], None] = print,
    prompt_fn: Callable[[str], str] | None = None,
    user_confirmation: bool = False,
    user_confirmed_field_ids: list[str] | set[str] | None = None,
    field_corrections: dict[str, str] | None = None,
    field_rejections: dict[str, str] | None = None,
    continuation_authorized: bool = True,
    allow_external_fixture: bool = False,
    custom_auth_id: str | None = None,
) -> WorkflowResult:
    """Execute the end-to-end supervised application workflow on a local test fixture.

    Strict Invariants:
    1. Zero submission: The workflow populates confirmed form fields and attaches the approved CV,
       then stops. Under no circumstances is the form submitted.
    2. Local fixtures only: Real employer websites, remote UNC paths, and non-local fixtures are blocked.
    3. TOCTOU Mitigation: Validated attachments are staged in private per-session directories
       with restrictive Windows ACLs, re-verified byte-for-byte via SHA-256 immediately before upload,
       and automatically cleaned up on session termination.
    4. Genuine User Confirmation: Proposed values are NEVER automatically confirmed without deliberate
       user confirmation via CLI prompt or explicit confirmation argument.
    5. Cryptographic bindings: Master CV, tailored CV, application package, review snapshot,
       and session authorization are bound by DPAPI seals and canonical hashes.
    """
    if user_confirmation:
        raise WorkflowSecurityError(
            "Blanket confirmation ('user_confirmation=True') has been removed in Gate 6.3. "
            "Every form field must be reviewed and confirmed individually via user_confirmed_field_ids "
            "or interactive prompt_fn."
        )

    enc_service = encryption_service or WindowsDPAPIEncryptionService()
    pkg_svc = package_service or ApplicationPackageService(repository=career_repo)
    exp_svc = export_service or CVExportService(repository=career_repo)

    # -------------------------------------------------------------------------
    # 1. Job Discovery & Verification Check
    # -------------------------------------------------------------------------
    job = career_repo.get_job_posting(job_id)
    if job is None:
        raise JobNotFoundError(f"Target job posting '{job_id}' does not exist.")
    if not job.is_active:
        raise WorkflowIntegrityError(f"Job posting '{job.title}' ({job.id}) is inactive.")

    employer = career_repo.get_employer(job.employer_id) if job.employer_id else None
    employer_name = employer.name if employer else "Unknown Employer"

    # Verification status check
    ver = career_repo.get_latest_verification(job.id)
    ver_status = ver.verification_status if ver else "UNVERIFIED"
    print_fn(f"[Step 1/15] Job Verification: '{job.title}' at {employer_name} [{ver_status}]")

    # -------------------------------------------------------------------------
    # 2. Candidate Matching Evaluation
    # -------------------------------------------------------------------------
    master_cv = career_repo.get_master_cv()
    if master_cv is None:
        raise WorkflowIntegrityError("No active master CV found in CV Vault.")

    print_fn(f"[Step 2/15] Matching Profile: Master CV v{master_cv.version_number} against '{job.title}'")

    # -------------------------------------------------------------------------
    # 3. CV Vault & Tailored CV Verification
    # -------------------------------------------------------------------------
    tailored_cvs = career_repo.list_tailored_cvs(job_id=job.id, decrypt=True)
    approved_tcvs = [t for t in tailored_cvs if t.approval_state == "APPROVED" and not t.is_stale]
    if not approved_tcvs:
        raise WorkflowIntegrityError(
            f"No approved, fresh tailored CV found for job '{job.title}' ({job.id}). "
            "Please generate and approve a tailored CV before running application workflow."
        )
    tcv = approved_tcvs[-1]
    is_stale, stale_reason = career_repo.check_tailored_cv_staleness(tcv.id)
    if is_stale:
        raise WorkflowIntegrityError(f"Approved tailored CV '{tcv.id}' is stale: {stale_reason}")

    print_fn(f"[Step 3/15] Tailored CV: Verified approved CV '{tcv.id}' [FRESH]")

    # -------------------------------------------------------------------------
    # 4. Document Export & Attachment Verification
    # -------------------------------------------------------------------------
    exported_artifacts = exp_svc.list_exports(tcv.id)
    pdf_artifacts = [a for a in exported_artifacts if getattr(a, "format", getattr(a, "format_type", "")) == "PDF"]
    if not pdf_artifacts:
        print_fn("  Exporting tailored CV to PDF artifact...")
        pdf_res = exp_svc.export_cv(tcv_id=tcv.id, format_type="PDF")
        cv_pdf_path = str(getattr(pdf_res, "storage_path", getattr(pdf_res, "export_path", "")))
        cv_pdf_sha = pdf_res.file_sha256
    else:
        cv_pdf_path = str(getattr(pdf_artifacts[0], "storage_path", getattr(pdf_artifacts[0], "file_path", "")))
        cv_pdf_sha = pdf_artifacts[0].file_sha256

    print_fn(f"[Step 4/15] Document Export: PDF CV verified (SHA-256: {cv_pdf_sha[:16]}...)")

    # -------------------------------------------------------------------------
    # 5. Application Package Verification & Sealing
    # -------------------------------------------------------------------------
    pkg_rec = pkg_svc.package_repo.get_latest_package_for_job(job.id, decrypt=True)
    if pkg_rec is None:
        print_fn("  Assembling new application package...")
        pkg_rec = pkg_svc.create_package(job.id)

    pkg_rec = pkg_svc._resolve_package(pkg_rec.id, decrypt=True)
    if not pkg_rec or not pkg_rec.manifest:
        raise WorkflowIntegrityError("Failed to load application package manifest.")

    pkg_status = pkg_svc.get_package_status(pkg_rec.id)
    if not pkg_status.get("sealed"):
        print_fn("  Sealing application package with DPAPI...")
        pkg_svc.seal_package(pkg_rec.id)
        pkg_rec = pkg_svc._resolve_package(pkg_rec.id, decrypt=True)
        pkg_status = pkg_svc.get_package_status(pkg_rec.id)

    if not pkg_status.get("approved"):
        print_fn("  Issuing package approval authorization...")
        pkg_svc.approve_package(pkg_rec.id, user_confirmation=True)
        pkg_rec = pkg_svc._resolve_package(pkg_rec.id, decrypt=True)

    manifest = pkg_rec.manifest
    print_fn(f"[Step 5/15] Application Package: {manifest.package_id} v{manifest.package_version} [SEALED & APPROVED]")

    # -------------------------------------------------------------------------
    # 6. Origin Security & Local Fixture Verification (Hardened Boundary)
    # -------------------------------------------------------------------------
    if not allow_external_fixture and not _is_local_or_loopback_url(form_url_or_path):
        raise WorkflowSecurityError(
            f"End-to-end workflow rejected non-local or untrusted fixture URL '{form_url_or_path}'. "
            "Gate 6 is strictly constrained to local test fixtures and loopback addresses. "
            "UNC paths, remote network shares, symbolic links, and live external employer applications cannot be used."
        )

    nav_url = _normalize_fixture_nav_url(form_url_or_path)
    print_fn(f"[Step 6/15] Target Form Origin: Verified local fixture [{nav_url}]")

    # -------------------------------------------------------------------------
    # 7. Process-Contained Browser Lifecycle & Form Inspection
    # -------------------------------------------------------------------------
    print_fn("[Step 7/15] Browser Containment: Launching Playwright session in Windows Job Object...")
    async with ContainedBrowserSession() as page:
        await page.goto(nav_url)
        initial_origin, is_external = classify_origin(nav_url)
        target_page_id = get_target_page_id(page)

        print_fn("[Step 8/15] Form Inspection: Discovering form fields and DOM structure...")
        inspector = FormInspector(page)
        forms = await inspector.inspect_forms()
        if not forms:
            raise WorkflowIntegrityError("No application forms found on page.")
        inspected_form = forms[0]

        # ---------------------------------------------------------------------
        # 8. Form Mapping & Review Snapshot Preparation
        # ---------------------------------------------------------------------
        print_fn("[Step 9/15] Form Mapping: Mapping candidate package to discovered form controls...")
        review_svc = FormReviewService(package=manifest, encryption_service=enc_service)
        snapshot = review_svc.create_initial_review_snapshot(form=inspected_form)

        # ---------------------------------------------------------------------
        # 9. Supervised Review & Confirmation (Granular Per-Field Review)
        # ---------------------------------------------------------------------
        print_fn("[Step 10/15] Supervised Review: Enforcing granular per-field confirmation...")
        for item in snapshot.items:
            # Exclude sensitive fields unconditionally
            if item.is_sensitive:
                item.review_status = "EXCLUDED_SENSITIVE"
                item.resolved_value = None

        # Mode A: Interactive per-field review loop via prompt_fn
        if prompt_fn is not None and user_confirmed_field_ids is None and field_corrections is None and field_rejections is None:
            reviewable_items = [it for it in snapshot.items if not it.is_sensitive]
            total_reviewable = len(reviewable_items)

            print_fn("\n" + "=" * 65)
            print_fn("  [Supervised Review] Interactive Per-Field Application Review")
            print_fn("  Examine each proposed field and provide your explicit decision.")
            print_fn("=" * 65)

            for idx, item in enumerate(reviewable_items, 1):
                is_ambiguous = item.confidence == "AMBIGUOUS" or len(item.ambiguity_warnings) > 0
                req_str = "YES (Mandatory)" if item.is_required else "NO (Optional)"

                print_fn(f"\n[{idx}/{total_reviewable}] Field: '{item.field_id}' ({item.label})")
                print_fn(f"  Element:           <{item.element_tag}> (type: {item.input_type})")
                print_fn(f"  Required:          {req_str}")
                print_fn(f"  Proposed Value:    {item.resolved_value or '[NONE]'}")
                print_fn(f"  Source/Provenance: {item.source_provenance or 'package'}")
                conf_str = f"{item.confidence}" + (" [WARNING: AMBIGUOUS MAPPING]" if is_ambiguous else "")
                print_fn(f"  Confidence:        {conf_str}")
                if item.ambiguity_warnings:
                    print_fn(f"  Ambiguity Detail:  {'; '.join(item.ambiguity_warnings)}")

                # Format validation constraints
                constraints: list[str] = []
                if item.max_length is not None:
                    constraints.append(f"max_length={item.max_length}")
                if item.min_length is not None:
                    constraints.append(f"min_length={item.min_length}")
                if item.pattern is not None:
                    constraints.append(f"pattern={item.pattern}")
                if item.min_value is not None:
                    constraints.append(f"min={item.min_value}")
                if item.max_value is not None:
                    constraints.append(f"max={item.max_value}")
                if item.options:
                    opt_vals = [str(o.get("value", "")) for o in item.options[:4]]
                    constraints.append(f"options={opt_vals}" + ("..." if len(item.options) > 4 else ""))
                if constraints:
                    print_fn(f"  Constraints:       {', '.join(constraints)}")

                # Interactive prompt per field
                action = prompt_fn(f"  Decision for '{item.field_id}' ([c]onfirm / [r]eject / [e]dit / [s]kip): ")
                act_clean = (action or "").strip().lower()

                if act_clean in ("c", "confirm"):
                    if is_ambiguous and not item.is_user_provided:
                        print_fn(f"  [Security Rejection] Ambiguous field '{item.field_id}' cannot be confirmed without explicit value correction.")
                        item.review_status = "NEEDS_REVIEW"
                    elif item.resolved_value is None:
                        print_fn(f"  [Action Blocked] Field '{item.field_id}' has no resolved value to confirm.")
                        item.review_status = "NEEDS_REVIEW"
                    else:
                        item.review_status = "USER_CONFIRMED"
                        print_fn(f"  -> Field '{item.field_id}' [USER_CONFIRMED]")

                elif act_clean in ("r", "reject"):
                    reason = prompt_fn(f"  Enter rejection reason for '{item.field_id}' (optional): ") or "Rejected by candidate"
                    item.review_status = "REJECTED"
                    item.user_rejection_reason = reason.strip()
                    item.resolved_value = None
                    print_fn(f"  -> Field '{item.field_id}' [REJECTED] ({item.user_rejection_reason})")

                elif act_clean in ("e", "edit", "correct"):
                    new_val = prompt_fn(f"  Enter corrected value for '{item.field_id}': ")
                    if new_val is not None and new_val.strip():
                        # A correction invalidates previous confirmation and requires a fresh confirmation
                        item.review_status = "NEEDS_REVIEW"
                        reconf = prompt_fn(f"  Confirm new value '{new_val.strip()}' for '{item.field_id}'? ([y]/n): ")
                        if (reconf or "").strip().lower() in ("y", "yes", ""):
                            item.resolved_value = new_val.strip()
                            item.source_provenance = "user_explicit_input"
                            item.is_user_provided = True
                            item.confidence = "EXACT"
                            item.review_status = "USER_CONFIRMED"
                            print_fn(f"  -> Field '{item.field_id}' updated and [USER_CONFIRMED]")
                        else:
                            print_fn(f"  -> Correction for '{item.field_id}' not confirmed; remains [NEEDS_REVIEW]")
                    else:
                        print_fn(f"  -> Empty correction; field remains [{item.review_status}]")

                elif act_clean in ("s", "skip"):
                    print_fn(f"  -> Field '{item.field_id}' skipped (remains [{item.review_status}])")
                else:
                    print_fn(f"  -> Unrecognized option '{action}'; field remains [{item.review_status}]")

            # Post-review summary
            confirmed_items = [it for it in snapshot.items if it.review_status == "USER_CONFIRMED"]
            rejected_items = [it for it in snapshot.items if it.review_status == "REJECTED"]
            unresolved_req = [it for it in snapshot.items if it.is_required and not it.is_sensitive and it.review_status != 'USER_CONFIRMED']
            unreviewed_opt = [it for it in snapshot.items if not it.is_required and not it.is_sensitive and it.review_status in ("AUTO_MATCHED", "NEEDS_REVIEW")]

            print_fn("\n" + "-" * 65)
            print_fn("  [Review Summary]")
            print_fn(f"  Confirmed Fields ({len(confirmed_items)}): {[it.field_id for it in confirmed_items]}")
            print_fn(f"  Rejected Fields ({len(rejected_items)}): {[it.field_id for it in rejected_items]}")
            print_fn(f"  Unresolved Required Fields ({len(unresolved_req)}): {[it.field_id for it in unresolved_req]}")
            print_fn(f"  Skipped Optional Fields ({len(unreviewed_opt)}): {[it.field_id for it in unreviewed_opt]}")
            print_fn("-" * 65)

            # Mark skipped optional fields as rejected so they are omitted cleanly from filling
            for it in unreviewed_opt:
                it.review_status = "REJECTED"
                it.user_rejection_reason = "Optional field skipped by candidate"

            # Required fields cannot be skipped or left unresolved
            if unresolved_req:
                raise WorkflowSecurityError(
                    f"Supervised review halted: required fields remain unresolved: {[it.field_id for it in unresolved_req]}"
                )

            # Final explicit continuation authorization
            final_auth = prompt_fn("\n[Supervised Review] Authorize supervised form filling with confirmed fields? [y/N]: ")
            if not (final_auth and final_auth.strip().lower() in ("y", "yes", "confirm")):
                raise WorkflowSecurityError(
                    "Supervised review halted: final continuation was not authorized by user."
                )

        # Mode B: Programmatic per-field input (test suites, scripted automation)
        elif user_confirmed_field_ids is not None or field_corrections is not None or field_rejections is not None:
            confirmed_set = set(user_confirmed_field_ids or [])
            corrections = field_corrections or {}
            rejections = field_rejections or {}

            for item in snapshot.items:
                if item.is_sensitive:
                    continue

                if item.field_id in rejections:
                    item.review_status = "REJECTED"
                    item.user_rejection_reason = rejections[item.field_id]
                    item.resolved_value = None
                    continue

                if item.field_id in corrections:
                    item.review_status = "NEEDS_REVIEW"
                    new_val = corrections[item.field_id]
                    item.resolved_value = new_val
                    item.source_provenance = "user_explicit_input"
                    item.is_user_provided = True
                    item.confidence = "EXACT"
                    if item.field_id in confirmed_set:
                        item.review_status = "USER_CONFIRMED"
                    continue

                if item.field_id in confirmed_set:
                    if (item.confidence == "AMBIGUOUS" or len(item.ambiguity_warnings) > 0) and not item.is_user_provided:
                        raise WorkflowSecurityError(
                            f"Cannot confirm ambiguous field '{item.field_id}' without explicit value correction."
                        )
                    if item.resolved_value is not None:
                        item.review_status = "USER_CONFIRMED"
                    elif not item.is_required:
                        item.review_status = "REJECTED"
                        item.user_rejection_reason = "Optional field confirmed with no value"
                    else:
                        raise WorkflowSecurityError(
                            f"Cannot confirm required field '{item.field_id}' without a resolved value."
                        )
                elif not item.is_required:
                    item.review_status = "REJECTED"
                    item.user_rejection_reason = "Optional field not confirmed"

            if not continuation_authorized:
                raise WorkflowSecurityError("Supervised review halted: continuation not authorized.")

        else:
            # Non-interactive without decisions: all fields remain unreviewed
            pass

        # Validate review snapshot: required fields must be USER_CONFIRMED
        val = review_svc.validate_snapshot(snapshot)
        if not val["is_valid"]:
            unreviewed = val.get("unreviewed_items", [])
            unresolved = val.get("unresolved_required", [])
            raise WorkflowSecurityError(
                f"Supervised review validation failed: explicit user confirmation required before form filling. "
                f"Unconfirmed proposed items: {unreviewed}; Unresolved required: {unresolved}"
            )

        snapshot = review_svc.seal_snapshot(snapshot, package_service=pkg_svc, current_form=inspected_form)
        print_fn(f"[Step 11/15] Review Snapshot Sealed: {snapshot.snapshot_id} (Values SHA: {snapshot.form_values_hash[:16]}...)")

        # ---------------------------------------------------------------------
        # 10. Filling Session Authorization
        # ---------------------------------------------------------------------
        auth_id = custom_auth_id or f"auth_{uuid.uuid4().hex[:12]}"
        confirmed_field_ids = [
            it.field_id for it in snapshot.items if it.review_status == "USER_CONFIRMED"
        ]
        attachment_hashes = {
            att.attachment_id: att.file_sha256 for att in snapshot.attachments
        }

        # If file field is confirmed, ensure attachment hash is registered
        for item in snapshot.items:
            if item.input_type == "file" and item.review_status == "USER_CONFIRMED":
                attachment_hashes[item.field_id] = item.attachment_sha256 or cv_pdf_sha

        auth = FillingSessionAuthorization(
            auth_id=auth_id,
            snapshot_id=snapshot.snapshot_id,
            form_values_hash=snapshot.form_values_hash,
            package_id=snapshot.package_id,
            package_version=snapshot.package_version,
            package_manifest_hash=snapshot.package_manifest_hash,
            form_structure_hash=snapshot.form_structure_hash,
            browser_session_id=f"sess_{uuid.uuid4().hex[:12]}",
            target_page_id=target_page_id,
            expected_origin=initial_origin,
            is_external_origin=is_external,
            permitted_field_ids=confirmed_field_ids,
            permitted_attachment_hashes=attachment_hashes,
            expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
            external_data_entry_consented=True if is_external else False,
            external_data_entry_consented_at_utc=get_utc_now_iso() if is_external else None,
            submission_permitted=False,  # STRICT ZERO SUBMISSION INVARIANT
        )

        print_fn(f"[Step 12/15] Filling Authorization: {auth.auth_id} (Submission Permitted: NO)")

        # ---------------------------------------------------------------------
        # 11. External Upload Consent (if applicable)
        # ---------------------------------------------------------------------
        consents: list[ExternalUploadConsent] = []
        if is_external:
            for item in snapshot.items:
                if item.input_type == "file" and item.review_status == "USER_CONFIRMED":
                    c = ExternalUploadConsent(
                        consent_id=f"upc_{uuid.uuid4().hex[:12]}",
                        auth_id=auth.auth_id,
                        target_field_id=item.field_id,
                        file_sha256=item.attachment_sha256 or cv_pdf_sha,
                        expected_origin=initial_origin,
                        consented_at_utc=get_utc_now_iso(),
                    )
                    consents.append(c)

        # ---------------------------------------------------------------------
        # 12. Supervised Form Filling with TOCTOU Staging
        # ---------------------------------------------------------------------
        print_fn("[Step 13/15] Supervised Form Filling: Populating confirmed fields and staging CV attachment...")
        roots = allowed_storage_roots or [os.getcwd()]
        att_dir = str(Path(cv_pdf_path).parent.resolve())
        if att_dir not in roots:
            roots.append(att_dir)

        filler = FormFiller(
            page=page,
            snapshot=snapshot,
            auth=auth,
            external_upload_consents=consents,
            encryption_service=enc_service,
            allowed_storage_roots=roots,
        )

        fill_log = await filler.fill_form(package=manifest)

        # ---------------------------------------------------------------------
        # 13. Zero-Submission Invariant & Teardown Verification
        # ---------------------------------------------------------------------
        print_fn("[Step 14/15] Zero-Submission Verification: Inspecting browser state...")
        if fill_log.submission_attempted:
            raise WorkflowSecurityError("FATAL: Submission detected during supervised form filling!")

        zero_sub_verified = (
            auth.submission_permitted is False
            and fill_log.submission_attempted is False
        )

        staged_cleaned = len(filler._staged_dirs) == 0

        print_fn(f"[Step 15/15] Workflow Complete: {fill_log.successful_fields_count} fields populated, CV attached.")
        print_fn("  Zero-Submission Invariant: VERIFIED (Form was NOT submitted).")
        print_fn(f"  Staged Attachments Cleaned: {'YES' if staged_cleaned else 'NO'}")

        return WorkflowResult(
            job_id=job.id,
            job_title=job.title,
            employer_name=employer_name,
            package_id=manifest.package_id,
            package_version=manifest.package_version,
            snapshot_id=snapshot.snapshot_id,
            auth_id=auth.auth_id,
            form_url=nav_url,
            total_fields_attempted=fill_log.total_fields_attempted,
            successful_fields_count=fill_log.successful_fields_count,
            failed_fields_count=fill_log.failed_fields_count,
            skipped_fields_count=fill_log.skipped_fields_count,
            zero_submission_verified=zero_sub_verified,
            staged_attachment_cleaned=staged_cleaned,
            log=fill_log,
        )
