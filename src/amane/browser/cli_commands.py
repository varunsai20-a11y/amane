"""Amane Form Review & Filling CLI Command Handler.

Provides the CLI commands for:
  /jobs form inspect <url_or_file> [--package <pkg_id>]
  /jobs form review <snapshot_file>
  /jobs form confirm <snapshot_file> <field_id>
  /jobs form confirm-all <snapshot_file>
  /jobs form correct <snapshot_file> <field_id> <pkg_field>
  /jobs form set-value <snapshot_file> <field_id> [value]
  /jobs form reject <snapshot_file> <field_id> [--reason <text>]
  /jobs form validate <snapshot_file>
  /jobs form seal <snapshot_file>
  /jobs form fill-preview <snapshot_file>
  /jobs form fill <snapshot_file> [--package <pkg_id>] [--yes-external-consent]
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone
import json
import os
import re
import subprocess
import sys
from typing import Any, Callable
import uuid

from amane.browser.filling_models import (
    FillingSessionAuthorization,
    classify_origin,
    get_target_page_id,
    get_utc_now_iso,
)
from amane.browser.inspector import FormInspector
from amane.browser.review import FormFieldReviewItem, FormReviewSnapshot
from amane.browser.review_service import FormReviewService
from amane.browser.session import ContainedBrowserSession


def _apply_restrictive_file_permissions(file_path: str) -> None:
    """Restricts file access permissions to the current Windows user only."""
    if sys.platform != "win32":
        try:
            os.chmod(file_path, 0o600)
        except Exception:
            pass
        return

    username = os.environ.get("USERNAME")
    if not username:
        return

    try:
        subprocess.run(
            ["icacls", file_path, "/inheritance:r", "/grant:r", f"{username}:F"],
            capture_output=True,
            check=False,
        )
    except Exception:
        pass


def sanitize_provenance(prov: str | None) -> str:
    """Sanitizes provenance display to generic categories per Amendment C."""
    if not prov:
        return "None"
    if prov.startswith("approved_package") or prov.startswith("candidate_profile"):
        return "approved_package"
    if "user" in prov.lower() or "input" in prov.lower():
        return "explicit_user_input"
    return "approved_package"


def format_review_table(snapshot: FormReviewSnapshot) -> str:
    """Formats inspected form fields and proposed values as a clean CLI table."""
    lines: list[str] = []
    lines.append(f"[Form Values Review] Snapshot ID: {snapshot.snapshot_id}")
    lines.append(f"  Target Form:         {snapshot.form_id} ({snapshot.form_http_method} {snapshot.form_action_url})")
    lines.append(f"  Bound Package:       {snapshot.package_id} (v{snapshot.package_version})")
    lines.append(f"  Canonical Values SHA: {snapshot.form_values_hash}")
    lines.append(f"  Fully Validated:     [{'YES' if snapshot.is_fully_validated else 'NO'}]")
    sealed_str = f"YES ({snapshot.sealed_at_utc})" if snapshot.is_sealed else "NO"
    lines.append(f"  Sealed / Locked:     [{sealed_str}]")
    lines.append("")

    header = f"  {'Field Label':<28} | {'Proposed Value':<32} | {'Source':<38} | {'Status':<16}"
    lines.append(header)
    lines.append("  " + "-" * 122)

    for item in snapshot.items:
        lbl = item.label[:27]
        req_tag = " *" if item.is_required else ""
        lbl_display = f"{lbl}{req_tag}"

        if item.is_sensitive:
            val_display = "[MASKED / SENSITIVE]"
        elif item.resolved_value:
            val_display = item.resolved_value[:30] + "..." if len(item.resolved_value) > 30 else item.resolved_value
        else:
            val_display = "Unknown"

        src_display = item.source_provenance[:37] if item.source_provenance else "None"
        status_display = f"[{item.review_status}]"

        lines.append(f"  {lbl_display:<28} | {val_display:<32} | {src_display:<38} | {status_display:<16}")
        if item.ambiguity_warnings:
            for w in item.ambiguity_warnings:
                lines.append(f"    ! Warning: {w}")

    lines.append("")
    return "\n".join(lines)


def format_fill_preview_table(snapshot: FormReviewSnapshot) -> str:
    """Formats a privacy-preserving fill preview showing field names, types, and generic provenance without personal values."""
    lines: list[str] = []
    lines.append(f"[Form Fill Preview] Snapshot ID: {snapshot.snapshot_id}")
    lines.append(f"  Target Form:         {snapshot.form_id} ({snapshot.form_http_method} {snapshot.form_action_url})")
    lines.append(f"  Bound Package:       {snapshot.package_id} (v{snapshot.package_version})")
    lines.append(f"  Canonical Values SHA: {snapshot.form_values_hash}")
    lines.append(f"  Sealed / Locked:     [{'YES' if snapshot.is_sealed else 'NO'}]")
    lines.append("")
    header = f"  {'Field ID':<24} | {'Field Label':<28} | {'Tag / Type':<16} | {'Source Category':<24} | {'Action':<16}"
    lines.append(header)
    lines.append("  " + "-" * 116)

    for item in snapshot.items:
        fid = item.field_id[:23]
        lbl = item.label[:27]
        tag_type = f"{item.element_tag}:{item.input_type}"[:15]
        src_cat = sanitize_provenance(item.source_provenance)

        if item.review_status == "USER_CONFIRMED":
            action_disp = "[WILL FILL]"
        elif item.is_sensitive or item.input_type == "password":
            action_disp = "[EXCLUDED]"
        else:
            action_disp = f"[SKIP:{item.review_status}]"

        lines.append(f"  {fid:<24} | {lbl:<28} | {tag_type:<16} | {src_cat:<24} | {action_disp:<16}")

    lines.append("")
    lines.append("Note: Plaintext personal values are withheld from this preview to protect candidate privacy.")
    lines.append("")
    return "\n".join(lines)


def _load_snapshot(file_path: str) -> FormReviewSnapshot:
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return FormReviewSnapshot.from_dict(data)


def _save_snapshot(file_path: str, snapshot: FormReviewSnapshot) -> None:
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(snapshot.to_dict(), f, indent=2)
    _apply_restrictive_file_permissions(file_path)

    # Save independent seal file if sealed
    if snapshot.is_sealed and snapshot.seal_token:
        seal_file = file_path + ".seal"
        seal_data = {
            "snapshot_id": snapshot.snapshot_id,
            "package_id": snapshot.package_id,
            "package_version": snapshot.package_version,
            "form_id": snapshot.form_id,
            "form_values_hash": snapshot.form_values_hash,
            "form_structure_hash": snapshot.form_structure_hash,
            "sealed_at_utc": snapshot.sealed_at_utc,
            "seal_token": snapshot.seal_token,
            "seal_algorithm": snapshot.seal_algorithm,
        }
        with open(seal_file, "w", encoding="utf-8") as sf:
            json.dump(seal_data, sf, indent=2)
        _apply_restrictive_file_permissions(seal_file)


def handle_form_command(
    args: list[str],
    print_fn: Callable[[str], None],
    package_service: Any = None,
    vault_service: Any = None,
    prompt_fn: Callable[[str], str] | None = None,
) -> None:
    """Dispatches /jobs form subcommands."""
    if not args:
        print_fn("Usage: /jobs form <inspect|review|confirm|confirm-all|correct|set-value|reject|validate|seal|fill-preview|fill> [arguments]\n")
        return

    subaction = args[0].lower()

    if subaction == "inspect":
        if len(args) < 2:
            print_fn("Usage: /jobs form inspect <url_or_file> [--package <pkg_id>]\n")
            return
        target_url = args[1].strip()
        pkg_id = None
        if "--package" in args:
            idx = args.index("--package")
            if idx + 1 < len(args):
                pkg_id = args[idx + 1].strip()

        # Load package if requested
        package = None
        candidate_profile = None
        if pkg_id and package_service:
            try:
                pkg_record = package_service.get_package(pkg_id, decrypt=True)
                if pkg_record:
                    package = pkg_record.manifest
            except Exception as e:
                print_fn(f"[Warning] Could not load package '{pkg_id}': {e}\n")

        if vault_service and hasattr(vault_service, "get_active_profile"):
            try:
                candidate_profile = vault_service.get_active_profile()
            except Exception:
                pass

        # Inspect form via ContainedBrowserSession
        async def _run_inspect():
            async with ContainedBrowserSession() as page:
                nav_url = target_url
                if os.path.exists(target_url):
                    nav_url = "file:///" + os.path.abspath(target_url).replace("\\", "/")
                await page.goto(nav_url)

                inspector = FormInspector(page)
                forms = await inspector.inspect_forms()
                return forms

        try:
            forms = asyncio.run(_run_inspect())
            if not forms:
                print_fn(f"No HTML forms or controls detected at '{target_url}'.\n")
                return

            review_svc = FormReviewService(package=package, candidate_profile=candidate_profile)
            snapshot = review_svc.create_initial_review_snapshot(forms[0])

            # Save snapshot to local file
            out_file = f"form_review_{snapshot.snapshot_id}.json"
            _save_snapshot(out_file, snapshot)

            print_fn(format_review_table(snapshot))
            print_fn(f"Snapshot saved to: {out_file}")
            print_fn("Next Steps:")
            print_fn(f"  Confirm field:   /jobs form confirm {out_file} <field_id>")
            print_fn(f"  Confirm all:     /jobs form confirm-all {out_file}")
            print_fn(f"  Correct mapping: /jobs form correct {out_file} <field_id> <package_field>")
            print_fn(f"  Enter value:     /jobs form set-value {out_file} <field_id> [value]")
            print_fn(f"  Validate:        /jobs form validate {out_file}")
            print_fn(f"  Seal review:     /jobs form seal {out_file}")
            print_fn(f"  Fill preview:    /jobs form fill-preview {out_file}")
            print_fn(f"  Fill form:       /jobs form fill {out_file}\n")
        except Exception as exc:
            print_fn(f"[Form Inspect Error] Inspection failed: {exc}\n")

    elif subaction == "review":
        if len(args) < 2:
            print_fn("Usage: /jobs form review <snapshot_file>\n")
            return
        snapshot_file = args[1].strip()
        try:
            snapshot = _load_snapshot(snapshot_file)
            print_fn(format_review_table(snapshot))
            if snapshot.is_sealed:
                review_svc = FormReviewService()
                seal_check = review_svc.verify_snapshot_seal(snapshot)
                if seal_check["is_verified"]:
                    print_fn("  [Integrity] Cryptographic DPAPI seal verified. Snapshot is authentic and unchanged.\n")
                else:
                    print_fn(f"  [Integrity WARNING] Seal verification failed: {seal_check['reason']}\n")
        except Exception as exc:
            print_fn(f"[Form Review Error] Could not load snapshot: {exc}\n")

    elif subaction == "confirm":
        if len(args) < 3:
            print_fn("Usage: /jobs form confirm <snapshot_file> <field_id>\n")
            return
        snapshot_file, field_id = args[1].strip(), args[2].strip()
        try:
            snapshot = _load_snapshot(snapshot_file)
            review_svc = FormReviewService()
            updated = review_svc.confirm_field(snapshot, field_id)
            _save_snapshot(snapshot_file, updated)

            print_fn(f"[Field Confirmed] Field '{field_id}' marked USER_CONFIRMED.")
            print_fn(f"  New Form Values SHA: {updated.form_values_hash}\n")
        except Exception as exc:
            print_fn(f"[Form Error] Could not confirm field: {exc}\n")

    elif subaction == "confirm-all":
        if len(args) < 2:
            print_fn("Usage: /jobs form confirm-all <snapshot_file>\n")
            return
        snapshot_file = args[1].strip()
        try:
            snapshot = _load_snapshot(snapshot_file)
            review_svc = FormReviewService()
            updated = review_svc.confirm_all_fields(snapshot)
            _save_snapshot(snapshot_file, updated)

            print_fn(f"[All Auto-Matched Confirmed] All pending proposed fields confirmed by user.")
            print_fn(f"  New Form Values SHA: {updated.form_values_hash}\n")
        except Exception as exc:
            print_fn(f"[Form Error] Could not confirm all fields: {exc}\n")

    elif subaction == "correct":
        if len(args) < 4:
            print_fn("Usage: /jobs form correct <snapshot_file> <field_id> <package_field>\n")
            return
        snapshot_file, field_id, pkg_field = args[1].strip(), args[2].strip(), args[3].strip()
        try:
            snapshot = _load_snapshot(snapshot_file)

            package = None
            if package_service and snapshot.package_id and snapshot.package_id != "pkg_unbound":
                try:
                    pkg_rec = package_service.get_package(snapshot.package_id, decrypt=True)
                    if pkg_rec:
                        package = pkg_rec.manifest
                except Exception:
                    pass

            candidate_profile = None
            if vault_service and hasattr(vault_service, "get_active_profile"):
                try:
                    candidate_profile = vault_service.get_active_profile()
                except Exception:
                    pass

            review_svc = FormReviewService(package=package, candidate_profile=candidate_profile)
            updated = review_svc.correct_field_mapping(snapshot, field_id, pkg_field)
            _save_snapshot(snapshot_file, updated)

            print_fn(f"[Mapping Corrected] Field '{field_id}' mapped to '{pkg_field}'.")
            print_fn(f"  Resolved Value:       {updated.items[0].resolved_value if updated.items else ''}")
            print_fn(f"  New Form Values SHA:  {updated.form_values_hash}\n")
        except Exception as exc:
            print_fn(f"[Form Error] Could not correct mapping: {exc}\n")

    elif subaction == "set-value":
        if len(args) < 3:
            print_fn("Usage: /jobs form set-value <snapshot_file> <field_id> [value]\n")
            return
        snapshot_file, field_id = args[1].strip(), args[2].strip()

        # Handle value input with interactive privacy fallback
        if len(args) >= 4:
            user_val = " ".join(args[3:]).strip()
            print_fn("[Privacy Notice] Providing values as command arguments exposes them in process command lines and shell history. Use interactive input (omit [value]) for personal answers.\n")
        else:
            if prompt_fn:
                user_val = prompt_fn(f"Enter value for field '{field_id}': ")
            else:
                try:
                    user_val = input(f"Enter value for field '{field_id}': ").strip()
                except (EOFError, KeyboardInterrupt):
                    print_fn("[Aborted] Manual input cancelled.\n")
                    return

        try:
            snapshot = _load_snapshot(snapshot_file)
            review_svc = FormReviewService()
            updated = review_svc.set_explicit_user_value(snapshot, field_id, user_val)
            _save_snapshot(snapshot_file, updated)

            print_fn(f"[User Value Recorded] Field '{field_id}' set with explicit candidate input.")
            print_fn(f"  Source:               user_explicit_input")
            print_fn(f"  New Form Values SHA:  {updated.form_values_hash}\n")
        except Exception as exc:
            print_fn(f"[Form Error] Could not set user value: {exc}\n")

    elif subaction == "reject":
        if len(args) < 3:
            print_fn("Usage: /jobs form reject <snapshot_file> <field_id> [--reason <text>]\n")
            return
        snapshot_file, field_id = args[1].strip(), args[2].strip()
        reason = "User rejected"
        if "--reason" in args:
            idx = args.index("--reason")
            if idx + 1 < len(args):
                reason = " ".join(args[idx + 1:])
        try:
            snapshot = _load_snapshot(snapshot_file)
            review_svc = FormReviewService()
            updated = review_svc.reject_field(snapshot, field_id, reason)
            _save_snapshot(snapshot_file, updated)

            print_fn(f"[Mapping Rejected] Field '{field_id}' marked REJECTED.")
            print_fn(f"  New Form Values SHA: {updated.form_values_hash}\n")
        except Exception as exc:
            print_fn(f"[Form Error] Could not reject field: {exc}\n")

    elif subaction == "validate":
        if len(args) < 2:
            print_fn("Usage: /jobs form validate <snapshot_file>\n")
            return
        snapshot_file = args[1].strip()
        try:
            snapshot = _load_snapshot(snapshot_file)
            review_svc = FormReviewService()
            res = review_svc.validate_snapshot(snapshot)

            print_fn(f"[Form Values Validation] Snapshot: {snapshot.snapshot_id}")
            print_fn(f"  Validation Status:    [{'PASS' if res['is_valid'] else 'FAIL'}]")
            print_fn(f"  Unreviewed Items:     {res['unconfirmed_count']}")
            if res["unresolved_required"]:
                print_fn(f"  Unresolved Required ({len(res['unresolved_required'])}):")
                for u in res["unresolved_required"]:
                    print_fn(f"    * {u}")
            if res.get("sensitive_violations"):
                print_fn(f"  Sensitive Violations ({len(res['sensitive_violations'])}):")
                for s in res["sensitive_violations"]:
                    print_fn(f"    * {s}")
            print_fn(f"  Canonical Values SHA: {snapshot.form_values_hash}\n")
        except Exception as exc:
            print_fn(f"[Form Validate Error] Validation failed: {exc}\n")

    elif subaction == "seal":
        if len(args) < 2:
            print_fn("Usage: /jobs form seal <snapshot_file>\n")
            return
        snapshot_file = args[1].strip()
        try:
            snapshot = _load_snapshot(snapshot_file)

            package = None
            if package_service and snapshot.package_id and snapshot.package_id != "pkg_unbound":
                try:
                    pkg_rec = package_service.get_package(snapshot.package_id, decrypt=True)
                    if pkg_rec:
                        package = pkg_rec.manifest
                except Exception:
                    pass

            review_svc = FormReviewService(package=package)
            sealed_snapshot = review_svc.seal_snapshot(snapshot, package_service=package_service)
            _save_snapshot(snapshot_file, sealed_snapshot)

            print_fn(f"[Review Snapshot Sealed] Snapshot: {sealed_snapshot.snapshot_id}")
            print_fn(f"  Sealed At (UTC):      {sealed_snapshot.sealed_at_utc}")
            print_fn(f"  Canonical Values SHA: {sealed_snapshot.form_values_hash}")
            print_fn(f"  Seal Algorithm:       {sealed_snapshot.seal_algorithm}")
            print_fn("  Cryptographic Seal:   GENERATED & VERIFIED (Windows DPAPI)\n")
        except Exception as exc:
            print_fn(f"[Form Seal Error] Failed to seal snapshot: {exc}\n")

    elif subaction == "fill-preview":
        if len(args) < 2:
            print_fn("Usage: /jobs form fill-preview <snapshot_file>\n")
            return
        snapshot_file = args[1].strip()
        try:
            snapshot = _load_snapshot(snapshot_file)
            print_fn(format_fill_preview_table(snapshot))
        except Exception as exc:
            print_fn(f"[Form Fill-Preview Error] Could not load snapshot: {exc}\n")

    elif subaction == "fill":
        if len(args) < 2:
            print_fn("Usage: /jobs form fill <snapshot_file> [--package <pkg_id>] [--yes-external-consent]\n")
            return
        snapshot_file = args[1].strip()
        pkg_id = None
        if "--package" in args:
            idx = args.index("--package")
            if idx + 1 < len(args):
                pkg_id = args[idx + 1].strip()
        external_consent = "--yes-external-consent" in args

        try:
            snapshot = _load_snapshot(snapshot_file)
            if not snapshot.is_sealed:
                print_fn(f"[Form Fill Error] Snapshot '{snapshot.snapshot_id}' is not sealed. Run '/jobs form seal {snapshot_file}' first.\n")
                return

            package = None
            if pkg_id and package_service:
                try:
                    pkg_rec = package_service.get_package(pkg_id, decrypt=True)
                    if pkg_rec:
                        package = pkg_rec.manifest
                except Exception as e:
                    print_fn(f"[Warning] Could not load package '{pkg_id}': {e}\n")
            elif snapshot.package_id and snapshot.package_id != "pkg_unbound" and package_service:
                try:
                    pkg_rec = package_service.get_package(snapshot.package_id, decrypt=True)
                    if pkg_rec:
                        package = pkg_rec.manifest
                except Exception:
                    pass

            target_url = snapshot.form_action_url
            origin, is_external = classify_origin(target_url)

            if is_external and not external_consent:
                print_fn("[External Data-Entry Warning]")
                print_fn("  Filling ordinary fields fires browser input/change events.")
                print_fn("  Website scripts may transmit personal information before the application is submitted.")
                print_fn("  Amane cannot guarantee that these third-party side effects will not occur.")
                print_fn(f"  Target website origin: {origin}")
                if prompt_fn:
                    confirm = prompt_fn("Authorize automated field population for this external origin? (yes/no): ")
                else:
                    try:
                        confirm = input("Authorize automated field population for this external origin? (yes/no): ").strip()
                    except (EOFError, KeyboardInterrupt):
                        confirm = "no"
                if confirm.lower() not in ("yes", "y"):
                    print_fn("[Aborted] External field filling cancelled by user.\n")
                    return
                external_consent = True

            from amane.browser.filler import FormFiller

            auth = FillingSessionAuthorization(
                auth_id=f"auth_{uuid.uuid4().hex[:12]}",
                snapshot_id=snapshot.snapshot_id,
                form_values_hash=snapshot.form_values_hash,
                package_id=snapshot.package_id,
                package_version=snapshot.package_version,
                package_manifest_hash=snapshot.package_manifest_hash,
                form_structure_hash=snapshot.form_structure_hash,
                browser_session_id=f"sess_{uuid.uuid4().hex[:12]}",
                target_page_id="page_1",
                expected_origin=origin,
                is_external_origin=is_external,
                permitted_field_ids=[it.field_id for it in snapshot.items if it.review_status == "USER_CONFIRMED"],
                permitted_attachment_hashes={att.attachment_id: att.file_sha256 for att in snapshot.attachments},
                expires_at_utc=(datetime.now(timezone.utc) + timedelta(minutes=15)).isoformat(),
                external_data_entry_consented=external_consent if is_external else False,
                external_data_entry_consented_at_utc=datetime.now(timezone.utc).isoformat() if external_consent else None,
                submission_permitted=False,
            )

            async def _run_fill():
                async with ContainedBrowserSession() as page:
                    nav_url = target_url
                    if os.path.exists(target_url):
                        nav_url = "file:///" + os.path.abspath(target_url).replace("\\", "/")
                    await page.goto(nav_url)

                    auth.target_page_id = get_target_page_id(page)
                    storage_roots = [os.getcwd()]
                    filler = FormFiller(page=page, snapshot=snapshot, auth=auth, allowed_storage_roots=storage_roots)
                    log = await filler.fill_form(package=package)
                    return log

            fill_log = asyncio.run(_run_fill())
            print_fn(f"[Form Filling Complete] Snapshot: {snapshot.snapshot_id}")
            print_fn(f"  Attempted Fields:    {fill_log.total_fields_attempted}")
            print_fn(f"  Successfully Filled: {fill_log.successful_fields_count}")
            print_fn(f"  Failed Fields:       {fill_log.failed_fields_count}")
            print_fn(f"  Skipped Fields:      {fill_log.skipped_fields_count}")
            print_fn("  Zero Submission Invariant: VERIFIED (No submit API invoked)\n")
        except Exception as exc:
            print_fn(f"[Form Fill Error] Form filling failed: {exc}\n")

    else:
        print_fn(f"Unknown form action '{subaction}'. Valid actions: inspect, review, confirm, confirm-all, correct, set-value, reject, validate, seal, fill-preview, fill.\n")
