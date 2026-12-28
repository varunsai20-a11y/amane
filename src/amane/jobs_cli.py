"""Amane Jobs CLI Command Dispatcher and Subsystem Handlers.

Provides the CLI command handlers for the /jobs namespace:
  /jobs verify <job_id>
  /jobs show <job_id>
  /jobs match <job_id> [--explain]
  /jobs matches
  /jobs tailor <job_id>
  /jobs tailor review <tcv_id>
  /jobs tailor decide <tcv_id> <claim_id> <accept|reject> [note]
  /jobs tailor approve <tcv_id> [--confirm]
  /jobs tailor export <tcv_id> [--format pdf|docx|all]
  /jobs tailor exports <tcv_id>
  /jobs package create <job_id>
  /jobs package review <pkg_id>
  /jobs package edit <pkg_id> --question <q_id> --answer <text>
  /jobs package validate <pkg_id>
  /jobs package list [job_id]
  /jobs package seal <pkg_id>
  /jobs package approve <pkg_id> [--confirm]
  /jobs package status <pkg_id>
  /jobs package verify <pkg_id>
  /jobs package revoke <pkg_id> [--confirm] [--reason <text>]
  /jobs form <inspect|review|confirm|confirm-all|correct|set-value|reject|validate|seal|fill-preview|fill> ...
  /jobs apply <job_id> [--form <url_or_file>] [--confirm]
"""

from __future__ import annotations

import asyncio
import os
import re
import shlex
import sys
from typing import Any, Callable

from amane.applications.service import ApplicationPackageService
from amane.browser.cli_commands import handle_form_command
from amane.browser.workflow import run_end_to_end_application_workflow
from amane.export.service import CVExportService
from amane.matching.service import MatchingService
from amane.storage.career_repository import CareerRepository, JobNotFoundError
from amane.storage.db import connect_db
from amane.tailoring.service import CVTailoringService
from amane.vault.service import CVVaultService
from amane.vault.encryption import default_encryption_service
from amane.verification.service import VerificationService


def _resolve_career_repo(repository: Any) -> CareerRepository:
    """Resolve CareerRepository from repository holder, connection, or create new."""
    from amane.storage import career_repository as cr_mod
    repo_cls = getattr(cr_mod, "CareerRepository", CareerRepository)
    try:
        if isinstance(repository, CareerRepository):
            return repository
    except TypeError:
        pass
    if hasattr(repository, "_conn"):
        enc = default_encryption_service()
        return repo_cls(repository._conn, encryption_service=enc)
    conn = connect_db()
    enc = default_encryption_service()
    return repo_cls(conn, encryption_service=enc)


def handle_jobs_command(
    cmd_arg: str,
    repository: Any,
    print_fn: Callable[[str], None] = print,
    prompt_fn: Callable[[str], str] | None = None,
    matching_service: Any = None,
    verification_service: Any = None,
    tailoring_service: Any = None,
    export_service: Any = None,
    package_service: Any = None,
    **kwargs: Any,
) -> None:
    """Route and execute /jobs commands."""
    try:
        args = shlex.split(cmd_arg, posix=(sys.platform != 'win32')) if cmd_arg.strip() else []
    except ValueError:
        args = cmd_arg.strip().split()

    if not args:
        print_fn("Usage: /jobs <command>")
        print_fn("Commands:")
        print_fn("  /jobs discover <greenhouse|lever|ashby> <company> [limit]    Add public postings for review")
        print_fn("  /jobs verify <job_id>              Verify employer requisition and posting status")
        print_fn("  /jobs show <job_id>                Display job posting details and verification status")
        print_fn("  /jobs match <job_id> [--explain]   Score job against master CV profile")
        print_fn("  /jobs matches                      List top job recommendations")
        print_fn("  /jobs tailor <job_id>              Generate and persist tailored CV draft")
        print_fn("  /jobs tailor review <tcv_id>       Inspect in-memory tailored CV diffs and claims")
        print_fn("  /jobs tailor decide <tcv_id> ...   Accept or reject pending review claims")
        print_fn("  /jobs tailor approve <tcv_id>      Approve tailored CV for downstream packaging")
        print_fn("  /jobs tailor export <tcv_id>       Export tailored CV to PDF / DOCX")
        print_fn("  /jobs tailor exports <tcv_id>      List exported document artifacts")
        print_fn("  /jobs package <subcommand>         Manage application packages (create, review, edit, validate, list, seal, approve)")
        print_fn("  /jobs form <subcommand>            Supervised form inspection, review, and filling")
        print_fn("  /jobs apply <job_id> [--form <url>] Run end-to-end supervised application workflow\n")
        return

    subcmd = args[0].lower()
    career_repo = _resolve_career_repo(repository)

    if subcmd == "discover":
        usage = "Usage: /jobs discover <greenhouse|lever|ashby> <company> [limit from 1 to 20]"
        if len(args) not in {3, 4} or args[1].lower() not in {"greenhouse", "lever", "ashby"}:
            print_fn(usage)
            return
        try:
            limit = int(args[3]) if len(args) == 4 else 5
        except ValueError:
            print_fn(usage)
            return
        if not 1 <= limit <= 20:
            print_fn(usage)
            return
        from amane.discovery.base import DiscoveryError
        from amane.discovery.models import SearchCriteria
        from amane.discovery.service import JobDiscoveryService

        try:
            summary = JobDiscoveryService(career_repo).discover_and_persist(
                args[1], args[2], criteria=SearchCriteria(limit=limit)
            )
        except DiscoveryError as error:
            print_fn(f"Public job discovery failed: {error}")
            return
        print_fn(f"Public postings fetched: {summary.total_fetched}. New: {summary.created_count}. "
                 f"Seen again or updated: {summary.re_observed_count + summary.updated_count}. "
                 f"Failed: {summary.failed_count}.")
        for job_id in summary.job_ids:
            job = career_repo.get_job_posting(job_id)
            if job is not None:
                print_fn(f"- {job.title} | {job.location} | {job.id} | {job.canonical_url or job.source_url}")
        if summary.job_ids:
            print_fn("To confirm a current requisition, run /jobs verify <job_id>.")
        return

    # -------------------------------------------------------------------------
    # 1. VERIFY
    # -------------------------------------------------------------------------
    if subcmd == "verify":
        if len(args) < 2:
            print_fn("Usage: /jobs verify <job_id>\n")
            return
        job_id = args[1]
        job = career_repo.get_job_posting(job_id)
        if job is None:
            print_fn(f"[Job Verification Error] Job posting '{job_id}' not found.\n")
            return

        service = verification_service or VerificationService(repository=career_repo)
        try:
            ver = service.verify_job(job_id)
        except Exception as exc:
            print_fn(f"[Job Verification Error] Verification failed: {exc}\n")
            return

        emp = career_repo.get_employer(job.employer_id) if job.employer_id else None
        emp_name = emp.name if emp else "Unknown"

        is_stale = False
        if hasattr(ver, "evidence_data") and isinstance(ver.evidence_data, dict):
            is_stale = bool(ver.evidence_data.get("retained_stale_status"))
        if not is_stale and hasattr(ver, "explanation"):
            is_stale = "STALE" in (ver.explanation or "")

        stale_tag = " [STALE]" if is_stale else ""
        posting_status = "ACTIVE" if job.is_active else "INACTIVE"

        print_fn(f"[Job Verification] {job.title}")
        print_fn(f"  Employer:            {emp_name}")
        print_fn(f"  Job ID:              {job.id}")
        print_fn(f"  Posting Status:      [{posting_status}]")
        print_fn(f"  Requisition Status:  [{ver.requisition_status}]")
        print_fn(f"  Fee Audit:           [{ver.fee_audit_status}]")
        print_fn(f"  Verification Status: [{ver.verification_status}]{stale_tag}")
        print_fn(f"  Verified At:         {ver.verified_at}")
        if getattr(ver, "explanation", None):
            print_fn(f"  Details:             {ver.explanation}\n")
        else:
            print_fn("")

    # -------------------------------------------------------------------------
    # 2. SHOW
    # -------------------------------------------------------------------------
    elif subcmd == "show":
        if len(args) < 2:
            print_fn("Usage: /jobs show <job_id>\n")
            return
        job_id = args[1]
        job = career_repo.get_job_posting(job_id)
        if job is None:
            print_fn(f"[Job Show Error] Job posting '{job_id}' not found.\n")
            return

        emp = career_repo.get_employer(job.employer_id) if job.employer_id else None
        emp_name = emp.name if emp else "Unknown"
        ver = career_repo.get_latest_verification(job_id)

        is_stale = False
        if ver:
            ev_str = str(getattr(ver, "evidence_data", "") or "")
            fail_str = str(getattr(ver, "failure_reasons", "") or "")
            if "retained_stale_status" in ev_str or "STALE" in fail_str:
                is_stale = True
        stale_tag = " [STALE]" if is_stale else ""
        ver_status = f"{ver.verification_status}{stale_tag}" if ver else "UNVERIFIED"

        print_fn(f"Job Posting: {job.title}")
        print_fn(f"  Job ID:              {job.id}")
        print_fn(f"  Employer:            {emp_name}")
        print_fn(f"  Location:            {job.location or 'Not specified'}")
        print_fn(f"  Verification Status: [{ver_status}]")
        if ver:
            print_fn(f"  Verified At:         {ver.verified_at}")
        if job.description:
            desc = job.description[:150] + "..." if len(job.description) > 150 else job.description
            print_fn(f"  Description:         {desc}\n")
        else:
            print_fn("")

    # -------------------------------------------------------------------------
    # 3. MATCH & MATCHES
    # -------------------------------------------------------------------------
    elif subcmd == "match":
        if len(args) < 2:
            print_fn("Usage: /jobs match <job_id> [--explain]\n")
            return
        job_id = args[1]
        explain = "--explain" in args

        service = matching_service or MatchingService(repository=career_repo)
        try:
            res = service.match_job(job_id)
        except Exception as exc:
            print_fn(f"[Job Match Error] Matching failed: {exc}\n")
            return

        job = career_repo.get_job_posting(job_id)
        title = job.title if job else job_id

        if explain:
            print_fn(f"[Detailed Requirements Breakdown] for {title}")
            for m in res.requirement_matches:
                print_fn(f"  {m.requirement.raw_text}: [{m.status}]")
            print_fn("")
        else:
            print_fn(f"[Job Match] {title}")
            sb = res.score_breakdown
            score_str = f"{sb.overall_score}%" if sb.overall_score is not None else "[N/A - INSUFFICIENT_EVIDENCE]"
            cov_str = f"{sb.required_coverage * 100:.1f}%" if sb.required_coverage is not None else "N/A"
            print_fn(f"  Match Score:         {score_str}")
            print_fn(f"  Eligibility:         [{res.eligibility.verdict}]")
            print_fn(f"  Trust Status:        [{res.verification_status}]")
            print_fn(f"  Required Coverage:   {cov_str}\n")

    elif subcmd == "matches":
        service = matching_service or MatchingService(repository=career_repo)
        try:
            recs = service.list_recommendations()
        except Exception as exc:
            print_fn(f"[Job Matching Error] Recommendation query failed: {exc}\n")
            return

        scored_recs = [r for r in recs if not r[1].is_insufficient_evidence]
        insufficient_recs = [r for r in recs if r[1].is_insufficient_evidence]

        print_fn(f"Top Job Recommendations for Master CV ({len(scored_recs)}):")
        for j, r in scored_recs:
            print_fn(f"  - {j.title}")

        if insufficient_recs:
            print_fn(f"\nOpportunities Requiring Additional Evidence ({len(insufficient_recs)}):")
            for j, r in insufficient_recs:
                print_fn(f"  - {j.title} [N/A - INSUFFICIENT_EVIDENCE]")
            print_fn("  Note: Numerical score N/A (INSUFFICIENT_EVIDENCE)")
        print_fn("")

    # -------------------------------------------------------------------------
    # 4. TAILOR
    # -------------------------------------------------------------------------
    elif subcmd == "tailor":
        if len(args) < 2:
            print_fn("Usage: /jobs tailor <job_id>\n")
            return

        tailor_sub = args[1].lower()

        if tailor_sub == "review":
            if len(args) < 3:
                print_fn("Usage: /jobs tailor review <tcv_id>\n")
                return
            tcv_id = args[2]
            tcv = career_repo.get_tailored_cv(tcv_id, decrypt=True)
            if tcv is None:
                print_fn(f"[Jobs Tailoring Error] Tailored CV '{tcv_id}' not found.\n")
                return

            job = career_repo.get_job_posting(tcv.job_id)
            job_title = job.title if job else "Unknown Role"
            emp = career_repo.get_employer(job.employer_id) if job and job.employer_id else None
            emp_name = emp.name if emp else "Unknown Employer"

            is_stale, _ = career_repo.check_tailored_cv_staleness(tcv.id)
            staleness_str = "STALE" if is_stale else "CURRENT"

            print_fn(f"[Tailored CV Review] {job_title} (ID: {tcv.id})")
            print_fn(f"  Approval State:      [{tcv.approval_state}]")
            print_fn(f"  Staleness Status:    [{staleness_str}]")
            print_fn(f"  Target Job:          {job_title} at {emp_name}")
            print_fn("  [Section Diffs & Adjustments]")
            for d in (tcv.diffs or []):
                print_fn(f"    {d.field_name}: [{d.diff_type}]")

            claims = tcv.claims or []
            pending_claims = [c for c in claims if c.verdict == "NEEDS_REVIEW"]
            rejected_claims = [c for c in claims if c.verdict == "REJECTED"]
            decisions = {d.claim_id: d for d in career_repo.get_claim_decisions(tcv_id)}

            print_fn(f"  [Pending Review Claims ({len(pending_claims)}) - Isolated from Usable Draft]:")
            for c in pending_claims:
                dec_rec = decisions.get(c.claim_id)
                if dec_rec:
                    dec_tag = f"DECIDED: {dec_rec.decision}"
                    user_note = dec_rec.notes
                else:
                    dec_tag = "AWAITING DECISION"
                    user_note = getattr(c, "user_note", None)
                print_fn(f"    Claim ID: {c.claim_id} [{dec_tag}]")
                print_fn(f"      Text: {c.tailored_text}")
                if user_note:
                    print_fn(f"      User Note: {user_note}")

            print_fn(f"  [Rejected Audit Log ({len(rejected_claims)} ungrounded claims purged)]:")
            for r in rejected_claims:
                print_fn(f"    - {r.tailored_text} ({r.rationale or 'Hallucination prevention'})")
            print_fn("")

        elif tailor_sub == "decide":
            if len(args) < 5:
                print_fn("Usage: /jobs tailor decide <tcv_id> <claim_id> <accept|reject> [note]\n")
                return
            tcv_id = args[2]
            claim_id = args[3]
            decision = args[4].lower()
            note = " ".join(args[5:]).strip() if len(args) > 5 else None

            if decision not in ("accept", "reject"):
                print_fn("Decision must be 'accept' or 'reject'\n")
                return

            dec_upper = "ACCEPTED" if decision == "accept" else "REJECTED"
            try:
                career_repo.record_claim_decision(tcv_id, claim_id, dec_upper, notes=note)
            except Exception as exc:
                print_fn(f"[Jobs Tailoring Error] Failed to record decision: {exc}\n")
                return

            print_fn("[Tailored CV Decision Recorded]")
            print_fn(f"  Tailored CV ID:  {tcv_id}")
            print_fn(f"  Claim ID:        {claim_id}")
            print_fn(f"  Decision:        [{dec_upper}]")
            if note:
                print_fn(f"  User Note:       {note}")
            print_fn("")

        elif tailor_sub == "approve":
            if len(args) < 3:
                print_fn("Usage: /jobs tailor approve <tcv_id> [--confirm]\n")
                return
            tcv_id = args[2]
            confirm = "--confirm" in args

            if not confirm:
                print_fn(f"[Approval Warning] Approving tailored CV '{tcv_id}' requires explicit confirmation with --confirm flag.\n")
                return

            # Undecided claims check
            tcv = career_repo.get_tailored_cv(tcv_id, decrypt=True)
            if tcv is None:
                print_fn(f"[Jobs Tailoring Error] Tailored CV '{tcv_id}' not found.\n")
                return

            decisions = {d.claim_id: d for d in career_repo.get_claim_decisions(tcv_id)}
            pending = [c for c in (tcv.claims or []) if c.verdict == "NEEDS_REVIEW" and c.claim_id not in decisions]
            if pending:
                print_fn(f"[Jobs Tailoring Error] Approval rejected: Cannot approve with {len(pending)} undecided pending claim(s).\n")
                return

            # Staleness check
            is_stale, stale_reason = career_repo.check_tailored_cv_staleness(tcv_id)
            if is_stale:
                print_fn(f"[Jobs Tailoring Error] Approval rejected: Cannot approve stale tailored CV ({stale_reason}).\n")
                return

            try:
                approved = career_repo.approve_tailored_cv(tcv_id, user_confirmation=True)
            except Exception as exc:
                print_fn(f"[Jobs Tailoring Error] Approval failed: {exc}\n")
                return

            print_fn("[Tailored CV Approved]")
            print_fn(f"  Tailored CV ID:  {approved.id}")
            print_fn(f"  Approval State:  [APPROVED]")
            print_fn(f"  Approved At:     {approved.approved_at}")
            print_fn("  Status:          Approved for application packaging and downstream workflows.\n")

        elif tailor_sub == "export":
            if len(args) < 3:
                print_fn("Usage: /jobs tailor export <tcv_id> [--format pdf|docx|all]\n")
                return
            tcv_id = args[2]
            fmt = "PDF"
            if "--format" in args:
                idx = args.index("--format")
                if idx + 1 < len(args):
                    fmt = args[idx + 1].upper()

            if fmt not in ("PDF", "DOCX", "ALL"):
                print_fn(f"[Jobs Tailor Export Error] Invalid format '{fmt}'. Valid formats: PDF, DOCX, ALL.\n")
                return

            exp_svc = export_service or CVExportService(repository=career_repo)
            try:
                if fmt == "ALL":
                    r_pdf = exp_svc.export_cv(tcv_id=tcv_id, format_type="PDF")
                    r_docx = exp_svc.export_cv(tcv_id=tcv_id, format_type="DOCX")
                    print_fn("[Tailored CV Export Complete - Both Formats]")
                    print_fn(f"  [{r_pdf.format}]  {r_pdf.storage_path} [VALIDATED] Attachment Record: {r_pdf.attachment_id}")
                    print_fn(f"  [{r_docx.format}] {r_docx.storage_path} [VALIDATED] Attachment Record: {r_docx.attachment_id}\n")
                else:
                    r = exp_svc.export_cv(tcv_id=tcv_id, format_type=fmt)
                    print_fn("[Tailored CV Export Complete]")
                    print_fn(f"  [{r.format}] {r.storage_path} [VALIDATED] Attachment Record: {r.attachment_id}\n")
            except Exception as exc:
                print_fn(f"[Jobs Tailor Export Error] Export failed: {exc}\n")

        elif tailor_sub == "exports":
            if len(args) < 3:
                print_fn("Usage: /jobs tailor exports <tcv_id>\n")
                return
            tcv_id = args[2]
            exp_svc = export_service or CVExportService(repository=career_repo)
            arts = exp_svc.list_exports(tcv_id)
            if not arts:
                print_fn("No exported document artifacts recorded for tailored CV.\n")
                return

            print_fn(f"[Exported Document Artifacts for Tailored CV: {tcv_id}]")
            for a in arts:
                print_fn(f"  [{a.format}] {a.storage_path} [VALIDATED] (SHA: {a.file_sha256[:16]}...)")
            print_fn("")

        else:
            # Generate tailored CV for job
            job_id = tailor_sub
            job = career_repo.get_job_posting(job_id)
            if job is None:
                print_fn(f"Job posting '{job_id}' not found.\n")
                return

            v_svc = kwargs.get("vault_service") or CVVaultService(career_repo)
            svc = tailoring_service or CVTailoringService(repository=career_repo, vault_service=v_svc)
            try:
                res = svc.tailor_for_job(job_id)
            except Exception as exc:
                print_fn(f"[CV Tailoring Error] Tailoring generation failed: {exc}\n")
                return

            if res.generation_status != "SUCCESS" or not res.tailored_profile:
                print_fn(f"[CV Tailoring Error] Tailoring generation failed: [{res.error_category}] {res.generation_summary}")
                print_fn("Automatic deterministic fallback is disabled by policy.\n")
                return

            emp = career_repo.get_employer(job.employer_id) if job and job.employer_id else None
            emp_name = emp.name if emp else "Unknown Employer"

            print_fn(f"[CV Tailoring Engine] Tailored Profile for {job.title}")
            print_fn(f"  Employer:            {emp_name}")
            print_fn(f"  Job Content Hash:    {res.job_content_hash}")
            print_fn(f"  Master CV Version:   v{res.master_cv_version}.0")
            print_fn(f"  Grounded Status:     [{res.generation_status}]")
            print_fn(f"  Claims Grounding:    {len(res.claims)} claims evaluated")
            print_fn("  Approval State:      [PENDING_REVIEW]")
            tcv_id = getattr(res, "tailored_cv_id", None) or getattr(res, "id", None) or "draft"
            print_fn(f"  Tailored CV ID:      {tcv_id}")
            print_fn("  Next Steps:")
            print_fn(f"    1. Review proposed changes:    /jobs tailor review {tcv_id}")
            print_fn(f"    2. Accept or reject claims:    /jobs tailor decide {tcv_id} <claim_id> <accept|reject>")
            print_fn(f"    3. Approve tailored CV:        /jobs tailor approve {tcv_id} --confirm\n")

    # -------------------------------------------------------------------------
    # 5. PACKAGE
    # -------------------------------------------------------------------------
    elif subcmd == "package":
        if len(args) < 2:
            print_fn("Usage: /jobs package <create|review|edit|validate|list>\n")
            return
        pkg_act = args[1].lower()
        pkg_svc = package_service or ApplicationPackageService(repository=career_repo)

        if pkg_act == "create":
            if len(args) < 3:
                print_fn("Usage: /jobs package create <job_id>\n")
                return
            job_id = args[2]
            try:
                rec = pkg_svc.create_package(job_id)
            except Exception as exc:
                print_fn(f"[Package Assembly Error] {exc}\n")
                return

            job = career_repo.get_job_posting(job_id)
            emp = career_repo.get_employer(job.employer_id) if job and job.employer_id else None
            emp_name = emp.name if emp else "Unknown"

            missing = [
                q.question_id
                for q in (rec.manifest.questions if rec.manifest else [])
                if q.is_mandatory and (q.classification == "NEEDS_USER_INPUT" or not q.answer_text)
            ]

            print_fn("[Application Package Assembled]")
            print_fn(f"  Job:                 {job.title} at {emp_name}")
            print_fn(f"  Package ID:          {rec.id}")
            print_fn(f"  Package Version:     v{rec.package_version}")
            print_fn(f"  Status:              [{rec.status}]")
            print_fn(f"  Canonical Hash:      {rec.manifest_hash}")
            if missing:
                print_fn(f"  [ACTION REQUIRED] Missing mandatory answers: {', '.join(missing)}")
            print_fn("")

        elif pkg_act == "review":
            if len(args) < 3:
                print_fn("Usage: /jobs package review <pkg_id>\n")
                return
            pkg_id = args[2]
            try:
                pkg_rec, val = pkg_svc.review_package(pkg_id)
            except Exception as exc:
                print_fn(f"[Package Review Error] {exc}\n")
                return

            job = career_repo.get_job_posting(pkg_rec.job_id)
            emp = career_repo.get_employer(job.employer_id) if job and job.employer_id else None
            emp_name = emp.name if emp else "Unknown"
            m = pkg_rec.manifest

            print_fn(f"[Application Package Review] {job.title} at {emp_name} (Package ID: {pkg_rec.id})")
            print_fn(f"  Package Version:     v{pkg_rec.package_version}")
            print_fn(f"  Status:              [{pkg_rec.status}]")
            print_fn(f"  Manifest Hash:       {pkg_rec.manifest_hash}")
            print_fn(f"  [File Attachments ({len(m.attachments)})]:")
            for att in m.attachments:
                print_fn(f"    - {att.attachment_type}: {att.storage_path} (SHA: {att.file_sha256[:16]}...)")
            print_fn("  [Cover Letter Draft]:")
            if m.cover_letter:
                print_fn(f"    Words: {m.cover_letter.word_count}")
            print_fn("  [Recruiter Outreach Message]:")
            if m.recruiter_message:
                print_fn(f"    Words: {m.recruiter_message.word_count}")
            print_fn(f"  [Application Questions & Answers ({len(m.questions)})]:")
            for q in m.questions:
                print_fn(f"    - {q.question_id}: {q.question_text} -> {q.answer_text or '[NOT ANSWERED]'}")
            print_fn("  [SAFETY NOTICE]: This application package is assembled for candidate review only.")
            print_fn("  Amane never submits applications or contacts employers automatically.\n")

        elif pkg_act == "edit":
            if len(args) < 3:
                print_fn("Usage: /jobs package edit <pkg_id> --question <id> --answer <text>\n")
                return
            pkg_id = args[2]
            q_id = None
            ans = None
            if "--question" in args:
                idx = args.index("--question")
                if idx + 1 < len(args):
                    q_id = args[idx + 1]
            if "--answer" in args:
                idx = args.index("--answer")
                if idx + 1 < len(args):
                    ans = args[idx + 1]

            if not q_id or ans is None:
                print_fn("Usage: /jobs package edit <pkg_id> --question <id> --answer <text>\n")
                return

            try:
                new_pkg = pkg_svc.edit_question(pkg_id, q_id, ans)
            except Exception as exc:
                print_fn(f"[Package Edit Error] {exc}\n")
                return

            print_fn("[Package Q&A Updated]")
            print_fn(f"  Package ID:      {new_pkg.id}")
            print_fn(f"  Version:         v{new_pkg.package_version}")
            print_fn(f"  Question ID:     {q_id}")
            print_fn(f"  Answer:          {ans}")
            print_fn("  Status:          [GROUNDED] (Provenance: user_input)\n")

        elif pkg_act == "validate":
            if len(args) < 3:
                print_fn("Usage: /jobs package validate <pkg_id>\n")
                return
            pkg_id = args[2]
            try:
                pkg_rec = pkg_svc._resolve_package(pkg_id, decrypt=True)
                val = pkg_svc.validator.validate_package(pkg_rec.manifest)
            except Exception as exc:
                print_fn(f"[Package Validation Error] {exc}\n")
                return

            st = "PASS" if val.is_valid else "FAIL"
            print_fn("[Application Package Validation]")
            print_fn(f"  Package ID:          {pkg_id}")
            print_fn(f"  Integrity Status:    [{st}]")
            if not val.is_valid:
                for err in val.errors:
                    print_fn(f"    - {err}")
            print_fn("")

        elif pkg_act == "list":
            target_job_id = args[2] if len(args) > 2 else None
            try:
                pkgs = pkg_svc.list_packages(job_id=target_job_id, decrypt=False)
            except Exception as exc:
                print_fn(f"[Package List Error] {exc}\n")
                return

            print_fn(f"[Application Packages ({len(pkgs)})]")
            for p in pkgs:
                print_fn(f"  {p.id} (v{p.package_version}) - Status: [{p.status}]")
            print_fn("")

        elif pkg_act == "seal":
            if len(args) < 3:
                print_fn("Usage: /jobs package seal <pkg_id>\n")
                return
            pkg_id = args[2]
            try:
                seal = pkg_svc.seal_package(pkg_id)
            except Exception as exc:
                print_fn(f"[Package Seal Error] {exc}\n")
                return

            print_fn("[Application Package Sealed]")
            print_fn(f"  Package ID:          {pkg_id}")
            print_fn(f"  Seal ID:             {seal.id}")
            print_fn("  Status:              [SEALED]")
            print_fn(f"  Sealed Manifest SHA: {seal.sealed_manifest_hash}\n")

        elif pkg_act == "approve":
            if len(args) < 3:
                print_fn("Usage: /jobs package approve <pkg_id> [--confirm]\n")
                return
            pkg_id = args[2]
            confirm = "--confirm" in args
            if not confirm:
                print_fn("[EXPLICIT USER APPROVAL REQUIRED] Approving an application package issues a single-use authorization token.")
                print_fn("Pass --confirm to approve.\n")
                return

            try:
                auth_rec = pkg_svc.approve_package(pkg_id, user_confirmation=True)
            except Exception as exc:
                print_fn(f"[Package Approval Error] {exc}\n")
                return

            print_fn("[Package Submission Approved]")
            print_fn(f"  Package ID:          {pkg_id}")
            print_fn(f"  Authorization ID:    {auth_rec.id}")
            print_fn("  Status:              [APPROVED]")
            print_fn(f"  Expires At:          {auth_rec.expires_at}\n")

        elif pkg_act == "status":
            if len(args) < 3:
                print_fn("Usage: /jobs package status <pkg_id>\n")
                return
            pkg_id = args[2]
            try:
                st = pkg_svc.get_package_status(pkg_id)
            except Exception as exc:
                print_fn(f"[Package Status Error] {exc}\n")
                return

            print_fn("[Package Lifecycle Status]")
            print_fn(f"  Package ID:          {pkg_id}")
            print_fn(f"  Status:              [{st['status']}]")
            print_fn(f"  Sealed:              [{'YES' if st['sealed'] else 'NO'}]")
            print_fn(f"  Approved:            [{'YES' if st['approved'] else 'NO'}]\n")

        elif pkg_act == "verify":
            if len(args) < 3:
                print_fn("Usage: /jobs package verify <pkg_id>\n")
                return
            pkg_id = args[2]
            try:
                res = pkg_svc.verify_sealed_package(pkg_id)
            except Exception as exc:
                print_fn(f"[Package Verification Error] {exc}\n")
                return

            v_res = "PASS" if res.is_valid else "FAIL"
            print_fn("[Sealed Package Verification]")
            print_fn(f"  Package ID:          {pkg_id}")
            print_fn(f"  Verification Result: [{v_res}]\n")

        elif pkg_act == "revoke":
            if len(args) < 3:
                print_fn("Usage: /jobs package revoke <pkg_id> [--confirm] [--reason <text>]\n")
                return
            pkg_id = args[2]
            confirm = "--confirm" in args
            reason = "Revoked by user"
            if "--reason" in args:
                idx = args.index("--reason")
                if idx + 1 < len(args):
                    reason = args[idx + 1]

            if not confirm:
                print_fn("[EXPLICIT CONFIRMATION REQUIRED] Pass --confirm to revoke package approval.\n")
                return

            try:
                pkg_svc.revoke_package_approval(pkg_id, reason=reason, user_confirmation=True)
            except Exception as exc:
                print_fn(f"[Package Revoke Error] {exc}\n")
                return

            print_fn("[Package Approval Revoked]")
            print_fn(f"  Package ID:          {pkg_id}")
            print_fn(f"  Revocation Reason:   {reason}\n")

        else:
            print_fn(f"Unknown package action '{pkg_act}'. Valid actions: create, review, edit, validate, list, seal, approve, status, verify, revoke.\n")

    # -------------------------------------------------------------------------
    # 6. FORM
    # -------------------------------------------------------------------------
    elif subcmd == "form":
        form_cmd_arg = " ".join(args[1:])
        handle_form_command(
            form_cmd_arg,
            print_fn=print_fn,
            prompt_fn=prompt_fn,
            package_service=package_service or ApplicationPackageService(repository=career_repo),
        )

    # -------------------------------------------------------------------------
    # 7. APPLY / WORKFLOW (Gate 6 End-to-End Supervised Workflow)
    # -------------------------------------------------------------------------
    elif subcmd in ("apply", "workflow"):
        if len(args) < 2:
            print_fn("Usage: /jobs apply <job_id> [--form <url_or_file>]\n")
            return
        job_id = args[1]
        form_url = None
        if "--form" in args:
            idx = args.index("--form")
            if idx + 1 < len(args):
                form_url = args[idx + 1]

        if "--confirm" in args:
            print_fn("[Security Error] Blanket '--confirm' has been removed in Gate 6.3. "
                     "Every field must be individually reviewed and confirmed.\n")
            return

        job = career_repo.get_job_posting(job_id)
        if job is None:
            print_fn(f"[Jobs Apply Error] Job posting '{job_id}' not found.\n")
            return

        target_form = form_url or job.official_apply_url or job.source_url
        if not target_form:
            print_fn(f"[Jobs Apply Error] No form URL specified and job '{job_id}' has no apply URL.\n")
            return

        try:
            res = asyncio.run(
                run_end_to_end_application_workflow(
                    job_id=job_id,
                    career_repo=career_repo,
                    form_url_or_path=target_form,
                    package_service=package_service,
                    export_service=export_service,
                    print_fn=print_fn,
                    prompt_fn=prompt_fn,
                )
            )
            print_fn(f"[Application Workflow Result] Completed successfully for '{res.job_title}'.")
        except Exception as exc:
            print_fn(f"[Jobs Apply Error] End-to-end workflow failed: {exc}\n")

    else:
        print_fn(f"Unknown jobs command '{subcmd}'. Type '/jobs' for help.\n")
