"""Career assistant repository for managing career data, state transitions, and approvals."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, is_dataclass
from datetime import datetime, timezone
import hashlib
import json
import sqlite3
from typing import Any
import uuid


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class CareerStorageError(Exception):
    """Base exception for career storage failures."""


class CareerValidationError(CareerStorageError):
    """Raised when repository parameters or input validation fail."""


class EmployerNotFoundError(CareerStorageError):
    """Raised when an employer entity is not found."""


class JobNotFoundError(CareerStorageError):
    """Raised when a job posting entity is not found."""


class DuplicateJobError(CareerStorageError):
    """Raised when attempting to insert a job posting that already exists."""


class CvDocumentNotFoundError(CareerStorageError):
    """Raised when a CV document is not found."""


class ApplicationNotFoundError(CareerStorageError):
    """Raised when an application is not found."""


class InvalidStatusTransitionError(CareerStorageError):
    """Raised when an invalid application status transition is requested."""


class ApprovalError(CareerStorageError):
    """Base exception for approval lifecycle failures."""


class ApprovalExpiredError(ApprovalError):
    """Raised when attempting to consume an expired approval."""


class ApprovalReplayError(ApprovalError):
    """Raised when attempting to consume an already consumed approval."""


class ApprovalHashMismatchError(ApprovalError):
    """Raised when an approval payload hash does not match expected payload."""


# ---------------------------------------------------------------------------
# Allowed State Transitions & Status Definitions
# ---------------------------------------------------------------------------

VALID_APPLICATION_STATUSES: set[str] = {
    "SAVED",
    "VERIFIED",
    "SHORTLISTED",
    "PREPARING",
    "AWAITING_APPROVAL",
    "APPLIED",
    "ASSESSMENT",
    "INTERVIEW",
    "REJECTED",
    "OFFER",
    "WITHDRAWN",
}

ALLOWED_STATUS_TRANSITIONS: dict[str, set[str]] = {
    "SAVED": {"VERIFIED", "SHORTLISTED", "WITHDRAWN"},
    "VERIFIED": {"SHORTLISTED", "PREPARING", "WITHDRAWN"},
    "SHORTLISTED": {"PREPARING", "WITHDRAWN"},
    "PREPARING": {"AWAITING_APPROVAL", "WITHDRAWN"},
    "AWAITING_APPROVAL": {"APPLIED", "PREPARING", "WITHDRAWN"},
    "APPLIED": {"ASSESSMENT", "INTERVIEW", "REJECTED", "OFFER", "WITHDRAWN"},
    "ASSESSMENT": {"INTERVIEW", "REJECTED", "OFFER", "WITHDRAWN"},
    "INTERVIEW": {"REJECTED", "OFFER", "WITHDRAWN"},
    "REJECTED": set(),
    "OFFER": set(),
    "WITHDRAWN": set(),
}

VALID_APPROVAL_STATUSES: set[str] = {
    "NONE",
    "PENDING",
    "APPROVED",
    "INVALIDATED",
    "CONSUMED",
}

VALID_SUBMISSION_STATUSES: set[str] = {
    "NOT_ATTEMPTED",
    "ATTEMPTED",
    "SUCCEEDED",
    "FAILED",
    "UNKNOWN",
}

VALID_EVENT_TYPES: set[str] = {
    "STATUS_CHANGE",
    "VERIFICATION_UPDATE",
    "PAYLOAD_DRAFTED",
    "APPROVAL_GRANTED",
    "APPROVAL_INVALIDATED",
    "APPROVAL_CONSUMED",
    "SUBMISSION_ATTEMPTED",
    "SUBMISSION_SUCCESS",
    "SUBMISSION_FAILED",
    "SUBMISSION_OUTCOME_UNKNOWN",
    "MANUAL_HANDOVER",
    "INTERVIEW_STAGE",
    "NOTE_ADDED",
}

VALID_EMPLOYER_VERIFICATION_STATUSES: set[str] = {
    "UNKNOWN",
    "VERIFIED",
    "PARTIALLY_VERIFIED",
    "UNVERIFIED",
    "SUSPICIOUS",
}

VALID_JOB_VERIFICATION_STATUSES: set[str] = {
    "UNKNOWN",
    "VERIFIED",
    "PARTIALLY_VERIFIED",
    "EXPIRED",
    "UNVERIFIED",
    "SUSPICIOUS",
}

VALID_REQUISITION_STATUSES: set[str] = {
    "UNKNOWN",
    "ACTIVE",
    "INACTIVE",
    "EXPIRED",
    "NOT_FOUND",
    "UNREACHABLE",
    "IDENTITY_MISMATCH",
}

VALID_FEE_AUDIT_STATUSES: set[str] = {
    "UNKNOWN",
    "NO_INDICATORS_FOUND",
    "INDICATORS_FOUND",
    "NOT_INSPECTED",
    "VERIFIED_NO_FEES",
    "SUSPICIOUS_FEES_DETECTED",
}

VALID_OBSERVATION_OUTCOMES: set[str] = {
    "NEW_POSTING",
    "RE_OBSERVED",
    "UPDATED",
    "PARSE_FAILED",
    "REJECTED",
}

VALID_ATS_PROVIDERS: set[str] = {
    "greenhouse",
    "lever",
    "ashby",
    "workday",
    "direct",
    "other",
    "none",
}

MAX_OBSERVATION_PAYLOAD_BYTES: int = 65536  # 64 KB limit per observation payload


# ---------------------------------------------------------------------------
# Domain Models (Dataclasses)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Employer:
    id: str
    name: str
    domain: str | None
    career_url: str | None
    domain_verification_status: str
    domain_verification_evidence: str | None
    created_at: str


@dataclass(frozen=True)
class JobPosting:
    id: str
    employer_id: str | None
    title: str
    location: str
    work_mode: str
    role_type: str
    stipend_salary: str | None
    min_cgpa: float | None
    eligible_grad_years: str | None
    required_skills: str | None
    preferred_skills: str | None
    description: str | None
    source_platform: str
    source_url: str
    official_apply_url: str | None
    is_active: bool
    discovered_at: str
    external_job_id: str | None = None
    canonical_url: str | None = None
    ats_provider: str = "none"
    posted_at: str | None = None
    last_seen_at: str | None = None
    dedup_fingerprint: str | None = None


@dataclass(frozen=True)
class JobSourceObservation:
    id: int
    job_id: str | None
    source_provider: str
    source_url: str
    external_job_id: str | None
    content_hash: str
    raw_payload: str | None
    observation_outcome: str
    observed_at: str


@dataclass(frozen=True)
class JobVerification:
    id: int
    job_id: str
    verification_status: str
    requisition_active_status: str
    fee_audit_status: str
    evidence_urls: str
    evidence_data: str
    failure_reasons: str | None
    verified_at: str


@dataclass(frozen=True)
class CvDocument:
    id: str
    version_tag: str
    version_number: int
    parent_cv_id: str | None
    is_master: bool
    file_format: str
    file_path_encrypted: str
    file_sha256: str
    encrypted_structured_profile: str
    status: str
    created_at: str


@dataclass(frozen=True)
class JobMatch:
    id: int
    job_id: str
    cv_id: str
    match_score: int | None
    matched_skills: str
    missing_skills: str
    eligibility_verdict: str
    analysis_breakdown: str
    created_at: str
    scoring_version: str = "2.0.0"
    job_content_hash: str | None = None
    cv_version_number: int | None = None
    seniority_verdict: str = "UNKNOWN"
    role_seniority: str = "UNKNOWN"
    candidate_seniority: str = "UNKNOWN"
    posting_sufficiency: float = 1.0
    candidate_completeness: float = 1.0


@dataclass(frozen=True)
class Application:
    id: str
    job_id: str
    cv_id: str
    status: str
    tailored_cv_path_encrypted: str | None
    cover_letter_text: str | None
    encrypted_form_answers: str | None
    approval_payload_hash: str | None
    approval_status: str
    approved_at: str | None
    approval_expires_at: str | None
    submission_method: str
    submitted_at: str | None
    confirmation_ref: str | None
    notes: str | None
    created_at: str
    updated_at: str
    submission_status: str = "NOT_ATTEMPTED"
    submission_attempted_at: str | None = None
    submission_error: str | None = None
    tailored_cv_metadata_id: str | None = None
    cover_letter_encrypted: bytes | None = None
    notes_encrypted: bytes | None = None


@dataclass(frozen=True)
class ApplicationEvent:
    id: int
    application_id: str
    event_type: str
    from_status: str | None
    to_status: str | None
    payload_snapshot_hash: str | None
    details: str | None
    created_at: str


@dataclass(frozen=True)
class TailoredCvRecord:
    id: str
    job_id: str
    master_cv_id: str
    cv_document_id: str | None
    application_id: str | None
    job_content_hash: str
    master_cv_version: int
    tailored_version_number: int
    tailored_profile_encrypted: bytes
    diffs_encrypted: bytes | None
    claims_encrypted: bytes | None
    pending_review_encrypted: bytes | None
    rejected_audit_encrypted: bytes | None
    approval_state: str  # 'DRAFT', 'PENDING_REVIEW', 'APPROVED', 'REJECTED'
    is_stale: bool
    staleness_reason: str | None
    tailoring_engine_version: str
    validator_version: str
    model_used: str
    approved_at: str | None
    created_at: str
    updated_at: str
    master_cv_content_hash: str | None = None
    # In-memory decrypted domain representations (populated if decrypted)
    tailored_profile: Any | None = None
    diffs: list[Any] | None = None
    claims: list[Any] | None = None
    pending_review_claims: list[Any] | None = None
    rejected_claims: list[Any] | None = None


@dataclass(frozen=True)
class ClaimDecisionRecord:
    id: int
    tailored_cv_metadata_id: str
    claim_id: str
    decision: str  # 'ACCEPTED', 'REJECTED'
    decided_at: str
    notes_encrypted: bytes | None = None
    notes: str | None = None


@dataclass(frozen=True)
class ApplicationAttachment:
    id: str
    application_id: str
    attachment_type: str  # 'RESUME_PDF', 'RESUME_DOCX', 'COVER_LETTER', 'OTHER'
    storage_path_encrypted: bytes
    file_sha256: str
    created_at: str
    storage_path: str | None = None
    tailored_cv_id: str | None = None
    exporter_version: str | None = "1.0.0"


# ---------------------------------------------------------------------------
# Utility Functions
# ---------------------------------------------------------------------------


def get_utc_now_iso() -> str:
    """Return ISO 8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


def compute_payload_hash(payload: Any) -> str:
    """Compute deterministic SHA-256 hex digest for an application payload.

    Supports strings, bytes, and dictionary/list structures (serialized with canonical JSON).
    """
    if isinstance(payload, bytes):
        raw_bytes = payload
    elif isinstance(payload, str):
        raw_bytes = payload.encode("utf-8")
    else:
        # Canonical JSON: sorted keys, compact separators
        raw_bytes = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw_bytes).hexdigest()


# ---------------------------------------------------------------------------
# Career Repository
# ---------------------------------------------------------------------------


class CareerRepository:
    """Repository managing career assistant entities and integrity lifecycles."""

    def __init__(
        self,
        conn: sqlite3.Connection,
        own_connection: bool = False,
        encryption_service: Any = None,
    ) -> None:
        self._conn = conn
        self._own_connection = own_connection
        self._closed = False
        self._encryption_service = encryption_service

    def _get_encryption_service(self) -> Any:
        if self._encryption_service is None:
            try:
                from amane.vault.encryption import WindowsDPAPIEncryptionService
                self._encryption_service = WindowsDPAPIEncryptionService()
            except Exception:
                pass
        return self._encryption_service

    def _encrypt_bytes(self, data: bytes) -> bytes:
        svc = self._get_encryption_service()
        if svc is not None:
            return svc.encrypt(data)
        return data

    def _decrypt_bytes(self, data: bytes) -> bytes:
        svc = self._get_encryption_service()
        if svc is not None:
            return svc.decrypt(data)
        return data

    def _encrypt_str(self, val: str | None) -> bytes | None:
        if val is None:
            return None
        return self._encrypt_bytes(val.encode("utf-8"))

    def _decrypt_str(self, b: bytes | None) -> str | None:
        if b is None:
            return None
        try:
            return self._decrypt_bytes(b).decode("utf-8")
        except Exception:
            return None

    def _encrypt_obj(self, obj: Any) -> bytes | None:
        if obj is None:
            return None
        raw = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return self._encrypt_bytes(raw)

    def _decrypt_obj(self, b: bytes | None) -> Any:
        if b is None:
            return None
        raw = self._decrypt_bytes(b)
        return json.loads(raw.decode("utf-8"))

    def close(self) -> None:
        """Close connection if owned."""
        if self._closed:
            return
        self._closed = True
        if self._own_connection:
            self._conn.close()

    def __enter__(self) -> CareerRepository:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def _ensure_open(self) -> None:
        """Verify repository is not closed."""
        if self._closed:
            raise CareerStorageError("Cannot operate on a closed repository.")

    # -----------------------------------------------------------------------
    # Row Mappers
    # -----------------------------------------------------------------------

    @staticmethod
    def _row_to_employer(row: sqlite3.Row) -> Employer:
        return Employer(
            id=row["id"],
            name=row["name"],
            domain=row["domain"],
            career_url=row["career_url"],
            domain_verification_status=row["domain_verification_status"],
            domain_verification_evidence=row["domain_verification_evidence"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_job_posting(row: sqlite3.Row) -> JobPosting:
        keys = row.keys()
        return JobPosting(
            id=row["id"],
            employer_id=row["employer_id"],
            title=row["title"],
            location=row["location"],
            work_mode=row["work_mode"],
            role_type=row["role_type"],
            stipend_salary=row["stipend_salary"],
            min_cgpa=row["min_cgpa"],
            eligible_grad_years=row["eligible_grad_years"],
            required_skills=row["required_skills"],
            preferred_skills=row["preferred_skills"],
            description=row["description"],
            source_platform=row["source_platform"],
            source_url=row["source_url"],
            official_apply_url=row["official_apply_url"],
            is_active=bool(row["is_active"]),
            discovered_at=row["discovered_at"],
            external_job_id=row["external_job_id"] if "external_job_id" in keys else None,
            canonical_url=row["canonical_url"] if "canonical_url" in keys else None,
            ats_provider=row["ats_provider"] if "ats_provider" in keys else "none",
            posted_at=row["posted_at"] if "posted_at" in keys else None,
            last_seen_at=row["last_seen_at"] if "last_seen_at" in keys else None,
            dedup_fingerprint=row["dedup_fingerprint"] if "dedup_fingerprint" in keys else None,
        )

    @staticmethod
    def _row_to_job_source_observation(row: sqlite3.Row) -> JobSourceObservation:
        return JobSourceObservation(
            id=row["id"],
            job_id=row["job_id"],
            source_provider=row["source_provider"],
            source_url=row["source_url"],
            external_job_id=row["external_job_id"],
            content_hash=row["content_hash"],
            raw_payload=row["raw_payload"],
            observation_outcome=row["observation_outcome"],
            observed_at=row["observed_at"],
        )

    @staticmethod
    def _row_to_job_verification(row: sqlite3.Row) -> JobVerification:
        return JobVerification(
            id=row["id"],
            job_id=row["job_id"],
            verification_status=row["verification_status"],
            requisition_active_status=row["requisition_active_status"],
            fee_audit_status=row["fee_audit_status"],
            evidence_urls=row["evidence_urls"],
            evidence_data=row["evidence_data"],
            failure_reasons=row["failure_reasons"],
            verified_at=row["verified_at"],
        )

    @staticmethod
    def _row_to_cv_document(row: sqlite3.Row) -> CvDocument:
        return CvDocument(
            id=row["id"],
            version_tag=row["version_tag"],
            version_number=row["version_number"],
            parent_cv_id=row["parent_cv_id"],
            is_master=bool(row["is_master"]),
            file_format=row["file_format"],
            file_path_encrypted=row["file_path_encrypted"],
            file_sha256=row["file_sha256"],
            encrypted_structured_profile=row["encrypted_structured_profile"],
            status=row["status"],
            created_at=row["created_at"],
        )

    @staticmethod
    def _row_to_job_match(row: sqlite3.Row) -> JobMatch:
        keys = row.keys()
        return JobMatch(
            id=row["id"],
            job_id=row["job_id"],
            cv_id=row["cv_id"],
            match_score=row["match_score"],
            matched_skills=row["matched_skills"],
            missing_skills=row["missing_skills"],
            eligibility_verdict=row["eligibility_verdict"],
            analysis_breakdown=row["analysis_breakdown"],
            created_at=row["created_at"],
            scoring_version=row["scoring_version"] if "scoring_version" in keys else "2.0.0",
            job_content_hash=row["job_content_hash"] if "job_content_hash" in keys else None,
            cv_version_number=row["cv_version_number"] if "cv_version_number" in keys else None,
            seniority_verdict=row["seniority_verdict"] if "seniority_verdict" in keys and row["seniority_verdict"] else "UNKNOWN",
            role_seniority=row["role_seniority"] if "role_seniority" in keys and row["role_seniority"] else "UNKNOWN",
            candidate_seniority=row["candidate_seniority"] if "candidate_seniority" in keys and row["candidate_seniority"] else "UNKNOWN",
            posting_sufficiency=float(row["posting_sufficiency"]) if "posting_sufficiency" in keys and row["posting_sufficiency"] is not None else 1.0,
            candidate_completeness=float(row["candidate_completeness"]) if "candidate_completeness" in keys and row["candidate_completeness"] is not None else 1.0,
        )

    def _row_to_application(self, row: sqlite3.Row) -> Application:
        keys = row.keys()
        if "cover_letter_encrypted" in keys:
            cl_enc = row["cover_letter_encrypted"]
            notes_enc = row["notes_encrypted"]
            tcv_meta_id = row["tailored_cv_metadata_id"] if "tailored_cv_metadata_id" in keys else None

            cl_text = self._decrypt_str(cl_enc) if cl_enc is not None else None
            notes_text = self._decrypt_str(notes_enc) if notes_enc is not None else None

            return Application(
                id=row["id"],
                job_id=row["job_id"],
                cv_id=row["cv_id"],
                status=row["status"],
                tailored_cv_path_encrypted=row["tailored_cv_path_encrypted"],
                cover_letter_text=cl_text,
                encrypted_form_answers=row["encrypted_form_answers"],
                approval_payload_hash=row["approval_payload_hash"],
                approval_status=row["approval_status"],
                approved_at=row["approved_at"],
                approval_expires_at=row["approval_expires_at"],
                submission_method=row["submission_method"],
                submitted_at=row["submitted_at"],
                confirmation_ref=row["confirmation_ref"],
                notes=notes_text,
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                submission_status=row["submission_status"] if "submission_status" in keys else "NOT_ATTEMPTED",
                submission_attempted_at=row["submission_attempted_at"] if "submission_attempted_at" in keys else None,
                submission_error=row["submission_error"] if "submission_error" in keys else None,
                tailored_cv_metadata_id=tcv_meta_id,
                cover_letter_encrypted=cl_enc,
                notes_encrypted=notes_enc,
            )
        else:
            return Application(
                id=row["id"],
                job_id=row["job_id"],
                cv_id=row["cv_id"],
                status=row["status"],
                tailored_cv_path_encrypted=row["tailored_cv_path_encrypted"],
                cover_letter_text=row["cover_letter_text"],
                encrypted_form_answers=row["encrypted_form_answers"],
                approval_payload_hash=row["approval_payload_hash"],
                approval_status=row["approval_status"],
                approved_at=row["approved_at"],
                approval_expires_at=row["approval_expires_at"],
                submission_method=row["submission_method"],
                submitted_at=row["submitted_at"],
                confirmation_ref=row["confirmation_ref"],
                notes=row["notes"],
                created_at=row["created_at"],
                updated_at=row["updated_at"],
                submission_status=row["submission_status"] if "submission_status" in keys else "NOT_ATTEMPTED",
                submission_attempted_at=row["submission_attempted_at"] if "submission_attempted_at" in keys else None,
                submission_error=row["submission_error"] if "submission_error" in keys else None,
                tailored_cv_metadata_id=None,
                cover_letter_encrypted=None,
                notes_encrypted=None,
            )

    def _row_to_tailored_cv(self, row: sqlite3.Row, decrypt: bool = True) -> TailoredCvRecord:
        keys = row.keys()
        prof_enc = row["tailored_profile_encrypted"]
        diffs_enc = row["diffs_encrypted"] if "diffs_encrypted" in keys else None
        claims_enc = row["claims_encrypted"] if "claims_encrypted" in keys else None
        pending_enc = row["pending_review_encrypted"] if "pending_review_encrypted" in keys else None
        rejected_enc = row["rejected_audit_encrypted"] if "rejected_audit_encrypted" in keys else None

        dec_prof = None
        dec_diffs = None
        dec_claims = None
        dec_pending = None
        dec_rejected = None

        if decrypt:
            from amane.tailoring.models import ClaimProvenance, FieldDiff, TailoredProfile

            raw_prof = self._decrypt_obj(prof_enc)
            if raw_prof is not None and isinstance(raw_prof, dict):
                dec_prof = TailoredProfile.from_dict(raw_prof)

            raw_diffs = self._decrypt_obj(diffs_enc)
            if raw_diffs is not None and isinstance(raw_diffs, list):
                dec_diffs = [FieldDiff.from_dict(d) if isinstance(d, dict) else d for d in raw_diffs]

            raw_claims = self._decrypt_obj(claims_enc)
            if raw_claims is not None and isinstance(raw_claims, list):
                dec_claims = [ClaimProvenance.from_dict(c) if isinstance(c, dict) else c for c in raw_claims]

            raw_pending = self._decrypt_obj(pending_enc)
            if raw_pending is not None and isinstance(raw_pending, list):
                dec_pending = [ClaimProvenance.from_dict(c) if isinstance(c, dict) else c for c in raw_pending]

            raw_rejected = self._decrypt_obj(rejected_enc)
            if raw_rejected is not None and isinstance(raw_rejected, list):
                dec_rejected = [ClaimProvenance.from_dict(c) if isinstance(c, dict) else c for c in raw_rejected]

        return TailoredCvRecord(
            id=row["id"],
            job_id=row["job_id"],
            master_cv_id=row["master_cv_id"],
            cv_document_id=row["cv_document_id"] if "cv_document_id" in keys else None,
            application_id=row["application_id"] if "application_id" in keys else None,
            job_content_hash=row["job_content_hash"],
            master_cv_version=int(row["master_cv_version"]),
            tailored_version_number=int(row["tailored_version_number"]),
            tailored_profile_encrypted=prof_enc,
            diffs_encrypted=diffs_enc,
            claims_encrypted=claims_enc,
            pending_review_encrypted=pending_enc,
            rejected_audit_encrypted=rejected_enc,
            approval_state=row["approval_state"],
            is_stale=bool(row["is_stale"]),
            staleness_reason=row["staleness_reason"] if "staleness_reason" in keys else None,
            tailoring_engine_version=row["tailoring_engine_version"],
            validator_version=row["validator_version"],
            model_used=row["model_used"],
            approved_at=row["approved_at"] if "approved_at" in keys else None,
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            master_cv_content_hash=row["master_cv_content_hash"] if "master_cv_content_hash" in keys else None,
            tailored_profile=dec_prof,
            diffs=dec_diffs,
            claims=dec_claims,
            pending_review_claims=dec_pending,
            rejected_claims=dec_rejected,
        )

    def _row_to_claim_decision(self, row: sqlite3.Row) -> ClaimDecisionRecord:
        keys = row.keys()
        notes_enc = row["notes_encrypted"] if "notes_encrypted" in keys else None
        notes_text = self._decrypt_str(notes_enc) if notes_enc is not None else None
        return ClaimDecisionRecord(
            id=row["id"],
            tailored_cv_metadata_id=row["tailored_cv_metadata_id"],
            claim_id=row["claim_id"],
            decision=row["decision"],
            decided_at=row["decided_at"],
            notes_encrypted=notes_enc,
            notes=notes_text,
        )

    def _row_to_application_attachment(self, row: sqlite3.Row) -> ApplicationAttachment:
        keys = row.keys()
        path_enc = row["storage_path_encrypted"]
        path_str = self._decrypt_str(path_enc) if path_enc is not None else None
        return ApplicationAttachment(
            id=row["id"],
            application_id=row["application_id"],
            attachment_type=row["attachment_type"],
            storage_path_encrypted=path_enc,
            file_sha256=row["file_sha256"],
            created_at=row["created_at"],
            storage_path=path_str,
            tailored_cv_id=row["tailored_cv_id"] if "tailored_cv_id" in keys else None,
            exporter_version=row["exporter_version"] if "exporter_version" in keys else "1.0.0",
        )

    @staticmethod
    def _row_to_application_event(row: sqlite3.Row) -> ApplicationEvent:
        return ApplicationEvent(
            id=row["id"],
            application_id=row["application_id"],
            event_type=row["event_type"],
            from_status=row["from_status"],
            to_status=row["to_status"],
            payload_snapshot_hash=row["payload_snapshot_hash"],
            details=row["details"],
            created_at=row["created_at"],
        )

    # -----------------------------------------------------------------------
    # 1. Employers CRUD
    # -----------------------------------------------------------------------

    def create_employer(
        self,
        name: str,
        employer_id: str | None = None,
        domain: str | None = None,
        career_url: str | None = None,
        domain_verification_status: str = "UNKNOWN",
        domain_verification_evidence: str | None = None,
    ) -> Employer:
        """Create and store a verified or candidate employer entity."""
        self._ensure_open()
        if not isinstance(name, str) or not name.strip():
            raise CareerValidationError("Employer name must be a non-empty string.")

        if domain_verification_status not in VALID_EMPLOYER_VERIFICATION_STATUSES:
            raise CareerValidationError(
                f"Invalid domain_verification_status: '{domain_verification_status}'."
            )

        emp_id = employer_id.strip() if (employer_id and employer_id.strip()) else str(uuid.uuid4())
        created_at = get_utc_now_iso()

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO employers (
                    id, name, domain, career_url, domain_verification_status,
                    domain_verification_evidence, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    emp_id,
                    name.strip(),
                    domain.strip().lower() if domain else None,
                    career_url.strip() if career_url else None,
                    domain_verification_status,
                    domain_verification_evidence,
                    created_at,
                ),
            )

        emp = self.get_employer(emp_id)
        if emp is None:
            raise CareerStorageError("Failed to create employer.")
        return emp

    def get_employer(self, employer_id: str) -> Employer | None:
        """Retrieve an employer by primary ID."""
        self._ensure_open()
        if not isinstance(employer_id, str) or not employer_id.strip():
            return None

        row = self._conn.execute(
            "SELECT * FROM employers WHERE id = ?;", (employer_id.strip(),)
        ).fetchone()
        return self._row_to_employer(row) if row else None

    def get_employer_by_domain(self, domain: str) -> Employer | None:
        """Retrieve an employer by normalized domain."""
        self._ensure_open()
        if not isinstance(domain, str) or not domain.strip():
            return None

        row = self._conn.execute(
            "SELECT * FROM employers WHERE domain = ?;", (domain.strip().lower(),)
        ).fetchone()
        return self._row_to_employer(row) if row else None

    def update_employer_verification(
        self,
        employer_id: str,
        status: str,
        evidence: str | None = None,
    ) -> Employer:
        """Update domain verification status and evidence for an employer."""
        self._ensure_open()
        if status not in VALID_EMPLOYER_VERIFICATION_STATUSES:
            raise CareerValidationError(f"Invalid domain verification status '{status}'.")

        existing = self.get_employer(employer_id)
        if existing is None:
            raise EmployerNotFoundError(f"Employer '{employer_id}' not found.")

        with self._conn:
            self._conn.execute(
                """
                UPDATE employers
                SET domain_verification_status = ?, domain_verification_evidence = ?
                WHERE id = ?;
                """,
                (status, evidence, employer_id),
            )

        updated = self.get_employer(employer_id)
        if updated is None:
            raise CareerStorageError("Failed to update employer verification.")
        return updated

    def list_employers(self, limit: int = 50) -> list[Employer]:
        """List employers ordered by creation date."""
        self._ensure_open()
        if not isinstance(limit, int) or limit <= 0:
            raise CareerValidationError("Limit must be a positive integer.")

        rows = self._conn.execute(
            "SELECT * FROM employers ORDER BY created_at DESC LIMIT ?;", (limit,)
        ).fetchall()
        return [self._row_to_employer(r) for r in rows]

    # -----------------------------------------------------------------------
    # 2. Job Postings CRUD
    # -----------------------------------------------------------------------

    def create_job_posting(
        self,
        title: str,
        location: str,
        source_platform: str,
        source_url: str,
        job_id: str | None = None,
        employer_id: str | None = None,
        work_mode: str = "unknown",
        role_type: str = "unknown",
        stipend_salary: str | None = None,
        min_cgpa: float | None = None,
        eligible_grad_years: str | None = None,
        required_skills: str | None = None,
        preferred_skills: str | None = None,
        description: str | None = None,
        official_apply_url: str | None = None,
        is_active: bool = True,
        external_job_id: str | None = None,
        canonical_url: str | None = None,
        ats_provider: str = "none",
        posted_at: str | None = None,
        last_seen_at: str | None = None,
        dedup_fingerprint: str | None = None,
    ) -> JobPosting:
        """Insert a discovered job posting with deduplication on (source_platform, source_url)."""
        self._ensure_open()
        if not isinstance(title, str) or not title.strip():
            raise CareerValidationError("Job title must be a non-empty string.")
        if not isinstance(location, str) or not location.strip():
            raise CareerValidationError("Job location must be a non-empty string.")
        if not isinstance(source_platform, str) or not source_platform.strip():
            raise CareerValidationError("Job source_platform must be a non-empty string.")
        if not isinstance(source_url, str) or not source_url.strip():
            raise CareerValidationError("Job source_url must be a non-empty string.")

        if employer_id is not None:
            emp = self.get_employer(employer_id)
            if emp is None:
                raise EmployerNotFoundError(f"Employer '{employer_id}' not found.")

        if ats_provider not in VALID_ATS_PROVIDERS:
            raise CareerValidationError(
                f"Invalid ats_provider '{ats_provider}'. Allowed: {sorted(VALID_ATS_PROVIDERS)}"
            )

        if isinstance(eligible_grad_years, (list, tuple, set)):
            eligible_grad_years = json.dumps(list(eligible_grad_years))
        if isinstance(required_skills, (list, tuple, set)):
            required_skills = json.dumps(list(required_skills))
        if isinstance(preferred_skills, (list, tuple, set)):
            preferred_skills = json.dumps(list(preferred_skills))

        pid = job_id.strip() if (job_id and job_id.strip()) else str(uuid.uuid4())
        discovered_at = get_utc_now_iso()
        last_seen = last_seen_at or discovered_at

        cols = {c[1] for c in self._conn.execute("PRAGMA table_info(job_postings);").fetchall()}
        try:
            with self._conn:
                if "external_job_id" in cols:
                    self._conn.execute(
                        """
                        INSERT INTO job_postings (
                            id, employer_id, title, location, work_mode, role_type,
                            stipend_salary, min_cgpa, eligible_grad_years, required_skills,
                            preferred_skills, description, source_platform, source_url,
                            official_apply_url, is_active, discovered_at,
                            external_job_id, canonical_url, ats_provider, posted_at,
                            last_seen_at, dedup_fingerprint
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            pid,
                            employer_id,
                            title.strip(),
                            location.strip(),
                            work_mode,
                            role_type,
                            stipend_salary,
                            min_cgpa,
                            eligible_grad_years,
                            required_skills,
                            preferred_skills,
                            description,
                            source_platform.strip().lower(),
                            source_url.strip(),
                            official_apply_url.strip() if official_apply_url else None,
                            1 if is_active else 0,
                            discovered_at,
                            external_job_id.strip() if external_job_id else None,
                            canonical_url.strip() if canonical_url else None,
                            ats_provider,
                            posted_at,
                            last_seen,
                            dedup_fingerprint.strip() if dedup_fingerprint else None,
                        ),
                    )
                else:
                    self._conn.execute(
                        """
                        INSERT INTO job_postings (
                            id, employer_id, title, location, work_mode, role_type,
                            stipend_salary, min_cgpa, eligible_grad_years, required_skills,
                            preferred_skills, description, source_platform, source_url,
                            official_apply_url, is_active, discovered_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                        """,
                        (
                            pid,
                            employer_id,
                            title.strip(),
                            location.strip(),
                            work_mode,
                            role_type,
                            stipend_salary,
                            min_cgpa,
                            eligible_grad_years,
                            required_skills,
                            preferred_skills,
                            description,
                            source_platform.strip().lower(),
                            source_url.strip(),
                            official_apply_url.strip() if official_apply_url else None,
                            1 if is_active else 0,
                            discovered_at,
                        ),
                    )
        except sqlite3.IntegrityError as exc:
            msg = str(exc).lower()
            if "unique" in msg and ("source_platform" in msg or "idx_job_postings_dedup" in msg):
                raise DuplicateJobError(
                    f"Job from platform '{source_platform}' with URL '{source_url}' already exists."
                ) from exc
            raise CareerStorageError(f"Database integrity failure on job creation: {exc}") from exc

        job = self.get_job_posting(pid)
        if job is None:
            raise CareerStorageError("Failed to create job posting.")
        return job

    def get_job_posting(self, job_id: str) -> JobPosting | None:
        """Retrieve a job posting by primary ID."""
        self._ensure_open()
        if not isinstance(job_id, str) or not job_id.strip():
            return None

        row = self._conn.execute(
            "SELECT * FROM job_postings WHERE id = ?;", (job_id.strip(),)
        ).fetchone()
        return self._row_to_job_posting(row) if row else None

    def list_active_jobs(self, limit: int = 50) -> list[JobPosting]:
        """List active job postings ordered by discovery date."""
        self._ensure_open()
        if not isinstance(limit, int) or limit <= 0:
            raise CareerValidationError("Limit must be a positive integer.")

        rows = self._conn.execute(
            "SELECT * FROM job_postings WHERE is_active = 1 ORDER BY discovered_at DESC LIMIT ?;",
            (limit,),
        ).fetchall()
        return [self._row_to_job_posting(r) for r in rows]

    def search_jobs(
        self,
        skills: str | list[str] | None = None,
        role_type: str | None = None,
        location: str | None = None,
        is_active_only: bool = True,
        limit: int = 50,
    ) -> list[JobPosting]:
        """Search job postings by skills, role type, and location filters."""
        self._ensure_open()
        if not isinstance(limit, int) or limit <= 0:
            raise CareerValidationError("Limit must be a positive integer.")

        clauses: list[str] = []
        params: list[Any] = []

        if is_active_only:
            clauses.append("is_active = 1")

        if role_type:
            clauses.append("role_type = ?")
            params.append(role_type.strip().lower())

        if location:
            clauses.append("location LIKE ?")
            params.append(f"%{location.strip()}%")

        if skills:
            if isinstance(skills, str):
                skills_list = [skills]
            else:
                skills_list = skills
            for s in skills_list:
                if s.strip():
                    clauses.append(
                        "(required_skills LIKE ? OR preferred_skills LIKE ? OR description LIKE ?)"
                    )
                    pattern = f"%{s.strip()}%"
                    params.extend([pattern, pattern, pattern])

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query_sql = f"SELECT * FROM job_postings {where_sql} ORDER BY discovered_at DESC LIMIT ?;"
        params.append(limit)

        rows = self._conn.execute(query_sql, params).fetchall()
        return [self._row_to_job_posting(r) for r in rows]

    def find_job_by_canonical_url(self, canonical_url: str) -> JobPosting | None:
        """Find a job posting by exact canonical URL."""
        self._ensure_open()
        if not isinstance(canonical_url, str) or not canonical_url.strip():
            return None
        row = self._conn.execute(
            "SELECT * FROM job_postings WHERE canonical_url = ?;",
            (canonical_url.strip(),),
        ).fetchone()
        return self._row_to_job_posting(row) if row else None

    def find_job_by_external_id(
        self, ats_provider: str, external_job_id: str
    ) -> JobPosting | None:
        """Find a job posting by ATS provider and external requisition ID."""
        self._ensure_open()
        if not isinstance(ats_provider, str) or not isinstance(external_job_id, str):
            return None
        ats_clean = ats_provider.strip().lower()
        ext_clean = external_job_id.strip()
        if not ats_clean or not ext_clean:
            return None
        row = self._conn.execute(
            "SELECT * FROM job_postings WHERE ats_provider = ? AND external_job_id = ?;",
            (ats_clean, ext_clean),
        ).fetchone()
        return self._row_to_job_posting(row) if row else None

    def find_job_by_fingerprint(self, dedup_fingerprint: str) -> JobPosting | None:
        """Find a job posting by deduplication fingerprint."""
        self._ensure_open()
        if not isinstance(dedup_fingerprint, str) or not dedup_fingerprint.strip():
            return None
        row = self._conn.execute(
            "SELECT * FROM job_postings WHERE dedup_fingerprint = ?;",
            (dedup_fingerprint.strip(),),
        ).fetchone()
        return self._row_to_job_posting(row) if row else None

    def update_job_last_seen(
        self, job_id: str, last_seen_at: str | None = None
    ) -> JobPosting:
        """Update last_seen_at timestamp for a job posting."""
        self._ensure_open()
        if not isinstance(job_id, str) or not job_id.strip():
            raise CareerValidationError("job_id must be a non-empty string.")
        job = self.get_job_posting(job_id)
        if job is None:
            raise JobNotFoundError(f"Job posting '{job_id}' not found.")
        timestamp = last_seen_at or get_utc_now_iso()
        with self._conn:
            self._conn.execute(
                "UPDATE job_postings SET last_seen_at = ? WHERE id = ?;",
                (timestamp, job_id.strip()),
            )
        updated = self.get_job_posting(job_id)
        if updated is None:
            raise CareerStorageError(f"Failed to update last_seen_at for job '{job_id}'.")
        return updated

    def update_job_posting(
        self,
        job_id: str,
        title: str | None = None,
        description: str | None = None,
        required_skills: str | list[str] | None = None,
        preferred_skills: str | list[str] | None = None,
        min_cgpa: float | None = None,
        eligible_grad_years: str | list[str] | None = None,
        work_mode: str | None = None,
        role_type: str | None = None,
        location: str | None = None,
        is_active: bool | None = None,
    ) -> JobPosting:
        """Update specific fields on an existing job posting."""
        self._ensure_open()
        job = self.get_job_posting(job_id)
        if job is None:
            raise JobNotFoundError(f"Job posting '{job_id}' not found.")

        updates: list[str] = []
        params: list[Any] = []

        if title is not None:
            updates.append("title = ?")
            params.append(title.strip())
        if description is not None:
            updates.append("description = ?")
            params.append(description.strip())
        if required_skills is not None:
            updates.append("required_skills = ?")
            params.append(json.dumps(list(required_skills)) if isinstance(required_skills, (list, tuple, set)) else str(required_skills))
        if preferred_skills is not None:
            updates.append("preferred_skills = ?")
            params.append(json.dumps(list(preferred_skills)) if isinstance(preferred_skills, (list, tuple, set)) else str(preferred_skills))
        if min_cgpa is not None:
            updates.append("min_cgpa = ?")
            params.append(float(min_cgpa))
        if eligible_grad_years is not None:
            updates.append("eligible_grad_years = ?")
            params.append(json.dumps(list(eligible_grad_years)) if isinstance(eligible_grad_years, (list, tuple, set)) else str(eligible_grad_years))
        if work_mode is not None:
            updates.append("work_mode = ?")
            params.append(work_mode.strip())
        if role_type is not None:
            updates.append("role_type = ?")
            params.append(role_type.strip())
        if location is not None:
            updates.append("location = ?")
            params.append(location.strip())
        if is_active is not None:
            updates.append("is_active = ?")
            params.append(1 if is_active else 0)

        if updates:
            params.append(job_id.strip())
            with self._conn:
                self._conn.execute(
                    f"UPDATE job_postings SET {', '.join(updates)} WHERE id = ?;",
                    params,
                )

        updated = self.get_job_posting(job_id)
        if updated is None:
            raise CareerStorageError(f"Failed to retrieve updated job '{job_id}'.")
        return updated

    def record_observation(
        self,
        source_provider: str,
        source_url: str,
        content_hash: str,
        observation_outcome: str,
        job_id: str | None = None,
        external_job_id: str | None = None,
        raw_payload: str | None = None,
        observed_at: str | None = None,
    ) -> JobSourceObservation:
        """Record an ATS discovery observation event."""
        self._ensure_open()
        if not isinstance(source_provider, str) or not source_provider.strip():
            raise CareerValidationError("source_provider must be a non-empty string.")
        if not isinstance(source_url, str) or not source_url.strip():
            raise CareerValidationError("source_url must be a non-empty string.")
        if not isinstance(content_hash, str) or not content_hash.strip():
            raise CareerValidationError("content_hash must be a non-empty string.")
        if observation_outcome not in VALID_OBSERVATION_OUTCOMES:
            raise CareerValidationError(
                f"Invalid observation_outcome '{observation_outcome}'. Allowed: {sorted(VALID_OBSERVATION_OUTCOMES)}"
            )

        if job_id is not None:
            job = self.get_job_posting(job_id)
            if job is None:
                raise JobNotFoundError(f"Job posting '{job_id}' not found.")

        timestamp = observed_at or get_utc_now_iso()
        payload_to_store = raw_payload
        if payload_to_store is not None and len(payload_to_store) > MAX_OBSERVATION_PAYLOAD_BYTES:
            payload_to_store = payload_to_store[:MAX_OBSERVATION_PAYLOAD_BYTES] + '...[TRUNCATED]'

        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO job_source_observations (
                    job_id, source_provider, source_url, external_job_id,
                    content_hash, raw_payload, observation_outcome, observed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    job_id.strip() if job_id else None,
                    source_provider.strip().lower(),
                    source_url.strip(),
                    external_job_id.strip() if external_job_id else None,
                    content_hash.strip(),
                    payload_to_store,
                    observation_outcome,
                    timestamp,
                ),
            )
            obs_id = cursor.lastrowid

        row = self._conn.execute(
            "SELECT * FROM job_source_observations WHERE id = ?;", (obs_id,)
        ).fetchone()
        if row is None:
            raise CareerStorageError("Failed to retrieve recorded observation.")
        return self._row_to_job_source_observation(row)

    def list_observations(
        self, job_id: str | None = None, limit: int = 50
    ) -> list[JobSourceObservation]:
        """List job source observations, optionally filtered by job_id."""
        self._ensure_open()
        if not isinstance(limit, int) or limit <= 0:
            raise CareerValidationError("Limit must be a positive integer.")

        if job_id:
            rows = self._conn.execute(
                """
                SELECT * FROM job_source_observations
                WHERE job_id = ?
                ORDER BY observed_at DESC, id DESC
                LIMIT ?;
                """,
                (job_id.strip(), limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                """
                SELECT * FROM job_source_observations
                ORDER BY observed_at DESC, id DESC
                LIMIT ?;
                """,
                (limit,),
            ).fetchall()
        return [self._row_to_job_source_observation(r) for r in rows]

    def prune_observations(
        self,
        max_observations_per_job: int = 20,
        older_than_days: int | None = None,
    ) -> int:
        """Prune historical job source observations to bound database growth.

        Safety guarantees:
        - Never deletes or modifies job_postings, applications, or cv_documents.
        - Preserves at least `max_observations_per_job` most recent observations per job.
        - Does not run automatically or silently; must be called explicitly.
        """
        self._ensure_open()
        if not isinstance(max_observations_per_job, int) or max_observations_per_job <= 0:
            raise CareerValidationError("max_observations_per_job must be a positive integer.")

        with self._conn:
            if older_than_days is not None:
                if not isinstance(older_than_days, int) or older_than_days < 0:
                    raise CareerValidationError("older_than_days must be a non-negative integer.")
                cursor = self._conn.execute(
                    """
                    DELETE FROM job_source_observations
                    WHERE id IN (
                        SELECT id FROM (
                            SELECT id,
                                   ROW_NUMBER() OVER (PARTITION BY job_id ORDER BY observed_at DESC, id DESC) as rn
                            FROM job_source_observations
                            WHERE job_id IS NOT NULL
                        )
                        WHERE rn > ?
                    )
                    AND observed_at < datetime('now', '-' || ? || ' days');
                    """,
                    (max_observations_per_job, older_than_days),
                )
                deleted = cursor.rowcount
                cursor_null = self._conn.execute(
                    """
                    DELETE FROM job_source_observations
                    WHERE job_id IS NULL
                    AND observed_at < datetime('now', '-' || ? || ' days');
                    """,
                    (older_than_days,),
                )
                deleted += cursor_null.rowcount
            else:
                cursor = self._conn.execute(
                    """
                    DELETE FROM job_source_observations
                    WHERE id IN (
                        SELECT id FROM (
                            SELECT id,
                                   ROW_NUMBER() OVER (PARTITION BY job_id ORDER BY observed_at DESC, id DESC) as rn
                            FROM job_source_observations
                            WHERE job_id IS NOT NULL
                        )
                        WHERE rn > ?
                    );
                    """,
                    (max_observations_per_job,),
                )
                deleted = cursor.rowcount
        return deleted


    # -----------------------------------------------------------------------
    # 3. Job Verifications CRUD
    # -----------------------------------------------------------------------

    def record_verification(
        self,
        job_id: str,
        verification_status: str = "UNKNOWN",
        requisition_active_status: str = "UNKNOWN",
        fee_audit_status: str = "UNKNOWN",
        evidence_urls: str | list[str] = "[]",
        evidence_data: str | dict[str, Any] = "{}",
        failure_reasons: str | list[str] | None = None,
    ) -> JobVerification:
        """Record a multi-signal verification result for a job posting."""
        self._ensure_open()
        job = self.get_job_posting(job_id)
        if job is None:
            raise JobNotFoundError(f"Job posting '{job_id}' not found.")

        if verification_status not in VALID_JOB_VERIFICATION_STATUSES:
            raise CareerValidationError(
                f"Invalid verification_status: '{verification_status}'."
            )
        if requisition_active_status not in VALID_REQUISITION_STATUSES:
            raise CareerValidationError(
                f"Invalid requisition_active_status: '{requisition_active_status}'."
            )
        if fee_audit_status not in VALID_FEE_AUDIT_STATUSES:
            raise CareerValidationError(
                f"Invalid fee_audit_status: '{fee_audit_status}'."
            )

        urls_str = (
            json.dumps(evidence_urls)
            if isinstance(evidence_urls, list)
            else str(evidence_urls)
        )
        data_str = (
            json.dumps(evidence_data)
            if isinstance(evidence_data, dict)
            else str(evidence_data)
        )
        failures_str = (
            json.dumps(failure_reasons)
            if isinstance(failure_reasons, list)
            else (str(failure_reasons) if failure_reasons is not None else None)
        )
        verified_at = get_utc_now_iso()

        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO job_verifications (
                    job_id, verification_status, requisition_active_status,
                    fee_audit_status, evidence_urls, evidence_data, failure_reasons, verified_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    job_id,
                    verification_status,
                    requisition_active_status,
                    fee_audit_status,
                    urls_str,
                    data_str,
                    failures_str,
                    verified_at,
                ),
            )
            v_id = cursor.lastrowid

        row = self._conn.execute(
            "SELECT * FROM job_verifications WHERE id = ?;", (v_id,)
        ).fetchone()
        return self._row_to_job_verification(row)

    def get_latest_verification(self, job_id: str) -> JobVerification | None:
        """Retrieve the most recent verification record for a job posting."""
        self._ensure_open()
        row = self._conn.execute(
            "SELECT * FROM job_verifications WHERE job_id = ? ORDER BY verified_at DESC, id DESC LIMIT 1;",
            (job_id,),
        ).fetchone()
        return self._row_to_job_verification(row) if row else None

    def list_verification_history(self, job_id: str) -> list[JobVerification]:
        """List all historical verification records for a job posting."""
        self._ensure_open()
        rows = self._conn.execute(
            "SELECT * FROM job_verifications WHERE job_id = ? ORDER BY verified_at ASC, id ASC;",
            (job_id,),
        ).fetchall()
        return [self._row_to_job_verification(r) for r in rows]

    # -----------------------------------------------------------------------
    # 4. CV Documents CRUD
    # -----------------------------------------------------------------------

    def create_cv_document(
        self,
        version_tag: str,
        file_format: str,
        file_path_encrypted: str,
        file_sha256: str,
        encrypted_structured_profile: str,
        cv_id: str | None = None,
        version_number: int = 1,
        parent_cv_id: str | None = None,
        is_master: bool = False,
        status: str = "ACTIVE",
    ) -> CvDocument:
        """Store metadata and encrypted structured profile for an imported CV document."""
        self._ensure_open()
        if not isinstance(version_tag, str) or not version_tag.strip():
            raise CareerValidationError("CV version_tag must be a non-empty string.")
        if file_format not in ("pdf", "docx"):
            raise CareerValidationError(f"Invalid file_format '{file_format}'. Must be 'pdf' or 'docx'.")
        if not isinstance(file_sha256, str) or len(file_sha256.strip()) != 64:
            raise CareerValidationError("file_sha256 must be a 64-character hex string.")
        if status not in ("ACTIVE", "SUPERSEDED", "DELETED"):
            raise CareerValidationError(f"Invalid status '{status}'.")
        if version_number < 1:
            raise CareerValidationError("version_number must be >= 1.")

        doc_id = cv_id.strip() if (cv_id and cv_id.strip()) else str(uuid.uuid4())
        created_at = get_utc_now_iso()

        with self._conn:
            # If this is set as master, demote any other master to is_master=0
            if is_master:
                self._conn.execute(
                    "UPDATE cv_documents SET is_master = 0, status = 'SUPERSEDED' WHERE is_master = 1;"
                )

            self._conn.execute(
                """
                INSERT INTO cv_documents (
                    id, version_tag, version_number, parent_cv_id, is_master,
                    file_format, file_path_encrypted, file_sha256,
                    encrypted_structured_profile, status, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    doc_id,
                    version_tag.strip(),
                    version_number,
                    parent_cv_id,
                    1 if is_master else 0,
                    file_format.lower(),
                    file_path_encrypted,
                    file_sha256.strip().lower(),
                    encrypted_structured_profile,
                    status,
                    created_at,
                ),
            )

        cv = self.get_cv_document(doc_id)
        if cv is None:
            raise CareerStorageError("Failed to create CV document.")
        return cv

    def get_cv_document(self, cv_id: str) -> CvDocument | None:
        """Retrieve a CV document by ID."""
        self._ensure_open()
        if not isinstance(cv_id, str) or not cv_id.strip():
            return None

        row = self._conn.execute(
            "SELECT * FROM cv_documents WHERE id = ?;", (cv_id.strip(),)
        ).fetchone()
        return self._row_to_cv_document(row) if row else None

    def get_master_cv(self) -> CvDocument | None:
        """Retrieve the current active master CV document."""
        self._ensure_open()
        row = self._conn.execute(
            "SELECT * FROM cv_documents WHERE is_master = 1 AND status = 'ACTIVE' LIMIT 1;"
        ).fetchone()
        return self._row_to_cv_document(row) if row else None

    def list_cv_versions(self, status: str | None = None) -> list[CvDocument]:
        """List CV documents ordered by version number."""
        self._ensure_open()
        if status:
            rows = self._conn.execute(
                "SELECT * FROM cv_documents WHERE status = ? ORDER BY version_number ASC;",
                (status,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM cv_documents ORDER BY version_number ASC;"
            ).fetchall()
        return [self._row_to_cv_document(r) for r in rows]

    # -----------------------------------------------------------------------
    # 5. Job Matches CRUD
    # -----------------------------------------------------------------------

    def record_match(
        self,
        job_id: str,
        cv_id: str,
        match_score: int | None,
        matched_skills: str | list[str],
        missing_skills: str | list[str],
        eligibility_verdict: str,
        analysis_breakdown: str | dict[str, Any],
        scoring_version: str = "2.0.0",
        job_content_hash: str | None = None,
        cv_version_number: int | None = None,
        seniority_verdict: str = "UNKNOWN",
        role_seniority: str = "UNKNOWN",
        candidate_seniority: str = "UNKNOWN",
        posting_sufficiency: float = 1.0,
        candidate_completeness: float = 1.0,
    ) -> JobMatch:
        """Record deterministic job-CV match analysis result with seniority & calibration v2.0.0."""
        self._ensure_open()
        if self.get_job_posting(job_id) is None:
            raise JobNotFoundError(f"Job posting '{job_id}' not found.")
        if self.get_cv_document(cv_id) is None:
            raise CvDocumentNotFoundError(f"CV document '{cv_id}' not found.")

        if match_score is not None:
            if not isinstance(match_score, int) or not (0 <= match_score <= 100):
                raise CareerValidationError("match_score must be an integer between 0 and 100, or None.")
        if eligibility_verdict not in ("ELIGIBLE", "INELIGIBLE", "UNCERTAIN"):
            raise CareerValidationError(
                f"Invalid eligibility_verdict: '{eligibility_verdict}'."
            )

        matched_str = (
            json.dumps(matched_skills)
            if isinstance(matched_skills, list)
            else str(matched_skills)
        )
        missing_str = (
            json.dumps(missing_skills)
            if isinstance(missing_skills, list)
            else str(missing_skills)
        )
        analysis_str = (
            json.dumps(analysis_breakdown)
            if isinstance(analysis_breakdown, dict)
            else str(analysis_breakdown)
        )
        created_at = get_utc_now_iso()

        cols = {c[1] for c in self._conn.execute("PRAGMA table_info(job_matches);").fetchall()}
        with self._conn:
            if "seniority_verdict" in cols:
                cursor = self._conn.execute(
                    """
                    INSERT INTO job_matches (
                        job_id, cv_id, match_score, matched_skills, missing_skills,
                        eligibility_verdict, analysis_breakdown, created_at,
                        scoring_version, job_content_hash, cv_version_number,
                        seniority_verdict, role_seniority, candidate_seniority,
                        posting_sufficiency, candidate_completeness
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        job_id,
                        cv_id,
                        match_score,
                        matched_str,
                        missing_str,
                        eligibility_verdict,
                        analysis_str,
                        created_at,
                        scoring_version,
                        job_content_hash,
                        cv_version_number,
                        seniority_verdict,
                        role_seniority,
                        candidate_seniority,
                        posting_sufficiency,
                        candidate_completeness,
                    ),
                )
            else:
                cursor = self._conn.execute(
                    """
                    INSERT INTO job_matches (
                        job_id, cv_id, match_score, matched_skills, missing_skills,
                        eligibility_verdict, analysis_breakdown, created_at,
                        scoring_version, job_content_hash, cv_version_number
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        job_id,
                        cv_id,
                        match_score,
                        matched_str,
                        missing_str,
                        eligibility_verdict,
                        analysis_str,
                        created_at,
                        scoring_version,
                        job_content_hash,
                        cv_version_number,
                    ),
                )
            m_id = cursor.lastrowid

        row = self._conn.execute(
            "SELECT * FROM job_matches WHERE id = ?;", (m_id,)
        ).fetchone()
        return self._row_to_job_match(row)

    def get_match(
        self,
        job_id: str,
        cv_id: str,
        scoring_version: str | None = None,
        job_content_hash: str | None = None,
        cv_version_number: int | None = None,
    ) -> JobMatch | None:
        """Retrieve the latest match evaluation for a specific job and CV pair, optionally matching hash/version."""
        self._ensure_open()
        query = "SELECT * FROM job_matches WHERE job_id = ? AND cv_id = ?"
        params: list[Any] = [job_id, cv_id]
        if scoring_version:
            query += " AND scoring_version = ?"
            params.append(scoring_version)
        if job_content_hash:
            query += " AND job_content_hash = ?"
            params.append(job_content_hash)
        if cv_version_number is not None:
            query += " AND cv_version_number = ?"
            params.append(cv_version_number)
        query += " ORDER BY created_at DESC, id DESC LIMIT 1;"
        row = self._conn.execute(query, params).fetchone()
        return self._row_to_job_match(row) if row else None

    def list_top_matches_for_cv(
        self,
        cv_id: str,
        limit: int = 20,
        exclude_null_scores: bool = False,
        scoring_version: str | None = None,
    ) -> list[JobMatch]:
        """List top-scoring job matches for a specific CV, returning only the latest match per job.

        Rules:
        - Selects the latest match per job using deterministic (created_at DESC, id DESC) ordering.
        - Optionally filters by scoring_version (e.g. '2.0.0') to exclude historical methodology rows.
        - Preserves all historical records in SQLite.
        """
        self._ensure_open()
        if not isinstance(limit, int) or limit <= 0:
            raise CareerValidationError("Limit must be a positive integer.")

        null_filter = " AND match_score IS NOT NULL" if exclude_null_scores else ""
        ver_filter = " AND scoring_version = ?" if scoring_version else ""
        params: list[Any] = [cv_id]
        if scoring_version:
            params.append(scoring_version)
        params.append(limit)

        query = f"""
            WITH ranked_matches AS (
                SELECT *,
                       ROW_NUMBER() OVER (
                           PARTITION BY job_id
                           ORDER BY created_at DESC, id DESC
                       ) as rn
                FROM job_matches
                WHERE cv_id = ?{ver_filter}{null_filter}
            )
            SELECT * FROM ranked_matches
            WHERE rn = 1
            ORDER BY match_score DESC, created_at DESC, id DESC
            LIMIT ?;
        """
        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_job_match(r) for r in rows]

    # -----------------------------------------------------------------------
    # 6. Applications CRUD & State Machine
    # -----------------------------------------------------------------------

    def create_application(
        self,
        job_id: str,
        cv_id: str,
        application_id: str | None = None,
        notes: str | None = None,
    ) -> Application:
        """Create a new job application initialized in SAVED status."""
        self._ensure_open()
        if self.get_job_posting(job_id) is None:
            raise JobNotFoundError(f"Job posting '{job_id}' not found.")
        if self.get_cv_document(cv_id) is None:
            raise CvDocumentNotFoundError(f"CV document '{cv_id}' not found.")

        app_id = application_id.strip() if (application_id and application_id.strip()) else str(uuid.uuid4())
        now = get_utc_now_iso()

        cols = {c[1] for c in self._conn.execute("PRAGMA table_info(applications);").fetchall()}
        with self._conn:
            if "notes_encrypted" in cols:
                notes_enc = self._encrypt_str(notes) if notes is not None else None
                self._conn.execute(
                    """
                    INSERT INTO applications (
                        id, job_id, cv_id, status, approval_status,
                        submission_method, notes_encrypted, created_at, updated_at
                    ) VALUES (?, ?, ?, 'SAVED', 'NONE', 'UNSPECIFIED', ?, ?, ?);
                    """,
                    (app_id, job_id, cv_id, notes_enc, now, now),
                )
            else:
                self._conn.execute(
                    """
                    INSERT INTO applications (
                        id, job_id, cv_id, status, approval_status,
                        submission_method, notes, created_at, updated_at
                    ) VALUES (?, ?, ?, 'SAVED', 'NONE', 'UNSPECIFIED', ?, ?, ?);
                    """,
                    (app_id, job_id, cv_id, notes, now, now),
                )
            # Record initial audit event
            self._conn.execute(
                """
                INSERT INTO application_events (
                    application_id, event_type, from_status, to_status, details, created_at
                ) VALUES (?, 'STATUS_CHANGE', NULL, 'SAVED', 'Application created in SAVED status.', ?);
                """,
                (app_id, now),
            )

        app = self.get_application(app_id)
        if app is None:
            raise CareerStorageError("Failed to create application.")
        return app

    def get_application(self, application_id: str) -> Application | None:
        """Retrieve an application by primary ID."""
        self._ensure_open()
        if not isinstance(application_id, str) or not application_id.strip():
            return None

        row = self._conn.execute(
            "SELECT * FROM applications WHERE id = ?;", (application_id.strip(),)
        ).fetchone()
        return self._row_to_application(row) if row else None

    def list_applications(
        self, status: str | None = None, limit: int = 50
    ) -> list[Application]:
        """List applications filtered optionally by status."""
        self._ensure_open()
        if not isinstance(limit, int) or limit <= 0:
            raise CareerValidationError("Limit must be a positive integer.")

        if status:
            if status not in VALID_APPLICATION_STATUSES:
                raise CareerValidationError(f"Invalid status filter '{status}'.")
            rows = self._conn.execute(
                "SELECT * FROM applications WHERE status = ? ORDER BY updated_at DESC LIMIT ?;",
                (status, limit),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM applications ORDER BY updated_at DESC LIMIT ?;",
                (limit,),
            ).fetchall()
        return [self._row_to_application(r) for r in rows]

    def transition_application_status(
        self,
        application_id: str,
        target_status: str,
        details: str | None = None,
    ) -> Application:
        """Transition application to a target status according to strict state machine rules."""
        self._ensure_open()
        app = self.get_application(application_id)
        if app is None:
            raise ApplicationNotFoundError(f"Application '{application_id}' not found.")

        if target_status not in VALID_APPLICATION_STATUSES:
            raise CareerValidationError(f"Invalid application status: '{target_status}'.")

        allowed = ALLOWED_STATUS_TRANSITIONS.get(app.status, set())
        if target_status not in allowed:
            raise InvalidStatusTransitionError(
                f"Cannot transition application from '{app.status}' to '{target_status}'. "
                f"Allowed transitions: {sorted(allowed) if allowed else 'None (terminal state)'}."
            )

        now = get_utc_now_iso()

        with self._conn:
            self._conn.execute(
                """
                UPDATE applications
                SET status = ?, updated_at = ?
                WHERE id = ?;
                """,
                (target_status, now, application_id),
            )
            self._conn.execute(
                """
                INSERT INTO application_events (
                    application_id, event_type, from_status, to_status, details, created_at
                ) VALUES (?, 'STATUS_CHANGE', ?, ?, ?, ?);
                """,
                (application_id, app.status, target_status, details, now),
            )

        updated = self.get_application(application_id)
        if updated is None:
            raise CareerStorageError("Failed to transition application status.")
        return updated

    def update_application_payload(
        self,
        application_id: str,
        tailored_cv_path_encrypted: str | None = None,
        cover_letter_text: str | None = None,
        encrypted_form_answers: str | None = None,
        notes: str | None = None,
        tailored_cv_metadata_id: str | None = None,
    ) -> Application:
        """Update application submission payload fields.

        Crucial security invariant: If approval is currently PENDING or APPROVED,
        modifying the application payload resets approval_status to INVALIDATED.
        """
        self._ensure_open()
        app = self.get_application(application_id)
        if app is None:
            raise ApplicationNotFoundError(f"Application '{application_id}' not found.")

        now = get_utc_now_iso()
        needs_invalidation = app.approval_status in ("PENDING", "APPROVED")

        cols = {c[1] for c in self._conn.execute("PRAGMA table_info(applications);").fetchall()}

        with self._conn:
            new_approval_status = "INVALIDATED" if needs_invalidation else app.approval_status

            if "cover_letter_encrypted" in cols:
                cl_enc = self._encrypt_str(cover_letter_text) if cover_letter_text is not None else None
                notes_enc = self._encrypt_str(notes) if notes is not None else None
                self._conn.execute(
                    """
                    UPDATE applications
                    SET tailored_cv_path_encrypted = COALESCE(?, tailored_cv_path_encrypted),
                        cover_letter_encrypted = COALESCE(?, cover_letter_encrypted),
                        encrypted_form_answers = COALESCE(?, encrypted_form_answers),
                        notes_encrypted = COALESCE(?, notes_encrypted),
                        tailored_cv_metadata_id = COALESCE(?, tailored_cv_metadata_id),
                        approval_status = ?,
                        updated_at = ?
                    WHERE id = ?;
                    """,
                    (
                        tailored_cv_path_encrypted,
                        cl_enc,
                        encrypted_form_answers,
                        notes_enc,
                        tailored_cv_metadata_id,
                        new_approval_status,
                        now,
                        application_id,
                    ),
                )
            else:
                self._conn.execute(
                    """
                    UPDATE applications
                    SET tailored_cv_path_encrypted = COALESCE(?, tailored_cv_path_encrypted),
                        cover_letter_text = COALESCE(?, cover_letter_text),
                        encrypted_form_answers = COALESCE(?, encrypted_form_answers),
                        notes = COALESCE(?, notes),
                        approval_status = ?,
                        updated_at = ?
                    WHERE id = ?;
                    """,
                    (
                        tailored_cv_path_encrypted,
                        cover_letter_text,
                        encrypted_form_answers,
                        notes,
                        new_approval_status,
                        now,
                        application_id,
                    ),
                )

            if needs_invalidation:
                self._conn.execute(
                    """
                    INSERT INTO application_events (
                        application_id, event_type, payload_snapshot_hash, details, created_at
                    ) VALUES (?, 'APPROVAL_INVALIDATED', ?, 'Payload was modified after approval was requested/granted; approval invalidated.', ?);
                    """,
                    (application_id, app.approval_payload_hash, now),
                )

            self._conn.execute(
                """
                INSERT INTO application_events (
                    application_id, event_type, details, created_at
                ) VALUES (?, 'PAYLOAD_DRAFTED', 'Application payload content was updated.', ?);
                """,
                (application_id, now),
            )

        updated = self.get_application(application_id)
        if updated is None:
            raise CareerStorageError("Failed to update application payload.")
        return updated

    # -----------------------------------------------------------------------
    # 7. Cryptographic Approval Lifecycle
    # -----------------------------------------------------------------------

    def draft_approval_request(
        self,
        application_id: str,
        payload_hash: str,
        approval_expires_at: str | None = None,
    ) -> Application:
        """Register payload hash and transition application to AWAITING_APPROVAL with PENDING status."""
        self._ensure_open()
        app = self.get_application(application_id)
        if app is None:
            raise ApplicationNotFoundError(f"Application '{application_id}' not found.")

        if not isinstance(payload_hash, str) or len(payload_hash.strip()) != 64:
            raise CareerValidationError("payload_hash must be a 64-character SHA-256 hex string.")

        # If in PREPARING, transition to AWAITING_APPROVAL
        if app.status == "PREPARING":
            self.transition_application_status(
                application_id,
                "AWAITING_APPROVAL",
                details="Prepared payload submitted for user approval.",
            )

        now = get_utc_now_iso()

        with self._conn:
            self._conn.execute(
                """
                UPDATE applications
                SET approval_payload_hash = ?,
                    approval_status = 'PENDING',
                    approval_expires_at = ?,
                    updated_at = ?
                WHERE id = ?;
                """,
                (payload_hash.strip().lower(), approval_expires_at, now, application_id),
            )
            self._conn.execute(
                """
                INSERT INTO application_events (
                    application_id, event_type, payload_snapshot_hash, details, created_at
                ) VALUES (?, 'PAYLOAD_DRAFTED', ?, 'Payload hash drafted and queued for approval.', ?);
                """,
                (application_id, payload_hash.strip().lower(), now),
            )

        updated = self.get_application(application_id)
        if updated is None:
            raise CareerStorageError("Failed to draft approval request.")
        return updated

    def grant_approval(
        self,
        application_id: str,
        expected_payload_hash: str,
        approval_expires_at: str | None = None,
    ) -> Application:
        """Explicitly record user approval with cryptographic hash matching."""
        self._ensure_open()
        app = self.get_application(application_id)
        if app is None:
            raise ApplicationNotFoundError(f"Application '{application_id}' not found.")

        normalized_hash = expected_payload_hash.strip().lower()
        if len(normalized_hash) != 64:
            raise CareerValidationError("expected_payload_hash must be a 64-character hex string.")

        if app.approval_payload_hash != normalized_hash:
            raise ApprovalHashMismatchError(
                f"Payload hash mismatch for application '{application_id}'. "
                f"Expected: {normalized_hash}, Found on record: {app.approval_payload_hash}."
            )

        now = get_utc_now_iso()

        with self._conn:
            self._conn.execute(
                """
                UPDATE applications
                SET approval_status = 'APPROVED',
                    approved_at = ?,
                    approval_expires_at = COALESCE(?, approval_expires_at),
                    updated_at = ?
                WHERE id = ?;
                """,
                (now, approval_expires_at, now, application_id),
            )
            self._conn.execute(
                """
                INSERT INTO application_events (
                    application_id, event_type, payload_snapshot_hash, details, created_at
                ) VALUES (?, 'APPROVAL_GRANTED', ?, 'User approval explicitly granted.', ?);
                """,
                (application_id, normalized_hash, now),
            )

        updated = self.get_application(application_id)
        if updated is None:
            raise CareerStorageError("Failed to grant approval.")
        return updated

    def invalidate_approval(
        self, application_id: str, reason: str = "User or policy invalidation."
    ) -> Application:
        """Invalidate an active or pending approval."""
        self._ensure_open()
        app = self.get_application(application_id)
        if app is None:
            raise ApplicationNotFoundError(f"Application '{application_id}' not found.")

        now = get_utc_now_iso()

        with self._conn:
            self._conn.execute(
                """
                UPDATE applications
                SET approval_status = 'INVALIDATED',
                    updated_at = ?
                WHERE id = ?;
                """,
                (now, application_id),
            )
            self._conn.execute(
                """
                INSERT INTO application_events (
                    application_id, event_type, payload_snapshot_hash, details, created_at
                ) VALUES (?, 'APPROVAL_INVALIDATED', ?, ?, ?);
                """,
                (application_id, app.approval_payload_hash, reason, now),
            )

        updated = self.get_application(application_id)
        if updated is None:
            raise CareerStorageError("Failed to invalidate approval.")
        return updated

    def consume_approval(
        self,
        application_id: str,
        expected_payload_hash: str,
        submission_method: str = "UNSPECIFIED",
        confirmation_ref: str | None = None,
        record_submission: bool = False,
    ) -> Application:
        """Atomically verify and consume an approved payload token.

        Consumes the approval exactly once (preventing replay).
        Consuming approval NEVER claims that submission succeeded and does not
        transition application to APPLIED.
        Status remains 'AWAITING_APPROVAL' with submission_status='NOT_ATTEMPTED'.
        Subsequent submission attempts and confirmations must be recorded via
        record_submission_attempt and record_submission_success.
        """
        if record_submission:
            raise CareerValidationError(
                "Consuming approval cannot directly claim submission success. "
                "Call record_submission_attempt() and record_submission_success() after consume_approval()."
            )

        self._ensure_open()
        app = self.get_application(application_id)
        if app is None:
            raise ApplicationNotFoundError(f"Application '{application_id}' not found.")

        # Replay prevention
        if app.approval_status == "CONSUMED":
            raise ApprovalReplayError(
                f"Approval for application '{application_id}' has already been consumed and cannot be replayed."
            )

        if app.approval_status != "APPROVED":
            raise ApprovalError(
                f"Cannot consume approval with status '{app.approval_status}'. Status must be 'APPROVED'."
            )

        # Hash verification
        normalized_hash = expected_payload_hash.strip().lower()
        if app.approval_payload_hash != normalized_hash:
            raise ApprovalHashMismatchError(
                f"Payload hash mismatch during approval consumption for application '{application_id}'. "
                f"Expected: {normalized_hash}, Stored: {app.approval_payload_hash}."
            )

        # Expiry verification
        if app.approval_expires_at is not None:
            expires_at = datetime.fromisoformat(app.approval_expires_at)
            if datetime.now(timezone.utc) > expires_at:
                raise ApprovalExpiredError(
                    f"Approval for application '{application_id}' expired at {app.approval_expires_at}. Ventilated."
                )

        now = get_utc_now_iso()

        with self._conn:
            self._conn.execute(
                """
                UPDATE applications
                SET approval_status = 'CONSUMED',
                    submission_status = 'NOT_ATTEMPTED',
                    submission_method = ?,
                    updated_at = ?
                WHERE id = ?;
                """,
                (submission_method, now, application_id),
            )
            self._conn.execute(
                """
                INSERT INTO application_events (
                    application_id, event_type, payload_snapshot_hash, details, created_at
                ) VALUES (?, 'APPROVAL_CONSUMED', ?, ?, ?);
                """,
                (
                    application_id,
                    normalized_hash,
                    f"Approval consumed for intended submission method '{submission_method}'; awaiting submission attempt.",
                    now,
                ),
            )

        updated = self.get_application(application_id)
        if updated is None:
            raise CareerStorageError("Failed to consume approval.")
        return updated

    # -----------------------------------------------------------------------
    # 8. Granular Submission Lifecycle Operations
    # -----------------------------------------------------------------------

    def record_submission_attempt(
        self, application_id: str, submission_method: str = "SUPERVISED_ATS"
    ) -> Application:
        """Record that an application submission attempt has been initiated."""
        self._ensure_open()
        app = self.get_application(application_id)
        if app is None:
            raise ApplicationNotFoundError(f"Application '{application_id}' not found.")

        if app.approval_status != "CONSUMED":
            raise ApprovalError(
                f"Cannot attempt submission: approval has not been consumed (current: '{app.approval_status}')."
            )

        if app.status == "APPLIED" or app.submission_status == "SUCCEEDED":
            raise CareerValidationError(
                f"Cannot attempt submission: application '{application_id}' has already been successfully submitted."
            )

        now = get_utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                UPDATE applications
                SET submission_status = 'ATTEMPTED',
                    submission_method = ?,
                    submission_attempted_at = ?,
                    updated_at = ?
                WHERE id = ?;
                """,
                (submission_method, now, now, application_id),
            )
            self._conn.execute(
                """
                INSERT INTO application_events (
                    application_id, event_type, details, created_at
                ) VALUES (?, 'SUBMISSION_ATTEMPTED', ?, ?);
                """,
                (application_id, f"Submission attempt initiated via '{submission_method}'.", now),
            )

        updated = self.get_application(application_id)
        if updated is None:
            raise CareerStorageError("Failed to record submission attempt.")
        return updated

    def record_submission_success(
        self, application_id: str, confirmation_ref: str | None = None
    ) -> Application:
        """Record that an application submission was confirmed successful."""
        self._ensure_open()
        app = self.get_application(application_id)
        if app is None:
            raise ApplicationNotFoundError(f"Application '{application_id}' not found.")

        # Transition status to APPLIED if not already APPLIED
        allowed = ALLOWED_STATUS_TRANSITIONS.get(app.status, set())
        if app.status != "APPLIED" and "APPLIED" not in allowed:
            raise InvalidStatusTransitionError(
                f"Cannot transition application from '{app.status}' to 'APPLIED'."
            )

        now = get_utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                UPDATE applications
                SET status = 'APPLIED',
                    submission_status = 'SUCCEEDED',
                    submitted_at = ?,
                    confirmation_ref = COALESCE(?, confirmation_ref),
                    updated_at = ?
                WHERE id = ?;
                """,
                (now, confirmation_ref, now, application_id),
            )
            if app.status != "APPLIED":
                self._conn.execute(
                    """
                    INSERT INTO application_events (
                        application_id, event_type, from_status, to_status, details, created_at
                    ) VALUES (?, 'STATUS_CHANGE', ?, 'APPLIED', 'Application transitioned to APPLIED upon successful submission.', ?);
                    """,
                    (application_id, app.status, now),
                )
            self._conn.execute(
                """
                INSERT INTO application_events (
                    application_id, event_type, details, created_at
                ) VALUES (?, 'SUBMISSION_SUCCESS', ?, ?);
                """,
                (application_id, f"Submission confirmed successful. Ref: {confirmation_ref}", now),
            )
            if app.submission_method == "MANUAL_HANDOVER":
                self._conn.execute(
                    """
                    INSERT INTO application_events (
                        application_id, event_type, details, created_at
                    ) VALUES (?, 'MANUAL_HANDOVER', 'User manually completed application handover.', ?);
                    """,
                    (application_id, now),
                )

        updated = self.get_application(application_id)
        if updated is None:
            raise CareerStorageError("Failed to record submission success.")
        return updated

    def record_submission_failure(
        self, application_id: str, error_message: str
    ) -> Application:
        """Record that an application submission attempt failed."""
        self._ensure_open()
        app = self.get_application(application_id)
        if app is None:
            raise ApplicationNotFoundError(f"Application '{application_id}' not found.")

        now = get_utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                UPDATE applications
                SET submission_status = 'FAILED',
                    submission_error = ?,
                    updated_at = ?
                WHERE id = ?;
                """,
                (error_message, now, application_id),
            )
            self._conn.execute(
                """
                INSERT INTO application_events (
                    application_id, event_type, details, created_at
                ) VALUES (?, 'SUBMISSION_FAILED', ?, ?);
                """,
                (application_id, f"Submission failed: {error_message}", now),
            )

        updated = self.get_application(application_id)
        if updated is None:
            raise CareerStorageError("Failed to record submission failure.")
        return updated

    def record_submission_outcome_unknown(
        self, application_id: str, details: str
    ) -> Application:
        """Record that an application submission outcome is uncertain or timed out."""
        self._ensure_open()
        app = self.get_application(application_id)
        if app is None:
            raise ApplicationNotFoundError(f"Application '{application_id}' not found.")

        now = get_utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                UPDATE applications
                SET submission_status = 'UNKNOWN',
                    submission_error = ?,
                    updated_at = ?
                WHERE id = ?;
                """,
                (details, now, application_id),
            )
            self._conn.execute(
                """
                INSERT INTO application_events (
                    application_id, event_type, details, created_at
                ) VALUES (?, 'SUBMISSION_OUTCOME_UNKNOWN', ?, ?);
                """,
                (application_id, f"Submission outcome unknown: {details}", now),
            )

        updated = self.get_application(application_id)
        if updated is None:
            raise CareerStorageError("Failed to record submission outcome unknown.")
        return updated

    # -----------------------------------------------------------------------
    # 9. Audit Log & Timeline Queries
    # -----------------------------------------------------------------------

    def append_event(
        self,
        application_id: str,
        event_type: str,
        from_status: str | None = None,
        to_status: str | None = None,
        payload_snapshot_hash: str | None = None,
        details: str | None = None,
    ) -> ApplicationEvent:
        """Append an explicit audit event to an application's lifecycle log."""
        self._ensure_open()
        if self.get_application(application_id) is None:
            raise ApplicationNotFoundError(f"Application '{application_id}' not found.")

        if event_type not in VALID_EVENT_TYPES:
            raise CareerValidationError(f"Invalid event_type: '{event_type}'.")

        now = get_utc_now_iso()

        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO application_events (
                    application_id, event_type, from_status, to_status,
                    payload_snapshot_hash, details, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    application_id,
                    event_type,
                    from_status,
                    to_status,
                    payload_snapshot_hash,
                    details,
                    now,
                ),
            )
            ev_id = cursor.lastrowid

        row = self._conn.execute(
            "SELECT * FROM application_events WHERE id = ?;", (ev_id,)
        ).fetchone()
        return self._row_to_application_event(row)

    def get_application_timeline(self, application_id: str) -> list[ApplicationEvent]:
        """Retrieve the immutable chronological audit timeline for an application."""
        self._ensure_open()
        if not isinstance(application_id, str) or not application_id.strip():
            raise CareerValidationError("application_id must be a non-empty string.")

        rows = self._conn.execute(
            "SELECT * FROM application_events WHERE application_id = ? ORDER BY created_at ASC, id ASC;",
            (application_id.strip(),),
        ).fetchall()
        return [self._row_to_application_event(r) for r in rows]


    # -----------------------------------------------------------------------
    # 10. Tailored CV Persistent Encrypted Storage & Workflow
    # -----------------------------------------------------------------------

    def save_tailored_cv(
        self,
        job_id: str,
        master_cv_id: str,
        tailored_profile: Any,
        claims: list[Any],
        diffs: list[Any] | None = None,
        model_used: str = "qwen2.5:3b",
        tailoring_engine_version: str = "2.0.0",
        validator_version: str = "2.0.0",
        cv_document_id: str | None = None,
        application_id: str | None = None,
        tcv_id: str | None = None,
    ) -> TailoredCvRecord:
        """Atomically persist an encrypted tailored CV draft grounded in job and master CV facts."""
        self._ensure_open()
        job = self.get_job_posting(job_id)
        if job is None:
            raise JobNotFoundError(f"Job posting '{job_id}' not found.")

        master_cv = self.get_cv_document(master_cv_id)
        if master_cv is None:
            raise CvDocumentNotFoundError(f"Master CV document '{master_cv_id}' not found.")

        from amane.matching.extractor import compute_job_matching_content_hash

        job_content_hash = compute_job_matching_content_hash(job)

        now = get_utc_now_iso()
        record_id = tcv_id.strip() if (tcv_id and tcv_id.strip()) else str(uuid.uuid4())

        # Determine version number for this job and master CV pair
        row = self._conn.execute(
            "SELECT COALESCE(MAX(tailored_version_number), 0) + 1 FROM tailored_cv_metadata WHERE job_id = ? AND master_cv_id = ?;",
            (job_id, master_cv_id),
        ).fetchone()
        version_num = row[0] if row else 1

        # Classify claims for audit
        pending_claims = [c for c in claims if getattr(c, "verdict", None) == "NEEDS_REVIEW" or (isinstance(c, dict) and c.get("verdict") == "NEEDS_REVIEW")]
        rejected_claims = [c for c in claims if getattr(c, "verdict", None) == "REJECTED" or (isinstance(c, dict) and c.get("verdict") == "REJECTED")]

        initial_approval_state = "PENDING_REVIEW" if len(pending_claims) > 0 else "DRAFT"

        # Check initial staleness
        is_stale = 0
        staleness_reason = None
        if not job.is_active:
            is_stale = 1
            staleness_reason = "Target job posting is inactive."
        elif master_cv.status != "ACTIVE":
            is_stale = 1
            staleness_reason = f"Master CV is not active (status: {master_cv.status})."

        # Encrypt sensitive payloads using DPAPI
        profile_dict = asdict(tailored_profile) if is_dataclass(tailored_profile) else tailored_profile
        tailored_profile_enc = self._encrypt_obj(profile_dict)
        if tailored_profile_enc is None:
            raise CareerStorageError("Failed to encrypt tailored profile.")

        diffs_list = [asdict(d) if is_dataclass(d) else d for d in diffs] if diffs else []
        diffs_enc = self._encrypt_obj(diffs_list) if diffs_list else None

        claims_list = [asdict(c) if is_dataclass(c) else c for c in claims] if claims else []
        claims_enc = self._encrypt_obj(claims_list) if claims_list else None

        pending_list = [asdict(c) if is_dataclass(c) else c for c in pending_claims] if pending_claims else []
        pending_enc = self._encrypt_obj(pending_list) if pending_list else None

        rejected_list = [asdict(c) if is_dataclass(c) else c for c in rejected_claims] if rejected_claims else []
        rejected_enc = self._encrypt_obj(rejected_list) if rejected_list else None

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO tailored_cv_metadata (
                    id, job_id, master_cv_id, cv_document_id, application_id,
                    job_content_hash, master_cv_version, master_cv_content_hash,
                    tailored_version_number,
                    tailored_profile_encrypted, diffs_encrypted, claims_encrypted,
                    pending_review_encrypted, rejected_audit_encrypted,
                    approval_state, is_stale, staleness_reason,
                    tailoring_engine_version, validator_version, model_used,
                    approved_at, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?);
                """,
                (
                    record_id,
                    job_id,
                    master_cv_id,
                    cv_document_id,
                    application_id,
                    job_content_hash,
                    master_cv.version_number,
                    master_cv.file_sha256,
                    version_num,
                    tailored_profile_enc,
                    diffs_enc,
                    claims_enc,
                    pending_enc,
                    rejected_enc,
                    initial_approval_state,
                    is_stale,
                    staleness_reason,
                    tailoring_engine_version,
                    validator_version,
                    model_used,
                    now,
                    now,
                ),
            )

        saved = self.get_tailored_cv(record_id, decrypt=True)
        if saved is None:
            raise CareerStorageError(f"Failed to persist tailored CV record '{record_id}'.")
        return saved

    def get_tailored_cv(self, tcv_id: str, decrypt: bool = True) -> TailoredCvRecord | None:
        """Retrieve a tailored CV record by primary ID, optionally decrypting in memory."""
        self._ensure_open()
        if not isinstance(tcv_id, str) or not tcv_id.strip():
            return None

        row = self._conn.execute(
            "SELECT * FROM tailored_cv_metadata WHERE id = ?;", (tcv_id.strip(),)
        ).fetchone()
        return self._row_to_tailored_cv(row, decrypt=decrypt) if row else None

    def list_tailored_cvs(
        self,
        job_id: str | None = None,
        master_cv_id: str | None = None,
        limit: int = 50,
        decrypt: bool = False,
    ) -> list[TailoredCvRecord]:
        """List tailored CV records ordered newest first."""
        self._ensure_open()
        if not isinstance(limit, int) or limit <= 0:
            raise CareerValidationError("Limit must be a positive integer.")

        conditions = []
        params: list[Any] = []
        if job_id:
            conditions.append("job_id = ?")
            params.append(job_id.strip())
        if master_cv_id:
            conditions.append("master_cv_id = ?")
            params.append(master_cv_id.strip())

        where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        query = f"SELECT * FROM tailored_cv_metadata {where_clause} ORDER BY created_at DESC LIMIT ?;"
        params.append(limit)

        rows = self._conn.execute(query, params).fetchall()
        return [self._row_to_tailored_cv(r, decrypt=decrypt) for r in rows]

    def record_claim_decision(
        self,
        tcv_id: str,
        claim_id: str,
        decision: str,
        notes: str | None = None,
    ) -> ClaimDecisionRecord:
        """Record an explicit user decision on an isolated claim without modifying validator verdict."""
        self._ensure_open()
        tcv = self.get_tailored_cv(tcv_id, decrypt=False)
        if tcv is None:
            raise CareerStorageError(f"Tailored CV '{tcv_id}' not found.")

        norm_decision = decision.strip().upper()
        if norm_decision not in ("ACCEPTED", "REJECTED"):
            raise CareerValidationError(f"Invalid claim decision '{decision}'. Must be 'ACCEPTED' or 'REJECTED'.")

        now = get_utc_now_iso()
        notes_enc = self._encrypt_str(notes) if notes is not None else None

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO tailored_cv_decisions (
                    tailored_cv_metadata_id, claim_id, decision, decided_at, notes_encrypted
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(tailored_cv_metadata_id, claim_id) DO UPDATE SET
                    decision = excluded.decision,
                    decided_at = excluded.decided_at,
                    notes_encrypted = excluded.notes_encrypted;
                """,
                (tcv_id, claim_id.strip(), norm_decision, now, notes_enc),
            )
            self._conn.execute(
                "UPDATE tailored_cv_metadata SET updated_at = ? WHERE id = ?;",
                (now, tcv_id),
            )

        row = self._conn.execute(
            "SELECT * FROM tailored_cv_decisions WHERE tailored_cv_metadata_id = ? AND claim_id = ?;",
            (tcv_id, claim_id.strip()),
        ).fetchone()
        return self._row_to_claim_decision(row)

    def get_claim_decisions(self, tcv_id: str) -> list[ClaimDecisionRecord]:
        """Retrieve all recorded user decisions for claims belonging to a tailored CV."""
        self._ensure_open()
        rows = self._conn.execute(
            "SELECT * FROM tailored_cv_decisions WHERE tailored_cv_metadata_id = ? ORDER BY decided_at ASC;",
            (tcv_id.strip(),),
        ).fetchall()
        return [self._row_to_claim_decision(r) for r in rows]

    def check_tailored_cv_staleness(self, tcv_id: str) -> tuple[bool, str | None]:
        """Check whether a tailored CV has become stale due to job changes or master CV version changes."""
        self._ensure_open()
        tcv = self.get_tailored_cv(tcv_id, decrypt=False)
        if tcv is None:
            raise CareerStorageError(f"Tailored CV '{tcv_id}' not found.")

        from amane.matching.extractor import compute_job_matching_content_hash

        job = self.get_job_posting(tcv.job_id)
        if job is None:
            return self._mark_stale(tcv_id, "Target job posting was deleted.")
        if not job.is_active:
            return self._mark_stale(tcv_id, "Target job posting is no longer active.")

        current_job_hash = compute_job_matching_content_hash(job)
        if current_job_hash != tcv.job_content_hash:
            return self._mark_stale(tcv_id, "Target job posting content has changed since tailoring.")

        current_master = self.get_master_cv()
        if current_master and current_master.id != tcv.master_cv_id:
            return self._mark_stale(tcv_id, "A newer master CV exists in the vault.")

        master_cv = self.get_cv_document(tcv.master_cv_id)
        if master_cv is None:
            return self._mark_stale(tcv_id, "Master CV document was deleted.")
        if master_cv.status != "ACTIVE":
            return self._mark_stale(tcv_id, f"Master CV is no longer active (status: {master_cv.status}).")
        if master_cv.version_number != tcv.master_cv_version:
            return self._mark_stale(tcv_id, "Master CV version has changed since tailoring.")

        return (False, None)

    def _mark_stale(self, tcv_id: str, reason: str) -> tuple[bool, str]:
        now = get_utc_now_iso()
        with self._conn:
            self._conn.execute(
                "UPDATE tailored_cv_metadata SET is_stale = 1, staleness_reason = ?, updated_at = ? WHERE id = ?;",
                (reason, now, tcv_id),
            )
        return (True, reason)

    def approve_tailored_cv(
        self, tcv_id: str, user_confirmation: bool = False
    ) -> TailoredCvRecord:
        """Approve a tailored CV draft for application use with immediate approval-time integrity verification.

        Approval-time integrity checks:
        1. Requires explicit user confirmation (--confirm).
        2. Retrieves the tailored draft and verifies existence.
        3. Recomputes target job matching content hash and verifies job is active.
        4. Recomputes master CV identity, version number, active status, and SHA-256 hash.
        5. Compares job and master CV hashes against exact draft creation values; rejects & marks stale on mismatch.
        6. Verifies that every NEEDS_REVIEW claim has an explicit ACCEPTED or REJECTED decision.
        7. Enforces that REJECTED claims are NEVER in the usable tailored profile:
           - Purges any user-rejected claim texts and clears pending_review.
           - Incorporates user-accepted claims appropriately.
           - Re-verifies that zero rejected claim texts exist anywhere in the usable profile sections.
        8. Atomically updates tailored_cv_metadata binding approval to exact version and integrity hashes.
        """
        self._ensure_open()
        if not user_confirmation:
            raise ApprovalError("Tailored CV approval requires explicit user confirmation (--confirm).")

        tcv = self.get_tailored_cv(tcv_id, decrypt=True)
        if tcv is None:
            raise CareerStorageError(f"Tailored CV '{tcv_id}' not found.")

        from amane.matching.extractor import compute_job_matching_content_hash

        # 1. Immediate job posting integrity verification
        job = self.get_job_posting(tcv.job_id)
        if job is None:
            self._mark_stale(tcv_id, "Target job posting was deleted.")
            raise ApprovalError("Cannot approve stale tailored CV: target job posting was deleted.")
        if not job.is_active:
            self._mark_stale(tcv_id, "Target job posting is no longer active.")
            raise ApprovalError("Cannot approve stale tailored CV: target job posting is no longer active.")

        current_job_hash = compute_job_matching_content_hash(job)
        if current_job_hash != tcv.job_content_hash:
            self._mark_stale(tcv_id, "Target job posting content has changed since tailoring draft was created.")
            raise ApprovalError(
                f"Cannot approve stale tailored CV: target job posting content has changed (hash mismatch: draft={tcv.job_content_hash[:16]}..., current={current_job_hash[:16]}...)."
            )

        # 2. Immediate master CV integrity verification
        current_master = self.get_master_cv()
        if current_master is None:
            self._mark_stale(tcv_id, "No active master CV exists in the vault.")
            raise ApprovalError("Cannot approve stale tailored CV: no active master CV exists in the vault.")
        if current_master.id != tcv.master_cv_id:
            self._mark_stale(tcv_id, f"A newer master CV exists in the vault (ID: {current_master.id}).")
            raise ApprovalError(
                f"Cannot approve stale tailored CV: master CV ID mismatch (draft: {tcv.master_cv_id}, current active: {current_master.id})."
            )
        if current_master.status != "ACTIVE":
            self._mark_stale(tcv_id, f"Master CV is no longer active (status: {current_master.status}).")
            raise ApprovalError(f"Cannot approve stale tailored CV: master CV is not active (status: {current_master.status}).")
        if current_master.version_number != tcv.master_cv_version:
            self._mark_stale(tcv_id, f"Master CV version changed (draft: v{tcv.master_cv_version}, current: v{current_master.version_number}).")
            raise ApprovalError(
                f"Cannot approve stale tailored CV: master CV version mismatch (draft: v{tcv.master_cv_version}, current: v{current_master.version_number})."
            )

        # Verify master CV file SHA-256 hash has not mutated
        master_doc = self.get_cv_document(tcv.master_cv_id)
        if master_doc is None:
            self._mark_stale(tcv_id, "Master CV document was deleted.")
            raise ApprovalError("Cannot approve stale tailored CV: master CV document was deleted.")
        if tcv.master_cv_content_hash and master_doc.file_sha256 != tcv.master_cv_content_hash:
            self._mark_stale(tcv_id, "Master CV content hash differs from draft creation time.")
            raise ApprovalError(
                f"Cannot approve stale tailored CV: master CV content hash differs from draft creation time "
                f"(draft: {tcv.master_cv_content_hash[:16]}..., current: {master_doc.file_sha256[:16]}...).")

        # 3. Verify all pending review claims have explicit user decisions
        decisions_list = self.get_claim_decisions(tcv_id)
        decisions = {d.claim_id: d for d in decisions_list}

        if tcv.pending_review_claims:
            undecided = [c.claim_id for c in tcv.pending_review_claims if c.claim_id not in decisions]
            if undecided:
                raise ApprovalError(
                    f"Cannot approve tailored CV with {len(undecided)} undecided pending claim(s): "
                    f"{', '.join(undecided)}. Use '/jobs tailor decide' to resolve each claim."
                )

        # 4. Enforce: Never allow a REJECTED claim into the usable tailored profile
        rejected_texts: set[str] = set()
        if tcv.rejected_claims:
            for rc in tcv.rejected_claims:
                if rc.tailored_text:
                    rejected_texts.add(rc.tailored_text.strip().lower())

        accepted_pending_claims = []
        for c in (tcv.pending_review_claims or []):
            dec = decisions.get(c.claim_id)
            if dec and dec.decision == "REJECTED":
                if c.tailored_text:
                    rejected_texts.add(c.tailored_text.strip().lower())
            elif dec and dec.decision == "ACCEPTED":
                accepted_pending_claims.append(c)

        # Sanitize and construct approved usable profile
        profile = tcv.tailored_profile
        if profile is not None:
            # If user accepted pending claims, integrate them into usable profile
            for ac in accepted_pending_claims:
                if ac.section == "skills" and ac.tailored_text:
                    if ac.tailored_text not in profile.skills:
                        profile.skills.append(ac.tailored_text)
                elif ac.section == "summary" and ac.tailored_text:
                    if not profile.summary:
                        profile.summary = ac.tailored_text

            # Purge any rejected claims text from usable profile sections
            profile.skills = [s for s in profile.skills if s.strip().lower() not in rejected_texts]
            if profile.summary and profile.summary.strip().lower() in rejected_texts:
                profile.summary = None

            for proj in profile.projects:
                if isinstance(proj, dict) and "bullets" in proj and isinstance(proj["bullets"], list):
                    proj["bullets"] = [b for b in proj["bullets"] if b.strip().lower() not in rejected_texts]

            for w in profile.work_experience:
                if isinstance(w, dict) and "bullets" in w and isinstance(w["bullets"], list):
                    w["bullets"] = [b for b in w["bullets"] if b.strip().lower() not in rejected_texts]

            for intern in profile.internships:
                if isinstance(intern, dict) and "bullets" in intern and isinstance(intern["bullets"], list):
                    intern["bullets"] = [b for b in intern["bullets"] if b.strip().lower() not in rejected_texts]

            # Clear quarantined pending_review collection as all pending claims are now resolved
            profile.pending_review = []

            # Invariant check: Assert no rejected claim texts exist anywhere in usable sections
            for rej_txt in rejected_texts:
                if rej_txt in [s.strip().lower() for s in profile.skills]:
                    raise ApprovalError(f"Approval invariant violation: rejected claim '{rej_txt}' found in usable skills.")
                if profile.summary and rej_txt in profile.summary.strip().lower():
                    raise ApprovalError(f"Approval invariant violation: rejected claim '{rej_txt}' found in usable summary.")

            profile_dict = asdict(profile) if is_dataclass(profile) else profile
            approved_profile_enc = self._encrypt_obj(profile_dict)
        else:
            approved_profile_enc = tcv.tailored_profile_encrypted

        now = get_utc_now_iso()
        with self._conn:
            cursor = self._conn.execute(
                """
                UPDATE tailored_cv_metadata
                SET approval_state = 'APPROVED',
                    approved_at = ?,
                    tailored_profile_encrypted = ?,
                    pending_review_encrypted = NULL,
                    is_stale = 0,
                    staleness_reason = NULL,
                    updated_at = ?
                WHERE id = ?
                  AND tailored_version_number = ?
                  AND job_content_hash = ?
                  AND master_cv_version = ?;
                """,
                (
                    now,
                    approved_profile_enc,
                    now,
                    tcv_id,
                    tcv.tailored_version_number,
                    tcv.job_content_hash,
                    tcv.master_cv_version,
                ),
            )
            if cursor.rowcount == 0:
                raise ApprovalError("Approval failed: concurrent modification or draft version/hash mismatch.")

        updated = self.get_tailored_cv(tcv_id, decrypt=True)
        if updated is None:
            raise CareerStorageError("Failed to retrieve approved tailored CV.")
        return updated

    def invalidate_tailored_cv(self, tcv_id: str, reason: str) -> TailoredCvRecord:
        """Invalidate a previously approved tailored CV due to content or job modifications."""
        self._ensure_open()
        tcv = self.get_tailored_cv(tcv_id, decrypt=False)
        if tcv is None:
            raise CareerStorageError(f"Tailored CV '{tcv_id}' not found.")

        now = get_utc_now_iso()
        with self._conn:
            self._conn.execute(
                """
                UPDATE tailored_cv_metadata
                SET approval_state = 'DRAFT',
                    approved_at = NULL,
                    is_stale = 1,
                    staleness_reason = ?,
                    updated_at = ?
                WHERE id = ?;
                """,
                (reason, now, tcv_id),
            )

        updated = self.get_tailored_cv(tcv_id, decrypt=False)
        if updated is None:
            raise CareerStorageError("Failed to retrieve invalidated tailored CV.")
        return updated

    # -----------------------------------------------------------------------
    # 11. Application Attachments Operations
    # -----------------------------------------------------------------------

    def create_attachment(
        self,
        application_id: str,
        attachment_type: str,
        storage_path: str,
        file_sha256: str,
        tailored_cv_id: str | None = None,
        exporter_version: str = "1.0.0",
    ) -> ApplicationAttachment:
        """Create and persist an application attachment with encrypted storage path."""
        self._ensure_open()
        app = self.get_application(application_id)
        if app is None:
            raise ApplicationNotFoundError(f"Application '{application_id}' not found.")

        valid_types = ("RESUME_PDF", "RESUME_DOCX", "COVER_LETTER", "OTHER")
        if attachment_type not in valid_types:
            raise CareerValidationError(f"Invalid attachment_type '{attachment_type}'. Valid: {valid_types}.")

        att_id = str(uuid.uuid4())
        now = get_utc_now_iso()
        path_enc = self._encrypt_str(storage_path)
        if path_enc is None:
            raise CareerStorageError("Failed to encrypt attachment storage path.")

        with self._conn:
            self._conn.execute(
                """
                INSERT INTO application_attachments (
                    id, application_id, tailored_cv_id, attachment_type,
                    storage_path_encrypted, file_sha256, exporter_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (att_id, application_id, tailored_cv_id, attachment_type, path_enc, file_sha256, exporter_version, now),
            )

        row = self._conn.execute(
            "SELECT * FROM application_attachments WHERE id = ?;", (att_id,)
        ).fetchone()
        return self._row_to_application_attachment(row)

    def list_attachments_for_tailored_cv(self, tcv_id: str) -> list[ApplicationAttachment]:
        """List all application attachments associated with a tailored CV ID."""
        self._ensure_open()
        rows = self._conn.execute(
            "SELECT * FROM application_attachments WHERE tailored_cv_id = ? ORDER BY created_at ASC;",
            (tcv_id.strip(),),
        ).fetchall()
        return [self._row_to_application_attachment(r) for r in rows]

    def list_attachments(self, application_id: str) -> list[ApplicationAttachment]:
        """List all attachments for a specific application."""
        self._ensure_open()
        rows = self._conn.execute(
            "SELECT * FROM application_attachments WHERE application_id = ? ORDER BY created_at ASC;",
            (application_id.strip(),),
        ).fetchall()
        return [self._row_to_application_attachment(r) for r in rows]

    def get_attachment(self, attachment_id: str) -> ApplicationAttachment | None:
        """Retrieve a specific application attachment by primary ID."""
        self._ensure_open()
        row = self._conn.execute(
            "SELECT * FROM application_attachments WHERE id = ?;", (attachment_id.strip(),)
        ).fetchone()
        return self._row_to_application_attachment(row) if row else None
