"""Data models, validation result containers, and exception definitions for the Application Package subsystem (Milestone 5E / 5F)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
from typing import Any, Literal


def get_utc_now_iso() -> str:
    """Return ISO 8601 UTC timestamp."""
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class ApplicationPackageError(Exception):
    """Base exception for all application package subsystem errors."""


class PackageIntegrityError(ApplicationPackageError):
    """Raised when package hash integrity, CV vault lineage, or job hash binding fails."""


class PackageValidationError(ApplicationPackageError):
    """Raised when package validation identifies unresolved mandatory inputs or corrupted materials."""


class PackageNotFoundError(ApplicationPackageError):
    """Raised when a requested application package record is not found."""


class PackageAuthorizationError(ApplicationPackageError):
    """Raised when package approval, authorization expiry, or consumption fails."""


class AuthorizationReplayError(PackageAuthorizationError):
    """Raised when attempting to reuse an already-consumed single-use authorization token."""


# ---------------------------------------------------------------------------
# Status and Classification Constants
# ---------------------------------------------------------------------------

VALID_PACKAGE_STATUSES: set[str] = {
    "DRAFT",
    "READY_FOR_REVIEW",
    "READY_FOR_SEALING",
    "SEALED",
    "APPROVED_FOR_SUBMISSION",
    "AUTHORIZATION_CONSUMED",
    "EXPIRED",
    "REVOKED",
    "STALE",
    "NEEDS_CHANGES",
    "REVIEWED",
    "WITHDRAWN",
}

VALID_AUTHORIZATION_STATUSES: set[str] = {
    "PENDING",
    "APPROVED",
    "CONSUMED",
    "EXPIRED",
    "REVOKED",
    "INVALIDATED",
}

VALID_QUESTION_CLASSIFICATIONS: set[str] = {
    "GROUNDED",
    "DRAFTED",
    "NEEDS_USER_INPUT",
    "REJECTED",
}

VALID_ATTACHMENT_TYPES: set[str] = {
    "TAILORED_CV_PDF",
    "TAILORED_CV_DOCX",
    "COVER_LETTER_PDF",
    "PORTFOLIO",
    "TRANSCRIPT",
    "OTHER",
}


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass
class PackageQuestionAnswer:
    """Represents a specific application question, its grounded or drafted answer, and audit classification."""

    question_id: str
    question_text: str
    answer_text: str | None = None
    classification: str = "NEEDS_USER_INPUT"
    provenance: str | None = None
    is_mandatory: bool = False
    notes: str | None = None
    updated_at: str = field(default_factory=get_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PackageQuestionAnswer:
        return cls(
            question_id=data["question_id"],
            question_text=data["question_text"],
            answer_text=data.get("answer_text"),
            classification=data.get("classification", "NEEDS_USER_INPUT"),
            provenance=data.get("provenance"),
            is_mandatory=bool(data.get("is_mandatory", False)),
            notes=data.get("notes"),
            updated_at=data.get("updated_at", get_utc_now_iso()),
        )


@dataclass
class PackageCoverLetter:
    """Represents a grounded draft cover letter tailored for a specific job application."""

    text: str
    word_count: int
    claims: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=get_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PackageCoverLetter:
        return cls(
            text=data.get("text", ""),
            word_count=int(data.get("word_count", 0)),
            claims=list(data.get("claims", [])),
            created_at=data.get("created_at", get_utc_now_iso()),
        )


@dataclass
class PackageRecruiterMessage:
    """Represents a concise, grounded recruiter outreach message for networking and LinkedIn."""

    text: str
    word_count: int
    claims: list[dict[str, Any]] = field(default_factory=list)
    created_at: str = field(default_factory=get_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PackageRecruiterMessage:
        return cls(
            text=data.get("text", ""),
            word_count=int(data.get("word_count", 0)),
            claims=list(data.get("claims", [])),
            created_at=data.get("created_at", get_utc_now_iso()),
        )


@dataclass
class PackageAttachmentRef:
    """Cryptographic reference to an exported or supporting file artifact included in the package."""

    attachment_id: str
    attachment_type: str
    file_name: str
    file_sha256: str
    file_size_bytes: int
    storage_path: str
    created_at: str = field(default_factory=get_utc_now_iso)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PackageAttachmentRef:
        return cls(
            attachment_id=data["attachment_id"],
            attachment_type=data["attachment_type"],
            file_name=data["file_name"],
            file_sha256=data["file_sha256"],
            file_size_bytes=int(data["file_size_bytes"]),
            storage_path=data["storage_path"],
            created_at=data.get("created_at", get_utc_now_iso()),
        )


@dataclass
class ApplicationPackageManifest:
    """Canonical, versioned manifest binding all approved materials, provenance, and hashes for one job."""

    package_id: str
    job_id: str
    job_title: str
    employer_name: str
    job_content_hash: str
    master_cv_id: str
    master_cv_version: int
    master_cv_content_hash: str
    tailored_cv_id: str
    tailored_version_number: int
    package_version: int = 1
    status: str = "DRAFT"
    cover_letter: PackageCoverLetter | None = None
    recruiter_message: PackageRecruiterMessage | None = None
    questions: list[PackageQuestionAnswer] = field(default_factory=list)
    attachments: list[PackageAttachmentRef] = field(default_factory=list)
    candidate_name: str = ""
    candidate_email: str = ""
    candidate_phone: str = ""
    generator_version: str = "amane_package_v1"
    created_at: str = field(default_factory=get_utc_now_iso)
    updated_at: str = field(default_factory=get_utc_now_iso)
    manifest_hash: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "package_id": self.package_id,
            "job_id": self.job_id,
            "job_title": self.job_title,
            "employer_name": self.employer_name,
            "job_content_hash": self.job_content_hash,
            "master_cv_id": self.master_cv_id,
            "master_cv_version": self.master_cv_version,
            "master_cv_content_hash": self.master_cv_content_hash,
            "tailored_cv_id": self.tailored_cv_id,
            "tailored_version_number": self.tailored_version_number,
            "package_version": self.package_version,
            "status": self.status,
            "cover_letter": self.cover_letter.to_dict() if self.cover_letter else None,
            "recruiter_message": self.recruiter_message.to_dict() if self.recruiter_message else None,
            "questions": [q.to_dict() for q in self.questions],
            "attachments": [a.to_dict() for a in self.attachments],
            "candidate_name": self.candidate_name,
            "candidate_email": self.candidate_email,
            "candidate_phone": self.candidate_phone,
            "generator_version": self.generator_version,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "manifest_hash": self.manifest_hash,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ApplicationPackageManifest:
        cl_data = data.get("cover_letter")
        rm_data = data.get("recruiter_message")
        return cls(
            package_id=data["package_id"],
            job_id=data["job_id"],
            job_title=data.get("job_title", ""),
            employer_name=data.get("employer_name", ""),
            job_content_hash=data.get("job_content_hash", ""),
            master_cv_id=data.get("master_cv_id", ""),
            master_cv_version=int(data.get("master_cv_version", 1)),
            master_cv_content_hash=data.get("master_cv_content_hash", ""),
            tailored_cv_id=data.get("tailored_cv_id", ""),
            tailored_version_number=int(data.get("tailored_version_number", 1)),
            package_version=int(data.get("package_version", 1)),
            status=data.get("status", "DRAFT"),
            cover_letter=PackageCoverLetter.from_dict(cl_data) if cl_data else None,
            recruiter_message=PackageRecruiterMessage.from_dict(rm_data) if rm_data else None,
            questions=[PackageQuestionAnswer.from_dict(q) for q in data.get("questions", [])],
            attachments=[PackageAttachmentRef.from_dict(a) for a in data.get("attachments", [])],
            candidate_name=data.get("candidate_name", ""),
            candidate_email=data.get("candidate_email", ""),
            candidate_phone=data.get("candidate_phone", ""),
            generator_version=data.get("generator_version", "amane_package_v1"),
            created_at=data.get("created_at", get_utc_now_iso()),
            updated_at=data.get("updated_at", get_utc_now_iso()),
            manifest_hash=data.get("manifest_hash", ""),
        )


@dataclass
class ApplicationPackageRecord:
    """Database persistence entity for an encrypted application package record."""

    id: str
    job_id: str
    application_id: str | None
    tailored_cv_metadata_id: str
    package_version: int
    status: str
    manifest_hash: str
    encrypted_manifest_payload: bytes
    encrypted_cover_letter: bytes | None
    encrypted_recruiter_message: bytes | None
    encrypted_answers: bytes | None
    job_content_hash: str
    master_cv_id: str
    master_cv_version: int
    master_cv_content_hash: str
    created_at: str
    updated_at: str
    notes: str | None = None
    manifest: ApplicationPackageManifest | None = None
    sealed_at: str | None = None
    seal_id: str | None = None
    seal_hash: str | None = None
    approval_id: str | None = None
    approval_status: str | None = None


@dataclass
class PackageValidationResult:
    """Detailed audit verification result for an assembled application package."""

    is_valid: bool
    is_ready_for_review: bool
    manifest_hash: str
    is_sealable: bool = False
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    unresolved_questions: list[str] = field(default_factory=list)
    attachment_validation: list[dict[str, Any]] = field(default_factory=list)
    integrity_checks: dict[str, bool] = field(default_factory=dict)


@dataclass
class PackageSealRecord:
    """Immutable cryptographic seal integrity record for a package version."""

    id: str
    package_id: str
    package_version: int
    sealed_manifest_hash: str
    job_id: str
    job_content_hash: str
    master_cv_id: str
    master_cv_version: int
    master_cv_content_hash: str
    tailored_cv_id: str
    schema_version: int = 7
    generator_version: str = "amane_package_v1"
    sealed_at: str = field(default_factory=get_utc_now_iso)
    encrypted_seal_payload: bytes = b""

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "package_id": self.package_id,
            "package_version": self.package_version,
            "sealed_manifest_hash": self.sealed_manifest_hash,
            "job_id": self.job_id,
            "job_content_hash": self.job_content_hash,
            "master_cv_id": self.master_cv_id,
            "master_cv_version": self.master_cv_version,
            "master_cv_content_hash": self.master_cv_content_hash,
            "tailored_cv_id": self.tailored_cv_id,
            "schema_version": self.schema_version,
            "generator_version": self.generator_version,
            "sealed_at": self.sealed_at,
        }


def hash_authorization_token(token: str) -> str:
    """Compute deterministic SHA-256 cryptographic digest of a bearer token."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


@dataclass
class PackageAuthorizationRecord:
    """Cryptographic authorization grant for submission workflow.

    Confidentiality contract (Milestone 5F.1):
    - SQLite stores ONLY authorization_token_hash (SHA-256 digest).
    - Plaintext bearer token is held in-memory ONLY immediately upon generation and returned once.
    - Plaintext bearer token is NEVER persisted, logged, or returned in status/review/verification views.
    """

    id: str
    package_id: str
    seal_id: str
    package_version: int
    sealed_manifest_hash: str
    authorization_token_hash: str
    approval_status: str = "APPROVED"
    approved_at: str = field(default_factory=get_utc_now_iso)
    expires_at: str = ""
    consumed_at: str | None = None
    revoked_at: str | None = None
    revocation_reason: str | None = None
    created_at: str = field(default_factory=get_utc_now_iso)
    updated_at: str = field(default_factory=get_utc_now_iso)
    plaintext_token: str | None = None

    @property
    def token_hash(self) -> str:
        return self.authorization_token_hash

    @property
    def authorization_token(self) -> str | None:
        """Plaintext bearer token if available immediately post-approval; None when read from storage."""
        return self.plaintext_token

    def to_dict(self) -> dict[str, Any]:
        """Convert record to dict, strictly excluding plaintext token and token hash."""
        return {
            "id": self.id,
            "package_id": self.package_id,
            "seal_id": self.seal_id,
            "package_version": self.package_version,
            "sealed_manifest_hash": self.sealed_manifest_hash,
            "approval_status": self.approval_status,
            "approved_at": self.approved_at,
            "expires_at": self.expires_at,
            "consumed_at": self.consumed_at,
            "revoked_at": self.revoked_at,
            "revocation_reason": self.revocation_reason,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PackageAuthorizationRecord:
        tok_hash = data.get("authorization_token_hash") or data.get("token_hash")
        if not tok_hash and "authorization_token" in data:
            raw = str(data["authorization_token"])
            tok_hash = raw if len(raw) == 64 else hash_authorization_token(raw)
        return cls(
            id=data["id"],
            package_id=data["package_id"],
            seal_id=data["seal_id"],
            package_version=int(data["package_version"]),
            sealed_manifest_hash=data["sealed_manifest_hash"],
            authorization_token_hash=tok_hash or "",
            approval_status=data.get("approval_status", "APPROVED"),
            approved_at=data.get("approved_at", get_utc_now_iso()),
            expires_at=data.get("expires_at", ""),
            consumed_at=data.get("consumed_at"),
            revoked_at=data.get("revoked_at"),
            revocation_reason=data.get("revocation_reason"),
            created_at=data.get("created_at", get_utc_now_iso()),
            updated_at=data.get("updated_at", get_utc_now_iso()),
            plaintext_token=None,
        )


@dataclass
class PackageSealVerificationResult:
    """Audit verification evaluation for an immutable sealed package."""

    is_valid: bool
    is_stale: bool
    is_expired: bool
    is_revoked: bool
    is_consumed: bool
    sealed_manifest_hash: str
    current_manifest_hash: str
    approval_status: str | None = None
    expires_at: str | None = None
    staleness_reason: str | None = None
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    integrity_checks: dict[str, bool] = field(default_factory=dict)

    @property
    def authorization_token(self) -> str | None:
        """Plaintext token is never accessible from verification results."""
        return None
