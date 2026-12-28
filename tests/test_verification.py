"""Comprehensive test suite for Amane Employer & Job Posting Verification Engine (Milestone 3C)."""

from __future__ import annotations

import json
import sqlite3
import pytest
import httpx

from amane.cli import handle_jobs_command
from amane.discovery.network import SafeHttpClient
from amane.storage.career_repository import CareerRepository
from amane.storage.db import connect_db
from amane.storage.repository import ConversationRepository
from amane.verification.employer_verifier import EmployerVerifier
from amane.verification.fee_audit import FeeAuditor
from amane.verification.models import (
    EmployerVerificationResult,
    FeeAuditResult,
    JobVerificationResult,
    RequisitionVerificationResult,
)
from amane.verification.requisition_verifier import RequisitionVerifier
from amane.verification.service import VerificationService, extract_board_token_from_url


@pytest.fixture
def repo() -> CareerRepository:
    """Provide an in-memory CareerRepository."""
    conn = connect_db(":memory:")
    repository = CareerRepository(conn, own_connection=True)
    yield repository
    repository.close()


@pytest.fixture
def conv_repo(repo: CareerRepository) -> ConversationRepository:
    """Provide ConversationRepository wrapping the same test database."""
    return ConversationRepository(repo._conn)


# ---------------------------------------------------------------------------
# 1. Fee & Recruitment Scam Auditor Tests
# ---------------------------------------------------------------------------


def test_fee_audit_training_and_security_deposit() -> None:
    """Verify that explicit training fee and security deposit demands are flagged."""
    auditor = FeeAuditor()
    text = (
        "We are looking for enthusiastic developers. Candidates must pay a mandatory training fee of "
        "Rs 15,000 and a refundable laptop deposit of Rs 5,000 before onboarding."
    )
    result = auditor.audit(text, title="Junior Developer")
    assert result.status == "INDICATORS_FOUND"
    assert result.risk_level == "HIGH"
    assert len(result.flagged_phrases) >= 2
    categories = {f["category"] for f in result.flagged_phrases}
    assert "TRAINING_FEE" in categories
    assert "SECURITY_DEPOSIT" in categories
    assert all("context" in f for f in result.flagged_phrases)


def test_fee_audit_personal_payment_and_crypto() -> None:
    """Verify that requests for UPI/crypto payments are flagged as high risk."""
    auditor = FeeAuditor()
    text = (
        "Selected candidates must send money via gpay or upi to personal account to guarantee "
        "their offer letter. Payment required before interview."
    )
    result = auditor.audit(text)
    assert result.status == "INDICATORS_FOUND"
    assert result.risk_level == "HIGH"
    categories = {f["category"] for f in result.flagged_phrases}
    assert "PERSONAL_PAYMENT_CHANNEL" in categories
    assert "PAYMENT_BEFORE_OFFER" in categories


def test_fee_audit_direct_deposit_not_flagged() -> None:
    """Verify that 'direct deposit' for payroll does NOT trigger false positive deposit alarms."""
    auditor = FeeAuditor()
    text = (
        "We offer competitive salary paid twice monthly via direct deposit into your bank account. "
        "Standard health insurance and 401(k) retirement plans included for all full-time employees."
    )
    result = auditor.audit(text, title="Senior Software Engineer")
    assert result.status == "NO_INDICATORS_FOUND"
    assert result.risk_level == "NONE"
    assert len(result.flagged_phrases) == 0


def test_fee_audit_explicit_fee_free_disclosure() -> None:
    """Verify that explicit fee-free hiring language is recognized."""
    auditor = FeeAuditor()
    text = (
        "Join our engineering team. Our company will never charge any fee at any stage of the recruitment process. "
        "We value transparency and merit-based hiring."
    )
    result = auditor.audit(text)
    assert result.status == "NO_INDICATORS_FOUND"
    assert "explicit fee-free" in result.explanation


def test_fee_audit_truncated_description_unknown() -> None:
    """Verify that empty or truncated descriptions remain UNKNOWN without false certainty."""
    auditor = FeeAuditor()
    assert auditor.audit("").status == "UNKNOWN"
    assert auditor.audit(None).status == "UNKNOWN"
    assert auditor.audit("Short desc").status == "UNKNOWN"


# ---------------------------------------------------------------------------
# 2. Live Requisition Verifier Tests
# ---------------------------------------------------------------------------


def test_greenhouse_requisition_active() -> None:
    """Verify active Greenhouse requisition returning 200 with matching ID."""
    mock_payload = {"id": 12345, "title": "Backend Engineer", "content": "Python job"}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_payload)

    client = SafeHttpClient(transport=httpx.MockTransport(handler))
    verifier = RequisitionVerifier(http_client=client, allow_dns_resolution=False)

    result = verifier.verify_requisition("greenhouse", "stripe", "12345")
    assert result.status == "ACTIVE"
    assert result.http_status == 200
    assert result.content_hash is not None


def test_greenhouse_requisition_expired_404() -> None:
    """Verify that Greenhouse 404 response transitions to EXPIRED."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "Job not found"})

    client = SafeHttpClient(transport=httpx.MockTransport(handler))
    verifier = RequisitionVerifier(http_client=client, allow_dns_resolution=False)

    result = verifier.verify_requisition("greenhouse", "stripe", "12345")
    assert result.status == "EXPIRED"
    assert result.http_status == 404


def test_greenhouse_requisition_rate_limit_unknown() -> None:
    """Verify that rate limits (HTTP 429) remain UNKNOWN and are NOT assumed expired."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "60"}, text="Rate Limit Exceeded")

    client = SafeHttpClient(transport=httpx.MockTransport(handler))
    verifier = RequisitionVerifier(http_client=client, allow_dns_resolution=False)

    result = verifier.verify_requisition("greenhouse", "stripe", "12345")
    assert result.status == "UNKNOWN"
    assert result.http_status == 429
    assert "rate limit" in result.explanation.lower()


def test_greenhouse_requisition_identity_mismatch() -> None:
    """Verify that mismatching remote ID flags IDENTITY_MISMATCH."""
    mock_payload = {"id": 99999, "title": "Unrelated Job"}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_payload)

    client = SafeHttpClient(transport=httpx.MockTransport(handler))
    verifier = RequisitionVerifier(http_client=client, allow_dns_resolution=False)

    result = verifier.verify_requisition("greenhouse", "stripe", "12345")
    assert result.status == "IDENTITY_MISMATCH"


def test_lever_requisition_active_and_expired() -> None:
    """Verify Lever active (200) and expired (404) outcomes."""
    # Active
    def handler_active(request: httpx.Request) -> httpx.Response:
        assert request.url.params["mode"] == "json"
        return httpx.Response(200, json={"id": "lever-1", "text": "Frontend Lead"})

    client1 = SafeHttpClient(transport=httpx.MockTransport(handler_active))
    v1 = RequisitionVerifier(http_client=client1, allow_dns_resolution=False)
    assert v1.verify_requisition("lever", "company", "lever-1").status == "ACTIVE"

    # Expired
    def handler_404(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="Not Found")

    client2 = SafeHttpClient(transport=httpx.MockTransport(handler_404))
    v2 = RequisitionVerifier(http_client=client2, allow_dns_resolution=False)
    assert v2.verify_requisition("lever", "company", "lever-1").status == "EXPIRED"


def test_ashby_requisition_active_and_not_in_list() -> None:
    """Verify Ashby job found in board vs expired when omitted from board list."""
    # Active
    mock_board = {"jobs": [{"id": "ashby-101", "title": "Data Scientist"}]}

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_board)

    client = SafeHttpClient(transport=httpx.MockTransport(handler))
    v = RequisitionVerifier(http_client=client, allow_dns_resolution=False)

    # Found in list
    assert v.verify_requisition("ashby", "org1", "ashby-101").status == "ACTIVE"

    # Omitted from active list -> EXPIRED
    assert v.verify_requisition("ashby", "org1", "ashby-999").status == "EXPIRED"



def test_ashby_missing_job_list_is_not_proof_of_expiration():
    client = SafeHttpClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={})))
    verifier = RequisitionVerifier(http_client=client, allow_dns_resolution=False)
    assert verifier.verify_requisition("ashby", "org1", "ashby-101").status == "UNKNOWN"


# ---------------------------------------------------------------------------
# 3. Employer Identity & Relationship Verifier Tests
# ---------------------------------------------------------------------------


def test_employer_verifier_corroborated_ats_link() -> None:
    """Verify employer legitimacy confirmed when website links to the claimed ATS board."""
    html_page = (
        b"<html><body><h1>Careers at Stripe</h1>"
        b"<p>Check our open roles on <a href='https://boards.greenhouse.io/stripe'>Greenhouse</a>.</p>"
        b"</body></html>"
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=html_page)

    client = SafeHttpClient(transport=httpx.MockTransport(handler))
    verifier = EmployerVerifier(http_client=client, allow_dns_resolution=False)

    result = verifier.verify_employer(
        employer_name="Stripe",
        domain="stripe.com",
        career_url="https://stripe.com/careers",
        claimed_ats_provider="greenhouse",
        claimed_board_token="stripe",
    )
    assert result.status == "VERIFIED"
    assert "corroborate" in result.explanation.lower()
    assert len(result.positive_findings) >= 2


def test_employer_verifier_partially_verified_no_ats_link() -> None:
    """Verify employer is PARTIALLY_VERIFIED when website is reachable but does not directly link to ATS."""
    html_page = b"<html><body><h1>Welcome to Acme Corp</h1><p>We are hiring engineers.</p></body></html>"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=html_page)

    client = SafeHttpClient(transport=httpx.MockTransport(handler))
    verifier = EmployerVerifier(http_client=client, allow_dns_resolution=False)

    result = verifier.verify_employer(
        employer_name="Acme Corp",
        domain="acmecorp.com",
        claimed_ats_provider="greenhouse",
        claimed_board_token="acme",
    )
    assert result.status == "PARTIALLY_VERIFIED"


def test_employer_verifier_free_email_domain_warning_unverified() -> None:
    """Verify free consumer email domain is treated as warning signal (UNVERIFIED), not automatic fraud."""
    verifier = EmployerVerifier(allow_dns_resolution=False)
    result = verifier.verify_employer(
        employer_name="Tech Solutions",
        domain="gmail.com",
    )
    assert result.status == "UNVERIFIED"
    assert "consumer email" in result.explanation.lower()
    assert "CONSUMER_EMAIL_DOMAIN" in result.evidence_data.get("warning_signals", [])


def test_employer_verifier_malformed_domain_suspicious() -> None:
    """Verify invalid domain format is flagged SUSPICIOUS."""
    verifier = EmployerVerifier(allow_dns_resolution=False)
    result = verifier.verify_employer(employer_name="Scam Co", domain="invalid_domain..com")
    assert result.status == "SUSPICIOUS"


# ---------------------------------------------------------------------------
# 4. VerificationService End-to-End & Storage Tests
# ---------------------------------------------------------------------------


def test_verification_service_fully_verified(repo: CareerRepository) -> None:
    """Verify end-to-end happy path: active ATS requisition + verified employer + clean description -> VERIFIED."""
    # Create employer and job posting
    emp = repo.create_employer(
        name="Stripe",
        domain="stripe.com",
        career_url="https://stripe.com/jobs",
    )
    job = repo.create_job_posting(
        title="Software Engineer, Core Infrastructure",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://boards.greenhouse.io/stripe/jobs/55501",
        canonical_url="https://boards.greenhouse.io/stripe/jobs/55501",
        employer_id=emp.id,
        external_job_id="55501",
        ats_provider="greenhouse",
        description="Build scalable distributed payments infrastructure using Python and Java.",
    )

    # Mock Greenhouse endpoint and employer careers page
    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "boards-api.greenhouse.io" in url_str:
            return httpx.Response(200, json={"id": 55501, "title": "Software Engineer, Core Infrastructure"})
        elif "stripe.com" in url_str:
            return httpx.Response(200, content=b"<html>See our roles on boards.greenhouse.io/stripe</html>")
        return httpx.Response(404)

    client = SafeHttpClient(transport=httpx.MockTransport(handler))
    service = VerificationService(repository=repo, http_client=client)

    result = service.verify_job(job.id, board_token="stripe")
    assert result.verification_status == "VERIFIED"
    assert result.requisition_status == "ACTIVE"
    assert result.fee_audit_status == "NO_INDICATORS_FOUND"
    assert result.employer_verification is not None
    assert result.employer_verification.status == "VERIFIED"

    # Verify database persistence
    latest = repo.get_latest_verification(job.id)
    assert latest is not None
    assert latest.verification_status == "VERIFIED"
    assert latest.requisition_active_status == "ACTIVE"

    # Verify employer record status updated
    updated_emp = repo.get_employer(emp.id)
    assert updated_emp is not None
    assert updated_emp.domain_verification_status == "VERIFIED"


def test_verification_service_fee_red_flag_suspicious(repo: CareerRepository) -> None:
    """Verify that recruitment fee indicator marks posting SUSPICIOUS even if requisition is active."""
    job = repo.create_job_posting(
        title="AI Trainee",
        location="Hyderabad",
        source_platform="greenhouse",
        source_url="https://boards.greenhouse.io/acme/jobs/66601",
        canonical_url="https://boards.greenhouse.io/acme/jobs/66601",
        external_job_id="66601",
        ats_provider="greenhouse",
        description="Great opportunity. Selected candidates must pay a registration fee of Rs 2000 for training.",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": 66601, "title": "AI Trainee"})

    client = SafeHttpClient(transport=httpx.MockTransport(handler))
    service = VerificationService(repository=repo, http_client=client)

    result = service.verify_job(job.id, board_token="acme")
    assert result.verification_status == "SUSPICIOUS"
    assert result.fee_audit.status == "INDICATORS_FOUND"
    assert any("fee" in r.lower() for r in result.failure_reasons)


def test_verification_service_expired_requisition(repo: CareerRepository) -> None:
    """Verify that closed ATS posting (HTTP 404) transitions to EXPIRED."""
    job = repo.create_job_posting(
        title="Old Position",
        location="Remote",
        source_platform="lever",
        source_url="https://jobs.lever.co/corp/lev-404",
        canonical_url="https://jobs.lever.co/corp/lev-404",
        external_job_id="lev-404",
        ats_provider="lever",
        description="Standard job description text exceeding fifty characters long.",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="Not Found")

    client = SafeHttpClient(transport=httpx.MockTransport(handler))
    service = VerificationService(repository=repo, http_client=client)

    result = service.verify_job(job.id, board_token="corp")
    assert result.verification_status == "EXPIRED"
    assert result.requisition_status == "EXPIRED"


def test_re_verification_preserves_history(repo: CareerRepository) -> None:
    """Verify that multiple verifications preserve historical evidence rows in job_verifications."""
    job = repo.create_job_posting(
        title="Software Engineer",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://boards.greenhouse.io/acme/jobs/77701",
        canonical_url="https://boards.greenhouse.io/acme/jobs/77701",
        external_job_id="77701",
        ats_provider="greenhouse",
        description="Standard description text exceeding fifty characters long for test.",
    )

    # First verification: Active
    def handler_active(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": 77701, "title": "Software Engineer"})

    s1 = VerificationService(repository=repo, http_client=SafeHttpClient(transport=httpx.MockTransport(handler_active)))
    s1.verify_job(job.id, board_token="acme")

    # Second verification: Expired (job was later closed)
    def handler_expired(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="Not Found")

    s2 = VerificationService(repository=repo, http_client=SafeHttpClient(transport=httpx.MockTransport(handler_expired)))
    s2.verify_job(job.id, board_token="acme")

    # Check history contains both records
    history = repo.list_verification_history(job.id)
    assert len(history) == 2
    # Latest is EXPIRED, earlier is PARTIALLY_VERIFIED
    assert history[0].verification_status in ("PARTIALLY_VERIFIED", "VERIFIED")
    assert history[1].verification_status == "EXPIRED"


# ---------------------------------------------------------------------------
# 5. CLI /jobs verify and /jobs show Tests
# ---------------------------------------------------------------------------


def test_cli_jobs_help(conv_repo: ConversationRepository) -> None:
    """Verify /jobs help output when missing arguments."""
    output: list[str] = []
    handle_jobs_command("", conv_repo, output.append)
    text = "".join(output)
    assert "/jobs verify <job_id>" in text
    assert "/jobs show <job_id>" in text


def test_cli_jobs_verify_and_show(repo: CareerRepository, conv_repo: ConversationRepository) -> None:
    """Verify CLI /jobs verify executes verification and /jobs show displays formatted results."""
    emp = repo.create_employer(name="CloudCorp", domain="cloudcorp.com")
    job = repo.create_job_posting(
        title="Cloud Platform Engineer",
        location="Hyderabad",
        source_platform="greenhouse",
        source_url="https://boards.greenhouse.io/cloudcorp/jobs/88801",
        canonical_url="https://boards.greenhouse.io/cloudcorp/jobs/88801",
        employer_id=emp.id,
        external_job_id="88801",
        ats_provider="greenhouse",
        description="Design distributed cloud systems with Kubernetes and Python.",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": 88801, "title": "Cloud Platform Engineer"})

    client = SafeHttpClient(transport=httpx.MockTransport(handler))
    service = VerificationService(repository=repo, http_client=client)

    # 1. Test /jobs verify
    out_verify: list[str] = []
    handle_jobs_command(f"verify {job.id}", conv_repo, out_verify.append, verification_service=service)
    verify_text = "".join(out_verify)
    assert "[Job Verification]" in verify_text
    assert "Cloud Platform Engineer" in verify_text
    assert "Posting Status:" in verify_text
    assert "Requisition Status:  [ACTIVE]" in verify_text
    assert "Fee Audit:           [NO_INDICATORS_FOUND]" in verify_text

    # 2. Test /jobs show
    out_show: list[str] = []
    handle_jobs_command(f"show {job.id}", conv_repo, out_show.append)
    show_text = "".join(out_show)
    assert "Job Posting: Cloud Platform Engineer" in show_text
    assert "Employer:            CloudCorp" in show_text
    assert "Location:            Hyderabad" in show_text
    assert "Verification Status:" in show_text


def test_extract_board_token_from_url() -> None:
    """Verify board token extraction from standard Greenhouse, Lever, and Ashby URLs."""
    assert extract_board_token_from_url("https://boards.greenhouse.io/stripe/jobs/123", "greenhouse") == "stripe"
    assert extract_board_token_from_url("https://boards-api.greenhouse.io/v1/boards/stripe/jobs", "greenhouse") == "stripe"
    assert extract_board_token_from_url("https://jobs.lever.co/netflix/abc-123", "lever") == "netflix"
    assert extract_board_token_from_url("https://jobs.ashbyhq.com/openai/xyz-456", "ashby") == "openai"
    assert extract_board_token_from_url("https://example.com/custom", "custom") is None


def test_unknown_fee_description_cannot_verify(repo: CareerRepository) -> None:
    """Verify that incomplete/truncated description (fee audit UNKNOWN) cannot yield VERIFIED status."""
    emp = repo.create_employer(name="Stripe", domain="stripe.com", career_url="https://stripe.com/jobs")
    job = repo.create_job_posting(
        title="Software Engineer",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://boards.greenhouse.io/stripe/jobs/55502",
        canonical_url="https://boards.greenhouse.io/stripe/jobs/55502",
        employer_id=emp.id,
        external_job_id="55502",
        ats_provider="greenhouse",
        description="Short desc",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "boards-api.greenhouse.io" in url_str:
            return httpx.Response(200, json={"id": 55502, "title": "Software Engineer"})
        elif "stripe.com" in url_str:
            return httpx.Response(200, content=b"<html>See our roles on boards.greenhouse.io/stripe</html>")
        return httpx.Response(404)

    client = SafeHttpClient(transport=httpx.MockTransport(handler))
    service = VerificationService(repository=repo, http_client=client)

    result = service.verify_job(job.id, board_token="stripe")
    assert result.fee_audit_status == "UNKNOWN"
    assert result.requisition_status == "ACTIVE"
    assert result.employer_verification.status == "VERIFIED"
    assert result.verification_status == "PARTIALLY_VERIFIED"
    assert any("fee audit" in c.lower() for c in result.unverified_checks)


def test_consumer_email_is_warning_signal_not_fraud(repo: CareerRepository) -> None:
    """Verify that active job from small employer with consumer email is PARTIALLY_VERIFIED, not SUSPICIOUS."""
    emp = repo.create_employer(name="Local Studio", domain="gmail.com")
    job = repo.create_job_posting(
        title="React Developer",
        location="Remote",
        source_platform="greenhouse",
        source_url="https://boards.greenhouse.io/localstudio/jobs/55503",
        canonical_url="https://boards.greenhouse.io/localstudio/jobs/55503",
        employer_id=emp.id,
        external_job_id="55503",
        ats_provider="greenhouse",
        description="Build responsive frontends using React, TypeScript, and modern CSS tooling.",
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"id": 55503, "title": "React Developer"})

    client = SafeHttpClient(transport=httpx.MockTransport(handler))
    service = VerificationService(repository=repo, http_client=client)

    result = service.verify_job(job.id, board_token="localstudio")
    assert result.requisition_status == "ACTIVE"
    assert result.employer_verification.status == "UNVERIFIED"
    assert result.verification_status == "PARTIALLY_VERIFIED"
    assert any("consumer email" in c.lower() for c in result.unverified_checks)


def test_unreachable_requisition_retains_prior_status_with_staleness(
    repo: CareerRepository, conv_repo: ConversationRepository
) -> None:
    """Verify that unreachable requisition retains prior VERIFIED status as STALE and CLI reports staleness."""
    emp = repo.create_employer(name="Stripe", domain="stripe.com", career_url="https://stripe.com/jobs")
    job = repo.create_job_posting(
        title="Infrastructure Engineer",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://boards.greenhouse.io/stripe/jobs/55504",
        canonical_url="https://boards.greenhouse.io/stripe/jobs/55504",
        employer_id=emp.id,
        external_job_id="55504",
        ats_provider="greenhouse",
        description="Maintain distributed payment systems with high reliability standards.",
    )

    # 1. Initial successful verification -> VERIFIED
    def handler_ok(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "boards-api.greenhouse.io" in url_str:
            return httpx.Response(200, json={"id": 55504, "title": "Infrastructure Engineer"})
        elif "stripe.com" in url_str:
            return httpx.Response(200, content=b"<html>boards.greenhouse.io/stripe</html>")
        return httpx.Response(404)

    s1 = VerificationService(repository=repo, http_client=SafeHttpClient(transport=httpx.MockTransport(handler_ok)))
    res1 = s1.verify_job(job.id, board_token="stripe")
    assert res1.verification_status == "VERIFIED"

    # 2. Re-verification when ATS is unreachable (HTTP 500)
    def handler_down(request: httpx.Request) -> httpx.Response:
        url_str = str(request.url)
        if "boards-api.greenhouse.io" in url_str:
            return httpx.Response(500, text="Internal Server Error")
        return httpx.Response(200, content=b"<html>boards.greenhouse.io/stripe</html>")

    s2 = VerificationService(repository=repo, http_client=SafeHttpClient(transport=httpx.MockTransport(handler_down)))
    res2 = s2.verify_job(job.id, board_token="stripe")

    # Retains VERIFIED as STALE
    assert res2.verification_status == "VERIFIED"
    assert res2.requisition_status == "UNREACHABLE"
    assert res2.evidence_data.get("retained_stale_status") is True
    assert any("STALE" in c for c in res2.unverified_checks)

    # 3. Check CLI formatting displays STALE and Verified At
    out_verify: list[str] = []
    handle_jobs_command(f"verify {job.id}", conv_repo, out_verify.append, verification_service=s2)
    verify_str = "".join(out_verify)
    assert "STALE" in verify_str
    assert "Verified At:" in verify_str

    out_show: list[str] = []
    handle_jobs_command(f"show {job.id}", conv_repo, out_show.append)
    show_str = "".join(out_show)
    assert "STALE" in show_str
    assert "Verified At:" in show_str
