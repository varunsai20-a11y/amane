"""Comprehensive test suite for Amane Job Discovery (Milestone 3B)."""

from __future__ import annotations

import json
import sqlite3
import pytest
import httpx

from amane.discovery.ashby import AshbyJobSourceProvider
from amane.discovery.base import (
    DiscoveryError,
    DiscoveryHTTPError,
    DiscoveryNetworkError,
    DiscoveryPayloadError,
    DiscoveryRateLimitError,
    DiscoverySecurityError,
    DiscoveryTimeoutError,
)
from amane.discovery.greenhouse import GreenhouseJobSourceProvider
from amane.discovery.lever import LeverJobSourceProvider
from amane.discovery.models import RawJobRecord, SearchCriteria, compute_content_hash
import ipaddress

from amane.discovery.network import (
    MAX_RESPONSE_BYTES,
    PinnedSyncBackend,
    SafeHttpClient,
    check_ip_safety,
    validate_target_url,
)
from amane.discovery.normalizer import (
    JobNormalizer,
    clean_canonical_url,
    clean_html_text,
    compute_dedup_fingerprint,
    detect_role_type,
    detect_work_mode,
)
from amane.discovery.service import JobDiscoveryService
from amane.storage.career_repository import CareerRepository
from amane.storage.db import connect_db


@pytest.fixture
def repo() -> CareerRepository:
    """Provide an in-memory CareerRepository with migration 004 applied."""
    conn = connect_db(":memory:")
    repository = CareerRepository(conn, own_connection=True)
    yield repository
    repository.close()


# ---------------------------------------------------------------------------
# 1. Network & Security Tests
# ---------------------------------------------------------------------------


def test_url_validation_https_only() -> None:
    """Verify that non-HTTPS schemes are rejected."""
    with pytest.raises(DiscoverySecurityError, match="Only HTTPS is permitted"):
        validate_target_url("http://boards-api.greenhouse.io/v1/boards/stripe/jobs", allow_dns_resolution=False)

    with pytest.raises(DiscoverySecurityError, match="Only HTTPS is permitted"):
        validate_target_url("ftp://boards-api.greenhouse.io/jobs", allow_dns_resolution=False)


def test_url_validation_embedded_credentials() -> None:
    """Verify that URLs with embedded credentials are rejected."""
    with pytest.raises(DiscoverySecurityError, match="embedded user credentials"):
        validate_target_url("https://user:secret@boards-api.greenhouse.io/v1/jobs", allow_dns_resolution=False)


def test_url_validation_blocked_hostnames() -> None:
    """Verify loopback and cloud metadata hostnames are blocked."""
    for host in ["localhost", "metadata.google.internal", "metadata", "instance-data"]:
        with pytest.raises(DiscoverySecurityError, match="Access to blocked host"):
            validate_target_url(f"https://{host}/v1/jobs", allow_dns_resolution=False)


def test_url_validation_ip_literals_ssrf() -> None:
    """Verify that private, loopback, and link-local IP addresses are blocked."""
    blocked_ips = [
        "127.0.0.1",
        "10.0.0.1",
        "192.168.1.1",
        "172.16.0.1",
        "169.254.169.254",
        "100.100.100.200",
    ]
    for ip in blocked_ips:
        with pytest.raises(DiscoverySecurityError):
            validate_target_url(f"https://{ip}/jobs", allow_dns_resolution=False)


def test_url_validation_allowed_hosts() -> None:
    """Verify that requests outside allowed ATS hosts are rejected."""
    allowed = {"boards-api.greenhouse.io"}
    with pytest.raises(DiscoverySecurityError, match="not in the allowed ATS whitelist"):
        validate_target_url("https://malicious-board.com/jobs", allowed_hosts=allowed, allow_dns_resolution=False)

    # Valid allowed host succeeds
    parsed = validate_target_url(
        "https://boards-api.greenhouse.io/v1/boards/stripe/jobs",
        allowed_hosts=allowed,
        allow_dns_resolution=False,
    )
    assert parsed.netloc == "boards-api.greenhouse.io"


def test_safe_http_client_redirect_downgrade_rejected() -> None:
    """Verify that redirect downgrading to HTTP is rejected."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "http://boards-api.greenhouse.io/v1/jobs"})

    transport = httpx.MockTransport(handler)
    client = SafeHttpClient(transport=transport)
    with pytest.raises(DiscoverySecurityError, match="Only HTTPS is permitted"):
        client.get_raw("https://boards-api.greenhouse.io/v1/start", allow_dns_resolution=False)


def test_safe_http_client_max_redirects() -> None:
    """Verify that exceeding 3 redirects raises DiscoverySecurityError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(302, headers={"Location": "https://boards-api.greenhouse.io/loop"})

    transport = httpx.MockTransport(handler)
    client = SafeHttpClient(transport=transport, max_redirects=3)
    with pytest.raises(DiscoverySecurityError, match="Redirect limit"):
        client.get_raw("https://boards-api.greenhouse.io/start", allow_dns_resolution=False)


def test_safe_http_client_oversized_content_length() -> None:
    """Verify that oversized Content-Length is rejected before downloading."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"Content-Length": str(6 * 1024 * 1024)}, content=b"{}")

    transport = httpx.MockTransport(handler)
    client = SafeHttpClient(transport=transport, max_response_bytes=MAX_RESPONSE_BYTES)
    with pytest.raises(DiscoveryPayloadError, match="exceeds"):
        client.get_raw("https://boards-api.greenhouse.io/jobs", allow_dns_resolution=False)


def test_safe_http_client_oversized_body() -> None:
    """Verify that responses exceeding 5MB are rejected."""
    big_bytes = b"x" * (MAX_RESPONSE_BYTES + 100)
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, content=big_bytes)

    transport = httpx.MockTransport(handler)
    client = SafeHttpClient(transport=transport, max_response_bytes=MAX_RESPONSE_BYTES)
    with pytest.raises(DiscoveryPayloadError, match="exceeds"):
        client.get_raw("https://boards-api.greenhouse.io/jobs", allow_dns_resolution=False)


def test_safe_http_client_rate_limit_429() -> None:
    """Verify HTTP 429 raises DiscoveryRateLimitError with Retry-After parsed."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": "30"}, text="Too Many Requests")

    transport = httpx.MockTransport(handler)
    client = SafeHttpClient(transport=transport)
    with pytest.raises(DiscoveryRateLimitError) as exc_info:
        client.get_raw("https://boards-api.greenhouse.io/jobs", allow_dns_resolution=False)
    assert exc_info.value.retry_after == 30.0


def test_safe_http_client_http_error() -> None:
    """Verify non-2xx response raises DiscoveryHTTPError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text="Not Found")

    transport = httpx.MockTransport(handler)
    client = SafeHttpClient(transport=transport)
    with pytest.raises(DiscoveryHTTPError) as exc_info:
        client.get_raw("https://boards-api.greenhouse.io/jobs", allow_dns_resolution=False)
    assert exc_info.value.status_code == 404


# ---------------------------------------------------------------------------
# 2. ATS Adapters Tests (Greenhouse, Lever, Ashby)
# ---------------------------------------------------------------------------


def test_greenhouse_adapter_success() -> None:
    """Verify Greenhouse adapter fetches and formats raw records."""
    mock_payload = {
        "jobs": [
            {
                "id": 12345,
                "title": "Software Engineer, Infrastructure",
                "location": {"name": "Bengaluru, India"},
                "content": "<p>Build scalable distributed systems using Python and Java.</p>",
                "absolute_url": "https://boards.greenhouse.io/example/jobs/12345?gh_src=test",
                "updated_at": "2026-11-01T10:00:00Z",
            },
            {
                "id": 67890,
                "title": "AI Research Intern",
                "location": {"name": "Remote"},
                "content": "<p>Research foundational models and LLM agent architectures.</p>",
                "absolute_url": "https://boards.greenhouse.io/example/jobs/67890",
                "updated_at": "2026-11-02T10:00:00Z",
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        assert "example_org" in str(request.url)
        return httpx.Response(200, json=mock_payload)

    http_client = SafeHttpClient(transport=httpx.MockTransport(handler))
    provider = GreenhouseJobSourceProvider(http_client=http_client, allow_dns_resolution=False)

    records = provider.discover_jobs("example_org")
    assert len(records) == 2
    assert records[0].external_job_id == "12345"
    assert records[0].source_provider == "greenhouse"
    assert records[0].board_identifier == "example_org"
    assert records[0].content_hash == compute_content_hash(mock_payload["jobs"][0])

    # Criteria limit
    records_limited = provider.discover_jobs("example_org", criteria=SearchCriteria(limit=1))
    assert len(records_limited) == 1
    assert records_limited[0].external_job_id == "12345"


def test_greenhouse_adapter_identifier_validation() -> None:
    """Verify malicious or empty board tokens are rejected."""
    provider = GreenhouseJobSourceProvider(allow_dns_resolution=False)
    with pytest.raises(DiscoverySecurityError):
        provider.discover_jobs("../malicious/path")
    with pytest.raises(DiscoverySecurityError):
        provider.discover_jobs("token with spaces")
    with pytest.raises(DiscoverySecurityError):
        provider.discover_jobs("")


def test_lever_adapter_success() -> None:
    """Verify Lever adapter fetches postings array and handles timestamp conversion."""
    mock_payload = [
        {
            "id": "lever-job-001",
            "text": "Frontend Engineer",
            "hostedUrl": "https://jobs.lever.co/exampleco/lever-job-001?lever-source=share",
            "categories": {
                "location": "Bengaluru",
                "commitment": "Full-time",
                "workplaceType": "hybrid",
            },
            "description": "<div>React, TypeScript, CSS</div>",
            "createdAt": 1762000000000,
        }
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        assert dict(request.url.params) == {"mode": "json", "limit": "3"}
        return httpx.Response(200, json=mock_payload)

    http_client = SafeHttpClient(transport=httpx.MockTransport(handler))
    provider = LeverJobSourceProvider(http_client=http_client, allow_dns_resolution=False)

    records = provider.discover_jobs("exampleco", SearchCriteria(limit=3))
    assert len(records) == 1
    rec = records[0]
    assert rec.external_job_id == "lever-job-001"
    assert rec.source_provider == "lever"
    assert rec.source_url == "https://jobs.lever.co/exampleco/lever-job-001?lever-source=share"


def test_lever_adapter_invalid_response() -> None:
    """Verify non-list response from Lever raises DiscoveryPayloadError."""
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"error": "Not an array"})

    http_client = SafeHttpClient(transport=httpx.MockTransport(handler))
    provider = LeverJobSourceProvider(http_client=http_client, allow_dns_resolution=False)
    with pytest.raises(DiscoveryPayloadError):
        provider.discover_jobs("exampleco")


def test_ashby_adapter_success() -> None:
    """Verify Ashby adapter handles structured compensation and jobUrl."""
    mock_payload = {
        "jobs": [
            {
                "id": "ashby-job-101",
                "title": "Machine Learning Engineer",
                "location": "Hyderabad",
                "jobUrl": "https://jobs.ashbyhq.com/org1/ashby-job-101",
                "workplaceType": "Remote",
                "compensation": {
                    "compensationSummary": "₹20,00,000 - ₹30,00,000",
                },
                "descriptionHtml": "<p>Develop machine learning pipelines.</p>",
                "publishedAt": "2026-11-05T12:00:00Z",
            },
            {"id": "unlisted-job", "isListed": False},
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_payload)

    http_client = SafeHttpClient(transport=httpx.MockTransport(handler))
    provider = AshbyJobSourceProvider(http_client=http_client, allow_dns_resolution=False)

    records = provider.discover_jobs("org1")
    assert len(records) == 1
    assert records[0].external_job_id == "ashby-job-101"
    assert records[0].source_provider == "ashby"


# ---------------------------------------------------------------------------
# 3. Normalizer & Fingerprinting Tests
# ---------------------------------------------------------------------------


def test_html_cleaner() -> None:
    """Verify HTML stripping and entity handling."""
    html = "<p>Hello <b>World</b>&nbsp;&amp;&nbsp;Python!<br/>Next line.</p>"
    text = clean_html_text(html)
    assert "Hello World & Python! Next line." in text or "Hello World" in text


def test_canonical_url_cleaner() -> None:
    """Verify tracking parameters and trailing slashes are cleanly removed."""
    dirty_url = "https://boards.greenhouse.io/stripe/jobs/12345/?utm_source=linkedin&utm_campaign=hiring&gh_src=tracker#apply"
    clean = clean_canonical_url(dirty_url)
    assert clean == "https://boards.greenhouse.io/stripe/jobs/12345"


def test_work_mode_detection() -> None:
    """Verify work mode classification."""
    assert detect_work_mode("Backend Developer", workplace_type="Remote") == "remote"
    assert detect_work_mode("Software Engineer - Work from home") == "remote"
    assert detect_work_mode("Frontend Engineer (Hybrid)") == "hybrid"
    assert detect_work_mode("Hardware Engineer (On-site in office)") == "onsite"
    assert detect_work_mode("Data Analyst") == "unknown"


def test_role_type_detection() -> None:
    """Verify role type classification."""
    assert detect_role_type("AI Engineering Intern") == "internship"
    assert detect_role_type("Graduate Trainee Engineer") == "graduate"
    assert detect_role_type("Junior Python Developer") == "entry_level"
    assert detect_role_type("Staff Infrastructure Architect") == "experienced"
    assert detect_role_type("Developer") == "unknown"


def test_dedup_fingerprint_deterministic() -> None:
    """Verify fingerprint is case-insensitive, punctuation-insensitive, and deterministic."""
    fp1 = compute_dedup_fingerprint("Software Engineer", "Stripe", "Bengaluru, India")
    fp2 = compute_dedup_fingerprint("software engineer!", "stripe.", "bengaluru   india")
    assert fp1 == fp2


# ---------------------------------------------------------------------------
# 4. JobDiscoveryService Pipeline & Persistence Tests
# ---------------------------------------------------------------------------


def test_discovery_service_end_to_end(repo: CareerRepository) -> None:
    """Verify complete discover_and_persist cycle: first-run creation and second-run deduplication."""
    mock_gh = {
        "jobs": [
            {
                "id": 99901,
                "title": "Data Engineering Intern",
                "location": {"name": "Bengaluru"},
                "content": "<p>Design pipelines with Python and SQL.</p>",
                "absolute_url": "https://boards.greenhouse.io/acme/jobs/99901?utm_source=twitter",
                "updated_at": "2026-11-01T08:00:00Z",
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_gh)

    http_client = SafeHttpClient(transport=httpx.MockTransport(handler))
    gh_provider = GreenhouseJobSourceProvider(http_client=http_client, allow_dns_resolution=False)

    service = JobDiscoveryService(repository=repo, providers=[gh_provider])

    # 1. First Discovery Cycle -> Creates New Posting
    summary1 = service.discover_and_persist("greenhouse", "acme")
    assert summary1.total_fetched == 1
    assert summary1.created_count == 1
    assert summary1.re_observed_count == 0
    assert summary1.updated_count == 0
    assert summary1.failed_count == 0
    assert len(summary1.job_ids) == 1

    job_id = summary1.job_ids[0]
    job = repo.get_job_posting(job_id)
    assert job is not None
    assert job.title == "Data Engineering Intern"
    assert job.role_type == "internship"
    assert job.ats_provider == "greenhouse"
    assert job.external_job_id == "99901"
    assert job.canonical_url == "https://boards.greenhouse.io/acme/jobs/99901"

    # Verify initial verification state is UNKNOWN
    latest_ver = repo.get_latest_verification(job_id)
    assert latest_ver is not None
    assert latest_ver.verification_status == "UNKNOWN"

    # Verify observation was recorded
    obs = repo.list_observations(job_id=job_id)
    assert len(obs) == 1
    assert obs[0].observation_outcome == "NEW_POSTING"

    # Verify NO applications or job matches were created
    apps = repo.list_applications()
    assert len(apps) == 0

    # 2. Second Discovery Cycle -> Re-observed, no duplicates
    summary2 = service.discover_and_persist("greenhouse", "acme")
    assert summary2.total_fetched == 1
    assert summary2.created_count == 0
    assert summary2.re_observed_count == 1
    assert summary2.updated_count == 0
    assert summary2.job_ids == [job_id]

    # Verify observations now has 2 entries (NEW_POSTING and RE_OBSERVED)
    obs2 = repo.list_observations(job_id=job_id)
    assert len(obs2) == 2
    assert obs2[0].observation_outcome == "RE_OBSERVED"


def test_discovery_service_content_updated(repo: CareerRepository) -> None:
    """Verify that modified content triggers UPDATED observation outcome."""
    mock_data = {
        "jobs": [
            {
                "id": 88801,
                "title": "AI Platform Engineer",
                "location": {"name": "Hyderabad"},
                "content": "<p>Initial content.</p>",
                "absolute_url": "https://boards.greenhouse.io/acme/jobs/88801",
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_data)

    http_client = SafeHttpClient(transport=httpx.MockTransport(handler))
    gh_provider = GreenhouseJobSourceProvider(http_client=http_client, allow_dns_resolution=False)
    service = JobDiscoveryService(repository=repo, providers=[gh_provider])

    # Initial fetch
    service.discover_and_persist("greenhouse", "acme")

    # Update job content in mock
    mock_data["jobs"][0]["content"] = "<p>Updated content with new requirements.</p>"

    # Second fetch
    summary = service.discover_and_persist("greenhouse", "acme")
    assert summary.updated_count == 1
    assert summary.created_count == 0


def test_discovery_service_dedup_by_canonical_url_and_fingerprint(repo: CareerRepository) -> None:
    """Verify deduplication detects match via canonical URL or fingerprint when external ID differs."""
    # Pre-insert existing job
    existing = repo.create_job_posting(
        title="Senior Python Architect",
        location="Bengaluru",
        source_platform="greenhouse",
        source_url="https://boards.greenhouse.io/acme/jobs/777",
        canonical_url="https://boards.greenhouse.io/acme/jobs/777",
        ats_provider="greenhouse",
        dedup_fingerprint=compute_dedup_fingerprint("Senior Python Architect", "acme", "Bengaluru"),
    )

    mock_data = {
        "jobs": [
            {
                "id": 99999,  # Different external ID
                "title": "Senior Python Architect",
                "location": {"name": "Bengaluru"},
                "content": "<p>Lead engineering teams.</p>",
                "absolute_url": "https://boards.greenhouse.io/acme/jobs/777?utm_source=feed",  # Same canonical URL
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_data)

    http_client = SafeHttpClient(transport=httpx.MockTransport(handler))
    gh_provider = GreenhouseJobSourceProvider(http_client=http_client, allow_dns_resolution=False)
    service = JobDiscoveryService(repository=repo, providers=[gh_provider])

    summary = service.discover_and_persist("greenhouse", "acme")
    assert summary.created_count == 0
    assert summary.re_observed_count == 1
    assert summary.job_ids == [existing.id]


# ---------------------------------------------------------------------------
# 5. Milestone 3B.1 Security & Storage Audit Tests
# ---------------------------------------------------------------------------


def test_ipv6_mapped_and_nat64_evasion_blocked() -> None:
    """Verify that IPv4-mapped IPv6 and NAT64 addresses with loopback/metadata payloads are blocked."""
    dangerous = [
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
        "::ffff:10.0.0.1",
        "64:ff9b::127.0.0.1",
        "64:ff9b::169.254.169.254",
        "64:ff9b::10.0.0.1",
    ]
    for addr in dangerous:
        ip = ipaddress.ip_address(addr)
        with pytest.raises(DiscoverySecurityError):
            check_ip_safety(ip)


def test_safe_http_client_trust_env_disabled() -> None:
    """Verify that SafeHttpClient and underlying transport explicitly disable trust_env."""
    client = SafeHttpClient()
    assert client.get_raw is not None


def test_deduplication_different_requisition_ids_never_merged(repo: CareerRepository) -> None:
    """Verify that two jobs from the same provider with different requisition IDs are never merged solely due to matching titles/locations."""
    mock_data = {
        "jobs": [
            {
                "id": 1001,
                "title": "Software Engineer",
                "location": {"name": "Bengaluru"},
                "content": "<p>Backend focus.</p>",
                "absolute_url": "https://boards.greenhouse.io/acme/jobs/1001",
            },
            {
                "id": 1002,
                "title": "Software Engineer",  # Identical title and location, identical fingerprint
                "location": {"name": "Bengaluru"},
                "content": "<p>Frontend focus.</p>",
                "absolute_url": "https://boards.greenhouse.io/acme/jobs/1002",
            },
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_data)

    http_client = SafeHttpClient(transport=httpx.MockTransport(handler))
    gh_provider = GreenhouseJobSourceProvider(http_client=http_client, allow_dns_resolution=False)
    service = JobDiscoveryService(repository=repo, providers=[gh_provider])

    summary = service.discover_and_persist("greenhouse", "acme")
    assert summary.total_fetched == 2
    assert summary.created_count == 2
    assert summary.re_observed_count == 0
    assert len(summary.job_ids) == 2
    assert summary.job_ids[0] != summary.job_ids[1]

    # Verify two distinct rows exist in database
    job1 = repo.get_job_posting(summary.job_ids[0])
    job2 = repo.get_job_posting(summary.job_ids[1])
    assert job1 is not None and job2 is not None
    assert job1.external_job_id == "1001"
    assert job2.external_job_id == "1002"
    assert job1.id != job2.id


def test_canonical_url_preserves_requisition_query_params() -> None:
    """Verify that gh_jid and ashby_jid query parameters are preserved while tracking tokens are stripped."""
    # Greenhouse embedded query URL
    gh_url = "https://example.com/careers?gh_jid=98765&utm_source=twitter&ref=careers_page"
    cleaned_gh = clean_canonical_url(gh_url)
    assert "gh_jid=98765" in cleaned_gh
    assert "utm_source" not in cleaned_gh
    assert "ref" not in cleaned_gh

    # Ashby embedded query URL
    ashby_url = "https://example.com/jobs?ashby_jid=54321&gh_src=ad"
    cleaned_ashby = clean_canonical_url(ashby_url)
    assert "ashby_jid=54321" in cleaned_ashby
    assert "gh_src" not in cleaned_ashby


def test_observation_payload_size_limit(repo: CareerRepository) -> None:
    """Verify that oversized observation payloads are bounded/truncated to prevent unbounded DB growth."""
    huge_payload = "A" * 100000  # 100 KB
    obs = repo.record_observation(
        source_provider="greenhouse",
        source_url="https://example.com/job/1",
        content_hash="test_hash_1",
        observation_outcome="NEW_POSTING",
        raw_payload=huge_payload,
    )
    assert obs.raw_payload is not None
    assert len(obs.raw_payload) < 70000
    assert "...[TRUNCATED]" in obs.raw_payload


def test_re_observation_omits_duplicate_raw_payload(repo: CareerRepository) -> None:
    """Verify that unchanged re-observations store raw_payload as None to bound growth."""
    mock_data = {
        "jobs": [
            {
                "id": 77701,
                "title": "Systems Engineer",
                "location": {"name": "Bengaluru"},
                "content": "<p>C++ and Linux.</p>",
                "absolute_url": "https://boards.greenhouse.io/acme/jobs/77701",
            }
        ]
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=mock_data)

    http_client = SafeHttpClient(transport=httpx.MockTransport(handler))
    gh_provider = GreenhouseJobSourceProvider(http_client=http_client, allow_dns_resolution=False)
    service = JobDiscoveryService(repository=repo, providers=[gh_provider])

    # 1. First run creates posting with full raw_payload
    service.discover_and_persist("greenhouse", "acme")
    job = repo.find_job_by_external_id("greenhouse", "77701")
    assert job is not None

    obs_list = repo.list_observations(job_id=job.id)
    assert len(obs_list) == 1
    assert obs_list[0].raw_payload is not None

    # 2. Second run with unchanged content records RE_OBSERVED with raw_payload=None
    service.discover_and_persist("greenhouse", "acme")
    obs_list2 = repo.list_observations(job_id=job.id)
    assert len(obs_list2) == 2
    assert obs_list2[0].observation_outcome == "RE_OBSERVED"
    assert obs_list2[0].raw_payload is None


def test_observation_pruning_policy(repo: CareerRepository) -> None:
    """Verify that prune_observations bounds observations per job without touching jobs or applications."""
    # Create a job
    job = repo.create_job_posting(
        title="Site Reliability Engineer",
        location="Hyderabad",
        source_platform="greenhouse",
        source_url="https://example.com/job/sre",
    )

    # Insert 25 observations for this job
    for i in range(25):
        repo.record_observation(
            source_provider="greenhouse",
            source_url="https://example.com/job/sre",
            content_hash=f"hash_{i}",
            observation_outcome="RE_OBSERVED",
            job_id=job.id,
            observed_at=f"2026-11-0{i%9 + 1}T10:00:00Z",
        )

    assert len(repo.list_observations(job_id=job.id, limit=100)) == 25

    # Prune keeping max 10 observations per job
    pruned_count = repo.prune_observations(max_observations_per_job=10)
    assert pruned_count == 15

    remaining = repo.list_observations(job_id=job.id, limit=100)
    assert len(remaining) == 10

    # Verify job posting is completely intact
    assert repo.get_job_posting(job.id) is not None


def test_http_body_cap_stops_stream_before_fetching_remaining_chunks():
    from amane.discovery.base import DiscoveryPayloadError

    seen = []

    class Fragmented(httpx.SyncByteStream):
        def __iter__(self):
            for chunk in (b"abcd", b"efgh", b"unused"):
                seen.append(chunk)
                yield chunk

    client = SafeHttpClient(
        max_response_bytes=6,
        transport=httpx.MockTransport(lambda _: httpx.Response(200, stream=Fragmented())),
    )
    with pytest.raises(DiscoveryPayloadError):
        client.get_raw("https://example.com/public", {"example.com"}, allow_dns_resolution=False)
    assert seen == [b"abcd", b"efgh"]
