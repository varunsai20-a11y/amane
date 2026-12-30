"""Normalization pipeline for ATS raw job records."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from html.parser import HTMLParser
import re
from typing import Any
import urllib.parse

from amane.discovery.models import NormalizedJobPosting, RawJobRecord

TRACKING_QUERY_PARAMS: set[str] = {
    "utm_source",
    "utm_medium",
    "utm_campaign",
    "utm_term",
    "utm_content",
    "ref",
    "source",
    "gh_src",
    "lever-source",
}


class _HTMLTextExtractor(HTMLParser):
    """Simple parser extracting readable plain text from HTML fragments."""

    def __init__(self) -> None:
        super().__init__()
        self._pieces: list[str] = []

    def handle_data(self, data: str) -> None:
        text = data.strip()
        if text:
            self._pieces.append(text)

    def get_text(self) -> str:
        return " ".join(self._pieces)


def clean_html_text(html_content: str | None) -> str:
    """Strip HTML tags and condense whitespace into readable plain text."""
    if not html_content or not isinstance(html_content, str):
        return ""
    extractor = _HTMLTextExtractor()
    extractor.feed(html_content)
    return extractor.get_text()


def clean_canonical_url(raw_url: str) -> str:
    """Normalize a job URL by removing tracking query params, lowercasing host, and stripping trailing slashes."""
    if not raw_url or not isinstance(raw_url, str):
        return ""
    parsed = urllib.parse.urlparse(raw_url.strip())
    # Filter out query parameters matching tracking keys
    query_tuples = urllib.parse.parse_qsl(parsed.query, keep_blank_values=False)
    filtered_tuples = [
        (k, v) for k, v in query_tuples if k.lower() not in TRACKING_QUERY_PARAMS
    ]
    new_query = urllib.parse.urlencode(filtered_tuples)

    # Normalize path: remove trailing slash unless root path
    clean_path = re.sub(r"/+", "/", parsed.path)
    if len(clean_path) > 1 and clean_path.endswith("/"):
        clean_path = clean_path[:-1]

    normalized = urllib.parse.urlunparse(
        (
            parsed.scheme.lower(),
            parsed.netloc.lower(),
            clean_path,
            "",
            new_query,
            "",  # strip fragment
        )
    )
    return normalized


def compute_dedup_fingerprint(title: str, employer_or_org: str, location: str) -> str:
    """Compute a deterministic hash representing the normalized identity of a posting."""
    norm_org = re.sub(r"[^a-z0-9]", "", employer_or_org.lower())
    norm_title = re.sub(r"[^a-z0-9]", "", title.lower())
    norm_loc = re.sub(r"[^a-z0-9]", "", location.lower())
    composite = f"{norm_org}:{norm_title}:{norm_loc}"
    return hashlib.sha256(composite.encode("utf-8")).hexdigest()


def detect_work_mode(text_corpus: str, workplace_type: str | None = None) -> str:
    """Classify work mode into 'remote', 'hybrid', 'onsite', or 'unknown'."""
    if workplace_type:
        wp_clean = workplace_type.lower()
        if "remote" in wp_clean:
            return "remote"
        if "hybrid" in wp_clean:
            return "hybrid"
        if "onsite" in wp_clean or "on-site" in wp_clean or "in-office" in wp_clean:
            return "onsite"

    lower = text_corpus.lower()
    if re.search(r"\b(remote|wfh|work from home)\b", lower):
        return "remote"
    if re.search(r"\b(hybrid)\b", lower):
        return "hybrid"
    if re.search(r"\b(on-site|onsite|in-office|office-based)\b", lower):
        return "onsite"
    return "unknown"


def detect_role_type(text_corpus: str, commitment: str | None = None) -> str:
    """Classify role type into 'internship', 'graduate', 'entry_level', 'experienced', or 'unknown'."""
    lower = text_corpus.lower()
    if commitment:
        comm_clean = commitment.lower()
        if "intern" in comm_clean:
            return "internship"

    if re.search(r"\b(graduate|fresher|new grad|campus recruit)\b", lower):
        return "graduate"
    if re.search(r"\b(intern|internship|trainee|co-op|summer analyst)\b", lower):
        return "internship"
    if re.search(r"\b(junior|entry level|associate|l1|level 1)\b", lower):
        return "entry_level"
    if re.search(r"\b(senior|staff|principal|lead|director|manager|architect|l4|l5|l6)\b", lower):
        return "experienced"
    return "unknown"


class JobNormalizer:
    """Transforms raw ATS records into standardized NormalizedJobPosting objects."""

    def normalize(self, raw_record: RawJobRecord) -> NormalizedJobPosting:
        """Route to provider-specific normalization logic."""
        provider = raw_record.source_provider.lower()
        if provider == "greenhouse":
            return self._normalize_greenhouse(raw_record)
        elif provider == "lever":
            return self._normalize_lever(raw_record)
        elif provider == "ashby":
            return self._normalize_ashby(raw_record)
        else:
            return self._normalize_generic(raw_record)

    def _normalize_greenhouse(self, raw: RawJobRecord) -> NormalizedJobPosting:
        data = raw.raw_payload
        title = data.get("title") or "Untitled Position"
        location_obj = data.get("location")
        location = "Unknown"
        if isinstance(location_obj, dict):
            location = location_obj.get("name") or "Unknown"
        elif isinstance(location_obj, str):
            location = location_obj

        raw_content = data.get("content") or ""
        desc_text = clean_html_text(raw_content)

        source_url = raw.source_url
        raw_apply_url = data.get("absolute_url") or source_url
        canonical_url = clean_canonical_url(raw_apply_url)

        corpus = f"{title} {location} {desc_text}"
        work_mode = detect_work_mode(corpus)
        role_type = detect_role_type(corpus)

        fingerprint = compute_dedup_fingerprint(title, raw.board_identifier, location)

        posted_at = data.get("updated_at")

        return NormalizedJobPosting(
            external_job_id=raw.external_job_id,
            ats_provider="greenhouse",
            title=title.strip(),
            location=location.strip(),
            work_mode=work_mode,
            role_type=role_type,
            source_url=source_url,
            canonical_url=canonical_url,
            official_apply_url=raw_apply_url,
            description_text=desc_text,
            stipend_salary=None,
            posted_at=posted_at,
            raw_content_hash=raw.content_hash,
            dedup_fingerprint=fingerprint,
        )

    def _normalize_lever(self, raw: RawJobRecord) -> NormalizedJobPosting:
        data = raw.raw_payload
        title = data.get("text") or "Untitled Position"
        categories = data.get("categories") or {}

        location = categories.get("location") or "Unknown"
        commitment = categories.get("commitment")
        workplace_type = categories.get("workplaceType")

        desc_plain = data.get("descriptionPlain")
        if desc_plain:
            desc_text = desc_plain.strip()
        else:
            desc_text = clean_html_text(data.get("description") or "")

        source_url = raw.source_url
        hosted_url = data.get("hostedUrl") or data.get("applyUrl") or source_url
        canonical_url = clean_canonical_url(hosted_url)

        corpus = f"{title} {location} {commitment or ''} {desc_text}"
        work_mode = detect_work_mode(corpus, workplace_type=workplace_type)
        role_type = detect_role_type(corpus, commitment=commitment)

        fingerprint = compute_dedup_fingerprint(title, raw.board_identifier, location)

        created_at_val = data.get("createdAt")
        posted_at = None
        if isinstance(created_at_val, (int, float)):
            # Lever provides epoch milliseconds
            try:
                dt = datetime.fromtimestamp(created_at_val / 1000.0, tz=timezone.utc)
                posted_at = dt.isoformat()
            except Exception:
                posted_at = None

        return NormalizedJobPosting(
            external_job_id=raw.external_job_id,
            ats_provider="lever",
            title=title.strip(),
            location=location.strip(),
            work_mode=work_mode,
            role_type=role_type,
            source_url=source_url,
            canonical_url=canonical_url,
            official_apply_url=hosted_url,
            description_text=desc_text,
            stipend_salary=None,
            posted_at=posted_at,
            raw_content_hash=raw.content_hash,
            dedup_fingerprint=fingerprint,
        )

    def _normalize_ashby(self, raw: RawJobRecord) -> NormalizedJobPosting:
        data = raw.raw_payload
        title = data.get("title") or "Untitled Position"
        location = data.get("location") or "Unknown"
        workplace_type = data.get("workplaceType")

        desc_html = data.get("descriptionHtml")
        desc_plain = data.get("descriptionPlain")
        if desc_plain:
            desc_text = desc_plain.strip()
        else:
            desc_text = clean_html_text(desc_html or "")

        source_url = raw.source_url
        job_url = data.get("jobUrl") or data.get("applyUrl") or source_url
        canonical_url = clean_canonical_url(job_url)

        corpus = f"{title} {location} {desc_text}"
        work_mode = detect_work_mode(corpus, workplace_type=workplace_type)
        role_type = detect_role_type(corpus)

        # Compensation formatting if available
        comp_info = data.get("compensation")
        stipend_salary = None
        if isinstance(comp_info, dict):
            comp_summary = (comp_info.get("scrapeableCompensationSalarySummary")
                            or comp_info.get("compensationSummary"))
            if comp_summary:
                stipend_salary = str(comp_summary)
            elif "minAmount" in comp_info and "maxAmount" in comp_info:
                curr = comp_info.get("currency", "")
                stipend_salary = f"{curr} {comp_info['minAmount']}-{comp_info['maxAmount']}".strip()

        fingerprint = compute_dedup_fingerprint(title, raw.board_identifier, location)
        posted_at = data.get("publishedAt")

        return NormalizedJobPosting(
            external_job_id=raw.external_job_id,
            ats_provider="ashby",
            title=title.strip(),
            location=location.strip(),
            work_mode=work_mode,
            role_type=role_type,
            source_url=source_url,
            canonical_url=canonical_url,
            official_apply_url=job_url,
            description_text=desc_text,
            stipend_salary=stipend_salary,
            posted_at=posted_at,
            raw_content_hash=raw.content_hash,
            dedup_fingerprint=fingerprint,
        )

    def _normalize_generic(self, raw: RawJobRecord) -> NormalizedJobPosting:
        data = raw.raw_payload
        title = str(data.get("title", "Untitled Position"))
        location = str(data.get("location", "Unknown"))
        desc_text = str(data.get("description", ""))
        canonical_url = clean_canonical_url(raw.source_url)
        corpus = f"{title} {location} {desc_text}"

        return NormalizedJobPosting(
            external_job_id=raw.external_job_id,
            ats_provider=raw.source_provider,
            title=title.strip(),
            location=location.strip(),
            work_mode=detect_work_mode(corpus),
            role_type=detect_role_type(corpus),
            source_url=raw.source_url,
            canonical_url=canonical_url,
            official_apply_url=raw.source_url,
            description_text=desc_text,
            stipend_salary=None,
            posted_at=None,
            raw_content_hash=raw.content_hash,
            dedup_fingerprint=compute_dedup_fingerprint(title, raw.board_identifier, location),
        )
