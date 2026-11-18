"""Coordination service managing discovery, normalization, deduplication, and persistence."""

from __future__ import annotations

import json
from typing import Any

from amane.discovery.ashby import AshbyJobSourceProvider
from amane.discovery.base import DiscoveryError, JobSourceProvider
from amane.discovery.greenhouse import GreenhouseJobSourceProvider
from amane.discovery.lever import LeverJobSourceProvider
from amane.discovery.models import DiscoverySummary, SearchCriteria
from amane.discovery.normalizer import JobNormalizer
from amane.storage.career_repository import CareerRepository


class JobDiscoveryService:
    """Coordinates public ATS discovery, deduplication pipelines, and career database persistence."""

    def __init__(
        self,
        repository: CareerRepository,
        normalizer: JobNormalizer | None = None,
        providers: list[JobSourceProvider] | None = None,
    ) -> None:
        self._repo = repository
        self._normalizer = normalizer or JobNormalizer()
        self._providers: dict[str, JobSourceProvider] = {}

        default_providers = providers or [
            GreenhouseJobSourceProvider(),
            LeverJobSourceProvider(),
            AshbyJobSourceProvider(),
        ]
        for p in default_providers:
            self.register_provider(p)

    def register_provider(self, provider: JobSourceProvider) -> None:
        """Register or override an ATS source provider adapter."""
        name = provider.provider_name.lower().strip()
        self._providers[name] = provider

    def get_provider(self, provider_name: str) -> JobSourceProvider:
        """Retrieve a registered provider adapter by identifier."""
        name = provider_name.lower().strip()
        if name not in self._providers:
            raise DiscoveryError(
                f"Unknown discovery provider '{provider_name}'. Registered: {sorted(self._providers.keys())}"
            )
        return self._providers[name]

    def discover_and_persist(
        self,
        provider_name: str,
        board_identifier: str,
        employer_id: str | None = None,
        criteria: SearchCriteria | None = None,
    ) -> DiscoverySummary:
        """Execute a full discovery cycle: fetch -> normalize -> deduplicate -> persist.

        Deduplication rules:
        1. Exact match on (ats_provider, external_job_id).
        2. Exact match on cleaned canonical_url.
        3. Exact match on composite dedup_fingerprint.

        Outcomes:
        - New jobs are stored with initial verification_status = 'UNKNOWN'.
        - Existing jobs have their last_seen_at updated and an observation recorded.
        - Neither applications nor job matches are created during discovery.
        """
        provider = self.get_provider(provider_name)
        raw_records = provider.discover_jobs(board_identifier, criteria=criteria)

        total_fetched = len(raw_records)
        created_count = 0
        re_observed_count = 0
        updated_count = 0
        failed_count = 0
        job_ids: list[str] = []
        errors: list[str] = []

        for raw in raw_records:
            try:
                norm = self._normalizer.normalize(raw)

                # Deduplication step 1: External ID
                existing = self._repo.find_job_by_external_id(norm.ats_provider, norm.external_job_id)

                # Deduplication step 2: Canonical URL
                if existing is None and norm.canonical_url:
                    cand = self._repo.find_job_by_canonical_url(norm.canonical_url)
                    if cand is not None:
                        # Safety guard: Never merge distinct vacancies from the same provider with different external IDs
                        if (
                            cand.ats_provider == norm.ats_provider
                            and cand.external_job_id
                            and norm.external_job_id
                            and cand.external_job_id != norm.external_job_id
                        ):
                            existing = None
                        else:
                            existing = cand

                # Deduplication step 3: Fingerprint
                if existing is None and norm.dedup_fingerprint:
                    cand = self._repo.find_job_by_fingerprint(norm.dedup_fingerprint)
                    if cand is not None:
                        # Safety guard: Never merge distinct vacancies from the same provider with different external IDs
                        if (
                            cand.ats_provider == norm.ats_provider
                            and cand.external_job_id
                            and norm.external_job_id
                            and cand.external_job_id != norm.external_job_id
                        ):
                            existing = None
                        else:
                            existing = cand

                raw_json = json.dumps(raw.raw_payload, sort_keys=True, separators=(",", ":"))

                if existing is not None:
                    # Job exists: update last_seen_at
                    self._repo.update_job_last_seen(existing.id)

                    # Determine if content changed since last observation
                    recent_obs = self._repo.list_observations(job_id=existing.id, limit=1)
                    if recent_obs and recent_obs[0].content_hash != norm.raw_content_hash:
                        outcome = "UPDATED"
                        updated_count += 1
                        payload_to_store = raw_json
                    else:
                        outcome = "RE_OBSERVED"
                        re_observed_count += 1
                        # Omit redundant payload on unchanged re-observation to bound DB growth
                        payload_to_store = None

                    self._repo.record_observation(
                        source_provider=norm.ats_provider,
                        source_url=norm.source_url,
                        content_hash=norm.raw_content_hash,
                        observation_outcome=outcome,
                        job_id=existing.id,
                        external_job_id=norm.external_job_id,
                        raw_payload=payload_to_store,
                    )
                    job_ids.append(existing.id)
                else:
                    # New job: insert into job_postings
                    created = self._repo.create_job_posting(
                        title=norm.title,
                        location=norm.location,
                        source_platform=norm.ats_provider,
                        source_url=norm.source_url,
                        employer_id=employer_id,
                        work_mode=norm.work_mode,
                        role_type=norm.role_type,
                        stipend_salary=norm.stipend_salary,
                        min_cgpa=norm.min_cgpa,
                        eligible_grad_years=norm.eligible_grad_years,
                        required_skills=norm.required_skills,
                        preferred_skills=norm.preferred_skills,
                        description=norm.description_text,
                        official_apply_url=norm.official_apply_url,
                        is_active=True,
                        external_job_id=norm.external_job_id,
                        canonical_url=norm.canonical_url,
                        ats_provider=norm.ats_provider,
                        posted_at=norm.posted_at,
                        dedup_fingerprint=norm.dedup_fingerprint,
                    )

                    # Record UNKNOWN verification state
                    evidence_urls = json.dumps([norm.source_url])
                    evidence_data = json.dumps(
                        {"ats_provider": norm.ats_provider, "external_job_id": norm.external_job_id}
                    )
                    self._repo.record_verification(
                        job_id=created.id,
                        verification_status="UNKNOWN",
                        requisition_active_status="UNKNOWN",
                        fee_audit_status="UNKNOWN",
                        evidence_urls=evidence_urls,
                        evidence_data=evidence_data,
                    )

                    # Record observation
                    self._repo.record_observation(
                        source_provider=norm.ats_provider,
                        source_url=norm.source_url,
                        content_hash=norm.raw_content_hash,
                        observation_outcome="NEW_POSTING",
                        job_id=created.id,
                        external_job_id=norm.external_job_id,
                        raw_payload=raw_json,
                    )
                    created_count += 1
                    job_ids.append(created.id)

            except Exception as exc:
                failed_count += 1
                errors.append(f"Failed processing job {raw.external_job_id}: {exc}")
                try:
                    raw_json = json.dumps(raw.raw_payload, sort_keys=True, separators=(",", ":"))
                    self._repo.record_observation(
                        source_provider=raw.source_provider,
                        source_url=raw.source_url,
                        content_hash=raw.content_hash,
                        observation_outcome="PARSE_FAILED",
                        external_job_id=raw.external_job_id,
                        raw_payload=raw_json,
                    )
                except Exception:
                    pass

        return DiscoverySummary(
            board_identifier=board_identifier,
            provider_name=provider.provider_name,
            total_fetched=total_fetched,
            created_count=created_count,
            re_observed_count=re_observed_count,
            updated_count=updated_count,
            failed_count=failed_count,
            job_ids=job_ids,
            errors=errors,
        )
