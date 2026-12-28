"""Disposable fixtures for the career discovery and matching workflow."""

import pytest

from tests.fixtures.test_encryption import disposable_encryption

from amane.storage.career_repository import CareerRepository
from amane.storage.db import connect_db
from amane.vault.service import CVVaultService
from test_matching import create_synthetic_profile, store_profile_in_vault


@pytest.fixture
def career_repo(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    conn = connect_db(":memory:")
    encryption = disposable_encryption(monkeypatch)
    try:
        repository = CareerRepository(conn, encryption_service=encryption)
        vault = CVVaultService(repository, encryption_service=encryption)
        store_profile_in_vault(vault, create_synthetic_profile(skills=["Python", "SQL"]))
        for index, location in enumerate(("Chennai", "Bengaluru", "Pune")):
            repository.create_job_posting(
                title="Entry-level Python Backend Developer",
                location=f"{location}, India",
                role_type="entry_level",
                description="Entry-level Python backend developer. No experience required.",
                required_skills="Python, SQL",
                source_platform="test",
                source_url=f"https://example.com/jobs/backend-{index}",
            )
        yield repository
    finally:
        conn.close()
