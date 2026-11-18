import pytest

from curation import config


@pytest.fixture(autouse=True)
def _no_retry_wait(monkeypatch):
    monkeypatch.setattr(config, "UPSTREAM_RETRY_BACKOFF_S", 0.0)
