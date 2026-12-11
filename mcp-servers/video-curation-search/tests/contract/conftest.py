import pytest


@pytest.fixture(autouse=True)
def _tenant_profile_reads(deployment_default_profile):
    """Every handler test here answers the tenant profile read with the deployment default."""
