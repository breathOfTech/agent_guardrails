import pytest

from demo_rca.graph import RCADemoService
from demo_rca.offline import use_stub_nemo_model


@pytest.fixture(autouse=True)
def simulate_nemo_backend():
    with use_stub_nemo_model():
        yield


@pytest.fixture
async def rca_service():
    service = RCADemoService()
    try:
        yield service
    finally:
        await service.close()
