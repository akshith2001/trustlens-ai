from pathlib import Path

import httpx
import pytest

from trustlens.api import create_app
from trustlens.registry import FileRegistry

pytestmark = pytest.mark.anyio


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


async def test_health_and_authentication(tmp_path: Path) -> None:
    app = create_app(api_key="secret", registry_path=tmp_path / "models.json")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        assert (await client.get("/health")).json()["status"] == "ok"
        assert (await client.get("/v1/models")).status_code == 401
        wrong_key = await client.get("/v1/models", headers={"x-api-key": "wrong"})
        assert wrong_key.status_code == 401
        valid_key = await client.get("/v1/models", headers={"x-api-key": "secret"})
        assert valid_key.json() == []


async def test_governance_and_monitoring_endpoints(tmp_path: Path) -> None:
    registry_path = tmp_path / "models.json"
    FileRegistry(registry_path).register(name="governed", version="1", artifact=b"x")
    app = create_app(api_key="secret", registry_path=registry_path)
    headers = {"x-api-key": "secret"}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        response = await client.post(
            "/v1/governance/evaluate",
            headers=headers,
            json={
                "probability": 0.9,
                "drift_auc": 0.8,
                "is_out_of_distribution": False,
            },
        )
        assert response.status_code == 200
        assert response.json()["action"] == "pause_and_investigate"

        monitoring = await client.get("/v1/monitoring", headers=headers)
        assert monitoring.json()["records"] == 1
        models = await client.get("/v1/models", headers=headers)
        assert models.json()[0]["name"] == "governed"

        invalid = await client.post(
            "/v1/governance/evaluate", headers=headers, json={"probability": 2}
        )
        assert invalid.status_code == 422


async def test_unconfigured_api_is_fail_closed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("TRUSTLENS_API_KEY", raising=False)
    app = create_app(registry_path=tmp_path / "models.json")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://testserver"
    ) as client:
        assert (await client.get("/v1/models")).status_code == 503
