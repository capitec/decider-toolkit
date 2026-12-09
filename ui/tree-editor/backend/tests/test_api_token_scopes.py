"""API-token scopes against a real Postgres (TREE_EDITOR_DB=1, as `test_live_sync.py`): a READ token only reads."""

import uuid

import httpx
import pytest
import pytest_asyncio

from tests.test_live_sync import db


@pytest_asyncio.fixture
async def api():
    from dsp_decikit.asgi import app
    from dsp_decikit.db.session import engine

    await engine.dispose()  # connections left by a test that ran on another event loop
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
        yield client
    await engine.dispose()


def bearer_client(api):
    # A client without the cookie the sign-up set: the token alone authenticates.
    return httpx.AsyncClient(transport=api._transport, base_url="http://test")


async def token_for(api, scope) -> dict:
    email = f"{uuid.uuid4().hex[:10]}@example.com"
    signed_up = await api.post("/api/auth/basic/register", data={"email": email, "password": "pw-123456", "name": "N"})
    assert signed_up.status_code == 302
    made = await api.post("/api/v1/auth/tokens", json={"name": scope, "scopes": [scope]})
    assert made.status_code == 200
    return {"Authorization": f"Bearer {made.json()['token']}"}


@db
@pytest.mark.asyncio
async def test_a_read_token_cannot_change_anything_or_manage_tokens(api):
    reader = await token_for(api, "read")
    async with bearer_client(api) as bearer:
        assert (await bearer.get("/api/v1/projects", headers=reader)).status_code == 200
        for method, path, body in [
            ("POST", "/api/v1/projects", {"name": "x"}),
            ("DELETE", f"/api/v1/projects/{uuid.uuid4()}", None),
            ("POST", "/api/v1/auth/tokens", {"name": "rw", "scopes": ["write"]}),
            ("GET", "/api/v1/auth/tokens", None),
            ("DELETE", f"/api/v1/auth/tokens/{uuid.uuid4()}", None),
        ]:
            reply = await bearer.request(method, path, json=body, headers=reader)
            assert reply.status_code == 403, (method, path)


@db
@pytest.mark.asyncio
async def test_a_write_token_can_create_a_project(api):
    writer = await token_for(api, "write")
    async with bearer_client(api) as bearer:
        reply = await bearer.post("/api/v1/projects", json={"name": "by write token"}, headers=writer)
    assert reply.status_code == 200


@db
@pytest.mark.asyncio
async def test_a_read_token_only_reads_on_the_live_socket(api):
    from types import SimpleNamespace

    from dsp_decikit.api.v1.project.live import _access
    from dsp_decikit.db.models.projects import AccessMode

    reader = await token_for(api, "read")
    project = await api.post("/api/v1/projects", json={"name": "live"})
    socket = SimpleNamespace(cookies={}, headers={"authorization": reader["Authorization"]})
    assert (await _access(uuid.UUID(project.json()["id"]), socket))[0] == AccessMode.READ


@db
@pytest.mark.asyncio
async def test_a_read_token_cannot_rerun_a_saved_query(api, tmp_path):
    import polars as pl

    from dsp_decikit.api.v1.dataset_stores.dataset_stores import get_dataset_store_manager
    from dsp_decikit.asgi import app
    from dsp_decikit.dataset_stores import DatasetStoreManager
    from dsp_decikit.dataset_stores.settings import DatasetStoresSettings

    (tmp_path / "t").mkdir()
    pl.DataFrame({"a": [1]}).write_parquet(tmp_path / "t" / "data.parquet")
    settings = DatasetStoresSettings.model_validate({"sources": {
        "src": {"type": "local", "directory_path": str(tmp_path), "access": [{"teams": ["risk"], "permission": "edit"}]}}})
    app.dependency_overrides[get_dataset_store_manager] = lambda: DatasetStoreManager(settings, frozenset({"risk"}))
    try:
        reader = await token_for(api, "read")
        url = "/api/v1/dataset-stores/src/tables/t/preview"
        async with bearer_client(api) as bearer:
            assert (await bearer.get(url, headers=reader)).status_code == 200
            assert (await bearer.get(url, params={"refresh": "true"}, headers=reader)).status_code == 403
    finally:
        app.dependency_overrides.pop(get_dataset_store_manager, None)
