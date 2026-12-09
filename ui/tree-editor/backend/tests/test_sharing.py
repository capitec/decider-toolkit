"""Sharing through the real app against a real Postgres (TREE_EDITOR_DB=1, as `test_live_sync.py`): who can see and
change what, each user acting through their own logged-in client.
"""

import uuid

import httpx
import pytest
import pytest_asyncio

from tests.test_live_sync import db

pytestmark = db


@pytest_asyncio.fixture
async def users():
    from dsp_decikit.asgi import app
    from dsp_decikit.db.session import engine

    clients = []

    async def new_user(name="N"):
        client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        clients.append(client)
        email = f"{uuid.uuid4().hex[:10]}@example.com"
        reply = await client.post("/api/auth/basic/register",
                                  data={"email": email, "password": "pw-123456", "name": name})
        assert reply.status_code == 302, reply.text
        client.email = email
        client.id = (await client.get("/api/v1/user/profile")).json()["id"]
        return client

    yield new_user
    for client in clients:
        await client.aclose()
    await engine.dispose()


async def test_users_are_found_by_name_and_a_one_character_query_is_refused(users):
    name = f"Zebediah{uuid.uuid4().hex}"
    owner, other = await users(), await users(name=name)

    found = (await owner.get("/api/v1/users/search", params={"q": name})).json()["users"]
    short = await owner.get("/api/v1/users/search", params={"q": "x"})

    assert [u["email"] for u in found] == [other.email]
    assert short.status_code == 400


async def test_the_overview_lists_only_the_dataset_stores_the_users_teams_may_read(users, monkeypatch, tmp_path):
    from dsp_decikit.dataset_stores.settings import DatasetStoresSettings
    from dsp_decikit.settings import settings

    sources = {
        "open": {"type": "local", "directory_path": str(tmp_path)},
        "secret": {"type": "local", "directory_path": str(tmp_path),
                   "access": [{"teams": ["finance"], "permission": "read"}]},
    }
    monkeypatch.setattr(settings, "datasources", DatasetStoresSettings.model_validate({"sources": sources}))
    user = await users()

    stores = (await user.get("/api/v1/dataset-stores")).json()["dataset_stores"]
    overview = (await user.get("/api/v1/overview")).json()

    assert [s["name"] for s in overview["dataset_stores"]] == [s["name"] for s in stores] == ["open"]
    assert overview["total_dataset_stores"] == 1


async def shared_folder(owner, sharee, mode, parent_id=None):
    folder = (await owner.post("/api/v1/folders", json={"name": "shared", "parent_id": parent_id})).json()
    share = await owner.post(f"/api/v1/folders/{folder['id']}/shares",
                             json={"share_type": "user", "user_id": sharee.id, "access_mode": mode})
    assert share.status_code == 201, share.text
    return folder["id"]


async def new_project(client, folder_id, name="p"):
    reply = await client.post("/api/v1/projects", json={"name": name, "folder_id": folder_id})
    assert reply.status_code == 200, reply.text
    return reply.json()["id"]


async def test_a_folder_admin_cannot_delete_other_users_projects_through_the_folder(users):
    owner, admin = await users(), await users()
    folder = await shared_folder(owner, admin, "admin")
    theirs = await new_project(owner, folder)
    own = await new_project(admin, folder)

    refused = await admin.delete(f"/api/v1/folders/{folder}", params={"delete_projects": "true"})

    assert refused.status_code == 403
    assert (await owner.get(f"/api/v1/projects/{theirs}")).status_code == 200
    assert (await admin.get(f"/api/v1/projects/{own}")).status_code == 200
    assert (await owner.get(f"/api/v1/folders/{folder}")).status_code == 200


async def test_a_folder_admin_deletes_a_folder_holding_only_their_own_projects_with_delete_projects(users):
    owner, admin = await users(), await users()
    folder = await shared_folder(owner, admin, "admin")
    own = await new_project(admin, folder)

    deleted = await admin.delete(f"/api/v1/folders/{folder}", params={"delete_projects": "true"})

    assert deleted.status_code == 204
    assert (await admin.get(f"/api/v1/projects/{own}")).status_code == 404
