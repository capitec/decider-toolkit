"""OIDC sign-in against a backend process with a provider configured without group remapping rules.

Needs a migrated Postgres and runs only when TREE_EDITOR_DB=1, as `test_sessions_across_nodes.py`, whose fake
identity provider it reuses.
"""

import json
import os
import subprocess
import sys
import time
import uuid

import httpx
import pytest

from tests.test_sessions_across_nodes import (  # noqa: F401
    BACKEND, CLIENT_ID, ISSUER, PROBE, finish_oidc_login, identity_provider, start_oidc_login,
)

pytestmark = pytest.mark.skipif(os.environ.get("TREE_EDITOR_DB") != "1", reason="needs Postgres (TREE_EDITOR_DB=1)")

PORT = int(os.environ.get("SESSIONS_TEST_PORT", "9100")) + 300
NODE = f"http://127.0.0.1:{PORT}"


@pytest.fixture(scope="module")
def node(identity_provider, tmp_path_factory):
    oidc = {"enabled": True, "providers": {"fake": {"client_id": CLIENT_ID, "client_secret": "client-secret",
                                                    "authority": ISSUER}}}
    env = {**os.environ, "DSP_AUTH__COOKIE__SECURE": "false", "DSP_AUTH__STATUS_COOKIE__SECURE": "false",
           "DSP_AUTH__OIDC": json.dumps(oidc),
           "DSP_AUTH__BASIC": json.dumps({"enabled": True, "registration_enabled": True})}
    log = open(tmp_path_factory.mktemp("node") / "node.log", "w")
    proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "dsp_decikit.asgi:app", "--host", "127.0.0.1",
                             "--port", str(PORT)], cwd=BACKEND, env=env, stdout=log, stderr=subprocess.STDOUT)
    try:
        for _ in range(120):
            assert proc.poll() is None, "the backend exited"
            try:
                if httpx.get(NODE + "/api/health").status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(0.5)
        else:
            pytest.fail("the backend did not start")
        yield NODE
    finally:
        proc.terminate()
        proc.wait(10)


def test_a_provider_without_remapping_rules_uses_the_group_names_as_teams(node):
    login, state = start_oidc_login(node)

    response = finish_oidc_login(node, login, state, code=uuid.uuid4().hex[:12])

    assert (response.status_code, response.headers.get("location")) == (307, "/")
    teams = httpx.get(node + "/api/v1/teams", cookies={"session_id": response.cookies["session_id"]}).json()
    assert "oidc-team" in json.dumps(teams)


def test_an_oidc_sign_in_to_an_account_made_with_a_password_removes_that_access(node):
    code = uuid.uuid4().hex[:12]
    signed_up = httpx.post(node + "/api/auth/basic/register",
                           data={"email": f"{code}@example.com", "password": "attacker-pw", "name": "N"})
    old_session = signed_up.cookies["session_id"]
    made = httpx.post(node + "/api/v1/auth/tokens", json={"name": "t", "scopes": ["read"]},
                      cookies={"session_id": old_session})
    token = {"Authorization": f"Bearer {made.json()['token']}"}
    assert httpx.get(node + PROBE, headers=token).status_code == 200

    login, state = start_oidc_login(node)
    signed_in = finish_oidc_login(node, login, state, code=code)

    assert signed_in.status_code == 307
    assert httpx.get(node + PROBE, cookies={"session_id": signed_in.cookies["session_id"]}).status_code == 200
    assert httpx.get(node + PROBE, cookies={"session_id": old_session}).status_code == 401
    assert httpx.get(node + PROBE, headers=token).status_code == 401
    password = httpx.post(node + "/api/auth/basic/login", data={"email": f"{code}@example.com", "password": "attacker-pw"})
    assert "unauthorized" in password.headers["location"]


@pytest.mark.parametrize("prefix, status", [
    ("unverified-", 302), ("stringfalse-", 302), ("null-", 302), ("zero-", 302), ("blank-", 302),
    ("verified-", 307), ("uppertrue-", 307), ("", 307),
])
def test_an_oidc_sign_in_is_refused_unless_the_provider_says_the_email_is_verified(node, prefix, status):
    code = prefix + uuid.uuid4().hex[:12]
    signed_up = httpx.post(node + "/api/auth/basic/register",
                           data={"email": f"{code}@example.com", "password": "attacker-pw", "name": "N"})
    password_session = signed_up.cookies["session_id"]

    login, state = start_oidc_login(node)
    signed_in = finish_oidc_login(node, login, state, code=code)

    assert signed_in.status_code == status
    assert ("/unauthorized" in signed_in.headers["location"]) == (status == 302)
    still_open = httpx.get(node + PROBE, cookies={"session_id": password_session}).status_code == 200
    assert still_open == (status == 302)


def test_an_oidc_sign_in_without_an_email_is_refused(node):
    login, state = start_oidc_login(node)

    signed_in = finish_oidc_login(node, login, state, code="noemail-" + uuid.uuid4().hex[:12])

    assert signed_in.status_code == 302
    assert "/unauthorized" in signed_in.headers["location"]
