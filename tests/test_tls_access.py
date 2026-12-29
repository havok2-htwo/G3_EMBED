"""How G3_EMBED wires the shared HTTPS access: GET /v1/tls and GET/PUT /api/admin/ports in the real app. The module
itself is tested in test_g3_tls.py."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend import g3_tls
from backend import genesis_embed_server as server
from backend import genesis_embed_server_auth as auth

PORTS = "/api/admin/ports"


@pytest.fixture
def admin(monkeypatch) -> TestClient:
    monkeypatch.setattr(g3_tls, "_http", ("0.0.0.0", server.DEFAULT_PORT))
    monkeypatch.setattr(g3_tls, "_two_ports", None)  # another test may have run the service in this process
    store, username = auth.get_auth_store(), auth.DEFAULT_ADMIN_USERNAME
    store._payload["users"][username]["must_change_password"] = False
    return TestClient(server.app, cookies={auth.SESSION_COOKIE_NAME: store.create_session(username)})


def test_tls_answers_before_the_catch_all_and_without_a_key():
    auth.get_auth_store().create_api_key("client")
    response = TestClient(server.app).get("/v1/tls")
    assert response.json() == {"schema": 1, "enabled": False}
    assert response.headers["cache-control"] == "no-store"


def test_ports_are_shown_and_refused_while_https_is_off(admin):
    answer = admin.get(PORTS)
    assert answer.status_code == 200 and answer.json() == {
        "schema": 1,
        "http": {"host": "0.0.0.0", "port": 8777},
        "https": {"enabled": False, "port": None, "saved_port": None, "default_port": None, "error": None},
    }
    refused = admin.put(PORTS, json={"https_port": 18800})
    assert refused.status_code == 409 and refused.json()["code"] == "https_off"
    assert admin.put(PORTS, json={"https_port": 8777}).json()["code"] == "invalid_port"


def test_ports_need_the_admin_and_no_other_site(admin):
    foreign = {"origin": "http://evil.example"}
    assert admin.put(PORTS, json={"https_port": 18800}, headers=foreign).status_code == 403
    auth.get_auth_store()._payload["users"][auth.DEFAULT_ADMIN_USERNAME]["must_change_password"] = True
    assert admin.get(PORTS).status_code == 403
    admin.cookies.clear()
    key = auth.get_auth_store().create_api_key("client")
    assert admin.get(PORTS).status_code == 401
    assert admin.put(PORTS, json={"https_port": None}, headers={"x-api-key": str(key.get("token"))}).status_code == 401
