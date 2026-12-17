"""GET /v1/load on the real G3_EMBED app: wired before the catch-all route, same gate as /v1/models, and the
embedding routes are counted for their sender."""
from __future__ import annotations

import time
import uuid

from fastapi.testclient import TestClient

from backend import genesis_embed_server as server
from backend import genesis_embed_server_auth as auth


def test_load_route_answers_json_not_the_catch_all():
    client = TestClient(server.app)  # no lifespan: no model preload, no batch worker
    response = client.get("/v1/load?history=1")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "load" and body["service"] == "embed"
    assert body["windows_s"] == [1, 5, 10, 30, 60]
    assert len(body["history"]["points"]) == 90
    assert response.headers["cache-control"] == "no-store"


def test_load_route_needs_a_key_once_one_exists():
    created = auth.get_auth_store().create_api_key("client")
    client = TestClient(server.app)
    assert client.get("/v1/load").status_code == 401  # /v1/models uses the same authorize_api_request (patched open here)
    ok = client.get("/v1/load", headers={"Authorization": f"Bearer {created['token']}"})
    assert ok.status_code == 200


def test_embedding_requests_count_for_their_sender(fake_model):
    sender = f"genesis3:test-{uuid.uuid4().hex[:8]}"
    client = TestClient(server.app)
    headers = {"X-G3-Client": sender}
    response = client.post("/v1/embeddings", json={"input": ["eins zwei"]}, headers=headers)
    assert response.status_code == 200
    time.sleep(1.05)  # the windows cover completed seconds
    body = client.get("/v1/load", headers=headers).json()
    assert body["clients"]["self"]["requests_per_s"]["5"] > 0
    assert body["clients"]["self"]["inflight"] == 0
    other = client.get("/v1/load", headers={"X-G3-Client": "someone-else"}).json()
    assert other["clients"]["self"]["requests_per_s"]["5"] == 0
