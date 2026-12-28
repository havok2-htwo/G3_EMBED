"""What the service keeps about single requests: nothing on disk and 5 minutes in memory, unless debug is on.
The switch itself is tested in test_g3_debug.py; here its wiring in the real app (fake model, folder of the test)."""
from __future__ import annotations

import json
import runpy
import time

import pytest
from fastapi.testclient import TestClient

from backend import g3_debug, g3_tls
from backend import genesis_embed_server as server
from backend import genesis_embed_server_api as api
from backend import genesis_embed_server_auth as auth
from backend import genesis_embed_server_storage as storage
from backend.genesis_embed_server_globals import batch_history, batch_runtime_state, embedding_history, request_counters

SECRET = "Mein Geheimtext 4711"
IP = "testclient"  # what TestClient reports as the sender


@pytest.fixture
def app_client(fake_model, monkeypatch, tmp_path):
    """Starts the real app with its real lifespan in tmp_path; call it again for a restart."""
    monkeypatch.setattr(server, "_preload_loaded_models", lambda: None)
    monkeypatch.setattr(api, "log_embedding", storage.log_embedding)  # conftest.py replaces it
    monkeypatch.setattr(server.app.state, "embed_batch_manager", None, raising=False)  # removed again after the test
    batch_history.clear()
    store = auth.get_auth_store()
    username = auth.DEFAULT_ADMIN_USERNAME
    store._payload["users"][username]["must_change_password"] = False
    cookies = {auth.SESSION_COOKIE_NAME: store.create_session(username)}
    yield lambda: TestClient(server.app, cookies=cookies)
    batch_history.clear()


def embed(client, text=SECRET):
    return client.post("/v1/embeddings", json={"input": [text]})


def everything_on_disk(folder) -> str:
    return "\n".join(path.read_text(encoding="utf-8", errors="replace") for path in folder.rglob("*") if path.is_file())


def test_debug_off_writes_nothing_and_deletes_the_old_request_log(app_client, tmp_path):
    kept = {"service.log": "kept", "genesis_embed_presets.json": "{}", "other_log.jsonl": "kept", "tls/server.key": "kept"}
    for name, text in {**kept, "embedding_log.jsonl": '{"source_ip": "192.0.2.7"}\n'}.items():
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / name).write_text(text, encoding="utf-8")
    with app_client() as client:
        assert not (tmp_path / "embedding_log.jsonl").exists()
        before = {path.name for path in tmp_path.rglob("*")}
        assert embed(client).status_code == 200
        assert {path.name for path in tmp_path.rglob("*")} == before
    assert {name: (tmp_path / name).read_text(encoding="utf-8") for name in kept} == kept
    content = everything_on_disk(tmp_path)
    assert SECRET not in content and IP not in content


def test_debug_on_records_the_request_without_its_text_until_it_is_switched_off(app_client, tmp_path):
    log = tmp_path / "debug.log"
    with app_client() as client:
        state = client.put("/api/admin/debug", json={"on": True, "hours": None})
        assert state.status_code == 200 and state.json()["on"] is True and "IP address" in state.json()["records"]
        assert embed(client).status_code == 200
        [entry] = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        assert entry["kind"] == "request" and entry["source_ip"] == IP and entry["input_chars"] > 0
        assert SECRET not in json.dumps(entry, ensure_ascii=False)
    with app_client() as client:  # debug and its recording survive a restart
        assert client.get("/api/admin/debug").json()["on"] is True and log.exists()
        assert client.put("/api/admin/debug", json={"on": False}).json()["on"] is False
        assert not log.exists() and not (tmp_path / "debug.json").exists()
        embed(client)
        assert not log.exists()


def test_debug_route_needs_the_admin(app_client):
    with app_client() as client:
        client.cookies.clear()
        assert client.get("/api/admin/debug").status_code == 401
        assert client.put("/api/admin/debug", json={"on": True}).status_code == 401
        assert g3_debug.is_on() is False


def cleanup_after(seconds: float) -> None:
    """What the thread of g3_debug.py does `seconds` later, without any new request."""
    for entry in [*embedding_history, *batch_history]:
        entry["ended"] -= seconds
    g3_debug._mode._next_cleanup = 0.0
    g3_debug._mode._check()


def test_history_goes_after_five_minutes_without_a_new_request(app_client):
    with app_client() as client:
        embed(client)
        cleanup_after(200)
        stats = client.get("/api/admin/stats").json()
        assert len(stats["history"]) == len(stats["recent_batches"]) == 1
        assert "ended" not in stats["history"][0] and "ended" not in stats["recent_batches"][0]
        assert "ended" not in client.get("/api/admin/queue").json()["recent_batches"][0]
        before = stats["summary"]
        cleanup_after(100)
        stats = client.get("/api/admin/stats").json()
        assert stats["history"] == [] and stats["recent_batches"] == []
        assert stats["summary"] == before and before["avg_total_duration_ms"] is not None  # sums since the start stay
        queue = client.get("/api/admin/queue").json()
        assert queue["last_batch_completed_at"] is None and queue["last_batch_duration_ms"] is None
        assert queue["total_batches_processed"] >= 1


def test_history_stays_while_debug_is_on(app_client):
    with app_client() as client:
        client.put("/api/admin/debug", json={"on": True})
        embed(client)
        cleanup_after(3600)
        assert len(embedding_history) == len(batch_history) == 1
        client.put("/api/admin/debug", json={"on": False})
        assert len(embedding_history) == len(batch_history) == 0


@pytest.mark.parametrize("batching", [True, False])
def test_error_text_with_an_input_appears_nowhere(app_client, fake_model, tmp_path, capfd, monkeypatch, batching):
    monkeypatch.setitem(request_counters, "errors_by_type", {})
    fake_model.fail_with = RuntimeError(f"index out of range in '{SECRET}'")
    with app_client() as client:
        assert client.put("/api/admin/settings", json={"batching_enabled": batching}).status_code == 200
        response = embed(client, "harmless")
        stats = client.get("/api/admin/stats").json()
        queue = client.get("/api/admin/queue").json()
    assert response.status_code == 500 and response.json()["detail"] == "embedding failed (RuntimeError)"
    captured = capfd.readouterr()
    seen = response.text + json.dumps([stats, queue], ensure_ascii=False) + captured.out + captured.err
    assert SECRET not in seen + everything_on_disk(tmp_path)
    # Type and place are still there for the search for the fault.
    assert stats["history"][0]["error"].startswith("RuntimeError at conftest.py:")
    assert stats["summary"]["errors_by_type"] == {"RuntimeError": 1}
    assert "/v1/embeddings failed: RuntimeError at conftest.py:" in captured.err
    if batching:
        assert batch_runtime_state["last_error"].startswith("RuntimeError at conftest.py:")


def test_no_access_lines_on_either_port(monkeypatch):
    calls = []
    monkeypatch.setattr(g3_tls, "run_server", lambda app, **kwargs: calls.append(kwargs))
    runpy.run_module("backend.genesis_embed_server", run_name="__main__")
    assert calls[0]["access_log"] is False  # g3_tls hands it to HTTP and HTTPS alike


def test_login_limiter_forgets_old_clients_but_not_blocked_ones():
    limiter = auth.LoginRateLimiter(max_failures=1, window_seconds=60)
    limiter.begin("192.0.2.1")
    limiter.begin("192.0.2.2")
    limiter._attempts["192.0.2.1"][0] = time.monotonic() - 61
    limiter.prune()
    assert list(limiter._attempts) == ["192.0.2.2"] and limiter.begin("192.0.2.2") > 0
