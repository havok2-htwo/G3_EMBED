"""The shared HTTPS access (backend/g3_tls.py) on a small fake app and real sockets: no model, no GPU, no network."""
from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import hashlib
import json
import os
import signal
import socket
import ssl
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

pytest.importorskip("cryptography")
from cryptography import x509  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402

from backend import g3_tls  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def make_app() -> FastAPI:
    events: list[str] = []

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI):
        events.append("start")
        yield {"shared": "from lifespan"}
        events.append("stop")

    app = FastAPI(lifespan=lifespan)
    app.state.events = events
    g3_tls.add_tls_route(app)

    @app.get("/hello")
    async def hello(request: Request):
        return {"scheme": request.url.scheme, "state": request.state.shared, "http": request.scope["http_version"],
                "key": request.headers.get("authorization")}

    @app.post("/upload")
    async def upload(request: Request):
        digest, size = hashlib.sha256(), 0
        async for chunk in request.stream():
            digest.update(chunk)
            size += len(chunk)
        return {"size": size, "sha256": digest.hexdigest()}

    @app.get("/stream")
    async def stream(count: int = 5, pause: float = 0.15):
        async def parts():
            try:
                for index in range(count):
                    yield f"part {index}\n"
                    await asyncio.sleep(pause)
                events.append("stream complete")
            except asyncio.CancelledError:
                events.append("stream cancelled")
                raise

        return StreamingResponse(parts(), media_type="text/plain")

    @app.get("/{full_path:path}")
    async def catch_all(full_path: str):
        return "landing page"

    return app


def free_port() -> int:
    with socket.create_server(("127.0.0.1", 0)) as sock:
        return sock.getsockname()[1]


class Service:
    def __init__(self, tls_dir: Path, port: int | None = None, tls_port: int | None = None, host: str = "127.0.0.1"):
        self.port, self.tls_port = port or free_port(), tls_port or free_port()
        self.app = make_app()
        self.server = g3_tls.build_server(self.app, service="embed", host=host, port=self.port, tls_dir=tls_dir)
        self.thread = threading.Thread(target=self.server.run, daemon=True)

    def __enter__(self) -> "Service":
        self.thread.start()
        deadline = time.monotonic() + 30
        while not self.server.started:
            assert self.thread.is_alive() and time.monotonic() < deadline, "HTTP server did not start"
            time.sleep(0.02)
        return self

    def __exit__(self, *_) -> None:
        self.stop()

    def stop(self) -> float:
        started = time.monotonic()
        self.server.should_exit = True
        self.thread.join(20)
        assert not self.thread.is_alive(), "service did not stop"
        return time.monotonic() - started

    @property
    def http(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    @property
    def https(self) -> str:
        return f"https://127.0.0.1:{self.tls_port}"

    def info(self) -> dict:
        return httpx.get(self.http + "/v1/tls", trust_env=False).json()

    def client(self, **kwargs) -> httpx.Client:
        """A client that trusts nothing but the reported CA."""
        context = ssl.create_default_context(cadata=self.info()["ca_pem"])
        return httpx.Client(verify=context, base_url=self.https, trust_env=False, timeout=30, **kwargs)


@pytest.fixture(autouse=True)
def clean_status(monkeypatch):
    for name in [name for name in os.environ if name.startswith("G3_TLS_")]:
        monkeypatch.delenv(name)
    yield
    g3_tls._set_status(g3_tls._payload())


@pytest.fixture
def start(monkeypatch, tmp_path):
    """start(): the service with HTTPS on. Keyword env values go to G3_TLS_<NAME>."""
    monkeypatch.setenv("G3_TLS_ENABLED", "1")
    with contextlib.ExitStack() as stack:

        def run(port=None, tls_port=None, **env) -> Service:
            service = Service(tmp_path / "tls", port, tls_port)
            monkeypatch.setenv("G3_TLS_PORT", str(service.tls_port))
            for name, value in env.items():
                monkeypatch.setenv(f"G3_TLS_{name}", str(value))
            return stack.enter_context(service)

        yield run


def peer_certificate(port: int) -> bytes:
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE
    with socket.create_connection(("127.0.0.1", port), 10) as raw, context.wrap_socket(raw) as tls:
        return tls.getpeercert(True)


# ---------------------------------------------------------------- both ports


def test_same_app_on_both_ports_with_one_lifespan(start):
    service = start()
    info = service.info()
    assert set(info) == {"schema", "enabled", "port", "cert_sha256", "not_after", "ca_pem"}
    assert (info["schema"], info["enabled"], info["port"]) == (1, True, service.tls_port)
    assert info["cert_sha256"] == hashlib.sha256(peer_certificate(service.tls_port)).hexdigest()
    headers = {"Authorization": "Bearer made-up"}
    plain = httpx.get(service.http + "/hello", headers=headers, trust_env=False).json()
    with service.client() as client:
        secure = client.get("/hello", headers=headers).json()
        assert client.get("/v1/tls").json() == info
    assert plain == {"scheme": "http", "state": "from lifespan", "http": "1.1", "key": "Bearer made-up"}
    assert secure == {**plain, "scheme": "https"}
    assert service.app.state.events == ["start"]
    service.stop()
    assert service.app.state.events == ["start", "stop"]
    for port in (service.port, service.tls_port):
        with pytest.raises(OSError):
            socket.create_connection(("127.0.0.1", port), 1)


def test_stream_arrives_piece_by_piece(start):
    service = start()
    with service.client() as client, client.stream("GET", "/stream") as response:
        times = [time.monotonic() for _ in response.iter_text()]
    assert len(times) >= 5
    assert times[-1] - times[0] > 0.4


def test_upload_arrives_unchanged(start):
    service = start()
    body = os.urandom(12 * 1024 * 1024 + 7)
    expected = {"size": len(body), "sha256": hashlib.sha256(body).hexdigest()}
    with service.client() as client:
        assert client.post("/upload", content=body).json() == expected
        chunks = (body[at:at + 70_001] for at in range(0, len(body), 70_001))
        assert client.post("/upload", content=chunks).json() == expected  # chunked


def test_client_abort_cancels_the_work(start):
    service = start()
    client = service.client()
    with client.stream("GET", "/stream?count=1000&pause=0.05") as response:
        next(response.iter_text())
    client.close()
    deadline = time.monotonic() + 5
    while "stream cancelled" not in service.app.state.events and time.monotonic() < deadline:
        time.sleep(0.05)
    assert "stream cancelled" in service.app.state.events
    with service.client() as again:
        assert again.get("/hello").status_code == 200


# ---------------------------------------------------------------- trust


def test_wrong_ca_wrong_name_and_old_tls_are_refused(start, tmp_path):
    service = start()
    other = g3_tls.prepare(g3_tls.Settings("other", "127.0.0.1", 1, tmp_path / "other"))
    for context in (ssl.create_default_context(cadata=other.ca_pem), ssl.create_default_context()):
        with pytest.raises(httpx.ConnectError, match="CERTIFICATE_VERIFY_FAILED"):
            httpx.get(service.https + "/hello", verify=context, trust_env=False)
    right = ssl.create_default_context(cadata=service.info()["ca_pem"])
    with socket.create_connection(("127.0.0.1", service.tls_port)) as raw, pytest.raises(ssl.SSLCertVerificationError):
        right.wrap_socket(raw, server_hostname="other.example")
    old = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    old.check_hostname, old.verify_mode = False, ssl.CERT_NONE
    old.set_ciphers("DEFAULT:@SECLEVEL=0")
    with pytest.warns(DeprecationWarning):
        old.minimum_version = old.maximum_version = ssl.TLSVersion.TLSv1_1
    with socket.create_connection(("127.0.0.1", service.tls_port)) as raw, pytest.raises(OSError):
        old.wrap_socket(raw)
    with service.client() as client:  # neither the failed handshakes nor plain HTTP on the port disturb it
        with contextlib.suppress(httpx.HTTPError):
            httpx.get(f"http://127.0.0.1:{service.tls_port}/hello", trust_env=False)
        assert client.get("/hello").status_code == 200


def test_certificate_fields(tmp_path):
    settings = g3_tls.Settings("embed", "0.0.0.0", 9777, tmp_path / "tls", names=("192.0.2.7", "embed.example"))
    material = g3_tls.prepare(settings)
    leaf = x509.load_pem_x509_certificate((tmp_path / "tls" / "server.pem").read_bytes())
    ca = x509.load_pem_x509_certificate(material.ca_pem.encode())
    leaf.verify_directly_issued_by(ca)
    for cert, is_ca in ((leaf, False), (ca, True)):
        assert isinstance(cert.public_key().curve, ec.SECP256R1)
        assert cert.extensions.get_extension_for_class(x509.BasicConstraints).value.ca is is_ca
    names = leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
    assert [str(ip) for ip in names.get_values_for_type(x509.IPAddress)] == ["192.0.2.7", "127.0.0.1", "::1"]
    assert names.get_values_for_type(x509.DNSName) == ["embed.example", "localhost"]
    usage = list(leaf.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value)
    assert usage == [x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]
    assert 5 * 365 <= (material.not_after - dt.datetime.now(dt.timezone.utc)).days <= 5 * 366


def test_only_the_server_key_is_stored_and_only_for_the_owner(tmp_path, capfd):
    folder = tmp_path / "tls"
    material = g3_tls.prepare(g3_tls.Settings("embed", "0.0.0.0", 9777, folder))
    assert sorted(file.name for file in folder.iterdir()) == ["ca.pem", "server.key", "server.pem"]
    assert [entry.name for entry in tmp_path.iterdir()] == ["tls"]  # no staging directory left
    key = (folder / "server.key").read_text()
    assert key.count("PRIVATE KEY") == 2 and "PRIVATE" not in (folder / "server.pem").read_text() + material.ca_pem
    assert key.splitlines()[1] not in "".join(capfd.readouterr())
    if os.name == "nt":
        listed = subprocess.run(["icacls", str(folder / "server.key")], capture_output=True, text=True, errors="replace")
        entries = [line for line in listed.stdout.splitlines() if ":(" in line]
        assert len(entries) == 3 and all(line.rstrip().endswith(":(F)") for line in entries)  # (I) = inherited
    else:
        assert (folder / "server.key").stat().st_mode & 0o777 == 0o600


# ---------------------------------------------------------------- restarts, never replace


def test_restart_keeps_the_certificate(start):
    first = start()
    before = first.info()
    with first.client() as client:
        assert client.get("/hello").status_code == 200
    first.stop()
    second = start(first.port, first.tls_port)
    assert second.info() == before


def test_new_names_do_not_replace_the_certificate(tmp_path, capfd):
    folder = tmp_path / "tls"
    before = g3_tls.prepare(g3_tls.Settings("embed", "0.0.0.0", 9777, folder))
    after = g3_tls.prepare(g3_tls.Settings("embed", "0.0.0.0", 9777, folder, names=("192.0.2.99",)))
    assert after.cert_sha256 == before.cert_sha256
    assert "does not cover 192.0.2.99" in capfd.readouterr().err


@pytest.mark.parametrize("name", ["server.key", "server.pem", "ca.pem"])
def test_incomplete_files_are_an_error_not_a_new_certificate(start, tmp_path, name, capfd):
    g3_tls.prepare(g3_tls.Settings("embed", "0.0.0.0", 9777, tmp_path / "tls"))
    (tmp_path / "tls" / name).unlink()
    left = {file.name: file.read_bytes() for file in (tmp_path / "tls").iterdir()}
    service = start()
    assert service.info() == {"schema": 1, "enabled": False, "error": "certificate_error"}
    assert httpx.get(service.http + "/hello", trust_env=False).status_code == 200
    assert {file.name: file.read_bytes() for file in (tmp_path / "tls").iterdir()} == left
    assert "ERROR: HTTPS is NOT available" in capfd.readouterr().err


def test_own_certificate(start, tmp_path):
    made = g3_tls.prepare(g3_tls.Settings("mine", "127.0.0.1", 1, tmp_path / "mine"))
    mine = tmp_path / "mine"
    combined = tmp_path / "combined.pem"
    combined.write_bytes((mine / "server.key").read_bytes() + (mine / "server.pem").read_bytes())
    service = start(CERT_FILE=combined, CA_FILE=mine / "ca.pem")
    assert service.info()["cert_sha256"] == made.cert_sha256
    with service.client() as client:
        assert client.get("/hello").status_code == 200
    assert not (tmp_path / "tls").exists()
    # A CA file that also holds a key never leaks it; without a CA file ca_pem is null.
    settings = g3_tls.Settings("mine", "127.0.0.1", 1, tmp_path / "tls", cert_file=combined, key_file=combined)
    assert g3_tls.prepare(settings).ca_pem is None
    leaky = g3_tls.Settings("mine", "127.0.0.1", 1, tmp_path / "tls", (), combined, combined, combined)
    assert "PRIVATE" not in g3_tls.prepare(leaky).ca_pem


def test_encrypted_key_is_an_error_and_never_a_prompt(tmp_path):
    from cryptography.hazmat.primitives import serialization

    g3_tls.prepare(g3_tls.Settings("mine", "127.0.0.1", 1, tmp_path / "mine"))
    key = serialization.load_pem_private_key((tmp_path / "mine" / "server.key").read_bytes(), None)
    locked = tmp_path / "locked.key"
    locked.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                         serialization.BestAvailableEncryption(b"made-up")))
    with pytest.raises(g3_tls.TlsError) as caught:
        g3_tls.prepare(g3_tls.Settings("mine", "127.0.0.1", 1, tmp_path / "x", (), tmp_path / "mine" / "server.pem", locked))
    assert caught.value.code == "certificate_error"


# ---------------------------------------------------------------- failures leave HTTP alone


def test_port_in_use(start, capfd):
    with socket.create_server(("127.0.0.1", 0)) as taken:
        service = start(tls_port=taken.getsockname()[1])
        assert service.info() == {"schema": 1, "enabled": False, "error": "port_unavailable"}
        assert httpx.get(service.http + "/hello", trust_env=False).status_code == 200
        service.stop()
    assert service.app.state.events == ["start", "stop"]
    assert "ERROR: HTTPS is NOT available (port_unavailable)" in capfd.readouterr().err


def test_missing_package(start, monkeypatch):
    monkeypatch.setitem(sys.modules, "cryptography", None)
    service = start()
    assert service.info()["error"] == "cryptography_missing"
    assert httpx.get(service.http + "/hello", trust_env=False).status_code == 200


@pytest.mark.parametrize("env", [{"PORT": "abc"}, {"PORT": "70000"}, {"NAMES": "bad name"}, {"KEY_FILE": "only.key"}])
def test_bad_settings(start, env):
    service = start(**env)
    assert service.info() == {"schema": 1, "enabled": False, "error": "config_error"}


def test_http_port_in_use_ends_the_service_with_one_shutdown(monkeypatch, tmp_path):
    monkeypatch.setenv("G3_TLS_ENABLED", "1")
    with socket.create_server(("127.0.0.1", 0)) as taken:
        service = Service(tmp_path / "tls", port=taken.getsockname()[1])
        monkeypatch.setenv("G3_TLS_PORT", str(service.tls_port))
        with pytest.raises(SystemExit):
            service.server.run()
    assert service.app.state.events == ["start", "stop"]
    socket.create_server(("127.0.0.1", service.tls_port)).close()


# ---------------------------------------------------------------- shutdown


def test_shutdown_lets_a_running_https_request_finish(start):
    service = start()
    with service.client() as client, client.stream("GET", "/stream?count=6&pause=0.2") as response:
        parts = response.iter_text()
        text = next(parts)
        service.server.should_exit = True
        text += "".join(parts)
    assert text.splitlines()[-1] == "part 5"
    service.stop()
    assert service.app.state.events == ["start", "stream complete", "stop"]


def test_shutdown_does_not_wait_for_a_silent_idle_client(start):
    service = start()
    context = ssl.create_default_context(cadata=service.info()["ca_pem"])
    with socket.create_connection(("127.0.0.1", service.tls_port)) as raw:
        with context.wrap_socket(raw, server_hostname="127.0.0.1") as tls:
            tls.sendall(b"GET /hello HTTP/1.1\r\nHost: x\r\n\r\n")
            assert tls.recv(4096).startswith(b"HTTP/1.1 200")
            assert service.stop() < g3_tls.SHUTDOWN_GRACE_S + 3  # asyncio alone: 30 s
    assert service.app.state.events == ["start", "stop"]


# ---------------------------------------------------------------- whole process, and off


SCRIPT = """
import sys
sys.path[:0] = [{root!r}, {tests!r}]
from test_g3_tls import make_app
from backend import g3_tls
app = make_app()
g3_tls.run_server(app, service="embed", host="127.0.0.1", port={port}, tls_dir={tls_dir!r})
"""


@pytest.mark.parametrize("enabled", [False, True])
def test_process_stops_on_a_signal(tmp_path, enabled):
    port, tls_port = free_port(), free_port()
    script = tmp_path / "service.py"
    script.write_text(SCRIPT.format(root=str(PROJECT_ROOT), tests=str(PROJECT_ROOT / "tests"), port=port,
                                    tls_dir=str(tmp_path / "tls")), encoding="utf-8")
    env = {**os.environ, "G3_TLS_ENABLED": "1" if enabled else "", "G3_TLS_PORT": str(tls_port)}
    flags = {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {}
    process = subprocess.Popen([sys.executable, str(script)], env=env, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, **flags)
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                info = httpx.get(f"http://127.0.0.1:{port}/v1/tls", trust_env=False).json()
                break
            except httpx.TransportError:
                assert process.poll() is None and time.monotonic() < deadline
                time.sleep(0.1)
        assert info["enabled"] is enabled
        if enabled:
            peer_certificate(tls_port)
        else:
            assert info == {"schema": 1, "enabled": False}
            with pytest.raises(OSError):
                socket.create_connection(("127.0.0.1", tls_port), 1)
            assert not (tmp_path / "tls").exists()
        process.send_signal(signal.CTRL_BREAK_EVENT if os.name == "nt" else signal.SIGINT)
        output = process.communicate(timeout=20)[0]
    finally:
        process.kill()
    assert output.count("Application startup complete") == 1
    assert output.count("Application shutdown complete") == 1
    assert "Traceback" not in output


@pytest.mark.parametrize("value", [None, "", "0", "off", "maybe"])
def test_off_is_plain_uvicorn(monkeypatch, tmp_path, value):
    import uvicorn

    if value is not None:
        monkeypatch.setenv("G3_TLS_ENABLED", value)
    calls = []
    monkeypatch.setattr(uvicorn, "run", lambda *args, **kwargs: calls.append((args, kwargs)))
    app = make_app()
    g3_tls.run_server(app, service="embed", host="0.0.0.0", port=8777, tls_dir=tmp_path / "tls", reload=False)
    assert calls == [((app,), {"host": "0.0.0.0", "port": 8777, "reload": False})]
    assert g3_tls.tls_payload() == {"schema": 1, "enabled": False}
    assert not (tmp_path / "tls").exists()


def test_import_does_not_need_cryptography():
    code = "import sys; import backend.g3_tls; print('cryptography' in sys.modules, 'uvicorn' in sys.modules)"
    done = subprocess.run([sys.executable, "-c", code], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True)
    assert done.stdout.split() == ["False", "False"]


def test_default_port_and_payload_is_json(tmp_path):
    settings = g3_tls.read_settings("embed", "0.0.0.0", 8777, tmp_path, env={})
    assert (settings.host, settings.port, settings.directory) == ("0.0.0.0", 9777, tmp_path)
    json.dumps(g3_tls.tls_payload())


def test_embed_app_answers_before_the_catch_all_and_without_a_key():
    from fastapi.testclient import TestClient

    from backend import genesis_embed_server as server
    from backend import genesis_embed_server_auth as auth

    auth.get_auth_store().create_api_key("client")
    response = TestClient(server.app).get("/v1/tls")
    assert response.json() == {"schema": 1, "enabled": False}
    assert response.headers["cache-control"] == "no-store"
