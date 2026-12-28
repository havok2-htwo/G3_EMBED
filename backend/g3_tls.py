"""G3 shared TLS access: an optional HTTPS port next to the unchanged HTTP port, plus GET /v1/tls (schema 1).

Copy verbatim next to g3_load.py (backend/g3_tls.py, or the package of g3_load.py) and do not edit per repo.

Off by default. Off means: run_server() is a plain uvicorn.run(), no certificate is created, `cryptography` is not
imported, and GET /v1/tls answers {"schema": 1, "enabled": false}. On means:

- a second uvicorn server in the same process and event loop serves the same app object (same API, streaming, API
  keys, load meter) over HTTPS, TLS 1.2 or newer, HTTP/1.1. The app's lifespan runs once: the HTTPS port opens when
  the app has started and has finished its requests before the app shuts down;
- a problem with HTTPS (port in use, unreadable certificate, missing package) never stops the HTTP service. It is
  written to stderr and GET /v1/tls answers enabled=false with a short `error` code;
- first start: a CA of its own (EC P-256) signs one server certificate, valid for 5 years. The CA key exists in memory
  only and is never written. The files (server.key, server.pem, ca.pem) are reused on every later start and never
  replaced or renewed: clients pin them. Delete the directory to get a new certificate.

Environment (read when the server starts):

    G3_TLS_ENABLED    1/true/yes/on switches HTTPS on (default off)
    G3_TLS_PORT       HTTPS port (default: HTTP port + 1000)
    G3_TLS_HOST       listen address (default: the HTTP listen address)
    G3_TLS_NAMES      comma-separated IPs and host names clients use, for the subjectAltName of a new certificate
                      (default: this machine's host name and primary IP; localhost, 127.0.0.1, ::1 are always in)
    G3_TLS_DIR        directory of the generated files (default: the tls_dir given by the service)
    G3_TLS_CERT_FILE  own certificate (PEM, server certificate first, then its chain); nothing is generated then
    G3_TLS_KEY_FILE   its unencrypted key (PEM; default: the certificate file)
    G3_TLS_CA_FILE    the CA clients should trust (PEM), only reported in ca_pem; without it ca_pem is null

GET /v1/tls needs no key and holds public data only. Over plain HTTP a man in the middle could replace the answer, so
the first contact should compare cert_sha256 with the fingerprint in the service log. A client must
ask only a service it addresses directly: behind a gateway or proxy the port belongs to the machine behind it.

Wiring (G3_EMBED shown):

    from .g3_tls import add_tls_route, run_server
    add_tls_route(app)                          # before a catch-all route (/{full_path:path})
    run_server(app, service="embed", host=DEFAULT_HOST, port=DEFAULT_PORT, tls_dir=LOGS_DIR / "tls")
                                                # instead of uvicorn.run(app, host=..., port=...)

Further keyword arguments of run_server go to uvicorn (both ports). Needs uvicorn >= 0.30 and, when switched on,
cryptography >= 42 (requirements ask for a newer one, older versions have known vulnerabilities).
"""
from __future__ import annotations

import asyncio
import contextlib
import datetime as dt
import hashlib
import ipaddress
import os
import secrets
import shutil
import socket
import ssl
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

SCHEMA = 1
TLS_ROUTE = "/v1/tls"
PORT_OFFSET = 1000
VALID_DAYS = 5 * 365 + 1
EXPIRY_WARNING_DAYS = 60
KEY_NAME, CERT_NAME, CA_NAME = "server.key", "server.pem", "ca.pem"
READY_WAIT_S = 20.0  # HTTP opens after this time at the latest, also when preparing HTTPS hangs
# A TLS connection closes only when the peer answers; idle clients often do not (asyncio waits 30 s). Once no
# request is running, the shutdown waits this long for them.
SHUTDOWN_GRACE_S = 3.0
_TRUE = frozenset({"1", "true", "yes", "on"})
_FALSE = frozenset({"", "0", "false", "no", "off"})


class TlsError(Exception):
    """`code` is public (GET /v1/tls), the message goes to the log only."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def _log(message: str) -> None:
    print(f"[G3_TLS] {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- GET /v1/tls


def _payload(
    *,
    enabled: bool = False,
    port: Optional[int] = None,
    material: Optional["Material"] = None,
    error: Optional[str] = None,
) -> dict[str, Any]:
    """The only place that knows the field names of GET /v1/tls."""
    body: dict[str, Any] = {"schema": SCHEMA, "enabled": enabled}
    if enabled and material is not None:
        body.update(
            port=port,
            cert_sha256=material.cert_sha256,
            not_after=material.not_after.strftime("%Y-%m-%dT%H:%M:%SZ"),
            ca_pem=material.ca_pem,
        )
    if error is not None:
        body["error"] = error
    return body


_status: dict[str, Any] = _payload()


def tls_payload() -> dict[str, Any]:
    """JSON body of GET /v1/tls. For services with their own route code."""
    return dict(_status)


def _set_status(status: dict[str, Any]) -> None:
    global _status
    _status = status


def add_tls_route(router: Any, path: str = TLS_ROUTE) -> None:
    """Register GET /v1/tls (no key) on a FastAPI app or APIRouter, before any catch-all route."""
    from starlette.responses import JSONResponse  # noqa: PLC0415

    async def g3_tls():
        return JSONResponse(tls_payload(), headers={"Cache-Control": "no-store"})

    router.add_api_route(path, g3_tls, methods=["GET"], summary="HTTPS access of this service (G3 /v1/tls)")


# ---------------------------------------------------------------- settings


def tls_enabled(env: Optional[Mapping[str, str]] = None) -> bool:
    raw = ((os.environ if env is None else env).get("G3_TLS_ENABLED") or "").strip().lower()
    if raw not in _TRUE and raw not in _FALSE:
        _log(f"ERROR: G3_TLS_ENABLED={raw!r} is neither on nor off; HTTPS stays off.")
    return raw in _TRUE


@dataclass(frozen=True)
class Settings:
    service: str
    host: str
    port: int
    directory: Path
    names: tuple[str, ...] = ()
    cert_file: Optional[Path] = None
    key_file: Optional[Path] = None
    ca_file: Optional[Path] = None


def read_settings(
    service: str, host: str, port: int, tls_dir: Any, env: Optional[Mapping[str, str]] = None
) -> Settings:
    env = os.environ if env is None else env

    def value(name: str) -> str:
        return (env.get(f"G3_TLS_{name}") or "").strip()

    def path(name: str) -> Optional[Path]:
        return Path(value(name)).expanduser() if value(name) else None

    raw_port = value("PORT")
    try:
        tls_port = int(raw_port) if raw_port else port + PORT_OFFSET
    except ValueError:
        raise TlsError("config_error", f"G3_TLS_PORT={raw_port!r} is not a number") from None
    if not 0 < tls_port < 65536 or tls_port == port:
        raise TlsError("config_error", f"HTTPS port {tls_port} is out of range or the HTTP port")
    cert_file, key_file = path("CERT_FILE"), path("KEY_FILE")
    if cert_file is None and (key_file is not None or path("CA_FILE") is not None):
        raise TlsError("config_error", "G3_TLS_KEY_FILE / G3_TLS_CA_FILE need G3_TLS_CERT_FILE")
    return Settings(
        service=service,
        host=value("HOST") or host,
        port=tls_port,
        directory=path("DIR") or Path(tls_dir),
        names=tuple(name.strip() for name in value("NAMES").split(",") if name.strip()),
        cert_file=cert_file,
        key_file=key_file or cert_file,
        ca_file=path("CA_FILE"),
    )


# ---------------------------------------------------------------- certificate


@dataclass(frozen=True)
class Material:
    context: ssl.SSLContext
    cert_sha256: str  # of the server certificate (DER), lower-case hex
    not_after: dt.datetime
    ca_pem: Optional[str]


def _crypto():
    try:
        from cryptography import x509  # noqa: PLC0415
    except ImportError as exc:
        raise TlsError(
            "cryptography_missing", f"the Python package cryptography cannot be used ({exc}); install requirements"
        ) from exc
    return x509


def _general_name(x509: Any, name: str) -> Any:
    try:
        return x509.IPAddress(ipaddress.ip_address(name.strip("[]")))
    except ValueError:
        pass
    try:
        host = name.rstrip(".").encode("idna").decode("ascii") if not name.isascii() else name.rstrip(".")
        if not host or any(char in host for char in "/: "):
            raise ValueError(name)
        return x509.DNSName(host)
    except ValueError:
        raise TlsError("config_error", f"{name!r} in G3_TLS_NAMES is neither an IP nor a host name") from None


def _own_names() -> list[str]:
    """Host name and the address of the default route (a UDP connect only picks the route, it sends nothing)."""
    names = []
    host = socket.gethostname()
    if host.isascii() and host:
        names.append(host)
    with contextlib.suppress(OSError), socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
        probe.connect(("192.0.2.1", 9))
        names.append(probe.getsockname()[0])
    return names


def _issue(service: str, names: list[Any]) -> tuple[bytes, bytes, bytes]:
    """(key PEM, certificate PEM, CA PEM). The CA key never leaves this function."""
    from cryptography import x509  # noqa: PLC0415
    from cryptography.hazmat.primitives import hashes, serialization  # noqa: PLC0415
    from cryptography.hazmat.primitives.asymmetric import ec  # noqa: PLC0415
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID  # noqa: PLC0415

    def subject(text: str) -> Any:
        return x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, text)])

    def usage(**on: bool) -> Any:
        flags = ("digital_signature", "content_commitment", "key_encipherment", "data_encipherment", "key_agreement",
                 "key_cert_sign", "crl_sign", "encipher_only", "decipher_only")
        return x509.KeyUsage(**{flag: on.get(flag, False) for flag in flags})

    now = dt.datetime.now(dt.timezone.utc).replace(microsecond=0)
    start, end = now - dt.timedelta(days=1), now + dt.timedelta(days=VALID_DAYS)  # a day of tolerance for slow clocks
    ca_key, key = ec.generate_private_key(ec.SECP256R1()), ec.generate_private_key(ec.SECP256R1())
    ca_name = subject(f"G3 {service} CA {secrets.token_hex(4)}")
    ca_ski = x509.SubjectKeyIdentifier.from_public_key(ca_key.public_key())

    def builder(name: Any, public_key: Any) -> Any:
        return (
            x509.CertificateBuilder().subject_name(name).issuer_name(ca_name).public_key(public_key)
            .serial_number(x509.random_serial_number()).not_valid_before(start).not_valid_after(end)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_subject_key_identifier(ca_ski), critical=False)
        )

    ca = (
        builder(ca_name, ca_key.public_key())
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(usage(key_cert_sign=True, crl_sign=True), critical=True)
        .add_extension(ca_ski, critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    leaf = (
        builder(subject(f"G3 {service}"), key.public_key())
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(usage(digital_signature=True), critical=True)
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .add_extension(x509.SubjectAlternativeName(names), critical=False)
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .sign(ca_key, hashes.SHA256())
    )
    pem = serialization.Encoding.PEM
    key_pem = key.private_bytes(pem, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    return key_pem, leaf.public_bytes(pem), ca.public_bytes(pem)


def _owner_only_windows(path: Path) -> None:
    """Full access for the current user, SYSTEM and Administrators, nothing inherited."""
    system32 = Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32"

    def run(*command: str) -> str:
        done = subprocess.run(command, capture_output=True, text=True, errors="replace", timeout=8,
                              stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if done.returncode != 0:
            raise OSError(f"{Path(command[0]).name} failed with exit code {done.returncode}")
        return done.stdout

    sid = run(str(system32 / "whoami.exe"), "/user", "/fo", "csv", "/nh").strip().rsplit(",", 1)[-1].strip('" \r\n')
    if not sid.startswith("S-1-"):
        raise OSError("the current user's SID is unknown")
    grants = [part for who in (sid, "S-1-5-18", "S-1-5-32-544") for part in ("/grant:r", f"*{who}:F")]
    run(str(system32 / "icacls.exe"), str(path), "/inheritance:r", *grants, "/q")


def _write_new(path: Path, data: bytes, *, private: bool = False) -> None:
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_BINARY", 0),
                         0o600 if private else 0o644)
    with os.fdopen(descriptor, "wb") as handle:
        if private and os.name == "nt":
            _owner_only_windows(path)  # while the file is still empty
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())


def _generate(settings: Settings, x509: Any) -> None:
    """Create the directory with its three files in one step (rename): never half a set, never over an existing one."""
    names = [_general_name(x509, name) for name in (*(settings.names or _own_names()), "localhost", "127.0.0.1", "::1")]
    names = list(dict.fromkeys(names))
    if not settings.names and Path("/.dockerenv").exists():
        _log("WARNING: inside a container the own host name and IP are not the ones clients use. Set G3_TLS_NAMES to "
             "the IPs and names of the host, delete the certificate directory and restart.")
    target = settings.directory
    target.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=".g3tls-", dir=target.parent))  # 0700
    try:
        key_pem, cert_pem, ca_pem = _issue(settings.service, names)
        _write_new(staging / KEY_NAME, key_pem, private=True)
        _write_new(staging / CERT_NAME, cert_pem)
        _write_new(staging / CA_NAME, ca_pem)
        if target.is_dir():
            target.rmdir()  # empty, checked by the caller; fails on a mount point
        for attempt in range(5):
            try:
                os.rename(staging, target)
                break
            except PermissionError:  # Windows: a virus scanner may still hold the new files
                if attempt == 4 or os.name != "nt":
                    raise
                time.sleep(0.2)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    _log(f"New CA and server certificate in {target} for: {', '.join(str(name.value) for name in names)}")


def _own_files(settings: Settings, x509: Any) -> tuple[Path, Path, Path]:
    """(certificate, key, CA) in the certificate directory; generated when the directory is missing or empty."""
    folder = settings.directory
    files = (folder / CERT_NAME, folder / KEY_NAME, folder / CA_NAME)
    if not folder.exists() or (folder.is_dir() and not any(folder.iterdir())):
        _generate(settings, x509)
    missing = [file.name for file in files if not file.is_file()]
    if missing:
        raise TlsError(
            "certificate_error",
            f"{folder} exists but lacks {', '.join(missing)}. Nothing was replaced: restore the files, or delete the "
            "directory for a new certificate (clients must then trust the new one)",
        )
    if os.name != "nt" and files[1].stat().st_mode & 0o077:
        _log(f"WARNING: {files[1]} was accessible to other users; setting it back to 0600.")
        os.chmod(files[1], 0o600)
    return files


def _check_leaf(settings: Settings, x509: Any, leaf: Any) -> None:
    left = leaf.not_valid_after_utc - dt.datetime.now(dt.timezone.utc)
    if left.days < EXPIRY_WARNING_DAYS:
        state = "has EXPIRED" if left.total_seconds() < 0 else f"expires in {left.days} days"
        _log(f"WARNING: the server certificate {state}. It is not renewed automatically.")
    try:
        covered = set(leaf.extensions.get_extension_for_class(x509.SubjectAlternativeName).value)
    except x509.ExtensionNotFound:
        covered = set()
    absent = [name for name in settings.names if _general_name(x509, name) not in covered]
    if absent:
        _log(f"WARNING: the existing certificate does not cover {', '.join(absent)} from G3_TLS_NAMES and is not "
             "replaced. Delete it to get a new one.")


def prepare(settings: Settings) -> Material:
    """Load the certificate, creating it on the first start (blocking; raises TlsError)."""
    x509 = _crypto()
    from cryptography.hazmat.primitives.serialization import Encoding  # noqa: PLC0415

    try:
        if settings.cert_file is not None:
            cert_file, key_file, ca_file = settings.cert_file, settings.key_file, settings.ca_file
        else:
            cert_file, key_file, ca_file = _own_files(settings, x509)
        context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        context.minimum_version = ssl.TLSVersion.TLSv1_2
        context.set_alpn_protocols(["http/1.1"])
        # The callable keeps OpenSSL from asking for a passphrase on the terminal: an encrypted key is an error.
        context.load_cert_chain(cert_file, key_file, password=lambda: "")
        leaf = x509.load_pem_x509_certificates(cert_file.read_bytes())[0]
        ca_pem = None
        if ca_file is not None:  # parsed and written again, so nothing but certificates can get out
            cas = x509.load_pem_x509_certificates(ca_file.read_bytes())
            ca_pem = "".join(ca.public_bytes(Encoding.PEM).decode("ascii") for ca in cas)
        _check_leaf(settings, x509, leaf)
    except (OSError, ValueError, subprocess.SubprocessError) as exc:  # ssl.SSLError is an OSError
        raise TlsError("certificate_error", f"certificate not usable: {exc}") from exc
    return Material(
        context=context,
        cert_sha256=hashlib.sha256(leaf.public_bytes(Encoding.DER)).hexdigest(),
        not_after=leaf.not_valid_after_utc,
        ca_pem=ca_pem,
    )


# ---------------------------------------------------------------- the two servers


def _bind(host: str, port: int) -> socket.socket:
    """Bound here and not by uvicorn, which would end the whole process when the port is in use."""
    try:
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        sock = socket.create_server((host, port), family=family, backlog=2048)
    except OSError as exc:
        raise TlsError("port_unavailable", f"cannot listen on {host}:{port}: {exc}") from exc
    sock.setblocking(False)
    return sock


def _uvicorn_server(config: Any) -> Any:
    import uvicorn  # noqa: PLC0415

    class SecondServer(uvicorn.Server):
        @contextlib.contextmanager
        def capture_signals(self):  # signals belong to the HTTP server
            yield

    return SecondServer(config)


class _TwoPorts:
    """ASGI wrapper around the app for the HTTP server: ties the HTTPS server to the app's lifespan."""

    def __init__(self, app: Any, service: str, host: str, port: int, tls_dir: Any, uvicorn_kwargs: dict[str, Any]):
        self.app = app
        self.args = (service, host, port, tls_dir)
        self.uvicorn_kwargs = uvicorn_kwargs
        self.http_server: Any = None
        self.state: dict[str, Any] = {}  # lifespan state, which uvicorn hands to the HTTP requests only
        self.running = 0  # requests in progress on the HTTPS port
        self.closing = False
        self.ready = asyncio.Event()
        self.task: Optional[asyncio.Task[None]] = None

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "lifespan":
            await self.app(scope, receive, send)
            return
        self.state = scope.get("state", {})
        answered = False

        async def watched_receive() -> dict[str, Any]:
            message = await receive()
            if message["type"] == "lifespan.shutdown" and self.task is not None:
                self.closing = True
                await asyncio.wait({self.task})
            return message

        async def watched_send(message: dict[str, Any]) -> None:
            nonlocal answered
            answered = True
            if message["type"] == "lifespan.startup.complete":
                self.task = asyncio.create_task(self._run(), name="g3-tls")
                with contextlib.suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self.ready.wait(), READY_WAIT_S)
            await send(message)

        try:
            await self.app(scope, watched_receive, watched_send)
        finally:
            if not answered:
                self._failed(TlsError("no_lifespan", "the app does not support ASGI lifespan"))

    async def _tls_app(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        scope.setdefault("state", {}).update(self.state)
        self.running += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.running -= 1

    def _failed(self, exc: TlsError) -> None:
        _set_status(_payload(error=exc.code))
        _log(f"ERROR: HTTPS is NOT available ({exc.code}): {exc}. The HTTP port keeps working.")

    async def _run(self) -> None:
        sock = None
        try:
            settings = read_settings(*self.args)
            material = await asyncio.to_thread(prepare, settings)
            sock = _bind(settings.host, settings.port)
            await self._serve(settings, material, sock)
            if not self._http_ends():
                raise TlsError("listener_stopped", "the HTTPS server ended while the service is running")
            _set_status(_payload())
        except TlsError as exc:
            self._failed(exc)
        except Exception as exc:  # noqa: BLE001 - HTTPS must never take the HTTP service down
            self._failed(TlsError("internal_error", f"{type(exc).__name__}: {exc}"))
        finally:
            self.ready.set()
            if sock is not None:
                sock.close()

    def _http_ends(self) -> bool:
        return self.closing or bool(self.http_server is not None and self.http_server.should_exit)

    async def _serve(self, settings: Settings, material: Material, sock: socket.socket) -> None:
        import uvicorn  # noqa: PLC0415

        # log_config=None: the HTTP server has set up logging, a second setup would drop the service's changes.
        config = uvicorn.Config(self._tls_app, **{
            **self.uvicorn_kwargs, "host": settings.host, "port": settings.port, "lifespan": "off", "log_config": None,
            "interface": "asgi3",  # uvicorn does not recognise a bound method
        })
        config.load()
        config.ssl = material.context
        server = _uvicorn_server(config)

        async def guarded() -> None:
            try:
                await server.serve(sockets=[sock])
            except SystemExit as exc:  # would end the process from inside a task
                raise TlsError("listener_stopped", f"uvicorn gave up with exit code {exc.code}") from exc

        serving = asyncio.create_task(guarded(), name="g3-tls-server")
        idle_since: Optional[float] = None
        try:
            while not serving.done():
                if server.started and not self.ready.is_set():
                    _set_status(_payload(enabled=True, port=settings.port, material=material))
                    host = f"[{settings.host}]" if ":" in settings.host else settings.host
                    _log(f"HTTPS on https://{host}:{settings.port}, same API as the HTTP port. Certificate SHA-256 "
                         f"{material.cert_sha256}, valid until {material.not_after:%Y-%m-%d}.")
                    self.ready.set()
                if self._http_ends():
                    server.should_exit = True
                    server.force_exit = server.force_exit or bool(self.http_server and self.http_server.force_exit)
                    idle_since = None if self.running else idle_since or time.monotonic()
                    if idle_since is not None and time.monotonic() - idle_since > SHUTDOWN_GRACE_S:
                        break  # only connections whose peer does not answer the TLS close are left
                await asyncio.wait({serving}, timeout=0.1 if self.ready.is_set() else 0.01)
            else:
                await serving  # raise what ended it
        finally:
            serving.cancel()


def build_server(app: Any, *, service: str, host: str, port: int, tls_dir: Any, **uvicorn_kwargs: Any) -> Any:
    """The HTTP uvicorn.Server that also runs the HTTPS port. run_server() starts it; tests drive it directly."""
    import uvicorn  # noqa: PLC0415

    both = _TwoPorts(app, service, host, port, tls_dir, uvicorn_kwargs)
    server = uvicorn.Server(uvicorn.Config(both, host=host, port=port, **uvicorn_kwargs))
    both.http_server = server
    return server


def run_server(app: Any, *, service: str, host: str, port: int, tls_dir: Any, **uvicorn_kwargs: Any) -> None:
    """Use instead of uvicorn.run(app, host=..., port=...). Blocks until the service ends."""
    import uvicorn  # noqa: PLC0415

    if not tls_enabled():
        _set_status(_payload())
        uvicorn.run(app, host=host, port=port, **uvicorn_kwargs)
        return
    server = build_server(app, service=service, host=host, port=port, tls_dir=tls_dir, **uvicorn_kwargs)
    with contextlib.suppress(KeyboardInterrupt):  # as uvicorn.run
        server.run()
    if not server.started:
        sys.exit(3)  # uvicorn's STARTUP_FAILURE
