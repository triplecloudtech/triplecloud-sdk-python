"""What the runtime's tests share: a signer standing in for the control plane's, bundle payloads,
and a stub delivery service that answers polls from a script.
"""

from __future__ import annotations

import base64
import json
import queue
import threading
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING, Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from cryptography.hazmat.primitives.serialization import Encoding, PublicFormat
from google.protobuf.timestamp_pb2 import Timestamp
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from triplecloud.agent_config.v1 import bundle_pb2, delivery_pb2
from triplecloud.sdk import signing_input
from triplecloud.sdk.delivery import BundleDelivery, DeliveryOptions

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Mapping

WORKSPACE_ID = "0192f0f0-0000-7000-8000-00000000000a"
"""The workspace every test bundle belongs to."""
ENVIRONMENT = "production"
"""The environment every test replica serves."""
SDK_KEY = "sdk-key"
"""The SDK key the stub service accepts."""
NOW = datetime(2026, 12, 7, 10, tzinfo=timezone.utc)
"""The instant every test judges at."""
SIGNED_AT = datetime(2026, 12, 6, 10, tzinfo=timezone.utc)
EXPIRES_AT = datetime(2026, 12, 13, 10, tzinfo=timezone.utc)
"""When every test bundle's signature expires, unless a test names its own."""
CONFIG = "support-agent"
WAIT_SECONDS = 5.0
"""The longest a test waits for something a background thread does."""


def read_now() -> datetime:
    """The fixed clock of every test replica."""
    return NOW


def wire_instant(at: datetime) -> Timestamp:
    instant = Timestamp()
    instant.FromDatetime(at)
    return instant


class TestSigner:
    """A workspace signing key: its id and the Ed25519 key behind it."""

    __test__ = False

    def __init__(self, key_id: str, seed: int) -> None:
        self.key_id = key_id
        self._key = Ed25519PrivateKey.from_private_bytes(bytes([seed]) * 32)

    def key_item(self) -> dict[str, Any]:
        """The key list item of `GET /sdk/v1/signing-keys` for this key, active."""
        public_key = self._key.public_key().public_bytes(Encoding.Raw, PublicFormat.Raw)
        return {
            "key_id": self.key_id,
            "algorithm": "ed25519",
            "public_key": base64.b64encode(public_key).decode(),
            "created_at": "2026-12-01T00:00:00Z",
            "retired_at": None,
            "valid_until": None,
        }

    def sign(self, payload: bytes, expires_at: datetime = EXPIRES_AT) -> bundle_pb2.SignedBundle:
        """`payload` signed at `SIGNED_AT`, expiring at `expires_at`."""
        signed_at = wire_instant(SIGNED_AT)
        expires = wire_instant(expires_at)
        message = signing_input(payload, self.key_id, signed_at, expires)
        return bundle_pb2.SignedBundle(
            payload=payload,
            key_id=self.key_id,
            signed_at=signed_at,
            expires_at=expires,
            signature=self._key.sign(message),
        )


def key_list_body(*signers: TestSigner) -> bytes:
    """The body of `GET /sdk/v1/signing-keys` listing `signers`."""
    return json.dumps({"items": [signer.key_item() for signer in signers]}).encode()


def payload(
    serial: int,
    document: str,
    *,
    environment: str = ENVIRONMENT,
    min_level: int = 0,
) -> bytes:
    """The payload of bundle `serial` of `environment` with one config whose document is
    `document`, needing `min_level`.
    """
    return bundle_pb2.BundlePayload(
        serial=serial,
        workspace_id=WORKSPACE_ID,
        environment=environment,
        configs=[
            bundle_pb2.ConfigOverrides(
                name=CONFIG, version_id=f"v{serial}", document=document.encode()
            )
        ],
        min_sdk_feature_level=min_level,
    ).SerializeToString()


def full(bundle: bundle_pb2.SignedBundle, etag: str) -> delivery_pb2.PollResponse:
    """A poll answer carrying `bundle` whole, under `etag`."""
    return delivery_pb2.PollResponse(full=delivery_pb2.FullBundle(bundle=bundle, etag=etag))


def delta(bundle_delta: delivery_pb2.BundleDelta, etag: str) -> delivery_pb2.PollResponse:
    """A poll answer carrying `bundle_delta`, under `etag`."""
    return delivery_pb2.PollResponse(delta=delivery_pb2.DeltaBundle(delta=bundle_delta, etag=etag))


def insert_all(base_serial: int, target: bundle_pb2.SignedBundle) -> delivery_pb2.BundleDelta:
    """A delta from `base_serial` that inserts the whole payload of `target`."""
    return delivery_pb2.BundleDelta(
        base_serial=base_serial,
        edits=[delivery_pb2.PayloadEdit(insert=delivery_pb2.PayloadInsert(bytes=target.payload))],
        key_id=target.key_id,
        signed_at=target.signed_at,
        expires_at=target.expires_at,
        signature=target.signature,
    )


def not_modified() -> delivery_pb2.PollResponse:
    return delivery_pb2.PollResponse(not_modified=delivery_pb2.NotModified())


def no_bundle() -> delivery_pb2.PollResponse:
    return delivery_pb2.PollResponse(no_bundle=delivery_pb2.NoBundle())


def sdk_too_old(required: int) -> delivery_pb2.PollResponse:
    return delivery_pb2.PollResponse(
        sdk_too_old=delivery_pb2.SdkTooOld(required_sdk_feature_level=required)
    )


def kill_event(
    serial: int, severity: delivery_pb2.KillSeverity, bundle: bundle_pb2.SignedBundle
) -> str:
    """The text of a `kill` event with id `serial`, carrying `bundle`."""
    command = delivery_pb2.KillCommand(
        severity=severity,
        target=delivery_pb2.KillTarget(config=CONFIG, pointer="/parameters/temperature"),
        bundle=bundle,
    )
    encoded = base64.b64encode(command.SerializeToString()).decode()
    return f"id: {serial}\nevent: kill\ndata: {encoded}\n\n"


PollScript = delivery_pb2.PollResponse | HTTPStatus
"""One scripted answer to a poll: an answer, or a bare status."""


class KillConnection:
    """One connection of the stub's kill stream, as the test sees it."""

    def __init__(self, last_event_id: str | None) -> None:
        self.last_event_id = last_event_id
        """The `Last-Event-ID` it was opened with."""
        self._texts: queue.Queue[str | None] = queue.Queue()

    def send(self, text: str) -> None:
        """Send `text` down the stream as it is."""
        self._texts.put(text)

    def close(self) -> None:
        """End the stream."""
        self._texts.put(None)

    def next_text(self) -> str | None:
        return self._texts.get()


@dataclass
class _StubState:
    keys_body: bytes
    polls: deque[PollScript] = field(default_factory=deque)
    poll_requests: list[delivery_pb2.PollRequest] = field(default_factory=list)
    key_requests: int = 0
    refuses_kills: bool = False
    kill_connections: queue.Queue[KillConnection] = field(default_factory=queue.Queue)
    lock: threading.Lock = field(default_factory=threading.Lock)


class StubDelivery:
    """A delivery service on a loopback port that answers polls from a script (`NotModified` once
    it runs out), serves a key list whose `ETag` is its length, and opens kill stream connections
    that the test writes to.
    """

    def __init__(self, keys_body: bytes) -> None:
        self._state = _StubState(keys_body)
        self._server = ThreadingHTTPServer(("127.0.0.1", 0), _handler_for(self._state))
        self._server.daemon_threads = True
        self._thread = threading.Thread(
            target=self._server.serve_forever, args=(0.01,), daemon=True
        )
        self._thread.start()

    @property
    def base_url(self) -> str:
        host, port = self._server.server_address[:2]
        return f"http://{host!s}:{port}"

    def options(self, **changes: Any) -> DeliveryOptions:
        """The options of a replica of this service on the fixed clock."""
        return DeliveryOptions(
            self.base_url, SDK_KEY, WORKSPACE_ID, ENVIRONMENT, **{"clock": read_now, **changes}
        )

    def start_delivery(self, **changes: Any) -> BundleDelivery:
        return BundleDelivery.start(self.options(**changes))

    def script(self, scripts: Iterable[PollScript]) -> None:
        """Answer the next polls with `scripts`, after any already scripted."""
        with self._state.lock:
            self._state.polls.extend(scripts)

    def set_keys(self, body: bytes) -> None:
        with self._state.lock:
            self._state.keys_body = body

    def refuse_kills(self, *, refuses: bool) -> None:
        """Answer kill stream connections `503` while `refuses` holds."""
        with self._state.lock:
            self._state.refuses_kills = refuses

    @property
    def poll_requests(self) -> list[delivery_pb2.PollRequest]:
        with self._state.lock:
            return list(self._state.poll_requests)

    @property
    def key_requests(self) -> int:
        with self._state.lock:
            return self._state.key_requests

    def next_kill_connection(self) -> KillConnection:
        """The next kill stream connection a client opens; waits for it."""
        return self.next_kill_connection_within(WAIT_SECONDS)

    def next_kill_connection_within(self, timeout_seconds: float) -> KillConnection:
        """The next kill stream connection a client opens within `timeout_seconds`.

        Raises:
            queue.Empty: none opened in time.

        """
        return self._state.kill_connections.get(timeout=timeout_seconds)

    def stop(self) -> None:
        """Stop answering: every later request finds the port closed."""
        self._server.shutdown()
        self._server.server_close()


class _StubHandler(BaseHTTPRequestHandler):
    """Answers the delivery routes from the stub's state, which a subclass names."""

    protocol_version = "HTTP/1.1"
    state: _StubState

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        del format, args

    def _is_authorized(self) -> bool:
        return self.headers.get("authorization") == f"Bearer {SDK_KEY}"

    def _answer(
        self, status: int, body: bytes = b"", headers: dict[str, str] | None = None
    ) -> None:
        self.send_response(status)
        for name, value in (headers or {}).items():
            self.send_header(name, value)
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers.get("content-length", "0")))
        if self.path != "/sdk/v1/poll":
            self._answer(HTTPStatus.NOT_FOUND)
            return
        if not self._is_authorized():
            self._answer(HTTPStatus.UNAUTHORIZED)
            return
        with self.state.lock:
            self.state.poll_requests.append(delivery_pb2.PollRequest.FromString(body))
            script = self.state.polls.popleft() if self.state.polls else not_modified()
        if isinstance(script, HTTPStatus):
            self._answer(script)
        else:
            self._answer(HTTPStatus.OK, script.SerializeToString())

    def do_GET(self) -> None:
        if self.path == "/sdk/v1/signing-keys":
            with self.state.lock:
                self.state.key_requests += 1
                body = self.state.keys_body
            etag = f'"{len(body)}"'
            if self.headers.get("if-none-match") == etag:
                self._answer(HTTPStatus.NOT_MODIFIED)
            else:
                self._answer(HTTPStatus.OK, body, {"etag": etag})
            return
        if self.path == f"/sdk/v1/environments/{ENVIRONMENT}/kills":
            self._stream_kills()
            return
        self._answer(HTTPStatus.NOT_FOUND)

    def _stream_kills(self) -> None:
        if not self._is_authorized():
            self._answer(HTTPStatus.UNAUTHORIZED)
            return
        with self.state.lock:
            refuses_kills = self.state.refuses_kills
        if refuses_kills:
            self._answer(HTTPStatus.SERVICE_UNAVAILABLE)
            return
        connection = KillConnection(self.headers.get("last-event-id"))
        self.send_response(HTTPStatus.OK)
        self.send_header("content-type", "text/event-stream")
        self.send_header("transfer-encoding", "chunked")
        self.end_headers()
        self.wfile.flush()
        self.state.kill_connections.put(connection)
        try:
            while (text := connection.next_text()) is not None:
                encoded = text.encode()
                self.wfile.write(f"{len(encoded):x}\r\n".encode() + encoded + b"\r\n")
                self.wfile.flush()
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
        except OSError:
            return
        self.close_connection = True


def _handler_for(state: _StubState) -> type[BaseHTTPRequestHandler]:
    return type("Handler", (_StubHandler,), {"state": state})


class Spans:
    """A tracer provider whose finished spans land in memory."""

    def __init__(self) -> None:
        self.exporter = InMemorySpanExporter()
        self.provider = TracerProvider()
        self.provider.add_span_processor(SimpleSpanProcessor(self.exporter))
        self._tracer = self.provider.get_tracer("test")

    def run_in_span(self, name: str, body: Callable[[], Any]) -> Any:
        """Run `body` inside a span named `name` that is current while it runs."""
        with self._tracer.start_as_current_span(name):
            return body()

    def finished(self, name: str) -> ReadableSpan:
        """The one finished span named `name`."""
        spans = [span for span in self.exporter.get_finished_spans() if span.name == name]
        assert len(spans) == 1, f"span {name} finished once"
        return spans[0]

    def stamps(self, name: str) -> Mapping[str, Any]:
        """The attributes of the one finished span named `name`."""
        return dict(self.finished(name).attributes or {})


def events_named(span: ReadableSpan, name: str) -> list[Mapping[str, Any]]:
    """The attributes of each event of `span` named `name`, in order."""
    return [dict(event.attributes or {}) for event in span.events if event.name == name]
