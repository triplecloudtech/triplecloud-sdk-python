"""Bringing the environment's signed bundle to the replica.

Delivery polls the delivery service, rebuilds deltas, fetches signing keys, follows the kill
stream, and keeps the last good bundle on disk so a replica starts and serves while the control
plane is unreachable.

The rules follow the control plane's reference replica: a bundle is held only once it verifies,
is of the replica's environment, and reads into a snapshot; anything refused changes nothing
held.

The poll loop and the kill stream run on background threads with blocking HTTP, so a replica
serves from sync and async code alike; every read of what is held is a plain attribute read.
"""

from __future__ import annotations

import contextlib
import dataclasses
import secrets
import socket
import threading
from typing import TYPE_CHECKING

import httpx
from google.protobuf.message import DecodeError
from typing_extensions import Self

from triplecloud.agent_config.v1 import delivery_pb2
from triplecloud.sdk.delivery._model import (
    APPLIED_KILLS_KEPT,
    CONNECT_TIMEOUT_SECONDS,
    DEFAULT_POLL_INTERVAL_SECONDS,
    KILL_STREAM_HEARTBEAT_INTERVAL_SECONDS,
    KILL_STREAM_IDLE_TIMEOUT_SECONDS,
    KILL_STREAM_MAX_RECONNECT_DELAY_SECONDS,
    KILL_STREAM_RECONNECT_DELAY_SECONDS,
    POLL_JITTER_FRACTION,
    REQUEST_TIMEOUT_SECONDS,
    SDK_NAME,
    AppliedKill,
    BundleOlderThanKillRefusal,
    BundleOrigin,
    DeliveryForm,
    DeliveryOptions,
    DeliveryStatus,
    DeltaBaseRefusal,
    DeltaRefusal,
    HeldBundle,
    IncompleteDiskRefusal,
    InvalidSnapshotRefusal,
    KeyFetch,
    KeysFetched,
    KeysMalformed,
    KeysNotModified,
    KeysRejected,
    KeysUnreachable,
    KillApplied,
    KillHeartbeat,
    KillIgnored,
    KillRefused,
    KillResync,
    KillSeverity,
    KillStep,
    KillUnreadable,
    MalformedRefusal,
    OtherEnvironmentRefusal,
    PollApplied,
    PollDeltaDiscarded,
    PollNoBundle,
    PollNotModified,
    PollRefused,
    PollRejected,
    PollSdkTooOld,
    PollStale,
    PollStep,
    PollUnreachable,
    Refusal,
    UnreadableDiskRefusal,
    VerificationRefusal,
)
from triplecloud.sdk.delivery._sse import SseFrame, SseFrameDecoder
from triplecloud.sdk.delivery._state import (
    AcceptedAnswer,
    DeliveryState,
    FetchedKeys,
    PollAnswer,
    ReceivedKill,
    RefusedDelta,
    RefusedError,
    needs_keys,
)
from triplecloud.sdk.delivery._store import (
    BUNDLE_FILE,
    SIGNING_KEYS_FILE,
    BundleStore,
    IncompleteStoreError,
    UnreadableStoreError,
)
from triplecloud.sdk.verification import SigningKeyList, SigningKeyListError

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import TracebackType

    from triplecloud.agent_config.v1 import bundle_pb2

__all__ = [
    "APPLIED_KILLS_KEPT",
    "BUNDLE_FILE",
    "CONNECT_TIMEOUT_SECONDS",
    "DEFAULT_POLL_INTERVAL_SECONDS",
    "KILL_STREAM_HEARTBEAT_INTERVAL_SECONDS",
    "KILL_STREAM_IDLE_TIMEOUT_SECONDS",
    "KILL_STREAM_MAX_RECONNECT_DELAY_SECONDS",
    "KILL_STREAM_RECONNECT_DELAY_SECONDS",
    "POLL_JITTER_FRACTION",
    "REQUEST_TIMEOUT_SECONDS",
    "SDK_NAME",
    "SIGNING_KEYS_FILE",
    "AppliedKill",
    "BackgroundTask",
    "BundleDelivery",
    "BundleOlderThanKillRefusal",
    "BundleOrigin",
    "DeliveryForm",
    "DeliveryOptions",
    "DeliveryStatus",
    "DeltaBaseRefusal",
    "DeltaRefusal",
    "HeldBundle",
    "IncompleteDiskRefusal",
    "InvalidSnapshotRefusal",
    "KeyFetch",
    "KeysFetched",
    "KeysMalformed",
    "KeysNotModified",
    "KeysRejected",
    "KeysUnreachable",
    "KillApplied",
    "KillHeartbeat",
    "KillIgnored",
    "KillRefused",
    "KillResync",
    "KillSeverity",
    "KillStep",
    "KillUnreadable",
    "MalformedRefusal",
    "OtherEnvironmentRefusal",
    "PollApplied",
    "PollDeltaDiscarded",
    "PollNoBundle",
    "PollNotModified",
    "PollRefused",
    "PollRejected",
    "PollSdkTooOld",
    "PollStale",
    "PollStep",
    "PollUnreachable",
    "Refusal",
    "UnreadableDiskRefusal",
    "VerificationRefusal",
]

_PROTOBUF = "application/x-protobuf"
_OK = 200
_NOT_MODIFIED = 304
_FIRST_SERVER_ERROR = 500
_NANOS_PER_SECOND = 1_000_000_000
_JITTER_DRAW_BITS = 32
_JITTER_DRAW_MAX = (1 << _JITTER_DRAW_BITS) - 1


def _jitter(interval_seconds: float) -> float:
    """`interval_seconds` moved by a random share of at most `POLL_JITTER_FRACTION` either way."""
    draw = secrets.randbits(_JITTER_DRAW_BITS) / _JITTER_DRAW_MAX
    return interval_seconds * (1.0 + (2.0 * draw - 1.0) * POLL_JITTER_FRACTION)


def _poll_interval_seconds(response: delivery_pb2.PollResponse) -> float | None:
    """The poll interval an answer names; `None` for none, or for a negative one."""
    if not response.HasField("poll_interval"):
        return None
    interval = response.poll_interval
    nanoseconds = int(interval.seconds) * _NANOS_PER_SECOND + int(interval.nanos)
    return nanoseconds / _NANOS_PER_SECOND if nanoseconds >= 0 else None


class BackgroundTask:
    """A loop delivery runs on a daemon thread until `stop` is called."""

    def __init__(
        self,
        name: str,
        run: Callable[[threading.Event], None],
        interrupt: Callable[[], None] | None = None,
    ) -> None:
        """Start `run` on a thread named `name`; `run` returns once the event it is given is set.
        `interrupt` wakes `run` from a blocking wait the event does not end.
        """
        self._stopped = threading.Event()
        self._interrupt = interrupt
        self._thread = threading.Thread(target=run, args=(self._stopped,), name=name, daemon=True)
        self._thread.start()

    @property
    def is_running(self) -> bool:
        """Whether the loop still runs."""
        return self._thread.is_alive()

    def stop(self, timeout_seconds: float | None = None) -> None:
        """Ask the loop to end and wait up to `timeout_seconds` (forever with `None`) for it."""
        self._stopped.set()
        if self._interrupt is not None:
            self._interrupt()
        self._thread.join(timeout_seconds)


class BundleDelivery:
    """The delivery of one environment's bundles to this replica. Thread-safe; get one from
    `BundleDelivery.start`.
    """

    def __init__(self, options: DeliveryOptions) -> None:
        """Use `BundleDelivery.start`, which also loads the stored bundle and polls once."""
        self._options = options
        self._http = httpx.Client(
            timeout=httpx.Timeout(REQUEST_TIMEOUT_SECONDS, connect=CONNECT_TIMEOUT_SECONDS)
        )
        self._state_lock = threading.Lock()
        self._state = DeliveryState()
        # Published copies of the state, read without a lock on every LLM call. The critical
        # kill is published after the bundle, so a reader that sees a kill reads a bundle at
        # least as new as the kill's.
        self._held: HeldBundle | None = None
        self._last_critical_kill: int | None = None
        self._status_changed = threading.Condition()
        self._status = DeliveryStatus()
        # Held across a write, so writes do not interleave and each stores what the state holds
        # once it is taken.
        self._store_lock = threading.Lock()
        self._store = BundleStore(options.state_dir) if options.state_dir is not None else None

    @classmethod
    def start(cls, options: DeliveryOptions) -> BundleDelivery:
        """Start delivery: hold the state directory's bundle if it passes acceptance, then fetch
        the keys, then poll once. An unreachable service or a refused directory is recorded in
        the status and does not fail the start: the replica serves the directory's bundle, or
        code defaults until a poll brings one.
        """
        delivery = cls(options)
        delivery._load_stored_bundle()
        delivery._fetch_signing_keys()
        delivery.poll()
        return delivery

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        """Close the HTTP client of polls and key requests. Stop the background tasks first."""
        self._http.close()

    @property
    def held(self) -> HeldBundle | None:
        """The held bundle; `None` in safe mode. A lock-free read, meant for every LLM call."""
        return self._held

    @property
    def last_critical_kill(self) -> int | None:
        """The serial of the last critical kill applied; `None` before the first. A lock-free
        read, meant for every LLM call: a trace that saw another value at its start drops what
        the kill targets by reading `held` again, which is at least as new as the kill's bundle.
        """
        return self._last_critical_kill

    @property
    def applied_kills(self) -> list[AppliedKill]:
        """The kills applied, oldest first, at most `APPLIED_KILLS_KEPT`: a kill that a poll
        brought before the stream did is not among them.
        """
        with self._state_lock:
            return self._state.applied_kills

    @property
    def options(self) -> DeliveryOptions:
        """The options delivery runs with."""
        return self._options

    @property
    def status(self) -> DeliveryStatus:
        """The current status."""
        with self._status_changed:
            return self._status

    def wait_for_status(
        self, predicate: Callable[[DeliveryStatus], bool], timeout_seconds: float
    ) -> DeliveryStatus | None:
        """The first status `predicate` accepts, the current one included, waiting up to
        `timeout_seconds` for it; `None` when none came in time.
        """
        with self._status_changed:
            if self._status_changed.wait_for(lambda: predicate(self._status), timeout_seconds):
                return self._status
            return None

    def poll(self) -> PollStep:
        """Poll once; after a discarded delta, poll once more with an empty `ETag`. The step of
        the last poll.
        """
        step = self._poll_once()
        if isinstance(step, PollDeltaDiscarded):
            return self._poll_once()
        return step

    def spawn_poll_loop(self) -> BackgroundTask:
        """Poll at the interval the last answer named, moved at random by
        `POLL_JITTER_FRACTION`, until the task is stopped. The first wait comes before the first
        poll: `start` already polled.
        """

        def run(stopped: threading.Event) -> None:
            while not stopped.wait(_jitter(self.status.poll_interval_seconds)):
                self.poll()

        return BackgroundTask("triplecloud-poll", run)

    def spawn_kill_stream(self) -> BackgroundTask:
        """Follow the environment's kill stream until the task is stopped:
        `GET /sdk/v1/environments/{environment}/kills` with `Last-Event-ID` = the kill cursor.

        A kill above the cursor whose bundle passes acceptance is applied: its bundle replaces the
        held one when newer, and the kill is recorded with its severity. A `resync` event, an
        unreadable frame and a refused kill make the replica poll at once. A connection that
        sends nothing for `DeliveryOptions.kill_stream_idle_timeout_seconds` is dropped and
        opened again. After a connection that opened, the next one waits the reconnect delay;
        after each one that did not, the wait doubles, up to
        `KILL_STREAM_MAX_RECONNECT_DELAY_SECONDS`. Every wait is jittered.
        """
        stream = _KillStream(self)
        return BackgroundTask("triplecloud-kill-stream", stream.follow, stream.interrupt)

    def _update_status(self, **changes: object) -> None:
        with self._status_changed:
            self._status = dataclasses.replace(self._status, **changes)  # type: ignore[arg-type]
            self._status_changed.notify_all()

    def _publish(self) -> None:
        """Show the state's held bundle and kills to readers; called with the state lock held."""
        state = self._state
        held = state.held
        self._held = held
        self._last_critical_kill = state.last_critical_kill
        self._update_status(
            serial=held.serial if held is not None else None,
            origin=held.origin if held is not None else None,
            applied_at=held.applied_at if held is not None else None,
            expires_at=held.bundle.expires_at if held is not None else None,
            kill_cursor=state.kill_cursor,
            last_critical_kill=state.last_critical_kill,
        )

    def _read_kill_cursor(self) -> int | None:
        with self._state_lock:
            return self._state.kill_cursor

    def _url(self, path: str) -> str:
        return f"{self._options.base_url}{path}"

    def _authorization(self) -> dict[str, str]:
        return {"authorization": f"Bearer {self._options.sdk_key}"}

    def _load_stored_bundle(self) -> None:
        """Unlike a polled candidate, an unknown key fetches no keys: the stored list is the one
        the stored bundle was accepted with.
        """
        if self._store is None:
            return
        refusal: Refusal | None = None
        try:
            with self._store_lock:
                stored = self._store.load()
        except IncompleteStoreError:
            refusal = IncompleteDiskRefusal()
        except UnreadableStoreError:
            refusal = UnreadableDiskRefusal()
        else:
            if stored is None:
                return
            with self._state_lock:
                try:
                    self._state.take_stored(stored.bundle, stored.signing_keys, self._options)
                except RefusedError as error:
                    refusal = error.refusal
                self._publish()
        if refusal is not None:
            self._update_status(disk_refusal=refusal)

    def _persist(self) -> None:
        """Write the key list, then the bundle, both as the state holds them once the store's
        lock is taken, so the keys of a stored bundle always reach the disk first.
        """
        if self._store is None:
            return
        with self._store_lock:
            with self._state_lock:
                files = self._state.files_to_store()
            if files.signing_keys is not None:
                try:
                    self._store.write_signing_keys(files.signing_keys)
                except OSError:
                    # A stored bundle whose key is not stored would be refused at the next start.
                    return
            if files.bundle is not None:
                # A failed write leaves the previous good bundle on disk, which still starts a
                # replica.
                try:
                    self._store.write_bundle(files.bundle)
                except OSError:
                    return

    def _poll_once(self) -> PollStep:
        poll_interval_seconds: float | None = None
        answer: PollAnswer
        response = self._send_poll()
        if isinstance(response, delivery_pb2.PollResponse):
            poll_interval_seconds = _poll_interval_seconds(response)
            answer = self._resolve_poll_response(response)
        else:
            answer = response
        with self._state_lock:
            step = self._state.take_poll_answer(answer)
            self._publish()
        now = self._options.now()
        if poll_interval_seconds is None:
            self._update_status(last_poll=step, last_poll_at=now)
        else:
            self._update_status(
                last_poll=step, last_poll_at=now, poll_interval_seconds=poll_interval_seconds
            )
        if isinstance(step, PollApplied):
            self._persist()
        return step

    def _send_poll(self) -> delivery_pb2.PollResponse | PollStep:
        """The service's answer to a poll, or the step of a poll it did not answer with one."""
        with self._state_lock:
            request = self._state.poll_request(self._options)
        try:
            response = self._http.post(
                self._url("/sdk/v1/poll"),
                headers={**self._authorization(), "content-type": _PROTOBUF},
                content=request.SerializeToString(),
            )
        except httpx.HTTPError:
            return PollUnreachable()
        if response.status_code >= _FIRST_SERVER_ERROR:
            return PollUnreachable()
        if response.status_code != _OK:
            return PollRejected(response.status_code)
        try:
            return delivery_pb2.PollResponse.FromString(response.content)
        except DecodeError:
            return PollRefused(MalformedRefusal())

    def _resolve_poll_response(self, response: delivery_pb2.PollResponse) -> PollAnswer:
        outcome = response.WhichOneof("outcome")
        if outcome == "not_modified":
            return PollNotModified()
        if outcome == "no_bundle":
            return PollNoBundle()
        if outcome == "sdk_too_old":
            return PollSdkTooOld(response.sdk_too_old.required_sdk_feature_level)
        if outcome == "full":
            return self._resolve_full(response.full)
        if outcome == "delta":
            return self._resolve_delta(response.delta)
        return PollRefused(MalformedRefusal())

    def _resolve_full(self, full: delivery_pb2.FullBundle) -> PollAnswer:
        if not full.HasField("bundle"):
            return PollRefused(MalformedRefusal())
        try:
            bundle = self._accept_bundle(full.bundle, BundleOrigin.POLL)
        except RefusedError as error:
            return PollRefused(error.refusal)
        return AcceptedAnswer(bundle, full.etag, DeliveryForm.FULL)

    def _resolve_delta(self, delta: delivery_pb2.DeltaBundle) -> PollAnswer:
        if not delta.HasField("delta"):
            return RefusedDelta(MalformedRefusal())
        try:
            with self._state_lock:
                envelope = self._state.rebuild_from_delta(delta.delta)
            bundle = self._accept_bundle(envelope, BundleOrigin.POLL)
        except RefusedError as error:
            return RefusedDelta(error.refusal)
        return AcceptedAnswer(bundle, delta.etag, DeliveryForm.DELTA)

    def _accept_bundle(self, envelope: bundle_pb2.SignedBundle, origin: BundleOrigin) -> HeldBundle:
        """Accept `envelope`; a key the held list lacks makes the replica fetch the keys once,
        with `If-None-Match`, and judge it again.

        Raises:
            RefusedError: a rule refused it.

        """
        try:
            with self._state_lock:
                return self._state.accept(envelope, self._options, origin)
        except RefusedError as error:
            if not needs_keys(error.refusal):
                raise
        self._fetch_signing_keys()
        with self._state_lock:
            return self._state.accept(envelope, self._options, origin)

    def _fetch_signing_keys(self) -> KeyFetch:
        with self._state_lock:
            etag = self._state.signing_keys_etag
        headers = self._authorization()
        if etag is not None:
            headers["if-none-match"] = etag
        try:
            response = self._http.get(self._url("/sdk/v1/signing-keys"), headers=headers)
            outcome = self._read_signing_keys(response)
        except httpx.HTTPError:
            outcome = KeysUnreachable()
        with self._state_lock:
            fetch = self._state.take_key_fetch(outcome)
        if isinstance(fetch, KeysFetched):
            self._persist()
        return fetch

    @staticmethod
    def _read_signing_keys(response: httpx.Response) -> FetchedKeys | KeyFetch:
        """The key list of a signing key answer, or the outcome of one that carries none."""
        if response.status_code == _NOT_MODIFIED:
            return KeysNotModified()
        if response.status_code >= _FIRST_SERVER_ERROR:
            return KeysUnreachable()
        if response.status_code != _OK:
            return KeysRejected(response.status_code)
        body = response.content
        try:
            keys = SigningKeyList.from_json(body)
        except SigningKeyListError:
            return KeysMalformed()
        return FetchedKeys(keys, body, response.headers.get("etag"))

    def _handle_kill_frame(self, frame: SseFrame) -> KillStep:
        """Apply one frame by the kill frame rules. A swap is written to the state directory; a
        resync, an unreadable frame and a refused kill make the runtime poll.
        """
        step: KillStep
        if frame.is_comment:
            step = KillHeartbeat()
        elif frame.event == "kill":
            step = self._take_kill_frame(frame)
        elif frame.event == "resync":
            step = KillResync()
        else:
            step = KillUnreadable()
        if isinstance(step, KillApplied) and step.has_swapped:
            self._persist()
        elif isinstance(step, KillResync | KillUnreadable | KillRefused):
            self.poll()
        if not isinstance(step, KillHeartbeat):
            self._update_status(last_kill=step)
        return step

    def _take_kill_frame(self, frame: SseFrame) -> KillStep:
        """Apply a `kill` frame: read it, then the cursor rule, then acceptance, so a kill
        already brought is ignored without judging its bundle.
        """
        received = ReceivedKill.from_frame(frame)
        if received is None:
            return KillUnreadable()
        kill, envelope = received
        with self._state_lock:
            ignored = self._state.ignored_kill(kill.serial)
        if ignored is not None:
            return ignored
        try:
            accepted = self._accept_bundle(envelope, BundleOrigin.KILL)
        except RefusedError as error:
            return KillRefused(kill.serial, error.refusal)
        now = self._options.now()
        with self._state_lock:
            step = self._state.take_kill(kill, accepted, now)
            self._publish()
        return step


class _KillStream:
    """The connection a runtime keeps open to the delivery service for kills.

    A runtime must detect a silent stream. A connection that a proxy, a NAT or a failover dropped
    without closing stays open on the client and delivers nothing: no kill arrives until the next
    poll, and that poll moves the kill cursor past the kills it brought, so their severities are
    lost. The service sends a heartbeat comment on an idle stream, so a connection silent for the
    idle timeout is taken for lost and replaced.
    """

    def __init__(self, delivery: BundleDelivery) -> None:
        self._delivery = delivery
        idle_timeout_seconds = delivery.options.kill_stream_idle_timeout_seconds
        # No request timeout: the stream stays open for as long as it keeps sending. Each read
        # is bounded, and so is the response head: a connection can fall silent before it too.
        self._http = httpx.Client(
            timeout=httpx.Timeout(
                idle_timeout_seconds,
                connect=min(CONNECT_TIMEOUT_SECONDS, idle_timeout_seconds),
            )
        )
        self._response_lock = threading.Lock()
        self._response: httpx.Response | None = None

    def follow(self, stopped: threading.Event) -> None:
        """Follow the stream until `stopped` is set."""
        options = self._delivery.options
        first_delay = options.kill_stream_reconnect_delay_seconds
        longest_delay = max(KILL_STREAM_MAX_RECONNECT_DELAY_SECONDS, first_delay)
        delay = first_delay
        try:
            while not stopped.is_set():
                was_open = self._read_stream(stopped)
                self._delivery._update_status(is_kill_stream_open=False)  # noqa: SLF001
                if was_open:
                    delay = first_delay
                if stopped.wait(_jitter(delay)):
                    return
                if not was_open:
                    delay = min(delay * 2, longest_delay)
        finally:
            self._http.close()

    def interrupt(self) -> None:
        """End the connection in flight, so `follow` sees the stop at once."""
        with self._response_lock:
            response = self._response
        if response is None:
            return
        # Closing the response from this thread waits for the read in flight; shutting the
        # socket down ends that read at once.
        network_stream = response.extensions.get("network_stream")
        connection = network_stream.get_extra_info("socket") if network_stream is not None else None
        if isinstance(connection, socket.socket):
            with contextlib.suppress(OSError):
                connection.shutdown(socket.SHUT_RDWR)

    def _read_stream(self, stopped: threading.Event) -> bool:
        """Open one connection with `Last-Event-ID` = the kill cursor (none when it is `None`),
        and apply its frames until it ends, fails or falls silent. Whether it opened.
        """
        delivery = self._delivery
        options = delivery.options
        cursor = delivery._read_kill_cursor()  # noqa: SLF001
        headers = {
            "authorization": f"Bearer {options.sdk_key}",
            "accept": "text/event-stream",
        }
        if cursor is not None:
            headers["last-event-id"] = str(cursor)
        url = f"{options.base_url}/sdk/v1/environments/{options.environment}/kills"
        was_open = False
        try:
            with self._http.stream("GET", url, headers=headers) as response:
                if response.status_code != _OK:
                    return False
                was_open = True
                with self._response_lock:
                    self._response = response
                delivery._update_status(is_kill_stream_open=True)  # noqa: SLF001
                self._read_frames(response, stopped)
        # A silent or dropped connection ends in a transport error, and one `interrupt` closed
        # under a read in a stream error.
        except (httpx.HTTPError, httpx.StreamError):
            pass
        finally:
            with self._response_lock:
                self._response = None
        return was_open

    def _read_frames(self, response: httpx.Response, stopped: threading.Event) -> None:
        decoder = SseFrameDecoder()
        for chunk in response.iter_bytes():
            for frame in decoder.push(chunk):
                if stopped.is_set():
                    return
                self._delivery._handle_kill_frame(frame)  # noqa: SLF001
