"""What a runtime holds of its environment's bundles, and the rules by which a candidate bundle,
a poll answer or a kill changes it. No I/O: the driver fetches and stores.
"""

from __future__ import annotations

import base64
from collections import deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

from google.protobuf.message import DecodeError

from triplecloud.agent_config.v1 import bundle_pb2, delivery_pb2
from triplecloud.evaluator import Snapshot, SnapshotError
from triplecloud.sdk.delivery._model import (
    APPLIED_KILLS_KEPT,
    AppliedKill,
    BundleOlderThanKillRefusal,
    BundleOrigin,
    DeliveryForm,
    DeliveryOptions,
    DeltaBaseRefusal,
    DeltaRefusal,
    HeldBundle,
    InvalidSnapshotRefusal,
    KeyFetch,
    KeysFetched,
    KillApplied,
    KillIgnored,
    KillRefused,
    KillSeverity,
    KillStep,
    OtherEnvironmentRefusal,
    PollApplied,
    PollDeltaDiscarded,
    PollStale,
    PollStep,
    Refusal,
    UnreadableDiskRefusal,
    VerificationRefusal,
)
from triplecloud.sdk.delta import BundleDeltaError, apply_bundle_delta
from triplecloud.sdk.verification import (
    BundleVerificationError,
    SigningKeyList,
    SigningKeyListError,
    UnknownKeyError,
    verify_bundle,
)

if TYPE_CHECKING:
    from datetime import datetime

    from triplecloud.sdk.delivery._sse import SseFrame


class RefusedError(Exception):
    """A candidate bundle the acceptance rules refused; carries the refusal."""

    def __init__(self, refusal: Refusal) -> None:
        """The refusal `refusal`."""
        super().__init__(refusal)
        self.refusal = refusal


@dataclass(frozen=True)
class AcceptedAnswer:
    """An accepted bundle a poll offered with `etag`."""

    bundle: HeldBundle
    etag: str
    delivery: DeliveryForm


@dataclass(frozen=True)
class RefusedDelta:
    """A delta that was refused, which is discarded."""

    refusal: Refusal


PollAnswer = PollStep | AcceptedAnswer | RefusedDelta
"""A poll answer resolved against the held bundle and keys, which the state has not taken yet:
the step of an answer that offers no bundle to hold or whose full bundle was refused, an accepted
bundle, or a refused delta."""


@dataclass(frozen=True)
class FetchedKeys:
    """A signing key list the service answered with, the body it came in, and its `ETag`."""

    keys: SigningKeyList
    body: bytes
    etag: str | None


@dataclass(frozen=True)
class ReceivedKill:
    """A kill read off the stream, before its bundle is judged."""

    serial: int
    severity: KillSeverity
    target: delivery_pb2.KillTarget

    @classmethod
    def from_frame(cls, frame: SseFrame) -> tuple[ReceivedKill, bundle_pb2.SignedBundle] | None:
        """The kill of a `kill` frame and the bundle it carries; `None` when the id is not a
        serial, or the data is not the base64 of a `KillCommand` with a target and a bundle.
        """
        serial = _serial_of_event_id(frame.id) if frame.id is not None else None
        if serial is None:
            return None
        try:
            command_bytes = base64.b64decode(frame.data, validate=True)
        except ValueError:
            return None
        # Canonical base64 only, as the reference decoder reads it: padded, no stray bits.
        if base64.b64encode(command_bytes).decode("ascii") != frame.data:
            return None
        try:
            command = delivery_pb2.KillCommand.FromString(command_bytes)
        except DecodeError:
            return None
        if not command.HasField("target") or not command.HasField("bundle"):
            return None
        # The wire treats an unspecified severity as critical; a severity this runtime does not
        # know is dropped no less urgently.
        severity = (
            KillSeverity.BEST_EFFORT
            if command.severity == delivery_pb2.KILL_SEVERITY_BEST_EFFORT
            else KillSeverity.CRITICAL
        )
        return cls(serial, severity, command.target), command.bundle


_U64_MAX = 2**64 - 1


def _serial_of_event_id(text: str) -> int | None:
    """The serial an event id spells: ASCII digits only, not zero, and within 64 bits."""
    if not text or not text.isascii() or not text.isdigit():
        return None
    serial = int(text)
    return serial if 0 < serial <= _U64_MAX else None


@dataclass(frozen=True)
class FilesToStore:
    """What the state directory is to hold, read from the state at one instant."""

    signing_keys: bytes | None
    """The body of the last key list; `None` when none was taken, or when it lacks the key of
    the held bundle, which a restart could then not verify."""
    bundle: bytes | None
    """The encoded envelope of the held bundle."""


def _accept_with_keys(
    envelope: bundle_pb2.SignedBundle,
    keys: SigningKeyList,
    options: DeliveryOptions,
    origin: BundleOrigin,
) -> HeldBundle:
    """Accept `envelope` by the runtime's rules, in order: it verifies against `keys` at the
    options' clock and SDK feature level, it is of the options' environment, and the evaluator
    reads its payload into a snapshot.

    Raises:
        RefusedError: a rule refused it.

    """
    now = options.now()
    try:
        bundle = verify_bundle(envelope, options.workspace_id, keys, now, options.sdk_feature_level)
    except BundleVerificationError as error:
        raise RefusedError(VerificationRefusal(error)) from error
    if bundle.payload.environment != options.environment:
        raise RefusedError(OtherEnvironmentRefusal())
    try:
        snapshot = Snapshot.from_payload(bundle.payload_bytes)
    except SnapshotError as error:
        raise RefusedError(InvalidSnapshotRefusal(str(error) or type(error).__name__)) from error
    return HeldBundle(bundle, snapshot, origin, now)


def needs_keys(refusal: Refusal) -> bool:
    """Whether `refusal` is one a fresh key list could lift."""
    return isinstance(refusal, VerificationRefusal) and isinstance(refusal.error, UnknownKeyError)


class DeliveryState:
    """The held bundle, the `ETag` the next poll sends, the keys bundles are verified with, and
    the serials the kill cursor is made of. Not thread-safe: the driver locks it.
    """

    def __init__(self) -> None:
        """Nothing held."""
        self.held: HeldBundle | None = None
        self._etag: str | None = None
        self._last_applied_kill: int | None = None
        self._last_polled_serial: int | None = None
        self._applied_kills: deque[AppliedKill] = deque(maxlen=APPLIED_KILLS_KEPT)
        self.last_critical_kill: int | None = None
        self._keys = SigningKeyList()
        # The body of the last `200` key list, which the state directory stores as served.
        self._signing_keys_body: bytes | None = None
        self.signing_keys_etag: str | None = None

    @property
    def applied_kills(self) -> list[AppliedKill]:
        """The kills applied, oldest first, at most `APPLIED_KILLS_KEPT`."""
        return list(self._applied_kills)

    def take_key_fetch(self, outcome: FetchedKeys | KeyFetch) -> KeyFetch:
        """Take the outcome of a key request: a fetched list replaces the keys, any other outcome
        keeps them.
        """
        if not isinstance(outcome, FetchedKeys):
            return outcome
        self._keys = outcome.keys
        self._signing_keys_body = outcome.body
        self.signing_keys_etag = outcome.etag
        return KeysFetched()

    def take_poll_answer(self, answer: PollAnswer) -> PollStep:
        """Take a poll answer by the poll rules."""
        if isinstance(answer, AcceptedAnswer):
            return self._hold_polled(answer)
        if isinstance(answer, RefusedDelta):
            self._etag = None
            return PollDeltaDiscarded(answer.refusal)
        return answer

    def take_stored(self, bundle: bytes, signing_keys: bytes, options: DeliveryOptions) -> None:
        """Take what the state directory held at start: a bundle that passes acceptance with the
        stored keys is held with them; a refused one changes nothing.

        Raises:
            RefusedError: the files do not decode, or the bundle is refused.

        """
        try:
            envelope = bundle_pb2.SignedBundle.FromString(bundle)
            keys = SigningKeyList.from_json(signing_keys)
        except (DecodeError, SigningKeyListError) as error:
            raise RefusedError(UnreadableDiskRefusal()) from error
        held = _accept_with_keys(envelope, keys, options, BundleOrigin.DISK)
        self._keys = keys
        self._signing_keys_body = signing_keys
        self._last_polled_serial = held.serial
        self.held = held

    def files_to_store(self) -> FilesToStore:
        """What the state directory is to hold now."""
        held = self.held
        lacks_held_key = held is not None and self._keys.find(held.bundle.envelope.key_id) is None
        return FilesToStore(
            signing_keys=None if lacks_held_key else self._signing_keys_body,
            bundle=held.bundle.envelope.SerializeToString() if held is not None else None,
        )

    def poll_request(self, options: DeliveryOptions) -> delivery_pb2.PollRequest:
        """The poll the runtime sends: the held `ETag`, or empty when it has none."""
        return delivery_pb2.PollRequest(
            environment=options.environment,
            etag=self._etag or "",
            sdk_name=options.sdk_name,
            sdk_version=options.sdk_version,
            sdk_feature_level=options.sdk_feature_level,
        )

    def accept(
        self, envelope: bundle_pb2.SignedBundle, options: DeliveryOptions, origin: BundleOrigin
    ) -> HeldBundle:
        """Accept `envelope` against the held keys, arriving by `origin`. Changes nothing.

        Raises:
            RefusedError: a rule refused it.

        """
        return _accept_with_keys(envelope, self._keys, options, origin)

    def rebuild_from_delta(self, delta: delivery_pb2.BundleDelta) -> bundle_pb2.SignedBundle:
        """The envelope `delta` rebuilds from the held payload, unverified.

        Raises:
            RefusedError: the held serial is not the delta's base, or the delta does not apply.

        """
        held = self.held
        if held is None or held.serial != delta.base_serial:
            raise RefusedError(
                DeltaBaseRefusal(held.serial if held is not None else None, delta.base_serial)
            )
        try:
            return apply_bundle_delta(held.bundle.payload_bytes, delta)
        except BundleDeltaError as error:
            raise RefusedError(DeltaRefusal(error)) from error

    def _hold_polled(self, answer: AcceptedAnswer) -> PollStep:
        """Hold a bundle a poll brought, unless it is older than the held one: an equal serial is
        a re-sign and is taken.
        """
        held = self.held
        serial = answer.bundle.serial
        if held is not None and serial < held.serial:
            return PollStale(held.serial, serial)
        # A re-sign brings no change, so it leaves the kill cursor where it is (see
        # `kill_cursor`).
        if held is None or serial > held.serial:
            self._last_polled_serial = serial
        self.held = answer.bundle
        self._etag = answer.etag or None
        return PollApplied(serial, answer.delivery)

    @property
    def kill_cursor(self) -> int | None:
        """The higher of the last applied kill's serial and the serial of the last bundle that a
        poll brought as a change (above the held serial, or with nothing held) or the state
        directory gave at start; `None` when there is neither. The kill stream's
        `Last-Event-ID`.

        Kills that commit together carry the same latest bundle, so the held serial would drop
        every such kill after the first: the cursor counts kills, not bundles. For the same
        reason a polled re-sign of the held serial leaves the cursor: after a kill swap clears
        the `ETag`, the next poll brings that bundle back, and it must not pass the kills that
        share it.
        """
        serials = [
            serial
            for serial in (self._last_applied_kill, self._last_polled_serial)
            if serial is not None
        ]
        return max(serials, default=None)

    def ignored_kill(self, serial: int) -> KillIgnored | None:
        """The step of a kill at or below the kill cursor, which is ignored; `None` for one above
        it.
        """
        cursor = self.kill_cursor
        if cursor is None or serial > cursor:
            return None
        return KillIgnored(serial, cursor)

    def take_kill(self, kill: ReceivedKill, accepted: HeldBundle, now: datetime) -> KillStep:
        """Take a kill whose bundle passed acceptance. It is ignored at or below the kill cursor,
        which may have moved since the frame was read, and refused when its bundle is older than
        the kill. Otherwise it is recorded with its severity at `now`, and its bundle replaces the
        held one when it is newer, clearing the `ETag` so the next poll asks for the whole
        bundle.
        """
        ignored = self.ignored_kill(kill.serial)
        if ignored is not None:
            return ignored
        if accepted.serial < kill.serial:
            return KillRefused(kill.serial, BundleOlderThanKillRefusal())
        has_swapped = self.held is None or accepted.serial > self.held.serial
        if has_swapped:
            self.held = accepted
            self._etag = None
        self._last_applied_kill = kill.serial
        if kill.severity is KillSeverity.CRITICAL:
            self.last_critical_kill = kill.serial
        self._applied_kills.append(
            AppliedKill(kill.serial, kill.severity, kill.target, has_swapped, now)
        )
        return KillApplied(kill.serial, has_swapped)
