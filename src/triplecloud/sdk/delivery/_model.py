"""The values delivery deals in: its options, the bundle it holds, and what each poll, key
request and kill frame did.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING

from triplecloud.evaluator import IMPLEMENTED_FEATURE_LEVEL

if TYPE_CHECKING:
    from collections.abc import Callable

    from triplecloud.agent_config.v1 import delivery_pb2
    from triplecloud.evaluator import Snapshot
    from triplecloud.sdk.delta import BundleDeltaError
    from triplecloud.sdk.verification import BundleVerificationError, VerifiedBundle

DEFAULT_POLL_INTERVAL_SECONDS = 30.0
"""The poll interval until an answer or a bundle names one, the control plane's default."""
POLL_JITTER_FRACTION = 0.1
"""The share of the poll interval by which each wait is moved at random, either way, so replicas
started together do not poll together."""
REQUEST_TIMEOUT_SECONDS = 10.0
"""The longest a poll or a key request may take, connection included; never applied to the kill
stream."""
CONNECT_TIMEOUT_SECONDS = 5.0
"""The longest a connection to the delivery service may take to open."""
KILL_STREAM_HEARTBEAT_INTERVAL_SECONDS = 15.0
"""How often the delivery service sends a heartbeat comment on an idle kill stream."""
KILL_STREAM_IDLE_TIMEOUT_SECONDS = KILL_STREAM_HEARTBEAT_INTERVAL_SECONDS * 3
"""How long a kill stream connection may send nothing before the replica takes it for lost: a
multiple of `KILL_STREAM_HEARTBEAT_INTERVAL_SECONDS`, so a late heartbeat does not end a live
connection."""
KILL_STREAM_RECONNECT_DELAY_SECONDS = 0.5
"""How long the kill stream waits before it connects again after a connection that opened, and
before the first retry of one that did not."""
KILL_STREAM_MAX_RECONNECT_DELAY_SECONDS = 30.0
"""The longest the kill stream waits between connections that do not open; each failure doubles
the wait up to it."""
APPLIED_KILLS_KEPT = 256
"""How many applied kills the replica remembers; older ones are dropped."""
SDK_NAME = "triplecloud-sdk-python"
"""The `sdk_name` every poll reports."""

_SDK_VERSION = metadata.version("triplecloud-sdk")


def _read_wall_clock() -> datetime:
    return datetime.now(timezone.utc)


@dataclass(frozen=True)
class DeliveryOptions:
    """Where a replica reaches the delivery service, and what it is.

    A replica of `environment` in `workspace_id`, polling the delivery service at `base_url` with
    `sdk_key`. `workspace_id` is the id every accepted bundle must name, as the control plane
    spells it.
    """

    base_url: str
    sdk_key: str = field(repr=False)
    workspace_id: str
    environment: str
    state_dir: Path | None = None
    """Keep the last good bundle and its keys here, and start from them; `None` keeps none."""
    clock: Callable[[], datetime] = _read_wall_clock
    """Judge expiry and key validity at this clock: an aware UTC instant. The wall clock unless
    a test names another."""
    kill_stream_idle_timeout_seconds: float = KILL_STREAM_IDLE_TIMEOUT_SECONDS
    """Take a kill stream connection that sends nothing for this long for lost. Meant for tests
    and for networks whose proxies cut idle streams sooner than the default allows."""
    kill_stream_reconnect_delay_seconds: float = KILL_STREAM_RECONNECT_DELAY_SECONDS
    """Wait this long before the next kill stream connection."""
    sdk_name: str = SDK_NAME
    """The SDK name every poll reports; an adapter names itself here."""
    sdk_version: str = _SDK_VERSION
    """The SDK version every poll reports."""
    sdk_feature_level: int = IMPLEMENTED_FEATURE_LEVEL

    def __post_init__(self) -> None:
        """The base URL loses its trailing slashes; a `state_dir` given as text becomes a path."""
        object.__setattr__(self, "base_url", self.base_url.rstrip("/"))
        if self.state_dir is not None:
            object.__setattr__(self, "state_dir", Path(self.state_dir))

    def now(self) -> datetime:
        """The instant the options judge by now."""
        return self.clock()


class BundleOrigin(enum.Enum):
    """Where a held bundle came from."""

    POLL = "poll"
    """A poll answer."""
    DISK = "disk"
    """The state directory, at start."""
    KILL = "kill"
    """A kill event."""


class DeliveryForm(enum.Enum):
    """How a poll delivered a bundle."""

    FULL = "full"
    """The whole signed bundle."""
    DELTA = "delta"
    """A delta against the held bundle."""


class KillSeverity(enum.Enum):
    """How urgently a kill drops its item."""

    BEST_EFFORT = "best_effort"
    """Traces that start after the kill no longer see the item; traces in flight keep it."""
    CRITICAL = "critical"
    """Every trace, in flight or not, drops the item from its next LLM call, and a trace it
    interrupts is flagged `tc.killed`. An unspecified or unknown severity is critical."""


@dataclass(frozen=True)
class HeldBundle:
    """A bundle the replica holds: verified, read into a snapshot, and never changed once held."""

    bundle: VerifiedBundle
    """The verified bundle."""
    snapshot: Snapshot
    """The evaluator's snapshot of the bundle's payload."""
    origin: BundleOrigin
    """Where the bundle came from."""
    applied_at: datetime
    """When the replica took the bundle."""

    @property
    def serial(self) -> int:
        """The bundle's serial."""
        return self.bundle.serial


@dataclass(frozen=True)
class AppliedKill:
    """A kill the replica applied."""

    serial: int
    """The kill's serial, its event id."""
    severity: KillSeverity
    """How urgently it drops its item."""
    target: delivery_pb2.KillTarget
    """The item it drops."""
    has_swapped: bool
    """Whether the kill's bundle replaced the held one; `False` when the held bundle was already
    at least as new."""
    applied_at: datetime
    """When the replica applied it."""


@dataclass(frozen=True)
class VerificationRefusal:
    """The verifier refused the bundle."""

    error: BundleVerificationError


@dataclass(frozen=True)
class OtherEnvironmentRefusal:
    """The bundle verifies but is of another environment."""


@dataclass(frozen=True)
class InvalidSnapshotRefusal:
    """The bundle verifies but the evaluator cannot read its payload; `reason` says why."""

    reason: str


@dataclass(frozen=True)
class MalformedRefusal:
    """The answer is not what the contract carries."""


@dataclass(frozen=True)
class DeltaBaseRefusal:
    """A delta whose base is not the held serial."""

    held: int | None
    """The serial held, if any."""
    base: int
    """The delta's base serial."""


@dataclass(frozen=True)
class DeltaRefusal:
    """A delta that does not apply to the held payload."""

    error: BundleDeltaError


@dataclass(frozen=True)
class IncompleteDiskRefusal:
    """Only one of the state directory's two files is present."""


@dataclass(frozen=True)
class UnreadableDiskRefusal:
    """A file of the state directory cannot be read or does not decode."""


@dataclass(frozen=True)
class BundleOlderThanKillRefusal:
    """A kill's bundle is older than the kill."""


Refusal = (
    VerificationRefusal
    | OtherEnvironmentRefusal
    | InvalidSnapshotRefusal
    | MalformedRefusal
    | DeltaBaseRefusal
    | DeltaRefusal
    | IncompleteDiskRefusal
    | UnreadableDiskRefusal
    | BundleOlderThanKillRefusal
)
"""Why a candidate bundle was not taken. A refused candidate changes nothing held."""


@dataclass(frozen=True)
class PollUnreachable:
    """No answer: a transport error or a `5xx`."""


@dataclass(frozen=True)
class PollRejected:
    """An answer other than `200` and `5xx`; `401` means the SDK key is unknown or revoked."""

    status: int


@dataclass(frozen=True)
class PollNotModified:
    """The held bundle is current."""


@dataclass(frozen=True)
class PollNoBundle:
    """The environment has no signed bundle yet."""


@dataclass(frozen=True)
class PollSdkTooOld:
    """The current bundle needs a higher SDK feature level; the held bundle stays."""

    required_level: int


@dataclass(frozen=True)
class PollApplied:
    """A bundle was accepted and is held."""

    serial: int
    delivery: DeliveryForm


@dataclass(frozen=True)
class PollStale:
    """A verified bundle older than the held one; nothing changed."""

    held: int
    offered: int


@dataclass(frozen=True)
class PollRefused:
    """A full bundle was refused, or the answer is a `200` that does not carry one as the
    contract says.
    """

    refusal: Refusal


@dataclass(frozen=True)
class PollDeltaDiscarded:
    """A delta was refused; the held `ETag` was cleared so the next poll asks for the whole
    bundle.
    """

    refusal: Refusal


PollStep = (
    PollUnreachable
    | PollRejected
    | PollNotModified
    | PollNoBundle
    | PollSdkTooOld
    | PollApplied
    | PollStale
    | PollRefused
    | PollDeltaDiscarded
)
"""What one poll did."""


@dataclass(frozen=True)
class KeysFetched:
    """A `200` with a key list, which replaced the held keys."""


@dataclass(frozen=True)
class KeysNotModified:
    """A `304`: the held keys are current."""


@dataclass(frozen=True)
class KeysUnreachable:
    """No answer: a transport error or a `5xx`."""


@dataclass(frozen=True)
class KeysRejected:
    """An answer other than `200`, `304` and `5xx`."""

    status: int


@dataclass(frozen=True)
class KeysMalformed:
    """A `200` whose body is not a key list; the held keys stay."""


KeyFetch = KeysFetched | KeysNotModified | KeysUnreachable | KeysRejected | KeysMalformed
"""What one signing key request did."""


@dataclass(frozen=True)
class KillHeartbeat:
    """A comment, which the service sends on an idle stream."""


@dataclass(frozen=True)
class KillResync:
    """The stream could not say what the replica missed; the replica polled."""


@dataclass(frozen=True)
class KillUnreadable:
    """A frame that is not a kill the contract carries; the replica polled."""


@dataclass(frozen=True)
class KillIgnored:
    """A kill at or below the kill cursor: a poll or an earlier kill already brought it."""

    serial: int
    cursor: int
    """The kill cursor it did not exceed."""


@dataclass(frozen=True)
class KillApplied:
    """A kill that was applied and recorded."""

    serial: int
    has_swapped: bool
    """Whether its bundle replaced the held one."""


@dataclass(frozen=True)
class KillRefused:
    """A kill whose bundle was refused; nothing was recorded and the replica polled."""

    serial: int
    refusal: Refusal


KillStep = KillHeartbeat | KillResync | KillUnreadable | KillIgnored | KillApplied | KillRefused
"""What one kill stream frame did."""


@dataclass(frozen=True)
class DeliveryStatus:
    """What a replica can tell its operator about its bundle: what it serves, and how the last
    poll went. Exposed so a customer can wire it into a health check.
    """

    serial: int | None = None
    """The serial of the held bundle; `None` in safe mode."""
    origin: BundleOrigin | None = None
    """Where the held bundle came from."""
    applied_at: datetime | None = None
    """When the held bundle was taken."""
    expires_at: datetime | None = None
    """When the held bundle's signature expires."""
    last_poll: PollStep | None = None
    """The step of the last poll, `None` before the first."""
    last_poll_at: datetime | None = None
    """When the last poll ended."""
    poll_interval_seconds: float = DEFAULT_POLL_INTERVAL_SECONDS
    """The interval the poll loop waits, before jitter."""
    disk_refusal: Refusal | None = None
    """Why the state directory's bundle was not held at start."""
    kill_cursor: int | None = None
    """The serial a kill must exceed to be applied, and the kill stream's `Last-Event-ID`."""
    last_kill: KillStep | None = None
    """The step of the last kill stream frame other than a heartbeat."""
    last_critical_kill: int | None = None
    """The serial of the last critical kill applied."""
    is_kill_stream_open: bool = False
    """Whether the kill stream is connected."""

    @property
    def is_safe_mode(self) -> bool:
        """Whether no bundle was ever held: every parameter serves its code default."""
        return self.serial is None

    def is_expired_at(self, at: datetime) -> bool:
        """Whether the held bundle's signature has expired at `at`. An expired bundle is still
        served, since nothing better is held, but the replica is degraded until a poll succeeds.
        """
        return self.expires_at is not None and at >= self.expires_at
