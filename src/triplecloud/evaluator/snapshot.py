"""A bundle payload read into memory, and the resolution of a config for a request.

The rule mirrors the control plane's `resolve_config`, except that lookup here never relies on
the order of the wire: configs and pins are keyed in maps.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from google.protobuf.message import DecodeError

from triplecloud.agent_config.v1 import bundle_pb2
from triplecloud.evaluator.document import ConfigDocument, DocumentError

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from triplecloud.evaluator.context import RequestContext
    from triplecloud.evaluator.evaluation import Decision
    from triplecloud.evaluator.ticket import TicketInput

IMPLEMENTED_FEATURE_LEVEL = 1
"""The SDK feature level this package implements, on the scale of the control plane's
`SdkFeatureLevel`. A bundle whose `min_sdk_feature_level` is above it must be refused."""


class SnapshotError(Exception):
    """Why a payload was refused. A refused payload yields no snapshot, so a caller keeps the one
    it had.
    """


class UndecodablePayloadError(SnapshotError):
    """The bytes are not a `BundlePayload`."""


@dataclass(frozen=True)
class FeatureLevelTooHighError(SnapshotError):
    """The bundle uses features of a higher SDK feature level than this package implements."""

    required: int
    """The lowest feature level that may apply the bundle."""
    implemented: int
    """The feature level this package implements."""

    def __post_init__(self) -> None:
        super().__init__(
            f"the bundle needs SDK feature level {self.required}, this package implements "
            f"{self.implemented}"
        )


@dataclass(frozen=True)
class DuplicateConfigError(SnapshotError):
    """Two configs of the bundle carry the same name."""

    config: str

    def __post_init__(self) -> None:
        super().__init__(f"the bundle lists the config {self.config!r} more than once")


@dataclass(frozen=True)
class DuplicatePinError(SnapshotError):
    """Two pins of one config carry the same end user org id."""

    config: str
    end_user_org_id: str

    def __post_init__(self) -> None:
        super().__init__(
            f"the config {self.config!r} pins the end user org {self.end_user_org_id!r} more "
            "than once"
        )


@dataclass(frozen=True)
class NotInBundle:
    """The bundle does not list the config: the environment does not serve it."""


@dataclass(frozen=True)
class InvalidConfig:
    """A config document served to a request that the registry's shape or layer rules refuse.

    Only requests served that document see this; nothing falls back to another version.
    """

    version_id: str
    """The id of the version served: the live version, or the pinned one."""
    is_pinned: bool
    """Whether the version was served because the request's end user org is pinned to it."""
    error: DocumentError
    """Why the document was refused."""


@dataclass(frozen=True)
class ResolvedConfig:
    """A config document served to a request, parsed and ready to evaluate."""

    version_id: str
    """The id of the version served: the live version, or the pinned one."""
    is_pinned: bool
    """Whether the version was served because the request's end user org is pinned to it."""
    document: ConfigDocument
    """The parsed document of the version served."""


Resolution = NotInBundle | InvalidConfig | ResolvedConfig
"""The outcome of resolving a config for one request."""


@dataclass(frozen=True)
class _ConfigVersion:
    """One version of a config, live or pinned, parsed once when the snapshot is built."""

    version_id: str
    document: ConfigDocument | DocumentError

    @classmethod
    def from_document(cls, version_id: str, document: bytes) -> _ConfigVersion:
        try:
            return cls(version_id, ConfigDocument.parse(document))
        except DocumentError as error:
            return cls(version_id, error)

    def resolve(self, *, is_pinned: bool) -> InvalidConfig | ResolvedConfig:
        if isinstance(self.document, DocumentError):
            return InvalidConfig(self.version_id, is_pinned, self.document)
        return ResolvedConfig(self.version_id, is_pinned, self.document)


@dataclass(frozen=True)
class _ConfigEntry:
    live: _ConfigVersion
    version_by_org_id: Mapping[str, _ConfigVersion]


class Snapshot:
    """The live configs of one environment at one bundle serial, ready to answer requests.

    Every document, live and pinned, is parsed once when the snapshot is built. A snapshot is
    immutable, does no I/O, and is safe to share between threads.
    """

    __slots__ = ("_config_by_name", "_environment", "_serial", "_workspace_id")

    def __init__(
        self,
        workspace_id: str,
        environment: str,
        serial: int,
        config_by_name: Mapping[str, _ConfigEntry],
    ) -> None:
        """Use `Snapshot.from_payload`."""
        self._workspace_id = workspace_id
        self._environment = environment
        self._serial = serial
        self._config_by_name = config_by_name

    @classmethod
    def from_payload(cls, payload: bytes) -> Snapshot:
        """Reads the bytes of a verified `BundlePayload` into a snapshot.

        A document that does not parse does not refuse the snapshot: only the requests served it
        get `InvalidConfig`.

        Raises:
            SnapshotError: bytes that are not a payload (`UndecodablePayloadError`), a payload
                whose `min_sdk_feature_level` is above `IMPLEMENTED_FEATURE_LEVEL`, and a payload
                that repeats a config name or, within one config, an end user org id. Nothing is
                resolved to "one of" the repeats.

        """
        try:
            message = bundle_pb2.BundlePayload.FromString(payload)
        except DecodeError as error:
            raise UndecodablePayloadError(str(error)) from error
        if message.min_sdk_feature_level > IMPLEMENTED_FEATURE_LEVEL:
            raise FeatureLevelTooHighError(message.min_sdk_feature_level, IMPLEMENTED_FEATURE_LEVEL)
        config_by_name: dict[str, _ConfigEntry] = {}
        for overrides in message.configs:
            if overrides.name in config_by_name:
                raise DuplicateConfigError(overrides.name)
            version_by_org_id: dict[str, _ConfigVersion] = {}
            for pin in overrides.pins:
                if pin.end_user_org_id in version_by_org_id:
                    raise DuplicatePinError(overrides.name, pin.end_user_org_id)
                version_by_org_id[pin.end_user_org_id] = _ConfigVersion.from_document(
                    pin.version_id, pin.document
                )
            config_by_name[overrides.name] = _ConfigEntry(
                _ConfigVersion.from_document(overrides.version_id, overrides.document),
                version_by_org_id,
            )
        return cls(message.workspace_id, message.environment, message.serial, config_by_name)

    @property
    def workspace_id(self) -> str:
        """The workspace the bundle belongs to, as the text the payload carries."""
        return self._workspace_id

    @property
    def environment(self) -> str:
        """The slug of the environment the bundle belongs to."""
        return self._environment

    @property
    def serial(self) -> int:
        """The position of the bundle in its environment."""
        return self._serial

    def resolve(self, config_name: str, end_user_org_id: str | None = None) -> Resolution:
        """Resolves the config `config_name` for a request.

        The name and the org id match exactly, case-sensitive. A request whose end user org id
        equals a pin of the config is served that pin's version; every other request is served
        the live version. `None` and `""` both mean the request has no org id.
        """
        config = self._config_by_name.get(config_name)
        if config is None:
            return NotInBundle()
        pin_version = config.version_by_org_id.get(end_user_org_id) if end_user_org_id else None
        if pin_version is None:
            return config.live.resolve(is_pinned=False)
        return pin_version.resolve(is_pinned=True)

    def evaluate(
        self,
        config_names: Sequence[str],
        context: RequestContext,
        ticket: TicketInput | None = None,
    ) -> Decision:
        """Evaluates the configs `config_names` for one request.

        Each name is resolved as `resolve` does, with the context's end user org id, and answered
        in request order, a repeated name each time. A config not in the bundle or served an
        invalid document does not stop the others. In a resolved document every study is
        evaluated in document order. A study whose layer is taken, by the rule of
        `AssignmentReason.LAYER_TAKEN`, is skipped unhashed; otherwise the unit the context
        offers it is hashed with the bundle's workspace id, the arm owning the slot assigns the
        request, and its parameters are laid over the document's.

        With a `ticket` input and a context that has a session id, the studies of a session-,
        end user- or end user org-unit keep what the session ticket holds for them, and the
        decision carries the ticket for the session to hold next. A ticket that does not verify,
        is bound to another workspace, environment or session, or comes with a context that has
        no session id is ignored and reported in `Decision.is_ticket_rejected`.
        """
        # Imported here: the evaluation module reads the resolution types of this one.
        from triplecloud.evaluator.evaluation import evaluate_snapshot  # noqa: PLC0415

        return evaluate_snapshot(self, config_names, context, ticket)
