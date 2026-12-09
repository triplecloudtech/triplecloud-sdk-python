"""The session ticket: what a session's frozen studies hold, signed so that any replica sharing the
key trusts a ticket another one issued.

The byte layout is a contract every SDK port reproduces byte for byte: `test-vectors/README.md`
states it, and `test-vectors/evaluate/tickets.json` pins it.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import re
import struct
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from triplecloud.evaluator.document import StudyUnit

if TYPE_CHECKING:
    from collections.abc import Iterator

TICKET_TAG_DOMAIN = b"triplecloud.evaluator.v1.ticket\0"
"""What the signed message starts with: the ASCII name of the tag, then a zero byte."""

TICKET_FORMAT_VERSION = 1
"""The first byte of every ticket payload this package writes and the only one it reads."""

TICKET_KEY_MIN_LENGTH_BYTES = 32
"""The shortest key a ticket may be signed with."""

_TAG_LENGTH_BYTES = 32
_BASE64URL_UNPADDED = re.compile(r"[A-Za-z0-9_-]*")


class TicketKeyError(ValueError):
    """Bytes refused as a `TicketKey`: the key is shorter than `TICKET_KEY_MIN_LENGTH_BYTES`."""


class TicketKey:
    """The secret that signs and verifies session tickets."""

    __slots__ = ("_key",)

    def __init__(self, key: bytes) -> None:
        """A key from its bytes.

        Raises:
            TicketKeyError: the key is shorter than `TICKET_KEY_MIN_LENGTH_BYTES`.

        """
        if len(key) < TICKET_KEY_MIN_LENGTH_BYTES:
            message = f"a ticket key is {len(key)} bytes, fewer than {TICKET_KEY_MIN_LENGTH_BYTES}"
            raise TicketKeyError(message)
        self._key = bytes(key)

    def __repr__(self) -> str:
        """Never shows the key."""
        return "TicketKey(...)"

    def sign(self, payload: bytes) -> bytes:
        """The HMAC-SHA256 tag of `TICKET_TAG_DOMAIN` followed by `payload`."""
        return hmac.new(self._key, TICKET_TAG_DOMAIN + payload, hashlib.sha256).digest()


@dataclass(frozen=True)
class TicketInput:
    """The session ticket side of one evaluation call: the key that verifies and signs tickets,
    and the ticket the session holds, if it holds one. Every string given as `ticket` is
    verified, the empty string included.
    """

    key: TicketKey
    ticket: str | None = None


class TicketError(Exception):
    """Why a ticket string was refused; one subclass per check."""


class TicketNotBase64Error(TicketError):
    """The text is not base64url without padding, in its one canonical form."""


class TicketTooShortForTagError(TicketError):
    """The bytes are fewer than an HMAC-SHA256 tag."""


class TicketTagMismatchError(TicketError):
    """The tag does not verify with the key: another key signed it, or a byte was changed."""


class TicketUnsupportedVersionError(TicketError):
    """The payload starts with a format version other than `TICKET_FORMAT_VERSION`."""


class TicketTruncatedError(TicketError):
    """The payload ends inside a field."""


class TicketNotUtf8Error(TicketError):
    """A string field is not UTF-8."""


class TicketUnknownUnitError(TicketError):
    """A unit name is neither empty nor the wire name of a unit."""


class TicketInvalidArmFlagError(TicketError):
    """The byte saying whether an arm follows is neither 0 nor 1."""


class TicketUnsortedEntriesError(TicketError):
    """An entry sorts before the one written ahead of it."""


class TicketRepeatedEntryError(TicketError):
    """An entry repeats the config and study of the one written ahead of it."""


class TicketTrailingBytesError(TicketError):
    """Bytes follow the last entry."""


@dataclass(frozen=True)
class TicketEntry:
    """What a session holds in one frozen study: the unit hashed and the arm it got."""

    unit: StudyUnit | None
    """The unit hashed when the study was first evaluated in the session; `None` when nothing
    was."""
    arm: str | None
    """The arm the session holds; `None` when it holds none."""


@dataclass
class SessionTicket:
    """A session ticket: the session it is bound to and, per frozen study, what it holds."""

    workspace_id: str
    environment: str
    session_id: str
    serial: int
    """The serial of the bundle that started the session."""
    _entry_by_study_by_config: dict[str, dict[str, TicketEntry]] = field(
        default_factory=dict, repr=False
    )

    def entry(self, config: str, study: str) -> TicketEntry | None:
        """What the session holds in the study `study` of the config `config`."""
        return self._entry_by_study_by_config.get(config, {}).get(study)

    def entries(self) -> Iterator[tuple[str, str, TicketEntry]]:
        """Every entry as (config, study, entry), sorted by config name, then study name, byte
        for byte.
        """
        # Code point order is UTF-8 byte order, and no name holds a lone surrogate.
        for config in sorted(self._entry_by_study_by_config):
            entry_by_study = self._entry_by_study_by_config[config]
            for study in sorted(entry_by_study):
                yield config, study, entry_by_study[study]

    def record(self, config: str, study: str, entry: TicketEntry) -> None:
        """Records `entry` for the study `study` of `config`, unless the ticket holds one."""
        self._entry_by_study_by_config.setdefault(config, {}).setdefault(study, entry)

    def record_all(self, other: SessionTicket) -> None:
        """Records every entry of `other`, as `record` does each."""
        for config, study, entry in other.entries():
            self.record(config, study, entry)

    @property
    def is_empty(self) -> bool:
        """Whether the ticket holds no entry."""
        return not any(self._entry_by_study_by_config.values())

    def is_bound_to(self, workspace_id: str, environment: str, session_id: str) -> bool:
        """Whether the ticket is bound to this workspace, environment and session."""
        return (self.workspace_id, self.environment, self.session_id) == (
            workspace_id,
            environment,
            session_id,
        )

    def encode(self, key: TicketKey) -> str:
        """The ticket as text, signed with `key`."""
        payload = self._to_payload()
        return base64.urlsafe_b64encode(payload + key.sign(payload)).rstrip(b"=").decode("ascii")

    def _to_payload(self) -> bytes:
        parts = [bytes([TICKET_FORMAT_VERSION])]
        parts.extend(
            _encode_text(text) for text in (self.workspace_id, self.environment, self.session_id)
        )
        entries = list(self.entries())
        parts.append(struct.pack(">QI", self.serial, len(entries)))
        for config, study, entry in entries:
            parts.append(_encode_text(config))
            parts.append(_encode_text(study))
            parts.append(_encode_text(entry.unit.value if entry.unit is not None else ""))
            if entry.arm is None:
                parts.append(b"\0")
            else:
                parts.append(b"\1")
                parts.append(_encode_text(entry.arm))
        return b"".join(parts)

    @classmethod
    def decode(cls, text: str, key: TicketKey) -> SessionTicket:
        """Reads a ticket that `key` signed.

        Whether the ticket is bound to the request's session is not checked here.

        Raises:
            TicketError: in this order, text that is not base64url without padding, bytes
                shorter than the tag, a tag that does not verify, then a payload that breaks the
                format in any way.

        """
        ticket_bytes = _decode_base64url(text)
        if len(ticket_bytes) < _TAG_LENGTH_BYTES:
            raise TicketTooShortForTagError
        payload = ticket_bytes[:-_TAG_LENGTH_BYTES]
        if not hmac.compare_digest(key.sign(payload), ticket_bytes[-_TAG_LENGTH_BYTES:]):
            raise TicketTagMismatchError
        return _PayloadReader(payload).read_ticket()


def _encode_text(text: str) -> bytes:
    encoded = text.encode("utf-8")
    return struct.pack(">I", len(encoded)) + encoded


def _decode_base64url(text: str) -> bytes:
    """The bytes of unpadded base64url text, refusing every non-canonical form."""
    if _BASE64URL_UNPADDED.fullmatch(text) is None or len(text) % 4 == 1:
        raise TicketNotBase64Error
    try:
        decoded = base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))
    except binascii.Error as error:
        raise TicketNotBase64Error from error
    # Unused bits of the last character must be zero: only the canonical text re-encodes to itself.
    if base64.urlsafe_b64encode(decoded).rstrip(b"=").decode("ascii") != text:
        raise TicketNotBase64Error
    return decoded


class _PayloadReader:
    """Reads a verified payload, refusing every break of the format."""

    def __init__(self, payload: bytes) -> None:
        self._payload = payload
        self._offset = 0

    def read_ticket(self) -> SessionTicket:
        version = self._read_bytes(1)[0]
        if version != TICKET_FORMAT_VERSION:
            raise TicketUnsupportedVersionError(version)
        ticket = SessionTicket(
            workspace_id=self._read_text(),
            environment=self._read_text(),
            session_id=self._read_text(),
            serial=struct.unpack(">Q", self._read_bytes(8))[0],
        )
        (count,) = struct.unpack(">I", self._read_bytes(4))
        previous_key: tuple[str, str] | None = None
        for _ in range(count):
            config = self._read_text()
            study = self._read_text()
            unit = self._read_unit()
            flag = self._read_bytes(1)[0]
            if flag == 0:
                arm = None
            elif flag == 1:
                arm = self._read_text()
            else:
                raise TicketInvalidArmFlagError(flag)
            entry_key = (config, study)
            if previous_key is not None:
                if entry_key == previous_key:
                    raise TicketRepeatedEntryError
                if entry_key < previous_key:
                    raise TicketUnsortedEntriesError
            previous_key = entry_key
            ticket.record(config, study, TicketEntry(unit, arm))
        if self._offset != len(self._payload):
            raise TicketTrailingBytesError
        return ticket

    def _read_bytes(self, length: int) -> bytes:
        end = self._offset + length
        if end > len(self._payload):
            raise TicketTruncatedError
        chunk = self._payload[self._offset : end]
        self._offset = end
        return chunk

    def _read_text(self) -> str:
        (length,) = struct.unpack(">I", self._read_bytes(4))
        try:
            return self._read_bytes(length).decode("utf-8")
        except UnicodeDecodeError as error:
            raise TicketNotUtf8Error from error

    def _read_unit(self) -> StudyUnit | None:
        """The empty string is no unit; any other text must be a unit's wire name."""
        name = self._read_text()
        if not name:
            return None
        try:
            return StudyUnit(name)
        except ValueError as error:
            raise TicketUnknownUnitError(name) from error
