"""Verifying a signed bundle before a replica holds it: the port of the control plane's reference
verifier.
"""

from __future__ import annotations

import base64
import binascii
import json
import re
import struct
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING

from cryptography.exceptions import InvalidSignature as _InvalidSignatureError
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
from google.protobuf.message import DecodeError

from triplecloud.agent_config.v1 import bundle_pb2

if TYPE_CHECKING:
    from google.protobuf.timestamp_pb2 import Timestamp

BUNDLE_SIGNING_CONTEXT = b"triplecloud.agent_config.v1.SignedBundle\0"
"""The first bytes of every signing input. It separates the domain of bundle signatures: a
signature made for any other purpose cannot pass as a bundle signature."""

_NANOS_PER_SECOND = 1_000_000_000
_U32_MAX = 2**32 - 1
_EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
# The instants the reference's date type can hold: years -9999 to 9999.
_MIN_SECONDS = -377_705_116_800
_MAX_SECONDS = 253_402_300_799
_RFC3339 = re.compile(
    r"(\d{4})-(\d{2})-(\d{2})[Tt](\d{2}):(\d{2}):(\d{2})(?:\.(\d{1,9}))?"
    r"(?:([Zz])|([+-])(\d{2}):(\d{2}))"
)
_ED25519_ALGORITHM = "ed25519"
# The field of Ed25519 and its curve constant, for the point check `SigningKeyList` makes.
_FIELD_PRIME = 2**255 - 19
_CURVE_D = (-121665 * pow(121666, -1, _FIELD_PRIME)) % _FIELD_PRIME


class SigningKeyListError(Exception):
    """Why a key list read off `GET /sdk/v1/signing-keys` is refused."""


class MalformedSigningKeyListError(SigningKeyListError):
    """The body is not the route's JSON shape."""


class InvalidSigningKeyError(SigningKeyListError):
    """A key is not the base64 of an Ed25519 public key; the argument is the key id."""


class UnknownSigningAlgorithmError(SigningKeyListError):
    """A key names an algorithm this verifier does not implement; the argument is the key id."""


def _to_unix_nanos(at: datetime) -> int:
    if at.tzinfo is None:
        message = "an instant needs a time zone"
        raise ValueError(message)
    return (at - _EPOCH) // timedelta(microseconds=1) * 1000


def _parse_rfc3339(text: str) -> int:
    """The instant of RFC 3339 text, as nanoseconds since the Unix epoch."""
    match = _RFC3339.fullmatch(text)
    if match is None:
        message = f"{text!r} is not an RFC 3339 instant"
        raise ValueError(message)
    year, month, day, hour, minute, second = (int(part) for part in match.groups()[:6])
    fraction, _, sign, offset_hours, offset_minutes = match.groups()[6:]
    # datetime refuses a leap second and any out-of-range field with ValueError.
    local = datetime(year, month, day, hour, minute, second, tzinfo=timezone.utc)
    offset_seconds = 0
    if sign is not None:
        offset_seconds = int(offset_hours) * 3600 + int(offset_minutes) * 60
        offset_seconds = -offset_seconds if sign == "-" else offset_seconds
    seconds = (local - _EPOCH) // timedelta(seconds=1) - offset_seconds
    nanos = int((fraction or "").ljust(9, "0"))
    return seconds * _NANOS_PER_SECOND + nanos


def _decode_canonical_base64(text: str) -> bytes | None:
    try:
        decoded = base64.b64decode(text, validate=True)
    except (binascii.Error, ValueError):
        return None
    return decoded if base64.b64encode(decoded).decode("ascii") == text else None


def _is_curve_point(key: bytes) -> bool:
    """Whether 32 bytes decompress to a point of Ed25519, as the reference's key reader requires:
    `x² = (y² - 1) / (d·y² + 1)` has a solution modulo the field prime.
    """
    y = int.from_bytes(key, "little") & ((1 << 255) - 1)
    y_squared = y * y % _FIELD_PRIME
    numerator = (y_squared - 1) % _FIELD_PRIME
    denominator = (_CURVE_D * y_squared + 1) % _FIELD_PRIME
    x_squared = numerator * pow(denominator, -1, _FIELD_PRIME) % _FIELD_PRIME
    return x_squared == 0 or pow(x_squared, (_FIELD_PRIME - 1) // 2, _FIELD_PRIME) == 1


@dataclass(frozen=True)
class PublicSigningKey:
    """The public half of a workspace signing key and the instant it stops counting."""

    id: str
    """The id a bundle's envelope names."""
    public_key: Ed25519PublicKey
    valid_until_unix_nanos: int | None
    """When the key stops being valid; `None` for the active key, which never stops."""

    def is_valid_at(self, at: datetime) -> bool:
        """Whether the key is valid at `at`: it is active, or `at` is before its end."""
        return self.valid_until_unix_nanos is None or (
            _to_unix_nanos(at) < self.valid_until_unix_nanos
        )


@dataclass(frozen=True)
class SigningKeyList:
    """The workspace's public signing keys, as the delivery service lists them."""

    keys: tuple[PublicSigningKey, ...] = ()
    """The keys, in the order the service listed them."""

    @classmethod
    def from_json(cls, body: bytes) -> SigningKeyList:
        """The list of a `GET /sdk/v1/signing-keys` body.

        A list with one unreadable key is refused whole, so no key is silently missing from it.

        Raises:
            SigningKeyListError: the body or one of its keys cannot be read.

        """
        try:
            parsed = json.loads(body)
            items = parsed["items"]
            if not isinstance(items, list):
                raise TypeError(items)  # noqa: TRY301
            # The whole body is read before any key is judged, as the reference reads it.
            bodies = [_read_key_body(item) for item in items]
        except (ValueError, KeyError, TypeError) as error:
            raise MalformedSigningKeyListError(str(error)) from error
        return cls(tuple(body.to_key() for body in bodies))

    def find(self, key_id: str) -> PublicSigningKey | None:
        """The key the list holds under `key_id`."""
        return next((key for key in self.keys if key.id == key_id), None)


@dataclass(frozen=True)
class _KeyBody:
    key_id: str
    algorithm: str
    public_key: str
    valid_until_unix_nanos: int | None

    def to_key(self) -> PublicSigningKey:
        if self.algorithm != _ED25519_ALGORITHM:
            raise UnknownSigningAlgorithmError(self.key_id)
        key_bytes = _decode_canonical_base64(self.public_key)
        if key_bytes is None or len(key_bytes) != 32 or not _is_curve_point(key_bytes):  # noqa: PLR2004
            raise InvalidSigningKeyError(self.key_id)
        return PublicSigningKey(
            self.key_id,
            Ed25519PublicKey.from_public_bytes(key_bytes),
            self.valid_until_unix_nanos,
        )


def _read_key_body(item: object) -> _KeyBody:
    if not isinstance(item, dict):
        raise TypeError(item)
    key_id, algorithm, public_key = item["key_id"], item["algorithm"], item["public_key"]
    valid_until = item["valid_until"]
    if not all(isinstance(value, str) for value in (key_id, algorithm, public_key)):
        raise TypeError(item)
    if valid_until is not None and not isinstance(valid_until, str):
        raise TypeError(valid_until)
    valid_until_unix_nanos = _parse_rfc3339(valid_until) if valid_until is not None else None
    return _KeyBody(key_id, algorithm, public_key, valid_until_unix_nanos)


class BundleVerificationError(Exception):
    """Why a signed bundle is refused. Each check of `verify_bundle` has its own subclass."""


class UnknownKeyError(BundleVerificationError):
    """The envelope names a key the key list does not hold."""


class KeyNoLongerValidError(BundleVerificationError):
    """The key is retired and its grace period is over."""


class MalformedEnvelopeError(BundleVerificationError):
    """A timestamp is missing or not normalized, or the payload is not a bundle."""


class InvalidSignatureError(BundleVerificationError):
    """The signature does not match the envelope."""


class ExpiredBundleError(BundleVerificationError):
    """The bundle is past its expiry."""


class OtherWorkspaceError(BundleVerificationError):
    """The bundle is validly signed but belongs to another workspace."""


@dataclass(frozen=True)
class SdkTooOldError(BundleVerificationError):
    """The bundle needs a higher SDK feature level than the verifier implements."""

    required_level: int
    """The minimum level the bundle states."""

    def __post_init__(self) -> None:
        super().__init__(f"the bundle needs SDK feature level {self.required_level}")


@dataclass(frozen=True)
class VerifiedBundle:
    """A bundle that passed `verify_bundle`: its envelope, exactly as signed, and its payload."""

    envelope: bundle_pb2.SignedBundle
    """The envelope as it was signed, for the replica to persist."""
    payload: bundle_pb2.BundlePayload
    """The decoded payload."""

    @property
    def payload_bytes(self) -> bytes:
        """The payload bytes the signature covers, which the evaluator's snapshot reads."""
        return self.envelope.payload

    @property
    def serial(self) -> int:
        """The bundle's serial."""
        return self.payload.serial

    @property
    def expires_at(self) -> datetime:
        """When the signature stops being acceptable, to the microsecond."""
        expires_at = self.envelope.expires_at
        return _EPOCH + timedelta(seconds=expires_at.seconds, microseconds=expires_at.nanos // 1000)


def _timestamp_parts(at: Timestamp) -> tuple[int, int]:
    if not 0 <= at.nanos < _NANOS_PER_SECOND:
        raise MalformedEnvelopeError
    return at.seconds, at.nanos


def signing_input(
    payload: bytes, key_id: str, signed_at: Timestamp, expires_at: Timestamp
) -> bytes:
    """The byte string a bundle signature covers, rebuilt from the envelope fields without any
    protobuf encoder.

    The layout is `BUNDLE_SIGNING_CONTEXT`, then the byte length of `key_id` as a big-endian u32
    and its bytes, then the seconds of `signed_at` as a big-endian i64 and its nanos as a
    big-endian u32, the same two for `expires_at`, and the byte length of `payload` as a
    big-endian u64 and the payload.

    Raises:
        MalformedEnvelopeError: a `nanos` lies outside `0..1_000_000_000`, or `key_id` is longer
            than a u32 can count.

    """
    key_id_bytes = key_id.encode("utf-8")
    if len(key_id_bytes) > _U32_MAX:
        raise MalformedEnvelopeError
    parts = [BUNDLE_SIGNING_CONTEXT, struct.pack(">I", len(key_id_bytes)), key_id_bytes]
    parts.extend(struct.pack(">qI", *_timestamp_parts(at)) for at in (signed_at, expires_at))
    parts += [struct.pack(">Q", len(payload)), payload]
    return b"".join(parts)


def verify_bundle(
    envelope: bundle_pb2.SignedBundle,
    workspace_id: str,
    keys: SigningKeyList,
    now: datetime,
    sdk_feature_level: int,
) -> VerifiedBundle:
    """`envelope` as a verified bundle of `workspace_id` at `now`, judged against `keys`, the
    public keys of that workspace, by a verifier implementing `sdk_feature_level`.

    The checks run in this order, each with its own error, as the control plane's reference
    verifier runs them:

    1. `key_id` names a key in `keys`: `UnknownKeyError`.
    2. That key is valid at `now`: `KeyNoLongerValidError`.
    3. Both timestamps are present and normalized: `MalformedEnvelopeError`.
    4. The Ed25519 signature over `signing_input` verifies: `InvalidSignatureError`.
    5. `now` is before `expires_at`: `ExpiredBundleError`; an `expires_at` outside the
       representable range is `MalformedEnvelopeError`.
    6. The payload decodes as a bundle: `MalformedEnvelopeError`.
    7. Its `workspace_id` is `workspace_id`: `OtherWorkspaceError`.
    8. Its `min_sdk_feature_level` is at most `sdk_feature_level`: `SdkTooOldError`.

    Expiry and the level are judged only after the signature, because `expires_at` and the
    payload are untrusted until then.

    Raises:
        BundleVerificationError: the subclass of the first check that fails.
        ValueError: `now` has no time zone.

    """
    key = keys.find(envelope.key_id)
    if key is None:
        raise UnknownKeyError
    if not key.is_valid_at(now):
        raise KeyNoLongerValidError
    if not envelope.HasField("signed_at") or not envelope.HasField("expires_at"):
        raise MalformedEnvelopeError
    signed_input = signing_input(
        envelope.payload, envelope.key_id, envelope.signed_at, envelope.expires_at
    )
    try:
        key.public_key.verify(envelope.signature, signed_input)
    except _InvalidSignatureError as error:
        raise InvalidSignatureError from error
    expires_at = envelope.expires_at
    if not _MIN_SECONDS <= expires_at.seconds <= _MAX_SECONDS:
        raise MalformedEnvelopeError
    if _to_unix_nanos(now) >= expires_at.seconds * _NANOS_PER_SECOND + expires_at.nanos:
        raise ExpiredBundleError
    try:
        payload = bundle_pb2.BundlePayload.FromString(envelope.payload)
    except DecodeError as error:
        raise MalformedEnvelopeError from error
    if payload.workspace_id != workspace_id:
        raise OtherWorkspaceError
    if payload.min_sdk_feature_level > sdk_feature_level:
        raise SdkTooOldError(payload.min_sdk_feature_level)
    return VerifiedBundle(envelope, payload)
