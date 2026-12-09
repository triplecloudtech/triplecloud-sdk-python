import datetime

from google.protobuf import duration_pb2 as _duration_pb2
from google.protobuf import timestamp_pb2 as _timestamp_pb2
from triplecloud.agent_config.v1 import bundle_pb2 as _bundle_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf.internal import enum_type_wrapper as _enum_type_wrapper
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class KillSeverity(int, metaclass=_enum_type_wrapper.EnumTypeWrapper):
    __slots__ = ()
    KILL_SEVERITY_UNSPECIFIED: _ClassVar[KillSeverity]
    KILL_SEVERITY_BEST_EFFORT: _ClassVar[KillSeverity]
    KILL_SEVERITY_CRITICAL: _ClassVar[KillSeverity]
KILL_SEVERITY_UNSPECIFIED: KillSeverity
KILL_SEVERITY_BEST_EFFORT: KillSeverity
KILL_SEVERITY_CRITICAL: KillSeverity

class PollRequest(_message.Message):
    __slots__ = ("environment", "etag", "sdk_name", "sdk_version", "sdk_feature_level")
    ENVIRONMENT_FIELD_NUMBER: _ClassVar[int]
    ETAG_FIELD_NUMBER: _ClassVar[int]
    SDK_NAME_FIELD_NUMBER: _ClassVar[int]
    SDK_VERSION_FIELD_NUMBER: _ClassVar[int]
    SDK_FEATURE_LEVEL_FIELD_NUMBER: _ClassVar[int]
    environment: str
    etag: str
    sdk_name: str
    sdk_version: str
    sdk_feature_level: int
    def __init__(self, environment: _Optional[str] = ..., etag: _Optional[str] = ..., sdk_name: _Optional[str] = ..., sdk_version: _Optional[str] = ..., sdk_feature_level: _Optional[int] = ...) -> None: ...

class PollResponse(_message.Message):
    __slots__ = ("not_modified", "full", "no_bundle", "delta", "sdk_too_old", "poll_interval")
    NOT_MODIFIED_FIELD_NUMBER: _ClassVar[int]
    FULL_FIELD_NUMBER: _ClassVar[int]
    NO_BUNDLE_FIELD_NUMBER: _ClassVar[int]
    DELTA_FIELD_NUMBER: _ClassVar[int]
    SDK_TOO_OLD_FIELD_NUMBER: _ClassVar[int]
    POLL_INTERVAL_FIELD_NUMBER: _ClassVar[int]
    not_modified: NotModified
    full: FullBundle
    no_bundle: NoBundle
    delta: DeltaBundle
    sdk_too_old: SdkTooOld
    poll_interval: _duration_pb2.Duration
    def __init__(self, not_modified: _Optional[_Union[NotModified, _Mapping]] = ..., full: _Optional[_Union[FullBundle, _Mapping]] = ..., no_bundle: _Optional[_Union[NoBundle, _Mapping]] = ..., delta: _Optional[_Union[DeltaBundle, _Mapping]] = ..., sdk_too_old: _Optional[_Union[SdkTooOld, _Mapping]] = ..., poll_interval: _Optional[_Union[datetime.timedelta, _duration_pb2.Duration, _Mapping]] = ...) -> None: ...

class NotModified(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class NoBundle(_message.Message):
    __slots__ = ()
    def __init__(self) -> None: ...

class SdkTooOld(_message.Message):
    __slots__ = ("required_sdk_feature_level",)
    REQUIRED_SDK_FEATURE_LEVEL_FIELD_NUMBER: _ClassVar[int]
    required_sdk_feature_level: int
    def __init__(self, required_sdk_feature_level: _Optional[int] = ...) -> None: ...

class FullBundle(_message.Message):
    __slots__ = ("bundle", "etag")
    BUNDLE_FIELD_NUMBER: _ClassVar[int]
    ETAG_FIELD_NUMBER: _ClassVar[int]
    bundle: _bundle_pb2.SignedBundle
    etag: str
    def __init__(self, bundle: _Optional[_Union[_bundle_pb2.SignedBundle, _Mapping]] = ..., etag: _Optional[str] = ...) -> None: ...

class DeltaBundle(_message.Message):
    __slots__ = ("delta", "etag")
    DELTA_FIELD_NUMBER: _ClassVar[int]
    ETAG_FIELD_NUMBER: _ClassVar[int]
    delta: BundleDelta
    etag: str
    def __init__(self, delta: _Optional[_Union[BundleDelta, _Mapping]] = ..., etag: _Optional[str] = ...) -> None: ...

class BundleDelta(_message.Message):
    __slots__ = ("base_serial", "edits", "key_id", "signed_at", "expires_at", "signature")
    BASE_SERIAL_FIELD_NUMBER: _ClassVar[int]
    EDITS_FIELD_NUMBER: _ClassVar[int]
    KEY_ID_FIELD_NUMBER: _ClassVar[int]
    SIGNED_AT_FIELD_NUMBER: _ClassVar[int]
    EXPIRES_AT_FIELD_NUMBER: _ClassVar[int]
    SIGNATURE_FIELD_NUMBER: _ClassVar[int]
    base_serial: int
    edits: _containers.RepeatedCompositeFieldContainer[PayloadEdit]
    key_id: str
    signed_at: _timestamp_pb2.Timestamp
    expires_at: _timestamp_pb2.Timestamp
    signature: bytes
    def __init__(self, base_serial: _Optional[int] = ..., edits: _Optional[_Iterable[_Union[PayloadEdit, _Mapping]]] = ..., key_id: _Optional[str] = ..., signed_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., expires_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., signature: _Optional[bytes] = ...) -> None: ...

class PayloadEdit(_message.Message):
    __slots__ = ("copy", "insert")
    COPY_FIELD_NUMBER: _ClassVar[int]
    INSERT_FIELD_NUMBER: _ClassVar[int]
    copy: PayloadCopy
    insert: PayloadInsert
    def __init__(self, copy: _Optional[_Union[PayloadCopy, _Mapping]] = ..., insert: _Optional[_Union[PayloadInsert, _Mapping]] = ...) -> None: ...

class PayloadCopy(_message.Message):
    __slots__ = ("offset", "length")
    OFFSET_FIELD_NUMBER: _ClassVar[int]
    LENGTH_FIELD_NUMBER: _ClassVar[int]
    offset: int
    length: int
    def __init__(self, offset: _Optional[int] = ..., length: _Optional[int] = ...) -> None: ...

class PayloadInsert(_message.Message):
    __slots__ = ("bytes",)
    BYTES_FIELD_NUMBER: _ClassVar[int]
    bytes: bytes
    def __init__(self, bytes: _Optional[bytes] = ...) -> None: ...

class KillTarget(_message.Message):
    __slots__ = ("config", "pointer")
    CONFIG_FIELD_NUMBER: _ClassVar[int]
    POINTER_FIELD_NUMBER: _ClassVar[int]
    config: str
    pointer: str
    def __init__(self, config: _Optional[str] = ..., pointer: _Optional[str] = ...) -> None: ...

class KillCommand(_message.Message):
    __slots__ = ("severity", "target", "bundle")
    SEVERITY_FIELD_NUMBER: _ClassVar[int]
    TARGET_FIELD_NUMBER: _ClassVar[int]
    BUNDLE_FIELD_NUMBER: _ClassVar[int]
    severity: KillSeverity
    target: KillTarget
    bundle: _bundle_pb2.SignedBundle
    def __init__(self, severity: _Optional[_Union[KillSeverity, str]] = ..., target: _Optional[_Union[KillTarget, _Mapping]] = ..., bundle: _Optional[_Union[_bundle_pb2.SignedBundle, _Mapping]] = ...) -> None: ...
