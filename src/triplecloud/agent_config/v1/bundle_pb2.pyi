import datetime

from google.protobuf import duration_pb2 as _duration_pb2
from google.protobuf import timestamp_pb2 as _timestamp_pb2
from google.protobuf.internal import containers as _containers
from google.protobuf import descriptor as _descriptor
from google.protobuf import message as _message
from collections.abc import Iterable as _Iterable, Mapping as _Mapping
from typing import ClassVar as _ClassVar, Optional as _Optional, Union as _Union

DESCRIPTOR: _descriptor.FileDescriptor

class BundlePayload(_message.Message):
    __slots__ = ("serial", "workspace_id", "environment", "compiled_at", "configs", "poll_interval", "min_sdk_feature_level")
    SERIAL_FIELD_NUMBER: _ClassVar[int]
    WORKSPACE_ID_FIELD_NUMBER: _ClassVar[int]
    ENVIRONMENT_FIELD_NUMBER: _ClassVar[int]
    COMPILED_AT_FIELD_NUMBER: _ClassVar[int]
    CONFIGS_FIELD_NUMBER: _ClassVar[int]
    POLL_INTERVAL_FIELD_NUMBER: _ClassVar[int]
    MIN_SDK_FEATURE_LEVEL_FIELD_NUMBER: _ClassVar[int]
    serial: int
    workspace_id: str
    environment: str
    compiled_at: _timestamp_pb2.Timestamp
    configs: _containers.RepeatedCompositeFieldContainer[ConfigOverrides]
    poll_interval: _duration_pb2.Duration
    min_sdk_feature_level: int
    def __init__(self, serial: _Optional[int] = ..., workspace_id: _Optional[str] = ..., environment: _Optional[str] = ..., compiled_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., configs: _Optional[_Iterable[_Union[ConfigOverrides, _Mapping]]] = ..., poll_interval: _Optional[_Union[datetime.timedelta, _duration_pb2.Duration, _Mapping]] = ..., min_sdk_feature_level: _Optional[int] = ...) -> None: ...

class ConfigOverrides(_message.Message):
    __slots__ = ("name", "version_id", "document", "pins")
    NAME_FIELD_NUMBER: _ClassVar[int]
    VERSION_ID_FIELD_NUMBER: _ClassVar[int]
    DOCUMENT_FIELD_NUMBER: _ClassVar[int]
    PINS_FIELD_NUMBER: _ClassVar[int]
    name: str
    version_id: str
    document: bytes
    pins: _containers.RepeatedCompositeFieldContainer[PinnedOverrides]
    def __init__(self, name: _Optional[str] = ..., version_id: _Optional[str] = ..., document: _Optional[bytes] = ..., pins: _Optional[_Iterable[_Union[PinnedOverrides, _Mapping]]] = ...) -> None: ...

class PinnedOverrides(_message.Message):
    __slots__ = ("end_user_org_id", "version_id", "document")
    END_USER_ORG_ID_FIELD_NUMBER: _ClassVar[int]
    VERSION_ID_FIELD_NUMBER: _ClassVar[int]
    DOCUMENT_FIELD_NUMBER: _ClassVar[int]
    end_user_org_id: str
    version_id: str
    document: bytes
    def __init__(self, end_user_org_id: _Optional[str] = ..., version_id: _Optional[str] = ..., document: _Optional[bytes] = ...) -> None: ...

class SignedBundle(_message.Message):
    __slots__ = ("payload", "key_id", "signed_at", "expires_at", "signature")
    PAYLOAD_FIELD_NUMBER: _ClassVar[int]
    KEY_ID_FIELD_NUMBER: _ClassVar[int]
    SIGNED_AT_FIELD_NUMBER: _ClassVar[int]
    EXPIRES_AT_FIELD_NUMBER: _ClassVar[int]
    SIGNATURE_FIELD_NUMBER: _ClassVar[int]
    payload: bytes
    key_id: str
    signed_at: _timestamp_pb2.Timestamp
    expires_at: _timestamp_pb2.Timestamp
    signature: bytes
    def __init__(self, payload: _Optional[bytes] = ..., key_id: _Optional[str] = ..., signed_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., expires_at: _Optional[_Union[datetime.datetime, _timestamp_pb2.Timestamp, _Mapping]] = ..., signature: _Optional[bytes] = ...) -> None: ...
