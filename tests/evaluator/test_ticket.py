"""The session ticket: its key, its encoding, and every check of its decoding."""

from __future__ import annotations

import base64
import struct

import pytest

from triplecloud.evaluator import (
    TICKET_KEY_MIN_LENGTH_BYTES,
    SessionTicket,
    StudyUnit,
    TicketEntry,
    TicketError,
    TicketInvalidArmFlagError,
    TicketKey,
    TicketKeyError,
    TicketNotBase64Error,
    TicketNotUtf8Error,
    TicketRepeatedEntryError,
    TicketTagMismatchError,
    TicketTooShortForTagError,
    TicketTrailingBytesError,
    TicketTruncatedError,
    TicketUnknownUnitError,
    TicketUnsortedEntriesError,
    TicketUnsupportedVersionError,
)

KEY = TicketKey(bytes(range(32)))


def text(value: bytes) -> bytes:
    return struct.pack(">I", len(value)) + value


def header(entry_count: int, version: int = 1) -> bytes:
    return (
        bytes([version])
        + text(b"ws")
        + text(b"prod")
        + text(b"session-1")
        + struct.pack(">QI", 7, entry_count)
    )


def entry(config: bytes, study: bytes, unit: bytes, arm: bytes | None) -> bytes:
    arm_part = b"\0" if arm is None else b"\1" + text(arm)
    return text(config) + text(study) + text(unit) + arm_part


def sign(payload: bytes, key: TicketKey = KEY) -> str:
    return base64.urlsafe_b64encode(payload + key.sign(payload)).rstrip(b"=").decode()


def make_ticket() -> SessionTicket:
    ticket = SessionTicket("ws", "prod", "session-1", 7)
    ticket.record("b-config", "study", TicketEntry(StudyUnit.SESSION, None))
    ticket.record("a-config", "é", TicketEntry(StudyUnit.END_USER, "treatment"))
    ticket.record("a-config", "z", TicketEntry(None, None))
    return ticket


def test_a_key_shorter_than_the_minimum_is_refused() -> None:
    with pytest.raises(TicketKeyError):
        TicketKey(bytes(TICKET_KEY_MIN_LENGTH_BYTES - 1))
    assert repr(TicketKey(bytes(TICKET_KEY_MIN_LENGTH_BYTES))) == "TicketKey(...)"


def test_encoding_writes_the_documented_layout_with_entries_sorted() -> None:
    payload = header(3) + (
        entry(b"a-config", b"z", b"", None)
        + entry(b"a-config", "é".encode(), b"end_user", b"treatment")
        + entry(b"b-config", b"study", b"session", None)
    )

    assert make_ticket().encode(KEY) == sign(payload)


def test_a_decoded_ticket_equals_the_one_encoded() -> None:
    decoded = SessionTicket.decode(make_ticket().encode(KEY), KEY)

    assert list(decoded.entries()) == list(make_ticket().entries())
    assert (decoded.workspace_id, decoded.environment, decoded.session_id, decoded.serial) == (
        "ws",
        "prod",
        "session-1",
        7,
    )


def test_recording_keeps_an_entry_already_held() -> None:
    ticket = make_ticket()
    ticket.record("b-config", "study", TicketEntry(StudyUnit.SESSION, "other"))

    assert ticket.entry("b-config", "study") == TicketEntry(StudyUnit.SESSION, None)


def test_a_ticket_is_bound_to_its_workspace_environment_and_session() -> None:
    ticket = make_ticket()

    assert ticket.is_bound_to("ws", "prod", "session-1")
    assert not ticket.is_bound_to("ws2", "prod", "session-1")
    assert not ticket.is_bound_to("ws", "staging", "session-1")
    assert not ticket.is_bound_to("ws", "prod", "session-2")


@pytest.mark.parametrize(
    ("ticket_text", "error_type"),
    [
        ("", TicketTooShortForTagError),
        (sign(header(0))[:-1] + "=", TicketNotBase64Error),
        (sign(header(0)) + "=", TicketNotBase64Error),
        (sign(header(0)).replace("-", "+").replace("_", "/") + "+", TicketNotBase64Error),
        ("A", TicketNotBase64Error),
        # 'B' carries a set bit past the last whole byte: not the canonical text of its bytes.
        ("AB", TicketNotBase64Error),
        ("éAAA", TicketNotBase64Error),
        (base64.urlsafe_b64encode(bytes(31)).rstrip(b"=").decode(), TicketTooShortForTagError),
        (sign(header(0), TicketKey(bytes(32))), TicketTagMismatchError),
        (sign(header(0))[:-2] + "AA", TicketTagMismatchError),
        (sign(header(0, version=2)), TicketUnsupportedVersionError),
        (sign(header(1)), TicketTruncatedError),
        (sign(header(0) + b"\0"), TicketTrailingBytesError),
        (sign(header(1) + entry(b"c", b"\xff", b"", None)), TicketNotUtf8Error),
        (sign(header(1) + entry(b"c", b"s", b"user", None)), TicketUnknownUnitError),
        (sign(header(1) + entry(b"c", b"s", b"", None)[:-1] + b"\2"), TicketInvalidArmFlagError),
        (
            sign(header(2) + entry(b"c", b"t", b"", None) + entry(b"c", b"s", b"", None)),
            TicketUnsortedEntriesError,
        ),
        (
            sign(header(2) + entry(b"c", b"s", b"", None) + entry(b"c", b"s", b"", b"a")),
            TicketRepeatedEntryError,
        ),
    ],
)
def test_decoding_refuses_each_break_with_its_own_error(
    ticket_text: str, error_type: type[TicketError]
) -> None:
    with pytest.raises(error_type):
        SessionTicket.decode(ticket_text, KEY)


def test_decoding_accepts_an_empty_signed_ticket() -> None:
    assert list(SessionTicket.decode(sign(header(0)), KEY).entries()) == []
