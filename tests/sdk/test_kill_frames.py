"""Reading the kill stream: frames split across chunks, and the kill a frame carries only when its
id is a serial and its data the canonical base64 of a whole kill command.
"""

from __future__ import annotations

import base64
import string

import pytest

from tests.sdk.support import TestSigner, kill_event, payload
from triplecloud.agent_config.v1 import delivery_pb2
from triplecloud.sdk.delivery import KillSeverity
from triplecloud.sdk.delivery._sse import SseFrame, SseFrameDecoder
from triplecloud.sdk.delivery._state import ReceivedKill, _serial_of_event_id

SIGNER = TestSigner("k1", 1)
DOCUMENT = '{"parameters": {}, "studies": []}'


def test_a_frame_split_across_chunks_with_crlf_is_decoded_whole() -> None:
    decoder = SseFrameDecoder()

    assert decoder.push(b"id: 7\r\nevent: kill\r") == []
    frames = decoder.push(b"\ndata: a\r\ndata: b\r\n\r\n: ping\n\n")

    assert frames == [SseFrame("7", "kill", "a\nb"), SseFrame(is_comment=True)]


def test_unknown_fields_are_skipped() -> None:
    assert SseFrameDecoder().push(b"retry: 10\nevent: resync\n\n") == [SseFrame(event="resync")]


@pytest.mark.parametrize(
    ("event_id", "serial"),
    [
        ("42", 42),
        ("0", None),
        ("+7", None),
        (" 7", None),
        ("", None),
        ("\N{ARABIC-INDIC DIGIT SEVEN}", None),
        (str(1 << 64), None),
    ],
)
def test_an_event_id_is_a_serial_only_when_it_is_digits_above_zero(
    event_id: str, serial: int | None
) -> None:
    assert _serial_of_event_id(event_id) == serial


def kill_frame(serial: int, severity: delivery_pb2.KillSeverity) -> SseFrame:
    bundle = SIGNER.sign(payload(serial, DOCUMENT))
    (frame,) = SseFrameDecoder().push(kill_event(serial, severity, bundle).encode())
    return frame


def test_a_kill_frame_carries_its_serial_severity_target_and_bundle() -> None:
    received = ReceivedKill.from_frame(kill_frame(9, delivery_pb2.KILL_SEVERITY_BEST_EFFORT))

    assert received is not None
    kill, bundle = received
    assert (kill.serial, kill.severity, kill.target.config) == (
        9,
        KillSeverity.BEST_EFFORT,
        "support-agent",
    )
    assert bundle.key_id == "k1"
    unspecified = ReceivedKill.from_frame(kill_frame(9, delivery_pb2.KILL_SEVERITY_UNSPECIFIED))
    assert unspecified is not None
    assert unspecified[0].severity is KillSeverity.CRITICAL


def test_a_kill_frame_whose_id_is_not_a_serial_carries_no_kill() -> None:
    frame = kill_frame(9, delivery_pb2.KILL_SEVERITY_CRITICAL)

    assert ReceivedKill.from_frame(SseFrame("9x", "kill", frame.data)) is None
    assert ReceivedKill.from_frame(SseFrame(None, "kill", frame.data)) is None


def test_a_kill_frame_whose_data_is_not_canonical_base64_carries_no_kill() -> None:
    # A serial whose command does not fill its last base64 quantum, so the encoding is padded.
    frame = next(
        frame
        for serial in range(9, 12)
        if (frame := kill_frame(serial, delivery_pb2.KILL_SEVERITY_CRITICAL)).data.endswith("=")
    )
    unpadded = frame.data.rstrip("=")
    padding = frame.data[len(unpadded) :]
    alphabet = string.ascii_uppercase + string.ascii_lowercase + string.digits + "+/"
    last_digit = alphabet[alphabet.index(unpadded[-1]) | 1]
    stray_bits = unpadded[:-1] + last_digit + padding
    # A lenient decoder reads the same command from both.
    assert base64.b64decode(stray_bits) == base64.b64decode(frame.data)
    assert base64.b64decode(unpadded + "==") == base64.b64decode(frame.data)

    assert ReceivedKill.from_frame(frame) is not None
    for data in (unpadded, stray_bits, f" {frame.data}"):
        assert ReceivedKill.from_frame(SseFrame(frame.id, "kill", data)) is None
