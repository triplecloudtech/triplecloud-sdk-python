"""Splitting a Server-Sent Events stream into frames, read as the SSE format tells a client to."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SseFrame:
    """One frame of an event stream."""

    id: str | None = None
    event: str | None = None
    data: str = ""
    is_comment: bool = False
    """Whether the frame holds only comments, which a service sends as a heartbeat."""

    @classmethod
    def from_block(cls, block: str) -> SseFrame:
        """The frame of `block`, its LF-ended lines without the blank line that ends it. A field
        other than `id`, `event` and `data` (`retry` included) is skipped.
        """
        frame_id: str | None = None
        event: str | None = None
        data_lines: list[str] = []
        is_comment = True
        for line in block.split("\n"):
            if line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "id":
                frame_id = value
            elif field == "event":
                event = value
            elif field == "data":
                data_lines.append(value)
            else:
                continue
            is_comment = False
        return cls(frame_id, event, "\n".join(data_lines), is_comment)


class SseFrameDecoder:
    """Splits the bytes of an event stream into frames, whatever chunks they arrive in. Lines may
    end with CRLF, LF or CR; bytes that are not UTF-8 decode to U+FFFD.
    """

    def __init__(self) -> None:
        """A decoder at the start of a stream."""
        # Bytes past the last complete frame, kept as bytes so a character split across two
        # chunks is decoded whole.
        self._buffer = bytearray()
        # How many leading bytes of the buffer were searched for a frame end without finding one.
        self._searched_length = 0
        # Whether the last byte pushed was a CR, which already ended a line: an LF right after it
        # ends no second line.
        self._is_last_byte_cr = False

    def push(self, chunk: bytes) -> list[SseFrame]:
        """The frames that `chunk` completes, in order; the bytes of a frame still open wait for
        the next chunk.
        """
        self._push_with_lf_line_ends(chunk)
        frames: list[SseFrame] = []
        while True:
            # A frame end may straddle the last searched byte and the first new one.
            start = max(self._searched_length - 1, 0)
            end = self._buffer.find(b"\n\n", start)
            if end < 0:
                self._searched_length = len(self._buffer)
                return frames
            block = bytes(self._buffer[: end + 2])
            del self._buffer[: end + 2]
            self._searched_length = 0
            frames.append(SseFrame.from_block(block.decode("utf-8", "replace").rstrip("\n")))

    def _push_with_lf_line_ends(self, chunk: bytes) -> None:
        """Append `chunk` with every CRLF and every lone CR as an LF."""
        if not chunk:
            return
        text = chunk.replace(b"\r\n", b"\n").replace(b"\r", b"\n")
        # A CRLF split across chunks: the CR already ended the line.
        if self._is_last_byte_cr and chunk.startswith(b"\n"):
            text = text[1:]
        self._buffer += text
        self._is_last_byte_cr = chunk.endswith(b"\r")
