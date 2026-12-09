"""A strict JSON reader that walks objects and arrays itself and keeps the text of chosen values.

The document's parameter values are kept as the JSON text they were written with, so a number a
double cannot hold reaches the caller unrounded, as the Rust reference's `RawValue` keeps it. The
grammar is RFC 8259's: no `NaN` or `Infinity`, no trailing comma, no byte order mark, no control
character inside a string, and nothing but whitespace after the value.
"""

from __future__ import annotations

import json
import re
from json.scanner import make_scanner
from typing import TYPE_CHECKING, NoReturn

if TYPE_CHECKING:
    from collections.abc import Callable

_WHITESPACE = re.compile(r"[ \t\n\r]*")


class JsonShapeError(Exception):
    """The text is not JSON, or not JSON of the shape the reader asked for."""


def _refuse_constant(name: str) -> NoReturn:
    message = f"{name} is not JSON"
    raise JsonShapeError(message)


# Reads one JSON value of any kind starting at an index and returns it with the index after it; it
# is the scanner `json.loads` itself runs, with its strict string rules.
_scan_value = make_scanner(
    json.JSONDecoder(parse_constant=_refuse_constant, strict=True)  # type: ignore[arg-type]
)


def skip_whitespace(text: str, index: int) -> int:
    """The index of the first non-whitespace character at or after `index`."""
    match = _WHITESPACE.match(text, index)
    # The pattern matches the empty string, so a match always exists.
    return match.end() if match is not None else index


def fail_at(text: str, index: int, expectation: str) -> NoReturn:
    """Raises a `JsonShapeError` saying what was expected at `index`."""
    line = text.count("\n", 0, index) + 1
    column = index - (text.rfind("\n", 0, index) + 1) + 1
    message = f"expected {expectation} at line {line} column {column}"
    raise JsonShapeError(message)


def read_value(text: str, index: int) -> tuple[object, int]:
    """The JSON value starting at `index` and the index after it."""
    try:
        return _scan_value(text, index)
    except StopIteration:
        fail_at(text, index, "a JSON value")
    except json.JSONDecodeError as error:
        fail_at(text, error.pos, f"valid JSON ({error.msg})")


def read_text_value(text: str, index: int) -> tuple[str, int]:
    """The JSON value at `index` as its own text, and the index after it."""
    _, end = read_value(text, index)
    return text[index:end], end


def read_string(text: str, index: int) -> tuple[str, int]:
    """The JSON string at `index`, which must hold valid Unicode text (no lone surrogate)."""
    if not text.startswith('"', index):
        fail_at(text, index, "a string")
    value, end = read_value(text, index)
    if not isinstance(value, str):
        fail_at(text, index, "a string")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        fail_at(text, index, "a string of valid Unicode text")
    return value, end


def read_object(text: str, index: int, read_member: Callable[[str, int], int]) -> int:
    """Reads the object at `index`, handing each key and the index of its value to `read_member`.

    `read_member` reads the value and returns the index after it. Returns the index after the
    object.
    """
    index = skip_whitespace(text, index)
    if not text.startswith("{", index):
        fail_at(text, index, "an object")
    index = skip_whitespace(text, index + 1)
    if text.startswith("}", index):
        return index + 1
    while True:
        key, index = read_string(text, index)
        index = skip_whitespace(text, index)
        if not text.startswith(":", index):
            fail_at(text, index, "':'")
        index = read_member(key, skip_whitespace(text, index + 1))
        index = skip_whitespace(text, index)
        if text.startswith(",", index):
            index = skip_whitespace(text, index + 1)
        elif text.startswith("}", index):
            return index + 1
        else:
            fail_at(text, index, "',' or '}'")


def read_array(text: str, index: int, read_element: Callable[[int], int]) -> int:
    """Reads the array at `index`, handing the index of each element to `read_element`.

    `read_element` reads the element and returns the index after it. Returns the index after the
    array.
    """
    index = skip_whitespace(text, index)
    if not text.startswith("[", index):
        fail_at(text, index, "an array")
    index = skip_whitespace(text, index + 1)
    if text.startswith("]", index):
        return index + 1
    while True:
        index = skip_whitespace(text, read_element(index))
        if text.startswith(",", index):
            index = skip_whitespace(text, index + 1)
        elif text.startswith("]", index):
            return index + 1
        else:
            fail_at(text, index, "',' or ']'")


def decode_text(document: bytes) -> str:
    """The UTF-8 text of `document`; anything else is refused, a byte order mark included."""
    try:
        return document.decode("utf-8")
    except UnicodeDecodeError as error:
        message = f"the document is not UTF-8 at byte {error.start}"
        raise JsonShapeError(message) from error
