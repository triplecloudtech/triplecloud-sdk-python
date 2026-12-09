"""What the vector runners share: loading a file, encoding its bundles, reading its cases and
contexts, comparing JSON values, and collecting failures. The formats are described in
`test-vectors/README.md`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from triplecloud.agent_config.v1 import bundle_pb2
from triplecloud.evaluator import RequestContext

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

VECTORS_DIRECTORY = Path(__file__).resolve().parent.parent / "test-vectors"


class CaseError(Exception):
    """A case that the runner cannot read, or whose result differs from its expectation."""


def load_vector_file(relative_path: str) -> Any:
    """The JSON of `test-vectors/<relative_path>`."""
    return json.loads((VECTORS_DIRECTORY / relative_path).read_text(encoding="utf-8"))


def read_fields(raw: Any, required: Sequence[str], optional: Sequence[str] = ()) -> dict[str, Any]:
    """The fields of the object `raw`, refusing a missing required field or an unknown one."""
    if not isinstance(raw, dict):
        message = f"expected an object, got {raw!r}"
        raise CaseError(message)
    unknown = sorted(set(raw) - set(required) - set(optional))
    if unknown:
        message = f"unknown fields {unknown}"
        raise CaseError(message)
    missing = [name for name in required if name not in raw]
    if missing:
        message = f"missing fields {missing}"
        raise CaseError(message)
    return dict(raw)


def run_cases(
    section: str, raw_cases: Sequence[Any], check_case: Callable[[dict[str, Any]], None]
) -> None:
    """Checks every case and fails once, listing every failure with the case's name."""
    assert raw_cases, f"no {section}"
    failures: list[str] = []
    for index, raw in enumerate(raw_cases):
        label = raw.get("name", f"case #{index}") if isinstance(raw, dict) else f"case #{index}"
        try:
            check_case(raw)
        except CaseError as error:
            failures.append(f"{label}: {error}")
    assert not failures, f"{len(failures)} of {len(raw_cases)} {section} failed:\n" + "\n".join(
        failures
    )


def exactly_one(case: Mapping[str, Any], first: str, second: str) -> tuple[str, Any] | None:
    """The one of two exclusive fields `case` sets, or `None` when it sets neither."""
    if first in case and second in case:
        message = f"both {first} and {second} are set"
        raise CaseError(message)
    for name in (first, second):
        if name in case:
            return name, case[name]
    return None


def _document_bytes(raw: Mapping[str, Any]) -> bytes:
    source = exactly_one(raw, "document", "document_text")
    if source is None:
        message = "neither document nor document_text is set"
        raise CaseError(message)
    name, value = source
    if name == "document_text":
        return str(value).encode("utf-8")
    return json.dumps(value, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def encode_bundle(raw: Any) -> bytes:
    """The bundle `raw` encoded as a `BundlePayload`, configs and pins in the order listed."""
    bundle = read_fields(
        raw, ["serial", "workspace_id", "environment", "configs"], ["min_sdk_feature_level"]
    )
    payload = bundle_pb2.BundlePayload(
        serial=bundle["serial"],
        workspace_id=bundle["workspace_id"],
        environment=bundle["environment"],
        min_sdk_feature_level=bundle.get("min_sdk_feature_level", 0),
    )
    for raw_config in bundle["configs"]:
        config = read_fields(
            raw_config, ["name", "version_id"], ["document", "document_text", "pins"]
        )
        overrides = payload.configs.add(
            name=config["name"],
            version_id=config["version_id"],
            document=_document_bytes(config),
        )
        for raw_pin in config.get("pins", []):
            pin = read_fields(
                raw_pin, ["end_user_org_id", "version_id"], ["document", "document_text"]
            )
            overrides.pins.add(
                end_user_org_id=pin["end_user_org_id"],
                version_id=pin["version_id"],
                document=_document_bytes(pin),
            )
    return payload.SerializeToString()


def bundle_payload(bundles: Mapping[str, Any], bundle_id: str) -> bytes:
    """The payload of the bundle `bundle_id` of `bundles`."""
    if bundle_id not in bundles:
        message = f"unknown bundle {bundle_id!r}"
        raise CaseError(message)
    return encode_bundle(bundles[bundle_id])


def read_context(raw: Any) -> RequestContext:
    """A request context of the vector format; `null` is refused for every field."""
    fields = read_fields(
        raw, [], ["end_user_id", "end_user_org_id", "session_id", "trace_id", "call_sequence"]
    )
    if any(value is None for value in fields.values()):
        message = "a context field is null"
        raise CaseError(message)
    return RequestContext(**fields)


def json_values_match(expected: Any, actual: Any) -> bool:
    """Whether two JSON values are equal, numbers compared as `test-vectors/README.md` states:
    integers exactly, a pair with a float as doubles, so `1` equals `1.0`.
    """
    if isinstance(expected, bool) or isinstance(actual, bool):
        return type(expected) is type(actual) and expected == actual
    if isinstance(expected, (int, float)) and isinstance(actual, (int, float)):
        if isinstance(expected, int) and isinstance(actual, int):
            return expected == actual
        return float(expected) == float(actual)
    if isinstance(expected, list) and isinstance(actual, list):
        return len(expected) == len(actual) and all(
            json_values_match(left, right) for left, right in zip(expected, actual, strict=True)
        )
    if isinstance(expected, dict) and isinstance(actual, dict):
        return expected.keys() == actual.keys() and all(
            json_values_match(value, actual[key]) for key, value in expected.items()
        )
    return type(expected) is type(actual) and expected == actual


def parse_parameter_values(text_by_name: Mapping[str, str]) -> dict[str, Any]:
    """Parameters served as JSON text, parsed; a value that does not parse is a case error."""
    try:
        return {name: json.loads(text) for name, text in text_by_name.items()}
    except json.JSONDecodeError as error:
        message = f"a parameter is not JSON: {error}"
        raise CaseError(message) from error


def check_parameters(
    field: str,
    expected: Any,
    text_field: str,
    expected_texts: Mapping[str, str],
    served: Mapping[str, str],
) -> list[str]:
    """The problems of `served` against a vector's values and exact texts."""
    problems: list[str] = []
    actual = parse_parameter_values(served)
    if not json_values_match(expected, actual):
        problems.append(f"{field}: expected {expected!r}, got {actual!r}")
    for name, expected_text in expected_texts.items():
        served_text = served.get(name)
        if served_text is None:
            problems.append(f"{text_field} {name!r}: parameter is missing")
        elif served_text != expected_text:
            problems.append(f"{text_field} {name!r}: expected {expected_text}, got {served_text}")
    return problems


def raise_problems(problems: Sequence[str]) -> None:
    """Raises one `CaseError` listing `problems`, if there are any."""
    if problems:
        raise CaseError("; ".join(problems))
