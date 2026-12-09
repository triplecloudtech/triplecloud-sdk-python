"""Runs `test-vectors/runtime/units.json`: the canonical trace id, the call sequence a trace scope
gives its calls through to the arm of a study that hashes each call, and the hashed unit of an
exposure.
"""

from __future__ import annotations

import json
from typing import Any

from tests.sdk.support import (
    WORKSPACE_ID,
    StubDelivery,
    TestSigner,
    full,
    key_list_body,
    payload,
)
from tests.vectors import CaseError, load_vector_file, read_fields, run_cases
from triplecloud.evaluator import EvaluatedConfig
from triplecloud.sdk import Parameter, Runtime, TraceId, TraceIdentity
from triplecloud.sdk.telemetry import exposure_context_id
from triplecloud.sdk.trace import InvalidTraceIdError, MalformedTraceIdError, TraceIdError

UNITS = read_fields(
    load_vector_file("runtime/units.json"),
    [
        "workspace_id",
        "config",
        "document",
        "trace_id_bytes_cases",
        "trace_id_hex_cases",
        "call_cases",
        "exposure_cases",
    ],
)
TEMPERATURE_BY_ARM = {"hot": 1.5, "cold": 0.1}
"""The temperature each arm of the document's study serves."""
ERROR_BY_TRACE_ID_ERROR: dict[type[TraceIdError], str] = {
    InvalidTraceIdError: "invalid",
    MalformedTraceIdError: "malformed",
}


def check_trace_id(read: Any, expect: Any) -> None:
    """Compare the trace id `read` gives, or the error it raises, with `expect`."""
    try:
        actual: Any = {"unit_id": str(read())}
    except TraceIdError as error:
        actual = ERROR_BY_TRACE_ID_ERROR[type(error)]
    if actual != expect:
        message = f"got {actual!r}, expected {expect!r}"
        raise CaseError(message)


def test_trace_ids_are_written_as_the_vectors_say() -> None:
    def check_bytes_case(raw: Any) -> None:
        case = read_fields(raw, ["name", "bytes", "expect"])
        check_trace_id(lambda: TraceId.from_bytes(bytes(case["bytes"])), case["expect"])

    def check_hex_case(raw: Any) -> None:
        case = read_fields(raw, ["name", "hex", "expect"])
        check_trace_id(lambda: TraceId.from_hex(case["hex"]), case["expect"])

    run_cases("trace_id_bytes_cases", UNITS["trace_id_bytes_cases"], check_bytes_case)
    run_cases("trace_id_hex_cases", UNITS["trace_id_hex_cases"], check_hex_case)


def test_calls_of_a_trace_hash_the_unit_ids_the_vectors_say() -> None:
    assert UNITS["workspace_id"] == WORKSPACE_ID
    signer = TestSigner("k1", 1)
    service = StubDelivery(key_list_body(signer))
    service.script([full(signer.sign(payload(1, json.dumps(UNITS["document"]))), "e1")])
    runtime = Runtime(service.start_delivery())
    temperature = Parameter("temperature", float, 0.0)

    def check_case(raw: Any) -> None:
        case = read_fields(raw, ["name", "trace_id_bytes", "calls"])
        trace_id = TraceId.from_bytes(bytes(case["trace_id_bytes"]))
        scope = runtime.join_trace(TraceIdentity(trace_id))
        for raw_call in case["calls"]:
            # The slot is for ports that expose it; this runtime exposes the arm it leads to.
            expected = read_fields(raw_call, ["call_sequence", "unit_id", "slot", "arm"])
            call = scope.begin_call(UNITS["config"])
            served = call.served
            arm = served.studies[0].arm_name if isinstance(served, EvaluatedConfig) else None
            actual = {
                "call_sequence": call.call_sequence,
                "unit_id": f"{trace_id}/{call.call_sequence}",
                "arm": arm,
                "temperature": call.read(temperature).value,
            }
            wanted = {
                "call_sequence": expected["call_sequence"],
                "unit_id": expected["unit_id"],
                "arm": expected["arm"],
                "temperature": TEMPERATURE_BY_ARM[expected["arm"]],
            }
            if actual != wanted:
                message = f"call {expected['call_sequence']}: got {actual}, expected {wanted}"
                raise CaseError(message)

    try:
        run_cases("call_cases", UNITS["call_cases"], check_case)
    finally:
        runtime.delivery.close()
        service.stop()


def test_exposures_hash_their_unit_as_the_vectors_say() -> None:
    def check_case(raw: Any) -> None:
        case = read_fields(raw, ["name", "workspace_id", "unit", "unit_id", "context_id"])
        actual = exposure_context_id(case["workspace_id"], case["unit"], case["unit_id"])
        if actual != case["context_id"]:
            message = f"got {actual}"
            raise CaseError(message)

    run_cases("exposure_cases", UNITS["exposure_cases"], check_case)
