"""Parameters as code declares them: the reads a call is served from its decision, the refused
declarations, and the schema the customer's CI publishes, checked as the control plane checks
it.
"""

from __future__ import annotations

from typing import Any, Literal

import jsonschema
import pytest
from pydantic import BaseModel, ConfigDict

from tests.sdk.support import CONFIG, payload
from triplecloud.evaluator import EvaluatedConfig, NotInBundle, RequestContext, Snapshot
from triplecloud.sdk.parameters import (
    RESERVED_PREFIX,
    SCHEMA_DIALECT,
    DeclarationError,
    DefaultReason,
    DefaultSource,
    DuplicateNameError,
    EmptyNameError,
    Endpoint,
    OverrideSource,
    Parameter,
    ParameterSet,
    ReservedNameError,
    SdkParameters,
    ServedConfig,
    ToolDecision,
    ToolMode,
    UnserializableDefaultError,
)


class Sampling(BaseModel):
    model_config = ConfigDict(frozen=True)

    temperature: float
    top_p: float


def served(document: str) -> ServedConfig:
    """What a call is served for `support-agent` from a bundle whose document is `document`."""
    snapshot = Snapshot.from_payload(payload(3, document))
    return snapshot.evaluate([CONFIG], RequestContext()).configs[0].outcome


TEMPERATURE = Parameter("temperature", float, 0.2, is_call_scoped=True)
EVALUATED = served('{"parameters": {"temperature": 0.9, "model": 7}, "studies": []}')


@pytest.mark.parametrize(
    ("decision", "value", "source"),
    [
        (None, 0.2, DefaultSource(DefaultReason.NO_DECISION)),
        (NotInBundle(), 0.2, DefaultSource(DefaultReason.NOT_IN_BUNDLE)),
        (served('{"parameters": 1}'), 0.2, DefaultSource(DefaultReason.INVALID_DOCUMENT)),
        (EVALUATED, 0.9, OverrideSource()),
    ],
    ids=["no decision", "not in bundle", "invalid document", "overridden"],
)
def test_a_read_serves_the_override_or_the_default_with_its_reason(
    decision: ServedConfig | None, value: float, source: object
) -> None:
    read = TEMPERATURE.read(decision)

    assert (read.value, read.source) == (value, source)


def test_a_parameter_the_decision_does_not_override_reads_its_default() -> None:
    read = Parameter("max_tokens", int, 512).read(EVALUATED)

    assert read.value == 512
    assert read.source == DefaultSource(DefaultReason.NOT_OVERRIDDEN)


@pytest.mark.parametrize(
    ("value_type", "default", "override"),
    [
        # The document says `model` is a number; the code now declares a string.
        (str, "gpt-5", '{"model": 7}'),
        # Strict reads: a number written as text, a float for an integer, a string for a bool.
        (float, 0.5, '{"model": "0.9"}'),
        (int, 3, '{"model": 1.0}'),
        (bool, False, '{"model": "true"}'),
        (int, 3, '{"model": null}'),
    ],
)
def test_an_override_that_does_not_read_into_the_declared_type_serves_the_default(
    value_type: type[Any], default: object, override: str
) -> None:
    decision = served(f'{{"parameters": {override}, "studies": []}}')

    read = Parameter("model", value_type, default).read(decision)

    assert read.value == default
    assert read.source == DefaultSource(DefaultReason.OVERRIDE_MISMATCH)


def test_an_integer_override_reads_into_a_float_parameter() -> None:
    read = TEMPERATURE.read(served('{"parameters": {"temperature": 1}, "studies": []}'))

    assert read.value == 1.0
    assert read.source == OverrideSource()


def test_a_read_of_a_structured_parameter_takes_the_whole_override() -> None:
    decision = served(
        '{"parameters": {"sampling": {"temperature": 0.7, "top_p": 0.5}}, "studies": []}'
    )
    sampling = Parameter("sampling", Sampling, Sampling(temperature=0.2, top_p=1.0))

    read = sampling.read(decision)

    assert read.value == Sampling(temperature=0.7, top_p=0.5)
    assert read.source == OverrideSource()


def test_a_served_config_keeps_the_version_and_what_each_study_did() -> None:
    decision = served(
        '{"parameters": {"temperature": 0.2}, "studies": [{'
        '"name": "hot", "unit": "trace", "layer": "calls", "salt": "s",'
        '"fallback": {"exclude": true},'
        '"arms": [{"name": "hot", "slots": [0, 10000], "parameters": {"temperature": 1.5}}]'
        "}]}"
    )

    assert isinstance(decision, EvaluatedConfig)
    assert decision.version_id == "v3"
    assert not decision.is_pinned
    assert len(decision.studies) == 1
    # The request names no trace, and the study excludes requests without its unit.
    assert decision.studies[0].study_name == "hot"
    assert decision.studies[0].arm_name is None


@pytest.mark.parametrize(
    ("name", "error"),
    [
        ("", EmptyNameError),
        ("tc.endpoints", ReservedNameError),
        ("tc.mine", ReservedNameError),
        ("temperature", DuplicateNameError),
    ],
)
def test_a_declaration_is_refused_for_an_empty_reserved_or_repeated_name(
    name: str, error: type[DeclarationError]
) -> None:
    parameter_set = ParameterSet(CONFIG).declare(TEMPERATURE)

    with pytest.raises(error):
        parameter_set.declare(Parameter(name, float, 1.0))


def test_only_the_reserved_prefix_is_reserved() -> None:
    parameter_set = ParameterSet(CONFIG).declare(Parameter("router.tc.weight", float, 1.0))

    assert parameter_set.declares("router.tc.weight")


def test_a_default_that_does_not_serialize_is_refused() -> None:
    parameter_set = ParameterSet(CONFIG)

    with pytest.raises(UnserializableDefaultError) as raised:
        parameter_set.declare(Parameter("opaque", object, object()))

    assert raised.value.args[0] == "opaque"
    assert not parameter_set.declares("opaque")


def test_a_prompt_must_be_text() -> None:
    with pytest.raises(TypeError):
        Parameter("prompt.system", int, 1, is_prompt=True)


def test_every_set_declares_the_sdk_parameters() -> None:
    names = ParameterSet(CONFIG).names

    assert names == [
        "tc.endpoints",
        "tc.guards",
        "tc.prices",
        "tc.rate_limits",
        "tc.region",
        "tc.retry_budget",
        "tc.tool_modes",
    ]
    assert all(name.startswith(RESERVED_PREFIX) for name in names)


def test_the_sdk_parameters_read_their_shapes_from_a_bundle() -> None:
    sdk = SdkParameters()
    decision = served(
        '{"parameters": {"tc.endpoints": {"fast": [{"id": "east", "weight": 3, '
        '"region": "us"}, {"id": "west"}]}, "tc.tool_modes": {"search": "read_only"}, '
        '"tc.guards": {"max_steps": 4, "unknown_guard": 1}}, "studies": []}'
    )

    pools = sdk.endpoints.read(decision)
    modes = sdk.tool_modes.read(decision)
    guards = sdk.guards.read(decision)

    assert pools.value == {
        "fast": [
            Endpoint(id="east", weight=3, region="us"),
            Endpoint(id="west", weight=1, region=None, enabled=True),
        ]
    }
    assert modes.value == {"search": ToolMode.READ_ONLY}
    # A field the code does not know is skipped, as the Rust SDK's reader skips it.
    assert guards.value.max_steps == 4
    assert guards.value.max_run_cost_usd is None


@pytest.mark.parametrize(
    ("mode", "is_read_only", "decision"),
    [
        (ToolMode.LIVE, False, ToolDecision.RUN),
        (ToolMode.STUB, True, ToolDecision.USE_RECORDED_OUTPUT),
        (ToolMode.READ_ONLY, True, ToolDecision.RUN),
        (ToolMode.READ_ONLY, False, ToolDecision.REFUSE),
    ],
)
def test_a_tool_mode_decides_what_the_adapter_does(
    mode: ToolMode, *, is_read_only: bool, decision: ToolDecision
) -> None:
    assert mode.decide(is_read_only=is_read_only) is decision


def exported_set() -> ParameterSet:
    return (
        ParameterSet(CONFIG)
        .declare(TEMPERATURE)
        .declare(Parameter("prompt.system", str, "You help.", is_prompt=True))
        .declare(Parameter("sampling", Sampling, Sampling(temperature=0.2, top_p=1.0)))
        .declare(
            Parameter(
                "tone",
                str,
                "short",
                schema={"enum": ["short", "long"]},
            )
        )
        .declare(Parameter("mode", Literal["fast", "slow"], "fast"))
    )


def test_an_exported_schema_carries_defaults_and_markers() -> None:
    schema = exported_set().export_schema()

    assert schema["$schema"] == SCHEMA_DIALECT
    assert schema["title"] == CONFIG
    assert schema["type"] == "object"
    properties = schema["properties"]
    assert isinstance(properties, dict)
    assert len(properties) == 12
    assert properties["temperature"] == {"type": "number", "default": 0.2, "x-call-scoped": True}
    assert properties["prompt.system"] == {
        "type": "string",
        "default": "You help.",
        "x-prompt": True,
    }
    assert properties["tone"] == {"enum": ["short", "long"], "default": "short"}
    assert properties["sampling"]["default"] == {"temperature": 0.2, "top_p": 1.0}
    assert properties["tc.endpoints"]["x-call-scoped"] is True
    assert "x-call-scoped" not in properties["tc.region"]
    assert "x-call-scoped" not in properties["tc.guards"]
    # Optional fields with no value are left out of a default, as the Rust SDK writes them.
    assert properties["tc.guards"]["default"] == {}


def test_an_exported_schema_passes_the_publish_rules_and_validates_its_own_defaults() -> None:
    schema = exported_set().export_schema()
    jsonschema.Draft202012Validator.check_schema(schema)
    validator = jsonschema.Draft202012Validator(schema)
    properties = schema["properties"]
    assert isinstance(properties, dict)

    for name, property_schema in properties.items():
        assert "default" in property_schema, name
        assert validator.is_valid({name: property_schema["default"]}), name


@pytest.mark.parametrize(
    ("name", "value", "is_valid"),
    [
        ("temperature", "hot", False),
        ("tone", "medium", False),
        ("mode", "medium", False),
        ("sampling", {"temperature": 1.0}, False),
        ("tc.tool_modes", {"search": "sometimes"}, False),
        ("tc.tool_modes", {"search": "read_only"}, True),
        ("tc.endpoints", {"fast": [{"id": "openai-east", "weight": 3}]}, True),
        ("tc.endpoints", {"fast": [{"weight": 3}]}, False),
        ("tc.endpoints", {"fast": [{"id": "openai-east", "weight": -1}]}, False),
    ],
)
def test_an_exported_schema_refuses_an_override_of_the_wrong_shape(
    name: str, value: object, *, is_valid: bool
) -> None:
    validator = jsonschema.Draft202012Validator(exported_set().export_schema())

    assert validator.is_valid({name: value}) is is_valid
