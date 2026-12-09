"""Parameters as code declares them: each once, with its name, type and default, then read on
every call from the decision the held bundle makes.

A `ParameterSet` holds the declarations of one config and exports the JSON Schema the control
plane takes when the customer's CI publishes it: every property carries its `default`, and the
markers `x-call-scoped` and `x-prompt` where they are set. The SDK's own parameters, all named
under `RESERVED_PREFIX`, are part of every set.

A value reads into its declared type with pydantic in strict mode, so an override reads only
where the JSON value is of the declared type as written: `1.0` is not an integer, `"1"` is not a
number.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from typing import TYPE_CHECKING, Annotated, Any, Generic, TypeVar, cast, overload

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
)
from pydantic_core import PydanticSerializationError

from triplecloud.evaluator import EvaluatedConfig, InvalidConfig, NotInBundle

if TYPE_CHECKING:
    from collections.abc import Mapping

    from pydantic.json_schema import JsonSchemaMode

RESERVED_PREFIX = "tc."
"""The prefix of the SDK's own parameter names; a declaration of the customer's that starts with
it is refused."""
SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
"""The JSON Schema dialect of every exported schema."""

_CALL_SCOPED_KEY = "x-call-scoped"
_PROMPT_KEY = "x-prompt"
_DEFINITIONS_KEY = "$defs"
_U32_MAX = 2**32 - 1
_U64_MAX = 2**64 - 1

T = TypeVar("T")

ServedConfig = NotInBundle | InvalidConfig | EvaluatedConfig
"""What a call is served for one config: the evaluator's outcome for it."""


class DefaultReason(enum.Enum):
    """Why a call is served a parameter's default; the value is the reason as a span records
    it.
    """

    NO_DECISION = "no_decision"
    """The call has no decision: no bundle was ever held."""
    NOT_IN_BUNDLE = "not_in_bundle"
    """The bundle does not list the config."""
    INVALID_DOCUMENT = "invalid_document"
    """The document served for the config is refused by the evaluator."""
    NOT_OVERRIDDEN = "not_overridden"
    """The decision does not override the parameter."""
    OVERRIDE_MISMATCH = "override_mismatch"
    """The override does not read into the declared type: the code changed since the document
    was saved."""


@dataclass(frozen=True)
class OverrideSource:
    """The decision overrides the parameter: the document's value, or an assigned arm's."""


@dataclass(frozen=True)
class DefaultSource:
    """The declared default, for `reason`."""

    reason: DefaultReason


ValueSource = OverrideSource | DefaultSource
"""Where a served value came from."""


@dataclass(frozen=True)
class ParameterValue(Generic[T]):
    """The value a call is served for a parameter, and where it came from."""

    value: T
    source: ValueSource


class DeclarationError(Exception):
    """Why a declaration was refused."""


class EmptyNameError(DeclarationError):
    """The name is empty."""


class ReservedNameError(DeclarationError):
    """The name starts with `RESERVED_PREFIX`, which is the SDK's; the argument is the name."""


class DuplicateNameError(DeclarationError):
    """The set already declares the name; the argument is the name."""


class UnserializableDefaultError(DeclarationError):
    """The default does not serialize to JSON; the arguments are the name and why."""


class Parameter(Generic[T]):
    """One parameter of a config: its flat dotted name, the type its value reads into, and the
    default served whenever the bundle says nothing usable about it. Immutable.
    """

    __slots__ = ("_adapter", "_default", "_is_call_scoped", "_is_prompt", "_name", "_schema")

    @overload
    def __init__(
        self,
        name: str,
        value_type: type[T],
        default: T,
        *,
        schema: Mapping[str, object] | None = None,
        is_call_scoped: bool = False,
        is_prompt: bool = False,
    ) -> None: ...

    # A type form that is not a class, such as `float | None` or a `Literal`: `T` comes from the
    # annotation the parameter is assigned to.
    @overload
    def __init__(
        self,
        name: str,
        value_type: object,
        default: T,
        *,
        schema: Mapping[str, object] | None = None,
        is_call_scoped: bool = False,
        is_prompt: bool = False,
    ) -> None: ...

    def __init__(  # noqa: PLR0913 - the declaration and its markers, all keyword-only past three
        self,
        name: str,
        value_type: object,
        default: T,
        *,
        schema: Mapping[str, object] | None = None,
        is_call_scoped: bool = False,
        is_prompt: bool = False,
    ) -> None:
        """A parameter `name` reading into `value_type`, with `default`.

        Its schema is generated from `value_type` unless `schema` gives it; the export adds the
        `default` and the markers to it. `is_call_scoped` lets a study that assigns per call
        override it; `is_prompt` marks a `str` parameter a prompt, which the control plane shows
        and diffs as text.

        Raises:
            TypeError: `is_prompt` on a parameter whose type is not `str`.

        """
        if is_prompt and value_type is not str:
            message = f"parameter {name!r} is a prompt, so its type must be str"
            raise TypeError(message)
        self._name = name
        # The overloads tie `T` to `value_type`.
        self._adapter: TypeAdapter[T] = TypeAdapter(cast("type[T]", value_type))
        self._default = default
        self._schema = dict(schema) if schema is not None else None
        self._is_call_scoped = is_call_scoped
        self._is_prompt = is_prompt

    @property
    def name(self) -> str:
        """The parameter's name."""
        return self._name

    @property
    def default_value(self) -> T:
        """The value served when the bundle says nothing usable."""
        return self._default

    @property
    def is_call_scoped(self) -> bool:
        """Whether a study that assigns per call may override it."""
        return self._is_call_scoped

    @property
    def is_prompt(self) -> bool:
        """Whether the parameter is a prompt."""
        return self._is_prompt

    def read(self, served: ServedConfig | None) -> ParameterValue[T]:
        """The value a call is served from `served`, what the call was served for this
        parameter's config: the override when there is one and it reads into the declared type,
        otherwise the default. `None` is a call with no decision, as in safe mode.
        """
        if served is None:
            return self._serve_default(DefaultReason.NO_DECISION)
        if isinstance(served, NotInBundle):
            return self._serve_default(DefaultReason.NOT_IN_BUNDLE)
        if isinstance(served, InvalidConfig):
            return self._serve_default(DefaultReason.INVALID_DOCUMENT)
        raw = served.overrides.get(self._name)
        if raw is None:
            return self._serve_default(DefaultReason.NOT_OVERRIDDEN)
        try:
            value = self._adapter.validate_json(raw, strict=True)
        except ValidationError:
            return self._serve_default(DefaultReason.OVERRIDE_MISMATCH)
        return ParameterValue(value, OverrideSource())

    def _serve_default(self, reason: DefaultReason) -> ParameterValue[T]:
        return ParameterValue(self._default, DefaultSource(reason))


@dataclass(frozen=True)
class _Declared:
    """A parameter as a set holds it, apart from its type."""

    default: object
    adapter: TypeAdapter[Any]
    schema: dict[str, object] | None
    is_call_scoped: bool
    is_prompt: bool


class ParameterSet:
    """The parameters of one config: the SDK's own, and those the customer's code declares."""

    def __init__(self, config: str) -> None:
        """The set of config `config`, holding the SDK's own parameters."""
        self._config = config
        self._declared_by_name: dict[str, _Declared] = {}
        SdkParameters().declare_into(self)

    @property
    def config(self) -> str:
        """The config the set belongs to."""
        return self._config

    def declares(self, name: str) -> bool:
        """Whether the set declares `name`."""
        return name in self._declared_by_name

    @property
    def names(self) -> list[str]:
        """The declared names, in order."""
        return sorted(self._declared_by_name)

    def declare(self, parameter: Parameter[T]) -> ParameterSet:
        """Declare `parameter`; returns the set, so declarations chain.

        Raises:
            DeclarationError: the name is empty, reserved or already declared, or the default
                does not serialize.

        """
        if parameter.name.startswith(RESERVED_PREFIX):
            raise ReservedNameError(parameter.name)
        self._insert(parameter)
        return self

    def _insert(self, parameter: Parameter[Any]) -> None:
        """Declare `parameter` without the reserved-prefix rule: the SDK's own declarations."""
        # The parameter's own fields: a set is the parameter module's one other reader of them.
        name = parameter.name
        if not name:
            raise EmptyNameError
        if self.declares(name):
            raise DuplicateNameError(name)
        adapter = parameter._adapter  # noqa: SLF001
        try:
            default = adapter.dump_python(parameter.default_value, mode="json")
        except PydanticSerializationError as error:
            raise UnserializableDefaultError(name, str(error)) from error
        self._declared_by_name[name] = _Declared(
            default,
            adapter,
            parameter._schema,  # noqa: SLF001
            parameter.is_call_scoped,
            parameter.is_prompt,
        )

    def export_schema(self) -> dict[str, object]:
        """The JSON Schema of the set, as the control plane takes it: an object whose
        `properties` are the parameters, each with its `default` and its markers, and whose
        `$defs` hold the definitions the generated schemas share.
        """
        names = self.names
        generated: list[tuple[str, JsonSchemaMode, TypeAdapter[Any]]] = [
            (name, "validation", declared.adapter)
            for name in names
            if (declared := self._declared_by_name[name]).schema is None
        ]
        schema_by_key, definitions = TypeAdapter.json_schemas(
            generated, ref_template=f"#/{_DEFINITIONS_KEY}/{{model}}"
        )
        properties: dict[str, object] = {}
        for name in names:
            declared = self._declared_by_name[name]
            schema = dict(
                declared.schema
                if declared.schema is not None
                else schema_by_key[(name, "validation")]
            )
            schema["default"] = declared.default
            if declared.is_call_scoped:
                schema[_CALL_SCOPED_KEY] = True
            if declared.is_prompt:
                schema[_PROMPT_KEY] = True
            properties[name] = schema
        document: dict[str, object] = {
            "$schema": SCHEMA_DIALECT,
            "title": self._config,
            "type": "object",
            "properties": properties,
        }
        shared_definitions = definitions.get(_DEFINITIONS_KEY)
        if shared_definitions:
            document[_DEFINITIONS_KEY] = shared_definitions
        return document


_FROZEN = ConfigDict(frozen=True)
_U32 = Annotated[int, Field(ge=0, le=_U32_MAX)]
_U64 = Annotated[int, Field(ge=0, le=_U64_MAX)]


def _is_absent(value: object) -> bool:
    return value is None


class Endpoint(BaseModel):
    """One endpoint of a logical model's pool."""

    model_config = _FROZEN

    id: str
    """The id of a client the customer's code registered with the runtime. The bundle never
    carries a URL or a credential."""
    weight: _U32 = 1
    """The endpoint's share of the pool's calls, against the others' weights."""
    region: str | None = Field(default=None, exclude_if=_is_absent)
    """The region it serves from; an endpoint without one passes every region filter."""
    enabled: bool = True
    """Whether the pool may choose it."""


class RetryBudget(BaseModel):
    """`tc.retry_budget`: how many retries the replica may send against its successful calls."""

    model_config = _FROZEN

    ratio: float = 0.2
    """Retries allowed per successful call, over the budget's sliding window."""
    min_retries_per_second: float = 3.0
    """Retries per second allowed whatever the ratio, so a quiet replica can still retry."""


class RateLimit(BaseModel):
    """The limits of one logical model and priority class; an absent limit does not limit."""

    model_config = _FROZEN

    tokens_per_minute: _U64 | None = Field(default=None, exclude_if=_is_absent)
    """Tokens per minute."""
    requests_per_minute: _U64 | None = Field(default=None, exclude_if=_is_absent)
    """Requests per minute."""


class Guards(BaseModel):
    """`tc.guards`: the run guards of a trace, and the hourly cost of an agent on the replica; an
    absent guard does not trip.
    """

    model_config = _FROZEN

    max_steps: _U32 | None = Field(default=None, exclude_if=_is_absent)
    """LLM calls per trace."""
    max_retries_per_call: _U32 | None = Field(default=None, exclude_if=_is_absent)
    """Retries of one call."""
    max_run_cost_usd: float | None = Field(default=None, exclude_if=_is_absent)
    """Cost of one trace, in US dollars."""
    max_hourly_cost_usd: float | None = Field(default=None, exclude_if=_is_absent)
    """Cost of one agent name on the replica over the last hour, in US dollars."""


class ModelPrice(BaseModel):
    """The price of a provider model, in US dollars per million tokens."""

    model_config = _FROZEN

    input_usd_per_million: float
    """Input tokens."""
    output_usd_per_million: float
    """Output tokens."""
    cached_input_usd_per_million: float | None = Field(default=None, exclude_if=_is_absent)
    """Cached input tokens; without it they cost as input."""


class ToolDecision(enum.Enum):
    """What the adapter does with a tool call. The runtime only decides; the adapter enforces."""

    RUN = "run"
    """Run the tool."""
    USE_RECORDED_OUTPUT = "use_recorded_output"
    """Do not run the tool: answer with the output the caller recorded for it."""
    REFUSE = "refuse"
    """Do not run the tool: answer that it is refused in this mode."""


class ToolMode(enum.Enum):
    """How a tool runs; the value is its name in `tc.tool_modes`."""

    LIVE = "live"
    """As the agent's code runs it."""
    STUB = "stub"
    """Not run: the caller supplies its recorded output."""
    READ_ONLY = "read_only"
    """Run only if the customer marked it read-only; refused otherwise."""

    def decide(self, *, is_read_only: bool) -> ToolDecision:
        """What the adapter does with a tool in this mode; `is_read_only` is whether the customer
        marked the tool read-only.
        """
        if self is ToolMode.LIVE:
            return ToolDecision.RUN
        if self is ToolMode.STUB:
            return ToolDecision.USE_RECORDED_OUTPUT
        return ToolDecision.RUN if is_read_only else ToolDecision.REFUSE


EndpointPools = dict[str, list[Endpoint]]
"""`tc.endpoints`: logical model -> the endpoints that serve it."""
RateLimits = dict[str, dict[str, RateLimit]]
"""`tc.rate_limits`: logical model -> priority class -> limits."""
Prices = dict[str, ModelPrice]
"""`tc.prices`: provider model -> its price."""
ToolModes = dict[str, ToolMode]
"""`tc.tool_modes`: tool name -> how it runs."""


@dataclass(frozen=True)
class SdkParameters:
    """The SDK's own parameters, all under `tc.`, with defaults that change nothing: no pool, no
    limits, no guards, every tool live. A customer who sets none sees plain calls.
    """

    endpoints: Parameter[EndpointPools]
    """`tc.endpoints`, call-scoped."""
    region: Parameter[list[str]]
    """`tc.region`: the regions this replica may use; empty allows every region. The replica's
    own setting, so not call-scoped."""
    retry_budget: Parameter[RetryBudget]
    """`tc.retry_budget`, call-scoped."""
    rate_limits: Parameter[RateLimits]
    """`tc.rate_limits`, call-scoped."""
    guards: Parameter[Guards]
    """`tc.guards`, trace-scoped."""
    prices: Parameter[Prices]
    """`tc.prices`, call-scoped."""
    tool_modes: Parameter[ToolModes]
    """`tc.tool_modes`, trace-scoped."""

    def __init__(self) -> None:
        """Every parameter with its default."""
        object.__setattr__(
            self,
            "endpoints",
            Parameter("tc.endpoints", EndpointPools, {}, is_call_scoped=True),
        )
        object.__setattr__(self, "region", Parameter("tc.region", list[str], []))
        object.__setattr__(
            self,
            "retry_budget",
            Parameter("tc.retry_budget", RetryBudget, RetryBudget(), is_call_scoped=True),
        )
        object.__setattr__(
            self,
            "rate_limits",
            Parameter("tc.rate_limits", RateLimits, {}, is_call_scoped=True),
        )
        object.__setattr__(self, "guards", Parameter("tc.guards", Guards, Guards()))
        object.__setattr__(self, "prices", Parameter("tc.prices", Prices, {}, is_call_scoped=True))
        object.__setattr__(self, "tool_modes", Parameter("tc.tool_modes", ToolModes, {}))

    def declare_into(self, parameter_set: ParameterSet) -> None:
        """Declare every parameter in `parameter_set`, which holds none of them yet."""
        for parameter in (
            self.endpoints,
            self.region,
            self.retry_budget,
            self.rate_limits,
            self.guards,
            self.prices,
            self.tool_modes,
        ):
            parameter_set._insert(parameter)  # noqa: SLF001
