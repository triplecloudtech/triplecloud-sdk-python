# Python

Binding rules for the Python code under `src/`, for agents and contributors alike. The rules of the
repository as a whole live in [`AGENTS.md`](../../AGENTS.md); testing lives in
[`tests.md`](tests.md). This file is only about the language.

The linters are configured once, in `pyproject.toml`, and CI fails on every finding: `ruff check`,
`ruff format --check` and `mypy --strict`.

## Core principles

- Separation of responsibility first: every class, function and module has one.
- Correctness over cleverness; clarity over brevity. No code beyond what the task requires.
- The Rust SDK is the reference. A port keeps its behavior, its order of checks and its error
  kinds; it changes only what the language makes idiomatic. `test-vectors/` decides when the two
  disagree.

## Naming

The shared naming rules are in [`code.md`](code.md#naming). The forms below replace verb + object
for their kind.

- Modules, functions, methods and variables are `snake_case`, classes `PascalCase`, constants
  `SCREAMING_SNAKE_CASE`. A name the wire fixes (an attribute, a parameter name, a vector field)
  keeps its spelling.
- A read-only property is named after what it returns, never `get_`. An alternate constructor is a
  `classmethod` named `from_<source>` or `with_<thing>`.
- A name private to its module starts with `_`. Everything a package exports is listed in its
  `__init__.py` `__all__`.

## Documentation

- Every public module, class, function and method has a docstring stating its contract:
  guarantees, errors raised, invariants. A self-evident one needs one line.
- A `Raises:` section is expected wherever the failure modes are not obvious from the exception
  types alone.

## Types and errors

- The code type-checks under `mypy --strict`. `Any` crosses no public signature.
- Values are immutable where the Rust reference holds them by shared reference: frozen
  dataclasses, tuples, `Mapping` views.
- An error is an exception class of its own, one per kind of the Rust error enum it ports, under
  one base class per module so a caller can catch either. A check never raises a bare
  `ValueError`, `KeyError` or `AssertionError` to the caller.
- `assert` is for tests only; production code raises.

## Generated code

- `src/triplecloud/agent_config/` is generated from `proto/` by `scripts/generate_proto.sh` and
  never edited by hand; CI fails when it is not what the script produces.
