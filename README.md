# triplecloud-sdk-python

The public Python SDK repository of TripleCloud. Its `triplecloud.evaluator` package reads the
config bundles that the TripleCloud control plane signs and resolves a config from them, with no
I/O. `triplecloud.sdk` is the agent runtime: it keeps the signed bundle of an environment from
the delivery service, serves each LLM call of a trace its config, and records what it served in
OpenTelemetry. `triplecloud.langchain` and `triplecloud.pydantic_ai` adapt LangChain and Pydantic
AI agents to the runtime; install them with the `langchain` and `pydantic-ai` extras. It ports the
[Rust SDK](https://github.com/triplecloudtech/triplecloud-sdk-rust) and passes the same
`test-vectors/`.

```sh
uv sync
uv run pytest
uv run ruff format --check
uv run ruff check
uv run mypy
uv run scripts/generate_proto.sh
uv run scripts/check_vendored.py
```
