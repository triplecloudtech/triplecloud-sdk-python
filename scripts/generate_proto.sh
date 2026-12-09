#!/usr/bin/env sh
# Regenerates the protobuf modules under src/triplecloud/agent_config from proto/.
# Run through `uv run` so that grpc_tools is the version the lock file pins.
set -eu
root=$(cd "$(dirname "$0")/.." && pwd)
well_known=$(python -c 'import grpc_tools, os; print(os.path.join(os.path.dirname(grpc_tools.__file__), "_proto"))')
out="$root/src"
rm -f "$out"/triplecloud/agent_config/v1/*_pb2.py "$out"/triplecloud/agent_config/v1/*_pb2.pyi
python -m grpc_tools.protoc \
    --proto_path="$root/proto" \
    --proto_path="$well_known" \
    --python_out="$out" \
    --pyi_out="$out" \
    "$root"/proto/triplecloud/agent_config/v1/*.proto
