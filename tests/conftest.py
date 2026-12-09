"""The adapters' frameworks need Python 3.11: their tests are left out on older versions."""

from __future__ import annotations

import os
import sys

collect_ignore_glob = (
    ["langchain_adapter/*", "pydantic_ai_adapter/*"] if sys.version_info < (3, 11) else []
)

# Pydantic AI prints a banner on the first run of a process without observability set up.
os.environ.setdefault("PYDANTIC_AI_NO_BANNER", "1")
