"""Fails when `proto/` or `test-vectors/` differ from the Rust SDK's at the pinned commit.

The pin is `[tool.triplecloud.vendored]` in `pyproject.toml`. The trees are compared file by file,
byte for byte, in both directions, so a file added or removed on either side fails too.
"""

from __future__ import annotations

import io
import sys
import tarfile
import urllib.request
from pathlib import Path

import tomllib

ROOT = Path(__file__).resolve().parent.parent


def read_pin() -> tuple[str, str, list[str]]:
    """The repository, commit and paths `pyproject.toml` pins."""
    with (ROOT / "pyproject.toml").open("rb") as file:
        vendored = tomllib.load(file)["tool"]["triplecloud"]["vendored"]
    return vendored["repository"], vendored["commit"], vendored["paths"]


def fetch_upstream_files(repository: str, commit: str, paths: list[str]) -> dict[str, bytes]:
    """The files under `paths` at `commit`, keyed by their path from the repository root."""
    url = f"https://codeload.github.com/{repository}/tar.gz/{commit}"
    with urllib.request.urlopen(url, timeout=60) as response:
        archive = response.read()
    content_by_path: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        for member in tar.getmembers():
            # Every member sits under one top directory named after the repository and commit.
            relative = member.name.partition("/")[2]
            if member.isfile() and any(relative.startswith(f"{path}/") for path in paths):
                extracted = tar.extractfile(member)
                if extracted is not None:
                    content_by_path[relative] = extracted.read()
    return content_by_path


def read_local_files(paths: list[str]) -> dict[str, bytes]:
    """The files under `paths` here, keyed by their path from the repository root."""
    return {
        file.relative_to(ROOT).as_posix(): file.read_bytes()
        for path in paths
        for file in sorted((ROOT / path).rglob("*"))
        if file.is_file()
    }


def main() -> int:
    """Compares the trees and prints every difference; the exit status is 1 on any."""
    repository, commit, paths = read_pin()
    upstream = fetch_upstream_files(repository, commit, paths)
    local = read_local_files(paths)
    differences = sorted(
        path for path in upstream.keys() | local.keys() if upstream.get(path) != local.get(path)
    )
    if not upstream:
        print(f"{repository}@{commit} holds none of {paths}")
        return 1
    for path in differences:
        if path not in local:
            print(f"{path}: missing here")
        elif path not in upstream:
            print(f"{path}: not upstream")
        else:
            print(f"{path}: differs")
    if differences:
        print(f"{len(differences)} vendored files do not match {repository}@{commit}")
        return 1
    print(f"{len(local)} vendored files match {repository}@{commit}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
