"""The state directory: the last good bundle and the key list it verifies with."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pathlib import Path

BUNDLE_FILE = "bundle.pb"
"""The file holding the last good `SignedBundle`, encoded exactly as it was verified."""
SIGNING_KEYS_FILE = "signing-keys.json"
"""The file holding the body of the last `200` of `GET /sdk/v1/signing-keys`, as served."""


class IncompleteStoreError(Exception):
    """Only one of the state directory's two files is present."""


class UnreadableStoreError(Exception):
    """A file of the state directory cannot be read."""


@dataclass(frozen=True)
class StoredBundle:
    """The bytes of both files of a directory, undecoded."""

    bundle: bytes
    signing_keys: bytes


class BundleStore:
    """The state directory. Each file is written atomically (to `<name>.tmp`, synced, then
    renamed over the target), so a reader sees a whole old file or a whole new one. The keys are
    written before the bundle, so a stored bundle's key is already stored.
    """

    def __init__(self, directory: Path) -> None:
        """The store in `directory`, which is created at the first write."""
        self._directory = directory

    def load(self) -> StoredBundle | None:
        """Both files; `None` when both are absent.

        Raises:
            IncompleteStoreError: one file is absent.
            UnreadableStoreError: a file cannot be read.

        """
        bundle = self._read_if_present(BUNDLE_FILE)
        signing_keys = self._read_if_present(SIGNING_KEYS_FILE)
        if bundle is None and signing_keys is None:
            return None
        if bundle is None or signing_keys is None:
            raise IncompleteStoreError
        return StoredBundle(bundle, signing_keys)

    def write_signing_keys(self, body: bytes) -> None:
        """Replace `SIGNING_KEYS_FILE` with `body`.

        Raises:
            OSError: the file could not be written; the previous one stays.

        """
        self._write_atomically(SIGNING_KEYS_FILE, body)

    def write_bundle(self, envelope: bytes) -> None:
        """Replace `BUNDLE_FILE` with `envelope`, the encoded `SignedBundle`.

        Raises:
            OSError: the file could not be written; the previous one stays.

        """
        self._write_atomically(BUNDLE_FILE, envelope)

    def _write_atomically(self, name: str, contents: bytes) -> None:
        self._directory.mkdir(parents=True, exist_ok=True)
        staging = self._directory / f"{name}.tmp"
        with staging.open("wb") as file:
            file.write(contents)
            file.flush()
            os.fsync(file.fileno())
        staging.replace(self._directory / name)

    def _read_if_present(self, name: str) -> bytes | None:
        try:
            return (self._directory / name).read_bytes()
        except FileNotFoundError:
            return None
        except OSError as error:
            raise UnreadableStoreError(name) from error
