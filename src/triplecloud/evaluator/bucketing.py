"""Puts a unit in a slot.

The slot is a function of the study's salt, the workspace, the kind of unit and its id, so one
unit always lands in the same slot of the same study, and one string used as two kinds of unit
lands in two slots. `test-vectors/hash.json` pins the layout byte for byte.
"""

from __future__ import annotations

import hashlib
import struct

from triplecloud.evaluator.document import SLOT_COUNT, StudyUnit

SLOT_HASH_DOMAIN = b"triplecloud.evaluator.v1.slot\0"
"""What the hashed message starts with: the ASCII name of the hash, then a zero byte."""


def compute_slot_digest(salt: str, workspace_id: str, unit: StudyUnit, unit_id: str) -> bytes:
    """The SHA-256 digest a slot is taken from.

    The message is `SLOT_HASH_DOMAIN`, then, for the salt, the workspace id, the wire name of the
    unit and the unit id, the UTF-8 byte length as a big-endian u32 followed by the bytes.

    Raises:
        UnicodeEncodeError: a field holds a lone surrogate, which no UTF-8 text can.

    """
    digest = hashlib.sha256(SLOT_HASH_DOMAIN)
    for field in (salt, workspace_id, unit.value, unit_id):
        encoded = field.encode("utf-8")
        digest.update(struct.pack(">I", len(encoded)))
        digest.update(encoded)
    return digest.digest()


def compute_slot(salt: str, workspace_id: str, unit: StudyUnit, unit_id: str) -> int:
    """The slot of a unit, in `range(SLOT_COUNT)`: the first 8 bytes of
    `compute_slot_digest`, big-endian, modulo `SLOT_COUNT`.

    The empty string hashes like any other; the context never yields an empty id.
    """
    prefix = compute_slot_digest(salt, workspace_id, unit, unit_id)[:8]
    return int.from_bytes(prefix, "big") % SLOT_COUNT
