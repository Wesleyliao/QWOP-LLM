"""Strict, append-only experiment records with a verifiable hash chain.

The ledger is deliberately generic: the envelope establishes ordering and
integrity while ``payload`` is any JSON object owned by the caller.  Version 1
uses zero-based sequence numbers.  Record zero has
``previous_record_sha256: null``; later records point to the immediately
preceding record's hash.

Hashes are SHA-256 over compact, key-sorted UTF-8 JSON for the four envelope
fields other than ``record_sha256``.  Appends emit one canonical JSON object
and one LF in a single append-mode write, then flush it to durable storage.
Every append validates the existing ledger first, so damaged or truncated
history is never silently extended.
"""

from __future__ import annotations

from collections.abc import Mapping
import hashlib
import hmac
import json
import math
import os
from pathlib import Path
import re
from typing import Any, BinaryIO

try:  # Advisory locks prevent two local writers choosing the same sequence.
    import fcntl
except ImportError:  # pragma: no cover - the project targets macOS/Linux
    fcntl = None  # type: ignore[assignment]


LEDGER_VERSION = 1
GENESIS_SEQUENCE = 0

_ENVELOPE_FIELDS = frozenset(
    {
        "ledger_version",
        "sequence",
        "previous_record_sha256",
        "payload",
        "record_sha256",
    }
)
_HASHED_FIELDS = (
    "ledger_version",
    "sequence",
    "previous_record_sha256",
    "payload",
)
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_NO_EXPECTED_HEAD = object()


class LedgerValidationError(ValueError):
    """Raised when a payload or on-disk ledger violates the v1 contract."""


class _DuplicateKeyError(ValueError):
    pass


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise _DuplicateKeyError(f"duplicate object key {key!r}")
        result[key] = value
    return result


def _reject_json_constant(value: str) -> None:
    raise ValueError(f"non-finite JSON number {value!r}")


def _json_copy(value: Any, *, path: str) -> Any:
    """Validate and recursively copy one JSON value into built-in containers."""

    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise LedgerValidationError(f"{path} must not contain non-finite numbers")
        return value
    if isinstance(value, Mapping):
        copied: dict[str, Any] = {}
        for key, child in value.items():
            if not isinstance(key, str):
                raise LedgerValidationError(f"{path} object keys must be strings")
            copied[key] = _json_copy(child, path=f"{path}.{key}")
        return copied
    if isinstance(value, list):
        return [
            _json_copy(child, path=f"{path}[{index}]")
            for index, child in enumerate(value)
        ]
    raise LedgerValidationError(
        f"{path} contains non-JSON value of type {type(value).__name__}"
    )


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    try:
        text = json.dumps(
            value,
            ensure_ascii=False,
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
        return text.encode("utf-8")
    except (TypeError, ValueError, UnicodeError, RecursionError) as exc:
        raise LedgerValidationError(f"value cannot be encoded as canonical JSON: {exc}") from exc


def _calculate_record_sha256(record: Mapping[str, Any]) -> str:
    hashed = {field: record[field] for field in _HASHED_FIELDS}
    return hashlib.sha256(_canonical_bytes(hashed)).hexdigest()


def _parse_line(raw_line: bytes, *, line_number: int) -> dict[str, Any]:
    try:
        text = raw_line.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LedgerValidationError(
            f"line {line_number}: invalid UTF-8 at byte {exc.start}"
        ) from exc
    try:
        value = json.loads(
            text,
            object_pairs_hook=_object_without_duplicate_keys,
            parse_constant=_reject_json_constant,
        )
    except (json.JSONDecodeError, _DuplicateKeyError, ValueError, RecursionError) as exc:
        if isinstance(exc, json.JSONDecodeError):
            detail = f"invalid JSON at column {exc.colno}: {exc.msg}"
        else:
            detail = f"invalid JSON: {exc}"
        raise LedgerValidationError(f"line {line_number}: {detail}") from exc
    if not isinstance(value, dict):
        raise LedgerValidationError(f"line {line_number}: envelope must be a JSON object")
    return value


def _validate_record(
    record: Mapping[str, Any],
    *,
    expected_sequence: int,
    expected_previous_hash: str | None,
    line_number: int,
) -> dict[str, Any]:
    fields = frozenset(record)
    missing = sorted(_ENVELOPE_FIELDS - fields)
    unknown = sorted(fields - _ENVELOPE_FIELDS)
    if missing:
        raise LedgerValidationError(
            f"line {line_number}: missing envelope fields: {', '.join(missing)}"
        )
    if unknown:
        raise LedgerValidationError(
            f"line {line_number}: unknown envelope fields: {', '.join(unknown)}"
        )

    version = record["ledger_version"]
    if isinstance(version, bool) or not isinstance(version, int):
        raise LedgerValidationError(f"line {line_number}: ledger_version must be integer 1")
    if version != LEDGER_VERSION:
        raise LedgerValidationError(
            f"line {line_number}: unsupported ledger_version {version!r}"
        )

    sequence = record["sequence"]
    if isinstance(sequence, bool) or not isinstance(sequence, int):
        raise LedgerValidationError(f"line {line_number}: sequence must be an integer")
    if sequence != expected_sequence:
        raise LedgerValidationError(
            f"line {line_number}: expected sequence {expected_sequence}, got {sequence!r}"
        )

    previous_hash = record["previous_record_sha256"]
    if previous_hash != expected_previous_hash:
        raise LedgerValidationError(
            f"line {line_number}: previous_record_sha256 does not match sequence "
            f"{expected_sequence - 1}"
        )
    if previous_hash is not None and (
        not isinstance(previous_hash, str) or not _SHA256_RE.fullmatch(previous_hash)
    ):
        raise LedgerValidationError(
            f"line {line_number}: previous_record_sha256 must be null or lowercase SHA-256"
        )

    payload = record["payload"]
    if not isinstance(payload, Mapping):
        raise LedgerValidationError(f"line {line_number}: payload must be a JSON object")
    copied_payload = _json_copy(payload, path=f"line {line_number}.payload")

    claimed_hash = record["record_sha256"]
    if not isinstance(claimed_hash, str) or not _SHA256_RE.fullmatch(claimed_hash):
        raise LedgerValidationError(
            f"line {line_number}: record_sha256 must be a lowercase SHA-256"
        )

    copied: dict[str, Any] = {
        "ledger_version": version,
        "sequence": sequence,
        "previous_record_sha256": previous_hash,
        "payload": copied_payload,
        "record_sha256": claimed_hash,
    }
    calculated_hash = _calculate_record_sha256(copied)
    if not hmac.compare_digest(claimed_hash, calculated_hash):
        raise LedgerValidationError(f"line {line_number}: record_sha256 mismatch")
    return copied


def _read_records(raw: bytes) -> list[dict[str, Any]]:
    if not raw:
        return []
    if not raw.endswith(b"\n"):
        raise LedgerValidationError(
            "ledger is truncated: final record is not terminated by LF"
        )

    raw_lines = raw[:-1].split(b"\n")
    records: list[dict[str, Any]] = []
    previous_hash: str | None = None
    for index, raw_line in enumerate(raw_lines):
        line_number = index + 1
        if not raw_line:
            raise LedgerValidationError(f"line {line_number}: blank records are not allowed")
        parsed = _parse_line(raw_line, line_number=line_number)
        record = _validate_record(
            parsed,
            expected_sequence=GENESIS_SEQUENCE + index,
            expected_previous_hash=previous_hash,
            line_number=line_number,
        )
        records.append(record)
        previous_hash = record["record_sha256"]
    return records


def _lock(stream: BinaryIO, *, exclusive: bool) -> None:
    if fcntl is None:  # pragma: no cover - defensive portability fallback
        return
    operation = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
    fcntl.flock(stream.fileno(), operation)


class ExperimentLedger:
    """A versioned JSONL ledger whose records form a SHA-256 hash chain.

    ``read`` validates the complete file and returns newly allocated records.
    ``append`` snapshots the supplied payload, validates all prior records,
    appends sequence ``len(read())`` under an exclusive file lock, flushes and
    fsyncs, and returns a separate newly allocated record.
    """

    def __init__(self, path: str | Path):
        self.path = Path(path)

    def read(self) -> list[dict[str, Any]]:
        """Read and fully validate the ledger; a nonexistent path is empty."""

        try:
            with self.path.open("rb") as stream:
                _lock(stream, exclusive=False)
                raw = stream.read()
        except FileNotFoundError:
            return []
        return _read_records(raw)

    def append(
        self,
        payload: Mapping[str, Any],
        *,
        expected_head_sha256: str | None | object = _NO_EXPECTED_HEAD,
    ) -> dict[str, Any]:
        """Append a deep JSON snapshot and return an independent record copy.

        Supplying ``expected_head_sha256`` makes the append a compare-and-swap
        under the ledger's exclusive lock.  Pass ``None`` to require an empty
        ledger.  This lets higher-level multi-artifact workflows reject stale
        semantic decisions instead of merely serializing conflicting appends.
        """

        if not isinstance(payload, Mapping):
            raise TypeError("payload must be a mapping")
        if expected_head_sha256 is not _NO_EXPECTED_HEAD and (
            expected_head_sha256 is not None
            and (
                not isinstance(expected_head_sha256, str)
                or not _SHA256_RE.fullmatch(expected_head_sha256)
            )
        ):
            raise LedgerValidationError(
                "expected_head_sha256 must be null or a lowercase SHA-256"
            )
        try:
            payload_copy = _json_copy(payload, path="payload")
        except RecursionError as exc:
            raise LedgerValidationError(
                "payload nesting is cyclic or too deep for JSON"
            ) from exc

        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as stream:
            _lock(stream, exclusive=True)
            stream.seek(0)
            records = _read_records(stream.read())
            previous_hash = records[-1]["record_sha256"] if records else None
            if (
                expected_head_sha256 is not _NO_EXPECTED_HEAD
                and previous_hash != expected_head_sha256
            ):
                raise LedgerValidationError(
                    "ledger head changed before append: "
                    f"expected {expected_head_sha256!r}, got {previous_hash!r}"
                )
            record: dict[str, Any] = {
                "ledger_version": LEDGER_VERSION,
                "sequence": GENESIS_SEQUENCE + len(records),
                "previous_record_sha256": previous_hash,
                "payload": payload_copy,
            }
            record["record_sha256"] = _calculate_record_sha256(record)
            encoded = _canonical_bytes(record) + b"\n"

            # ``a+b`` opens the descriptor with O_APPEND.  One os.write keeps
            # the JSONL record indivisible between cooperating local writers.
            written = os.write(stream.fileno(), encoded)
            if written != len(encoded):  # pragma: no cover - rare I/O failure
                raise OSError(f"short ledger append: wrote {written} of {len(encoded)} bytes")
            os.fsync(stream.fileno())

        return _json_copy(record, path="record")


__all__ = [
    "ExperimentLedger",
    "GENESIS_SEQUENCE",
    "LEDGER_VERSION",
    "LedgerValidationError",
]
