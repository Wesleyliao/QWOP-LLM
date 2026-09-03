from __future__ import annotations

import hashlib
import json

import pytest

from qwop_llm.experiment_ledger import (
    ExperimentLedger,
    LedgerValidationError,
)


def _canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        allow_nan=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _rehash(record):
    hashed = {
        key: record[key]
        for key in (
            "ledger_version",
            "sequence",
            "previous_record_sha256",
            "payload",
        )
    }
    record["record_sha256"] = hashlib.sha256(_canonical(hashed)).hexdigest()


def _write_records(path, records, *, final_lf=True):
    raw = b"\n".join(_canonical(record) for record in records)
    if final_lf:
        raw += b"\n"
    path.write_bytes(raw)


def test_nonexistent_ledger_reads_empty_and_append_creates_parents(tmp_path):
    path = tmp_path / "nested" / "research" / "ledger.jsonl"
    ledger = ExperimentLedger(path)

    assert ledger.read() == []
    record = ledger.append({"event": "candidate_proposed"})

    assert path.is_file()
    assert record["ledger_version"] == 1
    assert record["sequence"] == 0
    assert record["previous_record_sha256"] is None
    assert record["payload"] == {"event": "candidate_proposed"}
    assert len(record["record_sha256"]) == 64
    assert ledger.read() == [record]


def test_append_builds_zero_based_hash_chain_and_canonical_jsonl(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = ExperimentLedger(path)
    first = ledger.append({"z": 1, "a": [True, None, "λ"]})
    second = ledger.append({"score": 2.5})

    assert second["sequence"] == 1
    assert second["previous_record_sha256"] == first["record_sha256"]
    assert path.read_bytes() == _canonical(first) + b"\n" + _canonical(second) + b"\n"
    assert ledger.read() == [first, second]


def test_hash_is_deterministic_across_payload_insertion_order(tmp_path):
    left = ExperimentLedger(tmp_path / "left.jsonl").append({"b": 2, "a": 1})
    right = ExperimentLedger(tmp_path / "right.jsonl").append({"a": 1, "b": 2})

    assert left["record_sha256"] == right["record_sha256"]


def test_payload_and_results_are_independent_deep_copies(tmp_path):
    ledger = ExperimentLedger(tmp_path / "ledger.jsonl")
    source = {"nested": {"values": [1, 2]}}
    appended = ledger.append(source)

    source["nested"]["values"].append(3)
    appended["payload"]["nested"]["values"].append(4)
    first_read = ledger.read()
    first_read[0]["payload"]["nested"]["values"].append(5)

    assert ledger.read()[0]["payload"] == {"nested": {"values": [1, 2]}}


@pytest.mark.parametrize("payload", [None, [], "event", 3])
def test_append_requires_mapping(payload, tmp_path):
    with pytest.raises(TypeError, match="payload must be a mapping"):
        ExperimentLedger(tmp_path / "ledger.jsonl").append(payload)


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({1: "bad-key"}, "object keys must be strings"),
        ({"value": (1, 2)}, "non-JSON value of type tuple"),
        ({"value": float("nan")}, "non-finite"),
        ({"value": float("inf")}, "non-finite"),
    ],
)
def test_append_rejects_non_json_payloads(payload, message, tmp_path):
    with pytest.raises(LedgerValidationError, match=message):
        ExperimentLedger(tmp_path / "ledger.jsonl").append(payload)


def test_append_rejects_cyclic_payload(tmp_path):
    payload = {}
    payload["self"] = payload

    with pytest.raises(LedgerValidationError, match="cyclic or too deep"):
        ExperimentLedger(tmp_path / "ledger.jsonl").append(payload)


def test_read_rejects_missing_final_lf_as_truncated(tmp_path):
    path = tmp_path / "ledger.jsonl"
    record = ExperimentLedger(path).append({"ok": True})
    _write_records(path, [record], final_lf=False)

    with pytest.raises(LedgerValidationError, match="truncated"):
        ExperimentLedger(path).read()


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        (b'{"broken":\n', "invalid JSON"),
        (b"[]\n", "envelope must be a JSON object"),
        (b"\n", "blank records"),
        (b"\xff\n", "invalid UTF-8"),
        (b'{"ledger_version":NaN}\n', "non-finite JSON number"),
        (b'{"x":1,"x":2}\n', "duplicate object key"),
    ],
)
def test_read_rejects_malformed_records(raw, message, tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_bytes(raw)

    with pytest.raises(LedgerValidationError, match=message):
        ExperimentLedger(path).read()


@pytest.mark.parametrize(
    ("mutation", "message"),
    [
        (lambda record: record.pop("payload"), "missing envelope fields"),
        (lambda record: record.update(extra=True), "unknown envelope fields"),
        (lambda record: record.update(ledger_version=2), "unsupported ledger_version"),
        (lambda record: record.update(ledger_version=True), "ledger_version must be integer"),
        (lambda record: record.update(sequence=True), "sequence must be an integer"),
        (lambda record: record.update(payload=[]), "payload must be a JSON object"),
        (lambda record: record.update(record_sha256="ABC"), "lowercase SHA-256"),
    ],
)
def test_read_rejects_invalid_envelope(mutation, message, tmp_path):
    path = tmp_path / "ledger.jsonl"
    record = ExperimentLedger(path).append({"event": "created"})
    mutation(record)
    _write_records(path, [record])

    with pytest.raises(LedgerValidationError, match=message):
        ExperimentLedger(path).read()


def test_read_rejects_payload_tampering(tmp_path):
    path = tmp_path / "ledger.jsonl"
    record = ExperimentLedger(path).append({"score": 1})
    record["payload"]["score"] = 999
    _write_records(path, [record])

    with pytest.raises(LedgerValidationError, match="record_sha256 mismatch"):
        ExperimentLedger(path).read()


def test_read_rejects_wrong_sequence_even_with_recomputed_hash(tmp_path):
    path = tmp_path / "ledger.jsonl"
    record = ExperimentLedger(path).append({"event": "created"})
    record["sequence"] = 4
    _rehash(record)
    _write_records(path, [record])

    with pytest.raises(LedgerValidationError, match="expected sequence 0, got 4"):
        ExperimentLedger(path).read()


def test_read_rejects_broken_previous_hash_even_with_recomputed_record_hash(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = ExperimentLedger(path)
    first = ledger.append({"event": "first"})
    second = ledger.append({"event": "second"})
    second["previous_record_sha256"] = "0" * 64
    _rehash(second)
    _write_records(path, [first, second])

    with pytest.raises(LedgerValidationError, match="previous_record_sha256 does not match"):
        ledger.read()


def test_append_refuses_to_extend_a_corrupt_ledger(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = ExperimentLedger(path)
    record = ledger.append({"event": "first"})
    record["payload"]["event"] = "rewritten"
    _write_records(path, [record])
    before = path.read_bytes()

    with pytest.raises(LedgerValidationError, match="record_sha256 mismatch"):
        ledger.append({"event": "must-not-append"})

    assert path.read_bytes() == before


def test_append_compare_and_swap_rejects_stale_or_wrong_head(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = ExperimentLedger(path)
    first = ledger.append({"event": "first"}, expected_head_sha256=None)

    with pytest.raises(LedgerValidationError, match="ledger head changed"):
        ledger.append({"event": "stale"}, expected_head_sha256=None)

    second = ledger.append(
        {"event": "second"}, expected_head_sha256=first["record_sha256"]
    )
    assert second["previous_record_sha256"] == first["record_sha256"]
    assert [record["payload"]["event"] for record in ledger.read()] == [
        "first",
        "second",
    ]


def test_append_compare_and_swap_rejects_invalid_expected_hash(tmp_path):
    with pytest.raises(LedgerValidationError, match="expected_head_sha256"):
        ExperimentLedger(tmp_path / "ledger.jsonl").append(
            {"event": "invalid"}, expected_head_sha256="ABC"
        )


def test_read_rejects_duplicate_keys_nested_in_payload(tmp_path):
    path = tmp_path / "ledger.jsonl"
    path.write_text(
        '{"ledger_version":1,"sequence":0,"previous_record_sha256":null,'
        '"payload":{"event":"a","event":"b"},"record_sha256":"'
        + "0" * 64
        + '"}\n',
        encoding="utf-8",
    )

    with pytest.raises(LedgerValidationError, match="duplicate object key 'event'"):
        ExperimentLedger(path).read()
