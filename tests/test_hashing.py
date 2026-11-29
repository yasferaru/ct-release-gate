"""Canonical JSON and entry-hash determinism."""

from __future__ import annotations

import math

import pytest

from conftest import MODEL, TS
from ctgate.hashing import canonical_json, sha256_bytes
from ctgate.ledger.ledger import GENESIS_HASH, build_entry, entry_hash


def test_canonical_json_sorted_no_whitespace() -> None:
    assert canonical_json({"b": 1, "a": [1, {"d": 2, "c": "é"}]}) == (
        '{"a":[1,{"c":"é","d":2}],"b":1}'.encode()
    )


def test_canonical_json_independent_of_key_order() -> None:
    a = {"x": 1, "y": {"p": 2, "q": 3}}
    b = {"y": {"q": 3, "p": 2}, "x": 1}
    assert canonical_json(a) == canonical_json(b)


def test_canonical_json_rejects_nan() -> None:
    with pytest.raises(ValueError):
        canonical_json({"v": math.nan})


def _fixed_entry() -> dict[str, object]:
    return build_entry(
        prev=None,
        event="thresholds_declared",
        actor="nina",
        run_id="run-1",
        ts=TS,
        model=MODEL,
        thresholds_sha256="a" * 64,
        payload={"files": {"thresholds.yaml": "a" * 64}},
    )


def test_genesis_entry() -> None:
    e = _fixed_entry()
    assert e["seq"] == 0
    assert e["prev_hash"] == GENESIS_HASH == "0" * 64


def test_hash_is_sha256_of_canonical_entry_without_hash() -> None:
    e = _fixed_entry()
    without = {k: v for k, v in e.items() if k != "hash"}
    assert e["hash"] == sha256_bytes(canonical_json(without))
    assert entry_hash(e) == e["hash"]  # the stored "hash" key is ignored


def test_hash_independent_of_key_order_and_repeatable() -> None:
    e = _fixed_entry()
    reordered = dict(reversed(list(e.items())))
    assert entry_hash(reordered) == entry_hash(e) == _fixed_entry()["hash"]


def test_hash_known_vector() -> None:
    # Locks the hashing scheme: if this changes, every existing ledger stops verifying.
    assert _fixed_entry()["hash"] == (
        "790058716b553f25c10b52dfb9ae6d04226b3ace62c9feece92dab6f10009e46"
    )


def test_any_field_change_changes_hash() -> None:
    e = _fixed_entry()
    for key, value in [("actor", "nina2"), ("seq", 1), ("payload", {}), ("run_id", "run-2")]:
        assert entry_hash({**e, key: value}) != e["hash"]
