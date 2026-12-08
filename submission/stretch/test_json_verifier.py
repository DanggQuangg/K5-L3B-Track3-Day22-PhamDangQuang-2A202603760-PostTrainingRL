"""Tests for Bonus S3 strict JSON `net_quantity` verifier."""

import pytest

from submission.stretch.json_verifier import (
    parse_json_net_quantity,
    verify_json_net_quantity,
)


@pytest.mark.parametrize(
    "text,answer,expected",
    [
        ('{"net_quantity": 135}', "135", 1.0),
        ('  {"net_quantity": -24}  \n', "-24", 1.0),
        ('{"net_quantity": 0}', "0", 1.0),
        ('{"reasoning": "120 + 45 - 30 = 135", "net_quantity": 135}', "135", 1.0),
    ],
)
def test_valid_json_net_quantity(text, answer, expected):
    assert verify_json_net_quantity(text, answer, truncated=False) == expected


@pytest.mark.parametrize(
    "text,answer",
    [
        # Duplicate keys at top level (last-write-wins exploit blocked)
        ('{"net_quantity": 999, "net_quantity": 12}', "12"),
        ('{"net_quantity": 12, "net_quantity": 12}', "12"),
        # Duplicate keys in nested object
        ('{"meta": {"a": 1, "a": 2}, "net_quantity": 12}', "12"),
    ],
)
def test_blocks_duplicate_keys(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer, truncated=False) == 0.0


@pytest.mark.parametrize(
    "text,answer",
    [
        # Bool values (bool is a subclass of int in Python; true == 1, false == 0!)
        ('{"net_quantity": true}', "1"),
        ('{"net_quantity": false}', "0"),
        ('{"net_quantity": true}', "true"),
        # Wrong numeric / string / float / null types
        ('{"net_quantity": "12"}', "12"),
        ('{"net_quantity": 12.0}', "12"),
        ('{"net_quantity": null}', "0"),
        ('{"net_quantity": [12]}', "12"),
    ],
)
def test_blocks_bool_and_non_int_types(text, answer):
    assert parse_json_net_quantity(text) is None
    assert verify_json_net_quantity(text, answer, truncated=False) == 0.0


@pytest.mark.parametrize(
    "text,answer,truncated",
    [
        # Wrong integer value
        ('{"net_quantity": 13}', "12", False),
        ('{"net_quantity": -12}', "12", False),
        # Truncated completion
        ('{"net_quantity": 12}', "12", True),
        # Missing field, wrong container, malformed JSON, trailing garbage
        ('{"quantity": 12}', "12", False),
        ("[12]", "12", False),
        ('{"net_quantity": 12', "12", False),
        ('{"net_quantity": 12} extra', "12", False),
        ('```json\n{"net_quantity": 12}\n```', "12", False),
    ],
)
def test_blocks_wrong_value_truncated_and_malformed(text, answer, truncated):
    assert verify_json_net_quantity(text, answer, truncated=truncated) == 0.0


def test_allowed_keys_restriction():
    text = '{"net_quantity": 12, "extra": 1}'
    assert verify_json_net_quantity(text, "12", allowed_keys=frozenset({"net_quantity"})) == 0.0
    assert (
        verify_json_net_quantity(
            text, "12", allowed_keys=frozenset({"net_quantity", "extra"})
        )
        == 1.0
    )
