"""Bonus S3: Strict JSON output verifier for the `net_quantity` field."""

import json

from rlvr.verifiers import verify_integer


class DuplicateKeyError(ValueError):
    """Raised when a JSON object contains duplicate keys."""


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    """Build a dict from JSON object pairs while rejecting duplicate keys."""
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise DuplicateKeyError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def parse_json_net_quantity(text: str) -> int | None:
    """Parse strict JSON text containing an integer `net_quantity` field.

    Rejects:
    - Non-string or empty/malformed JSON
    - Duplicate keys at any JSON object level
    - Non-object top-level JSON (lists, primitives, null)
    - Missing `net_quantity` key
    - Boolean (`bool` is a subclass of `int` in Python), float, string, or null values
    """
    if not isinstance(text, str):
        return None
    stripped = text.strip()
    if not stripped:
        return None
    try:
        parsed = json.loads(stripped, object_pairs_hook=_reject_duplicate_keys)
    except (json.JSONDecodeError, DuplicateKeyError, RecursionError):
        return None
    if not isinstance(parsed, dict) or "net_quantity" not in parsed:
        return None
    value = parsed["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(
    text: str,
    answer: str,
    truncated: bool = False,
    *,
    allowed_keys: frozenset[str] | None = None,
) -> float:
    """Score a JSON completion against canonical C0 integer `answer`.

    Returns 1.0 if `truncated` is False, `answer` is a valid C0 integer string,
    `parse_json_net_quantity(text)` succeeds (no duplicate keys, non-bool int),
    and `str(value) == answer`. Optionally restricts keys to `allowed_keys`.
    """
    if (
        type(truncated) is not bool
        or truncated
        or not isinstance(answer, str)
        or verify_integer(answer, answer) != 1.0
    ):
        return 0.0
    value = parse_json_net_quantity(text)
    if value is None:
        return 0.0
    if allowed_keys is not None:
        parsed = json.loads(text.strip(), object_pairs_hook=_reject_duplicate_keys)
        if not set(parsed.keys()).issubset(allowed_keys):
            return 0.0
    return float(str(value) == answer)
