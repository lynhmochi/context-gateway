"""Aggregate actual adapter measurements; no rate cards or Gateway token estimates."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

TOKEN_FIELDS = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")
Usage = dict[str, int | float | None]


def totals(rows: list[Usage]) -> Usage:
    """A partial sum is not a total. Cache counters are subsets of normalized input."""
    result: Usage = {}
    for key in (*TOKEN_FIELDS, "cost_usd"):
        values = [row[key] for row in rows if row.get(key) is not None]
        if not rows or len(values) != len(rows):
            result[key] = None
        else:
            result[key] = math.fsum(values) if key == "cost_usd" else sum(values)
    inp, out = result["input_tokens"], result["output_tokens"]
    result["total_tokens"] = None if inp is None or out is None else inp + out
    return result


def read_usage(path: Path) -> Usage:
    """One row per billed request, including retries. Reject ambiguous duplicate IDs."""
    rows: list[Usage] = []
    seen: set[str] = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        row: dict[str, Any] = json.loads(line)
        if not isinstance(row, dict) or not isinstance(row.get("request_id"), str) or not row["request_id"]:
            raise ValueError("missing request_id")
        if row["request_id"] in seen:
            raise ValueError("duplicate request_id")
        seen.add(row["request_id"])
        for key in TOKEN_FIELDS:
            value = row.get(key)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError(f"invalid {key}")
        cost = row.get("cost_usd")
        if cost is not None and (type(cost) not in (int, float) or not math.isfinite(cost) or cost < 0):
            raise ValueError("invalid cost_usd")

        inp = row.get("input_tokens")
        read, write = row.get("cache_read_tokens"), row.get("cache_write_tokens")
        inclusive = row.get("cache_in_input", True)
        if type(inclusive) is not bool:
            raise ValueError("cache_in_input must be boolean")
        if inp is not None:
            if not inclusive:
                row["input_tokens"] = None if read is None or write is None else inp + read + write
            elif (read or 0) + (write or 0) > inp:
                raise ValueError("cache tokens exceed inclusive input")
        rows.append(row)
    return totals(rows)
