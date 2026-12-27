"""Data models for DataFrame flow tracing."""

from __future__ import annotations

import datetime
import math
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

import polars as pl


def _json_safe(value: Any) -> Any:
    """Convert a Polars cell value into a strictly JSON-serialisable value."""
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, (datetime.datetime, datetime.date, datetime.time)):
        return value.isoformat()
    if isinstance(value, datetime.timedelta):
        return str(value)
    if isinstance(value, Decimal):
        return str(value)
    if isinstance(value, (bytes, bytearray)):
        return value.hex()
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return str(value)


@dataclass(frozen=True)
class SchemaDiff:
    """Difference in schema between two consecutive steps."""

    added: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    type_changed: dict[str, tuple[str, str]] = field(default_factory=dict)

    @property
    def has_changes(self) -> bool:
        return bool(self.added or self.removed or self.type_changed)

    def to_dict(self) -> dict[str, Any]:
        return {
            "added": list(self.added),
            "removed": list(self.removed),
            "type_changed": {k: list(v) for k, v in self.type_changed.items()},
        }


@dataclass
class StepSnapshot:
    """Captured state of a DataFrame at one step."""

    step_name: str
    row_count: int
    col_count: int
    schema: dict[str, str]  # col_name -> dtype string
    # Excluded from __eq__: comparing DataFrames returns a boolean DataFrame,
    # so ``s1 == s2`` would raise "the truth value of a DataFrame is ambiguous".
    sample: pl.DataFrame = field(compare=False)  # first N rows
    execution_time_ms: float = 0.0
    row_diff: int | None = None  # vs previous step (negative = rows removed)
    schema_diff: SchemaDiff | None = None
    null_counts: dict[str, int] = field(default_factory=dict)
    estimated_size_bytes: int = 0
    lazy: bool = False

    @property
    def is_empty(self) -> bool:
        """True when the step produced zero rows."""
        return self.row_count == 0

    @property
    def total_nulls(self) -> int:
        return sum(self.null_counts.values())

    @property
    def row_diff_pct(self) -> float | None:
        """Row change as a percentage of the previous step's row count."""
        if self.row_diff is None:
            return None
        previous = self.row_count - self.row_diff
        if previous <= 0:
            return None
        return self.row_diff / previous * 100

    def to_dict(self, include_sample: bool = True) -> dict[str, Any]:
        """Return a JSON-serialisable view of the snapshot."""
        data: dict[str, Any] = {
            "step_name": self.step_name,
            "row_count": self.row_count,
            "col_count": self.col_count,
            "schema": dict(self.schema),
            "execution_time_ms": self.execution_time_ms,
            "row_diff": self.row_diff,
            "schema_diff": self.schema_diff.to_dict() if self.schema_diff else None,
            "null_counts": dict(self.null_counts),
            "estimated_size_bytes": self.estimated_size_bytes,
            "lazy": self.lazy,
        }
        if include_sample:
            data["sample"] = [
                {k: _json_safe(v) for k, v in row.items()}
                for row in self.sample.to_dicts()
            ]
        return data


@dataclass
class Trace:
    """Complete trace of a traced function call."""

    function_name: str
    steps: list[StepSnapshot] = field(default_factory=list)
    input_snapshot: StepSnapshot | None = None
    total_time_ms: float = 0.0

    @property
    def step_count(self) -> int:
        return len(self.steps)

    @property
    def final_snapshot(self) -> StepSnapshot | None:
        """Last recorded step, falling back to the input snapshot."""
        if self.steps:
            return self.steps[-1]
        return self.input_snapshot

    @property
    def empty_steps(self) -> list[StepSnapshot]:
        """Steps that produced zero rows — usually the bug you are hunting."""
        return [s for s in self.steps if s.is_empty]

    @property
    def slowest_step(self) -> StepSnapshot | None:
        if not self.steps:
            return None
        return max(self.steps, key=lambda s: s.execution_time_ms)

    def to_dict(self, include_sample: bool = True) -> dict[str, Any]:
        """Return a JSON-serialisable view of the whole trace."""
        return {
            "function_name": self.function_name,
            "total_time_ms": self.total_time_ms,
            "input": (
                self.input_snapshot.to_dict(include_sample)
                if self.input_snapshot
                else None
            ),
            "steps": [s.to_dict(include_sample) for s in self.steps],
        }


#: Deprecated alias kept for backwards compatibility.
PipelineTrace = Trace
