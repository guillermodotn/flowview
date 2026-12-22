"""Capture DataFrame state and compute diffs between steps."""

from __future__ import annotations

import polars as pl

from flowview.models import SchemaDiff, StepSnapshot


def capture_snapshot(
    df: pl.DataFrame,
    step_name: str,
    execution_time_ms: float = 0.0,
    sample_rows: int = 5,
    previous: StepSnapshot | None = None,
    lazy: bool = False,
) -> StepSnapshot:
    """Capture the current state of a DataFrame as a StepSnapshot."""
    schema = {col: str(dtype) for col, dtype in df.schema.items()}
    sample = df.head(sample_rows)
    row_count, col_count = df.shape

    row_diff = None
    schema_diff = None
    if previous is not None:
        row_diff = row_count - previous.row_count
        schema_diff = compute_schema_diff(previous.schema, schema)

    return StepSnapshot(
        step_name=step_name,
        row_count=row_count,
        col_count=col_count,
        schema=schema,
        sample=sample,
        execution_time_ms=execution_time_ms,
        row_diff=row_diff,
        schema_diff=schema_diff,
        null_counts=count_nulls(df),
        estimated_size_bytes=estimated_size(df),
        lazy=lazy,
    )


def count_nulls(df: pl.DataFrame) -> dict[str, int]:
    """Return ``{column: null_count}`` for every column with at least one null."""
    try:
        counts = df.null_count().row(0)
    except Exception:
        return {}
    return {
        col: int(count) for col, count in zip(df.columns, counts, strict=True) if count
    }


def estimated_size(df: pl.DataFrame) -> int:
    """Return the estimated in-memory size of *df* in bytes."""
    try:
        return int(df.estimated_size("b"))
    except Exception:
        return 0


def compute_schema_diff(
    before: dict[str, str],
    after: dict[str, str],
) -> SchemaDiff:
    """Compute the difference between two schemas."""
    before_cols = set(before.keys())
    after_cols = set(after.keys())

    added = sorted(after_cols - before_cols)
    removed = sorted(before_cols - after_cols)

    type_changed: dict[str, tuple[str, str]] = {}
    for col in before_cols & after_cols:
        if before[col] != after[col]:
            type_changed[col] = (before[col], after[col])

    return SchemaDiff(added=added, removed=removed, type_changed=type_changed)
