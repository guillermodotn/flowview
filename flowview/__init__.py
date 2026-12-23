"""flowview — Visual debugger for Polars DataFrames.

Stop print-debugging your data transformations.

Usage:
    import flowview as fv

    # Method chains (idiomatic Polars):
    @fv.trace
    def process(df):
        return (
            df.filter(pl.col("status") == "active")
              .with_columns(...)
              .group_by("category")
              .agg(...)
        )

    # .pipe() chains and LazyFrames are supported too:
    @fv.trace
    def process(df):
        return df.lazy().pipe(clean).collect()

    # With options:
    @fv.trace(sample_rows=3, show_schema=True)
    def process(df):
        ...

    # Programmatic access instead of printing:
    @fv.record
    def process(df):
        ...

    result, trace = process(df)
"""

from flowview._version import __version__
from flowview.models import SchemaDiff, StepSnapshot, Trace
from flowview.proxy import TracedDataFrame, TracedLazyFrame, unwrap
from flowview.tracer import disable, disabled, enable, is_enabled, record, trace

__all__ = [
    "SchemaDiff",
    "StepSnapshot",
    "Trace",
    "TracedDataFrame",
    "TracedLazyFrame",
    "__version__",
    "disable",
    "disabled",
    "enable",
    "is_enabled",
    "record",
    "trace",
    "unwrap",
]
