"""Tests for the public API — toggles, trace capture and serialisation."""

import asyncio
import functools
from typing import NamedTuple

import polars as pl
import pytest

import flowview as fv
from flowview.models import Trace
from flowview.tracer import DISABLE_ENV_VAR


@pytest.fixture()
def sample_df() -> pl.DataFrame:
    return pl.DataFrame({"value": [1, 2, 3, 4], "cat": ["a", "b", "a", "b"]})


def _double(df: pl.DataFrame) -> pl.DataFrame:
    return df.with_columns((pl.col("value") * 2).alias("double"))


class TestEnableDisable:
    def test_enabled_by_default(self):
        assert fv.is_enabled()

    def test_disable_makes_decorator_a_noop(self, sample_df: pl.DataFrame, capsys):
        @fv.trace
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double)

        fv.disable()
        try:
            result = pipeline(sample_df)
        finally:
            fv.enable()

        assert result.shape == (4, 3)
        assert capsys.readouterr().out == ""
        assert pipeline.last_trace is None

    def test_disabled_context_manager(self, sample_df: pl.DataFrame, capsys):
        @fv.trace
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double)

        with fv.disabled():
            pipeline(sample_df)
            assert not fv.is_enabled()

        assert capsys.readouterr().out == ""
        assert fv.is_enabled()

    def test_env_var_disables_tracing(self, sample_df: pl.DataFrame, monkeypatch):
        monkeypatch.setenv(DISABLE_ENV_VAR, "1")
        assert not fv.is_enabled()

    def test_env_var_falsy_value_keeps_tracing(self, monkeypatch):
        monkeypatch.setenv(DISABLE_ENV_VAR, "0")
        assert fv.is_enabled()

    def test_enabled_false_option(self, sample_df: pl.DataFrame, capsys):
        @fv.trace(enabled=False)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double)

        result = pipeline(sample_df)
        assert result.shape == (4, 3)
        assert capsys.readouterr().out == ""


class TestRenderToggle:
    def test_render_false_prints_nothing(self, sample_df: pl.DataFrame, capsys):
        @fv.trace(render=False)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double)

        pipeline(sample_df)
        assert capsys.readouterr().out == ""

    def test_render_false_still_traces(self, sample_df: pl.DataFrame):
        @fv.trace(render=False)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double)

        pipeline(sample_df)
        assert pipeline.last_trace.step_count == 1


class TestLastTrace:
    def test_last_trace_starts_none(self, sample_df: pl.DataFrame):
        @fv.trace(render=False)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df

        assert pipeline.last_trace is None

    def test_last_trace_is_updated(self, sample_df: pl.DataFrame):
        @fv.trace(render=False)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.head(2)

        pipeline(sample_df)
        first = pipeline.last_trace
        pipeline(sample_df)

        assert isinstance(first, Trace)
        assert pipeline.last_trace is not first


class TestOnTrace:
    def test_callback_receives_trace(self, sample_df: pl.DataFrame):
        seen: list[Trace] = []

        @fv.trace(render=False, on_trace=seen.append)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double)

        pipeline(sample_df)

        assert len(seen) == 1
        assert seen[0].function_name == "pipeline"
        assert seen[0].step_count == 1

    def test_failing_callback_warns_but_does_not_break(self, sample_df: pl.DataFrame):
        def boom(_: Trace) -> None:
            raise ValueError("nope")

        @fv.trace(render=False, on_trace=boom)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double)

        with pytest.warns(RuntimeWarning, match="on_trace callback failed"):
            result = pipeline(sample_df)

        assert result.shape == (4, 3)


class TestRecord:
    def test_returns_result_and_trace(self, sample_df: pl.DataFrame, capsys):
        @fv.record
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double).head(2)

        result, trace = pipeline(sample_df)

        assert type(result) is pl.DataFrame
        assert result.shape == (2, 3)
        assert [s.step_name for s in trace.steps] == ["_double", "head(2)"]
        assert capsys.readouterr().out == ""

    def test_accepts_options(self, sample_df: pl.DataFrame):
        @fv.record(sample_rows=1)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double)

        _, trace = pipeline(sample_df)
        assert trace.steps[0].sample.height == 1

    def test_async_function(self, sample_df: pl.DataFrame):
        @fv.record
        async def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double)

        result, trace = asyncio.run(pipeline(sample_df))

        assert type(result) is pl.DataFrame
        assert trace.step_count == 1

    def test_record_when_disabled_returns_empty_trace(self, sample_df: pl.DataFrame):
        @fv.record
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double)

        # Disabled before any enabled call
        with fv.disabled():
            result, trace = pipeline(sample_df)
        assert result.shape == (4, 3)
        assert isinstance(trace, Trace)
        assert trace.function_name == "pipeline"
        assert trace.step_count == 0

        # Enabled call populates trace; next disabled call must not return stale trace
        _, enabled_trace = pipeline(sample_df)
        assert enabled_trace.step_count == 1

        with fv.disabled():
            result2, disabled_trace = pipeline(sample_df.head(1))
        assert result2.shape == (1, 3)
        assert isinstance(disabled_trace, Trace)
        assert disabled_trace is not enabled_trace
        assert disabled_trace.step_count == 0

    def test_trace_clears_last_trace_when_disabled(self, sample_df: pl.DataFrame):
        @fv.trace(render=False)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double)

        pipeline(sample_df)
        assert pipeline.last_trace is not None

        with fv.disabled():
            pipeline(sample_df)
        assert pipeline.last_trace is None

    def test_record_concurrent_async_calls_isolated(self):
        @fv.record
        async def pipeline(df: pl.DataFrame, delay: float) -> pl.DataFrame:
            out = df.pipe(_double)
            await asyncio.sleep(delay)
            return out

        df_small = pl.DataFrame({"value": [1]})
        df_large = pl.DataFrame({"value": [1, 2, 3, 4]})

        async def run() -> tuple[
            tuple[pl.DataFrame, Trace], tuple[pl.DataFrame, Trace]
        ]:
            return await asyncio.gather(
                pipeline(df_small, 0.02),
                pipeline(df_large, 0.0),
            )

        (res_small, trace_small), (res_large, trace_large) = asyncio.run(run())

        assert res_small.height == 1
        assert res_large.height == 4
        assert trace_small.steps[0].row_count == 1
        assert trace_large.steps[0].row_count == 4

    def test_disabled_context_isolated_between_async_tasks(
        self, sample_df: pl.DataFrame
    ):
        @fv.record
        async def pipeline(df: pl.DataFrame, delay: float) -> pl.DataFrame:
            await asyncio.sleep(delay)
            return df.pipe(_double)

        async def disabled_task() -> Trace:
            with fv.disabled():
                _, trace = await pipeline(sample_df, 0.02)
                return trace

        async def enabled_task() -> Trace:
            await asyncio.sleep(0.005)
            _, trace = await pipeline(sample_df, 0.0)
            return trace

        async def run() -> tuple[Trace, Trace]:
            return await asyncio.gather(disabled_task(), enabled_task())

        t_disabled, t_enabled = asyncio.run(run())
        assert t_disabled.step_count == 0
        assert t_enabled.step_count == 1


class TestTraceModel:
    def test_properties(self, sample_df: pl.DataFrame):
        @fv.record
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double).filter(pl.col("value") > 100)

        _, trace = pipeline(sample_df)

        assert trace.step_count == 2
        assert trace.final_snapshot is trace.steps[-1]
        assert trace.slowest_step in trace.steps
        assert len(trace.empty_steps) == 1
        assert trace.empty_steps[0].is_empty

    def test_row_diff_pct(self, sample_df: pl.DataFrame):
        @fv.record
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.head(2)

        _, trace = pipeline(sample_df)
        assert trace.steps[0].row_diff == -2
        assert trace.steps[0].row_diff_pct == -50.0

    def test_null_counts_and_size(self):
        df = pl.DataFrame({"a": [1, None, 3], "b": ["x", "y", "z"]})

        @fv.record
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.head(3)

        _, trace = pipeline(df)
        step = trace.steps[0]

        assert step.null_counts == {"a": 1}
        assert step.total_nulls == 1
        assert step.estimated_size_bytes > 0

    def test_returning_schema_preserves_type(self):
        @fv.record
        def pipeline(df: pl.DataFrame) -> pl.Schema:
            return df.schema

        result, _ = pipeline(pl.DataFrame({"a": [1]}))

        assert type(result) is pl.Schema
        assert result.names() == ["a"]

    def test_returning_namedtuple_preserves_type(self):
        class Split(NamedTuple):
            train: pl.DataFrame
            test: pl.DataFrame

        @fv.record
        def pipeline(df: pl.DataFrame) -> Split:
            return Split(df.head(1), df.tail(1))

        result, _ = pipeline(pl.DataFrame({"a": [1, 2]}))

        assert type(result) is Split
        assert type(result.train) is pl.DataFrame
        assert result.train.height == 1
        assert result.test.height == 1

    def test_nested_containers_with_proxies_are_rebuilt(self):
        @fv.record
        def pipeline(df: pl.DataFrame) -> dict[str, list[object]]:
            return {"parts": [df.head(1), {"tail": df.tail(1)}]}

        result, _ = pipeline(pl.DataFrame({"a": [1, 2]}))

        assert type(result["parts"][0]) is pl.DataFrame
        assert type(result["parts"][1]["tail"]) is pl.DataFrame

    def test_large_plain_containers_are_returned_unchanged(self):
        data = [{"value": i} for i in range(1000)]

        @fv.record
        def pipeline(df: pl.DataFrame) -> list[dict[str, int]]:
            return data

        result, _ = pipeline(pl.DataFrame({"a": [1]}))

        assert result is data

    def test_cyclic_containers_do_not_recurse(self):
        @fv.record
        def pipeline(df: pl.DataFrame) -> list[object]:
            items: list[object] = [df.head(1)]
            items.append(items)
            return items

        result, _ = pipeline(pl.DataFrame({"a": [1, 2]}))

        assert type(result[0]) is pl.DataFrame
        assert result[1] is result
        assert result[1][0] is result[0]

    def test_unaffected_siblings_keep_identity(self):
        plain = [{"x": 1}, {"x": 2}]

        @fv.record
        def pipeline(df: pl.DataFrame) -> tuple[pl.DataFrame, list[dict[str, int]]]:
            return df.head(1), plain

        frame, data = pipeline(pl.DataFrame({"a": [1]}))[0]

        assert type(frame) is pl.DataFrame
        assert data is plain

    def test_snapshots_with_same_scalars_are_equal(self):
        from flowview.models import StepSnapshot

        def make() -> StepSnapshot:
            return StepSnapshot(
                step_name="head(1)",
                row_count=1,
                col_count=1,
                schema={"a": "Int64"},
                sample=pl.DataFrame({"a": [1]}),
                execution_time_ms=0.1,
            )

        assert make() == make()
        assert make() in [make()]

    def test_returning_frame_containers_unwraps(self, sample_df: pl.DataFrame):
        @fv.record
        def pipeline(df: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
            return df.filter(pl.col("value") > 2), df.filter(pl.col("value") <= 2)

        (big, small), _ = pipeline(sample_df)
        assert type(big) is pl.DataFrame
        assert type(small) is pl.DataFrame
        assert (big.height, small.height) == (2, 2)

        @fv.record
        def dict_pipeline(df: pl.DataFrame) -> dict[str, pl.DataFrame]:
            return {"all": df.head(3)}

        mapping, _ = dict_pipeline(sample_df)
        assert type(mapping["all"]) is pl.DataFrame
        assert mapping["all"].height == 3

    def test_to_dict_is_json_serialisable(self, sample_df: pl.DataFrame):
        import json

        @fv.record
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double)

        _, trace = pipeline(sample_df)
        payload = json.loads(json.dumps(trace.to_dict()))

        assert payload["function_name"] == "pipeline"
        assert payload["input"]["row_count"] == 4
        assert payload["steps"][0]["step_name"] == "_double"
        assert payload["steps"][0]["schema_diff"]["added"] == ["double"]
        assert payload["steps"][0]["sample"][0]["double"] == 2

    def test_to_dict_without_sample(self, sample_df: pl.DataFrame):
        @fv.record
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.pipe(_double)

        _, trace = pipeline(sample_df)
        payload = trace.to_dict(include_sample=False)

        assert "sample" not in payload["steps"][0]

    def test_to_dict_serializes_temporal_decimal_binary_and_nan(self):
        import datetime
        import json
        from decimal import Decimal

        df = pl.DataFrame(
            {
                "d": [datetime.date(2026, 12, 21)],
                "dt": [datetime.datetime(2026, 12, 21, 10, 30, 0)],
                "t": [datetime.time(10, 30, 0)],
                "dur": [datetime.timedelta(hours=2)],
                "dec": pl.Series([Decimal("12.34")], dtype=pl.Decimal(10, 2)),
                "raw": [b"\xde\xad"],
                "flt": [float("nan")],
                "nested": [[datetime.date(2026, 1, 1)]],
            }
        )

        @fv.record
        def pipeline(frame: pl.DataFrame) -> pl.DataFrame:
            return frame.head(1)

        _, trace = pipeline(df)
        serialized = json.dumps(trace.to_dict(), allow_nan=False)
        row = json.loads(serialized)["steps"][0]["sample"][0]

        assert row["d"] == "2026-12-21"
        assert row["dt"] == "2026-12-21T10:30:00"
        assert row["t"] == "10:30:00"
        assert row["dec"] == "12.34"
        assert row["raw"] == "dead"
        assert row["flt"] is None
        assert row["nested"] == ["2026-01-01"]

    def test_pipeline_trace_alias(self):
        from flowview.models import PipelineTrace

        assert PipelineTrace is Trace


class TestTraceFailures:
    def test_last_trace_keeps_partial_steps_on_error(self):
        @fv.trace(render=False)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.with_columns((pl.col("a") + 1).alias("b")).filter(
                pl.col("missing") > 0
            )

        with pytest.raises(pl.exceptions.ColumnNotFoundError):
            pipeline(pl.DataFrame({"a": [1]}))

        assert pipeline.last_trace is not None
        assert [s.step_name for s in pipeline.last_trace.steps] == ["with_columns(b)"]

    def test_partial_callable_name_is_used(self):
        def base(df: pl.DataFrame, n: int) -> pl.DataFrame:
            return df.head(n)

        pipeline = fv.record(functools.partial(base, n=1))
        _, trace = pipeline(pl.DataFrame({"a": [1, 2]}))

        assert trace.function_name == "base"

    def test_async_pipe_is_traced(self):
        async def add_async(df: pl.DataFrame) -> pl.DataFrame:
            await asyncio.sleep(0)
            return df.with_columns((pl.col("a") + 1).alias("b"))

        @fv.record
        async def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return await df.pipe(add_async)

        result, trace = asyncio.run(pipeline(pl.DataFrame({"a": [1]})))

        assert type(result) is pl.DataFrame
        assert [s.step_name for s in trace.steps] == ["add_async"]
