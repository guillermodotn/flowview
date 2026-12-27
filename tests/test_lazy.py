"""Tests for LazyFrame tracing — flowview.proxy.TracedLazyFrame."""

import asyncio
import warnings

import polars as pl
import pytest

import flowview as fv
from flowview.models import Trace
from flowview.proxy import TracedDataFrame, TracedLazyFrame, unwrap


@pytest.fixture()
def sample_df() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "cat": ["a", "b", "a", "b", "c"],
            "value": [1, 2, 3, 4, 5],
        }
    )


@pytest.fixture()
def traced(sample_df: pl.DataFrame) -> TracedDataFrame:
    return TracedDataFrame(sample_df, Trace(function_name="test"), sample_rows=3)


def _trace_of(proxy: object) -> Trace:
    return object.__getattribute__(proxy, "_trace")


class TestLazyProxyBasics:
    def test_lazy_returns_traced_lazyframe(self, traced: TracedDataFrame):
        assert type(traced.lazy()) is TracedLazyFrame

    def test_isinstance_transparency(self, traced: TracedDataFrame):
        assert isinstance(traced.lazy(), pl.LazyFrame)

    def test_lazy_itself_is_not_a_step(self, traced: TracedDataFrame):
        lf = traced.lazy()
        assert _trace_of(lf).steps == []

    def test_unwrap_returns_real_lazyframe(self, traced: TracedDataFrame):
        assert type(unwrap(traced.lazy())) is pl.LazyFrame

    def test_attribute_assignment_blocked(self, traced: TracedDataFrame):
        with pytest.raises(AttributeError):
            traced.lazy()._frame = "broken"

    def test_non_frame_results_pass_through(self, traced: TracedDataFrame):
        schema = traced.lazy().collect_schema()
        assert list(schema.keys()) == ["cat", "value"]


class TestLazyCollect:
    def test_collect_records_one_step(self, traced: TracedDataFrame):
        result = traced.lazy().filter(pl.col("value") > 2).collect()
        trace = _trace_of(result)

        assert len(trace.steps) == 1
        assert trace.steps[0].row_count == 3
        assert trace.steps[0].lazy is True

    def test_step_name_lists_the_operations(self, traced: TracedDataFrame):
        result = (
            traced.lazy()
            .filter(pl.col("value") > 2)
            .with_columns((pl.col("value") * 2).alias("double"))
            .collect()
        )
        name = _trace_of(result).steps[0].step_name
        assert name == "collect(filter -> with_columns)"

    def test_collect_without_operations(self, traced: TracedDataFrame):
        result = traced.lazy().collect()
        assert _trace_of(result).steps[0].step_name == "collect"

    def test_concat_accepts_lazy_proxies(self, traced: TracedDataFrame):
        result = pl.concat([traced.lazy(), traced.lazy()]).collect()
        assert result.shape == (10, 2)

    def test_collect_returns_traced_dataframe(self, traced: TracedDataFrame):
        result = traced.lazy().collect()
        assert type(result) is TracedDataFrame

    def test_tracing_continues_after_collect(self, traced: TracedDataFrame):
        result = traced.lazy().collect().head(2)
        names = [s.step_name for s in _trace_of(result).steps]
        assert names == ["collect", "head(2)"]

    def test_lazy_group_by_agg(self, traced: TracedDataFrame):
        result = (
            traced.lazy()
            .group_by("cat")
            .agg(pl.col("value").sum().alias("total"))
            .collect()
        )
        trace = _trace_of(result)
        assert trace.steps[0].step_name == "collect(group_by.agg)"
        assert trace.steps[0].row_count == 3

    def test_collect_async_records_step(self, sample_df: pl.DataFrame):
        @fv.record
        async def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return await df.lazy().filter(pl.col("value") > 2).collect_async()

        result, trace = asyncio.run(pipeline(sample_df))

        assert type(result) is pl.DataFrame
        assert result.height == 3
        assert [s.step_name for s in trace.steps] == ["collect_async(filter)"]
        assert trace.steps[0].lazy is True

    def test_collect_async_lazy_steps(self, sample_df: pl.DataFrame):
        @fv.record(lazy_steps=True)
        async def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return await (
                df.lazy()
                .filter(pl.col("value") > 1)
                .with_columns((pl.col("value") * 2).alias("double"))
                .collect_async()
            )

        _, trace = asyncio.run(pipeline(sample_df))

        assert [s.step_name for s in trace.steps] == [
            'filter((col("value")) > (1))',
            "with_columns(double)",
        ]

    def test_lazy_pipe(self, traced: TracedDataFrame):
        def only_big(lf: pl.LazyFrame) -> pl.LazyFrame:
            return lf.filter(pl.col("value") > 3)

        result = traced.lazy().pipe(only_big).collect()
        assert _trace_of(result).steps[0].step_name == "collect(only_big)"


class TestLazyMaterializers:
    def test_describe_keeps_own_step_name(self, sample_df: pl.DataFrame):
        @fv.record(lazy_steps=True)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.lazy().filter(pl.col("value") > 1).describe()

        _, trace = pipeline(sample_df)

        assert [s.step_name for s in trace.steps] == [
            'filter((col("value")) > (1))',
            "describe",
        ]
        assert trace.steps[-1].row_count == 9

    def test_pipe_materializer_keeps_function_name(self, sample_df: pl.DataFrame):
        @fv.record(lazy_steps=True)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.lazy().filter(pl.col("value") > 1).pipe(lambda lf: lf.collect())

        _, trace = pipeline(sample_df)

        assert [s.step_name for s in trace.steps] == [
            'filter((col("value")) > (1))',
            "<lambda>",
        ]

    def test_pipe_kwargs_are_not_forwarded_to_collect_all(
        self, sample_df: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
    ):
        seen: dict[str, object] = {}
        real_collect_all = pl.collect_all

        def spy(frames: object, **kwargs: object) -> object:
            seen.update(kwargs)
            return real_collect_all(frames, **kwargs)

        monkeypatch.setattr("flowview.proxy.pl.collect_all", spy)

        @fv.record(lazy_steps=True)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return (
                df.lazy()
                .filter(pl.col("value") > 1)
                .pipe(lambda lf, engine=None: lf.collect(), engine="streaming")
            )

        _, trace = pipeline(sample_df)

        assert seen == {}
        assert [s.step_name for s in trace.steps] == [
            'filter((col("value")) > (1))',
            "<lambda>",
        ]


class TestLazyDunders:
    def test_bool_matches_polars(self, traced: TracedDataFrame):
        with pytest.raises(TypeError, match="ambiguous"):
            bool(traced.lazy())

    def test_lazy_groupby_proxy_is_transparent(self, traced: TracedDataFrame):
        from polars.lazyframe.group_by import LazyGroupBy

        gb = traced.lazy().group_by("cat")

        assert isinstance(gb, LazyGroupBy)

    def test_getitem_returns_traced_lazyframe(self, traced: TracedDataFrame):
        result = traced.lazy()[:2]

        assert type(result) is TracedLazyFrame

    def test_contains_delegates(self, traced: TracedDataFrame):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert "cat" in traced.lazy()
            assert "missing" not in traced.lazy()

    def test_lazy_ops_do_not_retain_plans_by_default(self, traced: TracedDataFrame):
        lf = traced.lazy().filter(pl.col("value") > 1)
        pending = object.__getattribute__(lf, "_pending")

        assert pending[-1].frame is None


class TestLazySteps:
    def test_each_operation_becomes_a_step(self, sample_df: pl.DataFrame):
        @fv.record(lazy_steps=True)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return (
                df.lazy()
                .filter(pl.col("value") > 1)
                .with_columns((pl.col("value") * 2).alias("double"))
                .group_by("cat")
                .agg(pl.col("double").sum().alias("total"))
                .collect()
            )

        result, trace = pipeline(sample_df)

        assert [s.step_name for s in trace.steps] == [
            'filter((col("value")) > (1))',
            "with_columns(double)",
            "group_by(cat).agg(total)",
        ]
        assert [s.row_count for s in trace.steps] == [4, 4, 3]
        assert result.shape == (3, 2)

    def test_intermediate_steps_carry_schema_diffs(self, sample_df: pl.DataFrame):
        @fv.record(lazy_steps=True)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return (
                df.lazy().with_columns((pl.col("value") * 2).alias("double")).collect()
            )

        _, trace = pipeline(sample_df)
        assert trace.steps[0].schema_diff is not None
        assert trace.steps[0].schema_diff.added == ["double"]

    def test_without_lazy_steps_one_step_only(self, sample_df: pl.DataFrame):
        @fv.record
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return df.lazy().filter(pl.col("value") > 1).head(2).collect()

        _, trace = pipeline(sample_df)
        assert len(trace.steps) == 1

    def test_lazy_steps_forwards_collect_engine(
        self, sample_df: pl.DataFrame, monkeypatch: pytest.MonkeyPatch
    ):
        seen: dict[str, object] = {}
        real_collect_all = pl.collect_all

        def spy(frames: object, **kwargs: object) -> object:
            seen.update(kwargs)
            return real_collect_all(frames, **kwargs)

        monkeypatch.setattr("flowview.proxy.pl.collect_all", spy)

        @fv.record(lazy_steps=True)
        def pipeline(df: pl.DataFrame) -> pl.DataFrame:
            return (
                df.lazy()
                .filter(pl.col("value") > 1)
                .with_columns((pl.col("value") * 2).alias("double"))
                .collect(engine="streaming")
            )

        _, trace = pipeline(sample_df)

        assert seen["engine"] == "streaming"
        assert [s.step_name for s in trace.steps] == [
            'filter((col("value")) > (1))',
            "with_columns(double)",
        ]


class TestLazyInput:
    def test_lazyframe_argument_is_traced(self, sample_df: pl.DataFrame):
        @fv.record
        def pipeline(lf: pl.LazyFrame) -> pl.DataFrame:
            return lf.filter(pl.col("value") > 2).collect()

        result, trace = pipeline(sample_df.lazy())

        assert type(result) is pl.DataFrame
        assert result.shape == (3, 2)
        assert len(trace.steps) == 1

    def test_lazyframe_input_has_no_input_snapshot(self, sample_df: pl.DataFrame):
        @fv.record
        def pipeline(lf: pl.LazyFrame) -> pl.DataFrame:
            return lf.collect()

        _, trace = pipeline(sample_df.lazy())
        assert trace.input_snapshot is None

    def test_returning_a_lazyframe_unwraps_the_proxy(self, sample_df: pl.DataFrame):
        @fv.record
        def pipeline(df: pl.DataFrame) -> pl.LazyFrame:
            return df.lazy().filter(pl.col("value") > 2)

        result, _ = pipeline(sample_df)
        assert type(result) is pl.LazyFrame
