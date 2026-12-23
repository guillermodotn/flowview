"""Tests for flowview.renderer."""

import io

import polars as pl
from rich.console import Console

from flowview import renderer
from flowview.models import SchemaDiff, StepSnapshot, Trace
from flowview.renderer import (
    _format_cell,
    _format_nulls,
    _format_schema_diff,
    _format_shape,
    _format_size,
    _format_time,
    render_trace,
)


class TestFormatTime:
    def test_microseconds(self):
        assert _format_time(0.5) == "500µs"

    def test_milliseconds(self):
        assert _format_time(42.3) == "42.3ms"

    def test_seconds(self):
        assert _format_time(1500.0) == "1.50s"


class TestFormatShape:
    def test_basic(self):
        result = _format_shape(1000, 5)
        assert "1,000" in result
        assert "5" in result


class TestFormatCell:
    def test_none(self):
        assert "null" in _format_cell(None)

    def test_float(self):
        assert _format_cell(3.14159) == "3.14"

    def test_int(self):
        assert _format_cell(1000) == "1,000"

    def test_bool(self):
        assert _format_cell(True) == "True"
        assert _format_cell(False) == "False"

    def test_string(self):
        assert _format_cell("hello") == "hello"


class TestFormatSchemaDiff:
    def test_added(self):
        diff = SchemaDiff(added=["col_a", "col_b"])
        result = _format_schema_diff(diff)
        assert "col_a" in result
        assert "col_b" in result

    def test_removed(self):
        diff = SchemaDiff(removed=["old_col"])
        result = _format_schema_diff(diff)
        assert "old_col" in result

    def test_type_changed(self):
        diff = SchemaDiff(type_changed={"x": ("Int64", "Float64")})
        result = _format_schema_diff(diff)
        assert "Int64" in result
        assert "Float64" in result


class TestRenderTrace:
    def test_renders_without_error(self):
        """Smoke test: rendering doesn't crash."""
        trace = Trace(
            function_name="test_pipeline",
            input_snapshot=StepSnapshot(
                step_name="input",
                row_count=100,
                col_count=3,
                schema={"a": "Int64", "b": "String", "c": "Float64"},
                sample=pl.DataFrame({"a": [1, 2], "b": ["x", "y"], "c": [1.0, 2.0]}),
                execution_time_ms=0,
            ),
            steps=[
                StepSnapshot(
                    step_name="filter_active",
                    row_count=80,
                    col_count=3,
                    schema={"a": "Int64", "b": "String", "c": "Float64"},
                    sample=pl.DataFrame(
                        {"a": [1, 2], "b": ["x", "y"], "c": [1.0, 2.0]}
                    ),
                    execution_time_ms=12.5,
                    row_diff=-20,
                    schema_diff=SchemaDiff(),
                ),
                StepSnapshot(
                    step_name="add_revenue",
                    row_count=80,
                    col_count=4,
                    schema={
                        "a": "Int64",
                        "b": "String",
                        "c": "Float64",
                        "revenue": "Float64",
                    },
                    sample=pl.DataFrame(
                        {
                            "a": [1, 2],
                            "b": ["x", "y"],
                            "c": [1.0, 2.0],
                            "revenue": [10.0, 20.0],
                        }
                    ),
                    execution_time_ms=3.2,
                    row_diff=0,
                    schema_diff=SchemaDiff(added=["revenue"]),
                ),
            ],
            total_time_ms=15.7,
        )

        config = {"show_sample": True, "show_schema": False}

        # Should not raise
        render_trace(trace, config)


class TestFormatSize:
    def test_bytes(self):
        assert _format_size(512) == "512 B"

    def test_kilobytes(self):
        assert _format_size(2048) == "2.0 KB"

    def test_megabytes(self):
        assert _format_size(5 * 1024 * 1024) == "5.0 MB"


class TestFormatNulls:
    def test_lists_columns_and_counts(self):
        result = _format_nulls({"email": 3, "phone": 12})
        assert "email: 3" in result
        assert "phone: 12" in result


def _snapshot(**overrides) -> StepSnapshot:
    defaults = dict(
        step_name="filter(active)",
        row_count=2,
        col_count=2,
        schema={"a": "Int64", "b": "String"},
        sample=pl.DataFrame({"a": [1, 2], "b": ["x", "y"]}),
        execution_time_ms=1.5,
    )
    defaults.update(overrides)
    return StepSnapshot(**defaults)


class TestRenderTraceOutput:
    def _render(self, trace: Trace, **config) -> str:
        buffer = io.StringIO()
        original = renderer.console
        renderer.console = Console(file=buffer, width=100, force_terminal=False)
        try:
            render_trace(trace, config)
        finally:
            renderer.console = original
        return buffer.getvalue()

    def test_warns_about_the_first_empty_step(self):
        trace = Trace(
            function_name="broken",
            steps=[
                _snapshot(
                    step_name="filter(missing)",
                    row_count=0,
                    sample=pl.DataFrame({"a": [], "b": []}),
                ),
                _snapshot(step_name="head(5)", row_count=0),
            ],
        )
        out = self._render(trace, show_sample=False)

        assert "filter(missing)" in out
        assert "0 rows" in out
        assert out.count("everything after it is empty") == 1

    def test_shows_row_diff_percentage(self):
        trace = Trace(
            function_name="shrink",
            steps=[_snapshot(row_count=2, row_diff=-2)],
        )
        out = self._render(trace, show_sample=False)
        assert "-2 rows, -50%" in out

    def test_shows_nulls_when_enabled(self):
        trace = Trace(
            function_name="nullable",
            steps=[_snapshot(null_counts={"b": 1})],
        )
        assert "nulls: b: 1" in self._render(trace, show_nulls=True)
        assert "nulls" not in self._render(trace, show_nulls=False)

    def test_shows_memory_when_enabled(self):
        trace = Trace(
            function_name="sized",
            steps=[_snapshot(estimated_size_bytes=2048)],
        )
        assert "2.0 KB" in self._render(trace, show_memory=True)

    def test_input_sample_is_rendered(self):
        trace = Trace(function_name="with_input", input_snapshot=_snapshot())
        out = self._render(trace, show_sample=True)
        assert "Input" in out
        assert "x" in out

    def test_lazy_step_is_marked(self):
        trace = Trace(
            function_name="lazy",
            steps=[_snapshot(step_name="collect(filter)", lazy=True)],
        )
        assert "(lazy)" in self._render(trace, show_sample=False)

    def test_escapes_markup_in_cells_titles_and_columns(self):
        df = pl.DataFrame(
            {
                "price[usd]": [1, 2],
                "note": ["[bold red]boom[/]", "[/bad]"],
            }
        )
        trace = Trace(
            function_name="markup",
            steps=[
                _snapshot(
                    step_name='filter(col("a").is_in([1, 2]))',
                    row_count=2,
                    col_count=2,
                    schema={"price[usd]": "Int64", "note": "String"},
                    sample=df,
                    schema_diff=SchemaDiff(added=["price[usd]"]),
                    null_counts={"price[usd]": 1},
                )
            ],
        )
        out = self._render(trace, show_sample=True, show_schema=True, show_nulls=True)
        assert "[/bad]" in out
        assert "[bold red]boom[/]" in out
        assert "price[usd]" in out
        assert "is_in([1, 2])" in out

    def test_empty_last_step_omits_subsequent_clause(self):
        trace = Trace(
            function_name="empty_end",
            steps=[
                _snapshot(
                    step_name="filter(missing)",
                    row_count=0,
                    sample=pl.DataFrame({"a": [], "b": []}),
                )
            ],
        )
        out = self._render(trace, show_sample=False)
        assert "filter(missing) produced 0 rows." in out
        assert "everything after it is empty" not in out

    def test_empty_step_followed_by_non_empty_omits_subsequent_clause(self):
        trace = Trace(
            function_name="recovered",
            steps=[
                _snapshot(
                    step_name="filter(missing)",
                    row_count=0,
                    sample=pl.DataFrame({"a": [], "b": []}),
                ),
                _snapshot(step_name="join(how=right)", row_count=5),
            ],
        )
        out = self._render(trace, show_sample=False)
        assert "filter(missing) produced 0 rows." in out
        assert "everything after it is empty" not in out

    def test_singular_step_count_in_footer(self):
        trace = Trace(function_name="one", steps=[_snapshot()])
        out = self._render(trace, show_sample=False)
        assert "1 step |" in out
        assert "1 steps" not in out

    def test_render_trace_accepts_custom_console(self):
        buffer = io.StringIO()
        custom = Console(file=buffer, width=100, force_terminal=False)
        trace = Trace(function_name="injected", steps=[_snapshot()])
        render_trace(trace, {"show_sample": False}, console=custom)
        assert "injected" in buffer.getvalue()
