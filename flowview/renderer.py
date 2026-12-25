"""Rich terminal rendering for flow traces."""

from __future__ import annotations

from typing import Any

import polars as pl
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from flowview.models import SchemaDiff, StepSnapshot, Trace

console = Console()

#: Separator used between the timing and size of a step.
_SEP = " \u00b7 "


def render_trace(
    trace: Trace,
    config: dict[str, Any],
    *,
    console: Console | None = None,
) -> None:
    """Render a complete trace to the terminal."""
    target = console if console is not None else globals()["console"]
    show_sample = config.get("show_sample", True)
    show_schema = config.get("show_schema", False)
    show_nulls = config.get("show_nulls", False)
    show_memory = config.get("show_memory", False)

    target.print()

    # Header
    header = Text(f" flowview: {trace.function_name} ", style="bold white on blue")
    target.print(header, justify="center")
    target.print()

    # Input step
    if trace.input_snapshot:
        _render_input(
            trace.input_snapshot,
            target=target,
            show_sample=show_sample,
            show_schema=show_schema,
            show_nulls=show_nulls,
            show_memory=show_memory,
        )

    # Steps
    for step in trace.steps:
        _render_arrow(target)
        _render_step(
            step,
            target=target,
            show_sample=show_sample,
            show_schema=show_schema,
            show_nulls=show_nulls,
            show_memory=show_memory,
        )

    # Footer
    target.print()
    total = f"Total: {_format_time(trace.total_time_ms)}"
    n = len(trace.steps)
    steps_count = f"{n} step" if n == 1 else f"{n} steps"
    footer = Text(f" {steps_count} | {total} ", style="bold white on blue")
    target.print(footer, justify="center")

    empty = trace.empty_steps
    if empty:
        first_empty = empty[0]
        # Identity scan: StepSnapshot.__eq__ cannot compare DataFrame samples.
        first_idx = next(i for i, step in enumerate(trace.steps) if step is first_empty)
        subsequent = trace.steps[first_idx + 1 :]
        step_label = escape(first_empty.step_name)
        if subsequent and all(s.is_empty for s in subsequent):
            msg = (
                f"[yellow]![/yellow] [bold]{step_label}[/bold] produced "
                "[red]0 rows[/red] — everything after it is empty."
            )
        else:
            msg = (
                f"[yellow]![/yellow] [bold]{step_label}[/bold] produced "
                "[red]0 rows[/red]."
            )
        target.print(msg, highlight=False, justify="center")

    target.print()


def _render_input(
    snapshot: StepSnapshot,
    *,
    target: Console,
    show_sample: bool = True,
    show_schema: bool = False,
    show_nulls: bool = False,
    show_memory: bool = False,
) -> None:
    """Render the input DataFrame info."""
    parts = [_format_shape(snapshot.row_count, snapshot.col_count)]
    if show_nulls and snapshot.null_counts:
        parts.append(_format_nulls(snapshot.null_counts))
    if show_memory:
        parts.append(f"[dim]{_format_size(snapshot.estimated_size_bytes)}[/dim]")

    panel = Panel(
        "\n".join(parts),
        title="[bold]Input[/bold]",
        title_align="left",
        border_style="dim",
        padding=(0, 1),
    )
    target.print(panel)

    if show_sample and snapshot.sample.height > 0:
        _render_sample_table(snapshot.sample, target=target)
    if show_schema:
        _render_schema(snapshot.schema, target=target)


def _render_arrow(target: Console) -> None:
    """Render a downward arrow between steps."""
    target.print("  [dim]\u2502[/dim]")
    target.print("  [dim]\u25bc[/dim]")


def _render_step(
    step: StepSnapshot,
    *,
    target: Console,
    show_sample: bool = True,
    show_schema: bool = False,
    show_nulls: bool = False,
    show_memory: bool = False,
) -> None:
    """Render a single step."""
    parts: list[str] = []

    # Shape line with diff
    shape_line = _format_shape(step.row_count, step.col_count)
    if step.row_diff:
        diff_style = "green" if step.row_diff > 0 else "red"
        sign = "+" if step.row_diff > 0 else ""
        diff = f"{sign}{step.row_diff:,} rows"
        pct = step.row_diff_pct
        if pct is not None:
            diff += f", {sign}{pct:.0f}%"
        shape_line += f"  [{diff_style}]({diff})[/{diff_style}]"
    if step.is_empty:
        shape_line += "  [bold red]EMPTY[/bold red]"

    parts.append(shape_line)

    # Schema diff
    if step.schema_diff and step.schema_diff.has_changes:
        parts.append(_format_schema_diff(step.schema_diff))

    # Null counts
    if show_nulls and step.null_counts:
        parts.append(_format_nulls(step.null_counts))

    # Timing (and size). Intermediate lazy steps have no meaningful timing:
    # the optimizer rewrites the plan, so only the collect is measured.
    footer_parts: list[str] = []
    if not (step.lazy and step.execution_time_ms == 0):
        footer_parts.append(_format_time(step.execution_time_ms))
    if show_memory:
        footer_parts.append(_format_size(step.estimated_size_bytes))
    if footer_parts:
        parts.append(f"[dim]{_SEP.join(footer_parts)}[/dim]")

    content = "\n".join(parts)

    title = f"[bold]{escape(step.step_name)}[/bold]"
    if step.lazy:
        title += " [dim](lazy)[/dim]"

    panel = Panel(
        content,
        title=title,
        title_align="left",
        border_style="red" if step.is_empty else "cyan",
        padding=(0, 1),
    )
    target.print(panel)

    # Sample table (outside the panel for better readability)
    if show_sample and step.sample.height > 0:
        _render_sample_table(step.sample, target=target)

    # Full schema
    if show_schema:
        _render_schema(step.schema, target=target)


def _render_sample_table(df: pl.DataFrame, *, target: Console) -> None:
    """Render a sample DataFrame as a Rich table."""
    table = Table(
        show_header=True,
        header_style="bold dim",
        border_style="dim",
        padding=(0, 1),
        show_edge=False,
    )

    # Add columns
    for col_name in df.columns:
        table.add_column(
            escape(col_name), style="dim" if col_name.startswith("_") else ""
        )

    # Add rows
    for row in df.iter_rows():
        table.add_row(*[_format_cell(v) for v in row])

    target.print(table)


def _render_schema(schema: dict[str, str], *, target: Console) -> None:
    """Render a full schema listing."""
    table = Table(
        title="Schema",
        show_header=True,
        header_style="bold dim",
        border_style="dim",
        padding=(0, 1),
    )
    table.add_column("Column", style="bold")
    table.add_column("Type", style="cyan")

    for col, dtype in schema.items():
        table.add_row(escape(col), escape(dtype))

    target.print(table)


def _format_shape(rows: int, cols: int) -> str:
    """Format a shape as 'N rows x M cols'."""
    return f"[bold]{rows:,}[/bold] rows x [bold]{cols}[/bold] cols"


def _format_time(ms: float) -> str:
    """Format milliseconds into a readable string."""
    if ms < 1:
        return f"{ms * 1000:.0f}µs"
    if ms < 1000:
        return f"{ms:.1f}ms"
    return f"{ms / 1000:.2f}s"


def _format_size(num_bytes: int) -> str:
    """Format a byte count into a readable string."""
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            precision = 0 if unit == "B" else 1
            return f"{size:.{precision}f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"  # pragma: no cover - unreachable


def _format_nulls(null_counts: dict[str, int]) -> str:
    """Format per-column null counts."""
    shown = ", ".join(f"{escape(col)}: {count:,}" for col, count in null_counts.items())
    return f"[yellow]nulls: {shown}[/yellow]"


def _format_schema_diff(diff: SchemaDiff) -> str:
    """Format a schema diff into a readable string."""
    parts: list[str] = []

    if diff.added:
        cols = ", ".join(escape(col) for col in diff.added)
        parts.append(f"[green]+cols: {cols}[/green]")

    if diff.removed:
        cols = ", ".join(escape(col) for col in diff.removed)
        parts.append(f"[red]-cols: {cols}[/red]")

    if diff.type_changed:
        changes = ", ".join(
            f"{escape(col)}: {escape(old)}->{escape(new)}"
            for col, (old, new) in diff.type_changed.items()
        )
        parts.append(f"[yellow]~types: {changes}[/yellow]")

    return "  ".join(parts)


def _format_cell(value: Any) -> str:
    """Format a cell value for display."""
    if value is None:
        return "[dim]null[/dim]"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, float):
        return f"{value:,.2f}"
    if isinstance(value, int):
        return f"{value:,}"
    return escape(str(value))
