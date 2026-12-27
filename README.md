# flowview

[![CI](https://github.com/guillermodotn/flowview/actions/workflows/ci.yml/badge.svg)](https://github.com/guillermodotn/flowview/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/flowview)](https://pypi.org/project/flowview/)
[![Python](https://img.shields.io/pypi/pyversions/flowview)](https://pypi.org/project/flowview/)
[![License](https://img.shields.io/github/license/guillermodotn/flowview)](https://github.com/guillermodotn/flowview/blob/main/LICENSE)

Visual debugger for Polars DataFrames. Stop print-debugging your data.

<p align="center">
  <img src="assets/demo.svg" alt="flowview demo" width="800">
</p>

## Install

```bash
pip install flowview
```

or with [uv](https://docs.astral.sh/uv/):

```bash
uv add flowview
```

## Quick Start

Add `@fv.trace` to any function that transforms a Polars DataFrame. flowview traces every method call and renders a visual flow in your terminal.

```python
import polars as pl
import flowview as fv

@fv.trace
def process(df: pl.DataFrame) -> pl.DataFrame:
    return (
        df.filter(pl.col("status") == "active")
          .with_columns((pl.col("price") * pl.col("quantity")).alias("revenue"))
          .group_by("category")
          .agg(pl.col("revenue").sum().alias("total_revenue"))
          .sort("total_revenue", descending=True)
    )

df = pl.DataFrame({
    "status": ["active", "inactive", "active"],
    "category": ["Books", "Books", "Electronics"],
    "price": [14.99, 599.99, 299.99],
    "quantity": [5, 1, 2],
})

result = process(df)
```

`.pipe()` chains work too:

```python
@fv.trace
def process(df: pl.DataFrame) -> pl.DataFrame:
    return df.pipe(clean).pipe(filter_active).pipe(add_revenue)
```

## What You See

Each step is displayed as a box showing:

- **Row count** with diff from the previous step (e.g., `700 rows x 4 cols (-300 rows, -30%)`)
- **Schema changes** — columns added or removed (e.g., `+cols: revenue  -cols: status`)
- **Sample data** — first N rows at each transformation
- **Execution time** per step (and estimated size with `show_memory=True`)
- **Empty results** — a step that drops every row is highlighted in red and called out in the footer

Steps are connected with arrows to show the flow. A summary footer shows the total step count and wall-clock time.

## LazyFrames

`.lazy()` keeps tracing alive. By default the whole lazy chain is recorded as a single `collect()` step, because nothing executes until then:

```python
@fv.trace
def process(df: pl.DataFrame) -> pl.DataFrame:
    return df.lazy().filter(...).group_by("category").agg(...).collect()

# step: collect(filter -> group_by.agg)
```

Pass `lazy_steps=True` to see each operation separately. flowview collects the intermediate plans with `pl.collect_all()`, so the query is re-executed — use it while debugging:

```python
@fv.trace(lazy_steps=True)
def process(df: pl.DataFrame) -> pl.DataFrame:
    return df.lazy().filter(...).group_by("category").agg(...).collect()

# steps: filter(...) -> group_by(category).agg(...)
```

A `pl.LazyFrame` passed straight into the decorated function is traced as well.
`collect_async()` is supported too: the step is recorded when the coroutine is awaited.

## Supported Operations

flowview traces any DataFrame or LazyFrame method that returns a new frame. These methods get human-readable step names:

| Method | Step name example |
|---|---|
| `filter(expr)` | `filter((col("status")) == ("active"))` |
| `with_columns(exprs)` | `with_columns(revenue, tax)` |
| `select(cols)` | `select(status, price)` |
| `drop(cols)` | `drop(status, category)` |
| `rename(mapping)` | `rename(price->unit_price)` |
| `sort(cols)` | `sort(price desc)` |
| `head(n)` / `tail(n)` | `head(10)` / `tail(n=5)` |
| `unique(subset)` | `unique(id)` |
| `cast(dtypes)` | `cast(price->Float64)` |
| `explode` / `drop_nulls` / `unnest` | `explode(tags)` |
| `unpivot(...)` / `pivot(...)` | `unpivot(on=jan, feb, index=product)` |
| `top_k(k, by=...)` | `top_k(5, by=revenue)` |
| `with_row_index(name)` | `with_row_index(idx)` |
| `join(other, ...)` | `join(on=id, how=left)` |
| `join_where(other, preds)` | `join_where((col("a")) > (col("b")))` |
| `group_by(cols).agg(exprs)` | `group_by(category).agg(total_revenue)` |
| `group_by(cols).having(pred).agg(...)` | `group_by(category).having((len()) > (2)).agg(total)` |
| `group_by(cols).head(n)` / `.map_groups(fn)` | `group_by(category).head(1)` |
| `rolling(...)` / `group_by_dynamic(...)` | `rolling(ts).agg(moving_total)` |
| `sql(query)` | `sql(SELECT id FROM self)` |
| `df[:n]` / `df[[cols]]` | `__getitem__(:10)` / `__getitem__(['id', 'price'])` |
| `pipe(fn)` | uses the function name, e.g. `clean_data` (also `functools.partial`) |

GroupBy shortcuts (`.sum()`, `.len()`, `.mean()`, ...) are traced under the name you wrote, e.g. `group_by(category).len()`. Any other method is traced with a fallback name like `transpose('tags')`.

## Options

```python
@fv.trace(sample_rows=3, show_sample=True, show_schema=True)
def process(df):
    ...
```

| Option | Type | Default | Description |
|---|---|---|---|
| `sample_rows` | `int` | `5` | Number of sample rows to capture at each step |
| `show_sample` | `bool` | `True` | Display sample data tables in the output |
| `show_schema` | `bool` | `False` | Display the full schema at each step |
| `show_nulls` | `bool` | `False` | Display per-column null counts |
| `show_memory` | `bool` | `False` | Display the estimated in-memory size of each step |
| `lazy_steps` | `bool` | `False` | Trace each lazy operation separately instead of one `collect()` step |
| `enabled` | `bool` | `True` | Set to `False` to make the decorator a no-op |
| `render` | `bool` | `True` | Set to `False` to collect the trace without printing it |
| `on_trace` | `callable` | `None` | Callback receiving the `Trace` after the call |

## Turning Tracing Off

```python
fv.disable()          # process-wide off switch
fv.enable()           # back on
with fv.disabled():   # temporary
    process(df)
```

Setting the `FLOWVIEW_DISABLE=1` environment variable disables tracing without touching the code — handy for production runs that still carry the decorator.

## Using the Trace Programmatically

`@fv.record` returns `(result, trace)` and prints nothing, which makes traces easy to assert on or log:

```python
@fv.record
def process(df):
    ...

result, trace = process(df)

trace.step_count          # 4
trace.steps[-1].row_count # 128
trace.empty_steps         # steps that dropped every row
trace.slowest_step        # the bottleneck
trace.to_dict()           # JSON-serialisable view of the whole trace
```

Every `@fv.trace`-decorated function also exposes its most recent trace as `process.last_trace`.

## How It Works

The `@fv.trace` decorator wraps the first DataFrame (or LazyFrame) argument in a lightweight proxy before calling your function. The proxy intercepts every method call, captures a snapshot of the result (row count, schema, null counts, sample rows, size, timing), and delegates to the real Polars frame underneath. When your function returns, the proxy is unwrapped and you get back a regular `pl.DataFrame`.

There is no monkey-patching and no global state. Each decorated call is fully isolated.

## Limitations

- **Pipe internals** are not individually traced — `df.pipe(fn)` produces a single step named after `fn`, not one step per operation inside `fn`.
- **Lazy timings** are only meaningful for the `collect()` step; the optimizer rewrites the plan, so intermediate `lazy_steps` entries show no timing.
- **IDE autocomplete** may not show DataFrame methods inside the decorated function body.
- **`type(df)`** returns `TracedDataFrame` inside the decorated function. `isinstance(df, pl.DataFrame)` works correctly.
- **Code that extracts the raw Rust handle** (for example, passing `df._df` to low-level APIs) still needs `fv.unwrap(df)` first. Standard helpers such as `pl.concat`, `vstack`, and `equals` work with the proxy directly.
- **Only the first DataFrame argument** is wrapped when a function takes multiple DataFrames.

## Requirements

Python 3.10+ and Polars 1.0+.

## License

[MIT](LICENSE)
