"""Proxy wrappers for transparent DataFrame/LazyFrame method chain tracing."""

from __future__ import annotations

import contextlib
import time
import warnings
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import polars as pl

from flowview.collector import capture_snapshot
from flowview.models import StepSnapshot, Trace

#: Methods that return a GroupBy-like object instead of a frame.
_GROUPBY_METHODS = frozenset({"group_by", "group_by_dynamic", "rolling"})

#: GroupBy methods that produce a frame and therefore need tracing.
_GROUPBY_TERMINALS = ("agg", "head", "tail", "map_groups")

#: group_by/rolling keyword arguments that are options, not grouping keys.
_GROUPBY_RESERVED_KWARGS = frozenset(
    {
        "by",
        "index_column",
        "maintain_order",
        "every",
        "period",
        "offset",
        "closed",
        "label",
        "include_boundaries",
        "start_by",
        "group_by",
    }
)


@dataclass(frozen=True)
class _LazyOp:
    """One operation recorded while a lazy plan is being built."""

    method: str  # bare method name, e.g. "filter"
    label: str  # full summary, e.g. 'filter(col("a") > 0)'
    frame: pl.LazyFrame  # the plan up to and including this operation


class TracedDataFrame:
    """Proxy that intercepts DataFrame method calls for tracing.

    Wraps a real ``pl.DataFrame`` and records a :class:`StepSnapshot`
    each time a method returns a new DataFrame.  Non-DataFrame results
    and attribute accesses are delegated transparently to the underlying
    DataFrame.  Methods returning a ``pl.LazyFrame`` (such as ``.lazy()``)
    return a :class:`TracedLazyFrame` so tracing survives the switch.
    """

    def __init__(
        self,
        df: pl.DataFrame,
        trace: Trace,
        sample_rows: int = 5,
        lazy_steps: bool = False,
    ) -> None:
        # Do not name this ``_df``: Polars stores its Rust handle there, so
        # shadowing it makes pl.concat/vstack/equals reject the proxy.
        object.__setattr__(self, "_frame", df)
        object.__setattr__(self, "_trace", trace)
        object.__setattr__(self, "_sample_rows", sample_rows)
        object.__setattr__(self, "_lazy_steps", lazy_steps)

    # ------------------------------------------------------------------
    # Type transparency
    # ------------------------------------------------------------------

    @property
    def __class__(self) -> type:
        """Make ``isinstance(proxy, pl.DataFrame)`` return ``True``."""
        return pl.DataFrame  # type: ignore[return-value]

    def __setattr__(self, name: str, value: Any) -> None:
        """Prevent attribute assignment on the proxy."""
        raise AttributeError(
            "TracedDataFrame does not support attribute assignment. "
            "Use Polars methods like .rename() instead."
        )

    # ------------------------------------------------------------------
    # Dunder methods (not intercepted by __getattr__)
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return repr(self._frame)

    def __str__(self) -> str:
        return str(self._frame)

    def __len__(self) -> int:
        return len(self._frame)

    def __bool__(self) -> bool:
        # Match Polars: ``bool(df)`` is ambiguous and must raise, so traced
        # and untraced code behave identically.
        return bool(self._frame)

    def __iter__(self) -> Any:
        return iter(self._frame)

    def __contains__(self, item: Any) -> bool:
        return item in self._frame

    def __getitem__(self, key: Any) -> Any:
        return self._frame[key]

    # ------------------------------------------------------------------
    # Core interception
    # ------------------------------------------------------------------

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._frame, name)

        if not callable(attr):
            return attr

        if name == "pipe":
            return self._make_pipe_wrapper()

        if name in _GROUPBY_METHODS:
            return self._make_groupby_wrapper(name, attr)

        return self._make_traced_wrapper(name, attr)

    def _wrap_result(
        self,
        result: Any,
        method_name: str,
        step_name: str,
        elapsed_ms: float,
    ) -> Any:
        """Record *result* if it is a frame and wrap it back into a proxy."""
        if isinstance(result, pl.DataFrame):
            df = unwrap(result)
            _record_step(
                self._trace,
                df,
                step_name=step_name,
                elapsed_ms=elapsed_ms,
                sample_rows=self._sample_rows,
            )
            return TracedDataFrame(df, self._trace, self._sample_rows, self._lazy_steps)

        if isinstance(result, pl.LazyFrame):
            # .lazy() and friends: keep tracing alive on the lazy side
            return TracedLazyFrame(
                unwrap(result), self._trace, self._sample_rows, self._lazy_steps
            )

        return result

    # ------------------------------------------------------------------
    # Generic method wrapper
    # ------------------------------------------------------------------

    def _make_traced_wrapper(self, method_name: str, method: Any) -> Any:
        """Create a wrapper that traces a method call if it returns a frame."""
        proxy = self

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            clean_args, clean_kwargs = _clean_call_args(args, kwargs)

            start = time.perf_counter()
            result = method(*clean_args, **clean_kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000

            step_name = _summarize_step(method_name, clean_args, clean_kwargs)
            return proxy._wrap_result(result, method_name, step_name, elapsed_ms)

        return wrapper

    # ------------------------------------------------------------------
    # Pipe wrapper
    # ------------------------------------------------------------------

    def _make_pipe_wrapper(self) -> Any:
        """Wrap ``.pipe()`` using the function name as step label."""
        proxy = self

        def wrapper(function: Any, *args: Any, **kwargs: Any) -> Any:
            step_name = getattr(function, "__name__", str(function))
            clean_args, clean_kwargs = _clean_call_args(args, kwargs)

            start = time.perf_counter()
            result = function(proxy._frame, *clean_args, **clean_kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000

            return proxy._wrap_result(result, step_name, step_name, elapsed_ms)

        return wrapper

    # ------------------------------------------------------------------
    # GroupBy wrapper
    # ------------------------------------------------------------------

    def _make_groupby_wrapper(self, method_name: str, method: Any) -> Any:
        """Create a wrapper for group_by-like methods that traces the result."""
        proxy = self

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            gb_result = method(*args, **kwargs)
            label = _summarize_groupby(method_name, args, kwargs)
            return _patch_groupby(
                gb_result, method_name, label, start, proxy._wrap_result
            )

        return wrapper


class TracedLazyFrame:
    """Proxy that keeps tracing alive across ``.lazy()`` / ``.collect()``.

    Lazy operations do not execute, so there is nothing to snapshot while
    the plan is being built.  The chain of operations is remembered and
    recorded on ``.collect()``:

    * by default as a single step labelled with the operations it contains,
      e.g. ``collect(filter -> with_columns -> group_by.agg)``;
    * with ``lazy_steps=True`` as one step per operation, by collecting the
      intermediate plans together via ``pl.collect_all()``.  This re-executes
      the query, so it is opt-in.
    """

    def __init__(
        self,
        lf: pl.LazyFrame,
        trace: Trace,
        sample_rows: int = 5,
        lazy_steps: bool = False,
        pending: tuple[_LazyOp, ...] = (),
    ) -> None:
        object.__setattr__(self, "_frame", lf)
        object.__setattr__(self, "_trace", trace)
        object.__setattr__(self, "_sample_rows", sample_rows)
        object.__setattr__(self, "_lazy_steps", lazy_steps)
        object.__setattr__(self, "_pending", pending)

    @property
    def __class__(self) -> type:
        """Make ``isinstance(proxy, pl.LazyFrame)`` return ``True``."""
        return pl.LazyFrame  # type: ignore[return-value]

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            "TracedLazyFrame does not support attribute assignment. "
            "Use Polars methods like .rename() instead."
        )

    def __repr__(self) -> str:
        return repr(self._frame)

    def __str__(self) -> str:
        return str(self._frame)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._frame, name)

        if not callable(attr):
            return attr

        if name == "pipe":
            return self._make_pipe_wrapper()

        if name in _GROUPBY_METHODS:
            return self._make_groupby_wrapper(name, attr)

        return self._make_traced_wrapper(name, attr)

    def _wrap_result(
        self,
        result: Any,
        method_name: str,
        step_name: str,
        elapsed_ms: float,
    ) -> Any:
        """Accumulate lazy ops, or record steps once the plan is collected."""
        if isinstance(result, pl.LazyFrame):
            lf = unwrap(result)
            return TracedLazyFrame(
                lf,
                self._trace,
                self._sample_rows,
                self._lazy_steps,
                (*self._pending, _LazyOp(method_name, step_name, lf)),
            )

        if isinstance(result, pl.DataFrame):
            df = unwrap(result)
            if self._lazy_steps and self._pending:
                # Every pending op becomes its own step; the last one is the
                # plan we just collected, so it carries the real timing.
                self._record_intermediate_steps(self._pending[:-1])
                final_name = self._pending[-1].label
            else:
                final_name = _lazy_step_name(step_name, self._pending)
            _record_step(
                self._trace,
                df,
                step_name=final_name,
                elapsed_ms=elapsed_ms,
                sample_rows=self._sample_rows,
                lazy=True,
            )
            return TracedDataFrame(df, self._trace, self._sample_rows, self._lazy_steps)

        return result

    def _record_intermediate_steps(self, pending: tuple[_LazyOp, ...]) -> None:
        """Collect the pending plans so each lazy op becomes its own step."""
        if not pending:
            return
        try:
            frames = pl.collect_all([op.frame for op in pending])
        except Exception as e:  # pragma: no cover - depends on the user's plan
            warnings.warn(
                f"flowview: could not collect intermediate lazy steps: {e}",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        for op, frame in zip(pending, frames, strict=True):
            _record_step(
                self._trace,
                frame,
                step_name=op.label,
                elapsed_ms=0.0,
                sample_rows=self._sample_rows,
                lazy=True,
            )

    def _make_traced_wrapper(self, method_name: str, method: Any) -> Any:
        proxy = self

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            clean_args, clean_kwargs = _clean_call_args(args, kwargs)

            start = time.perf_counter()
            result = method(*clean_args, **clean_kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000

            step_name = _summarize_step(method_name, clean_args, clean_kwargs)
            return proxy._wrap_result(result, method_name, step_name, elapsed_ms)

        return wrapper

    def _make_pipe_wrapper(self) -> Any:
        proxy = self

        def wrapper(function: Any, *args: Any, **kwargs: Any) -> Any:
            step_name = getattr(function, "__name__", str(function))
            clean_args, clean_kwargs = _clean_call_args(args, kwargs)

            start = time.perf_counter()
            result = function(proxy._frame, *clean_args, **clean_kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000

            return proxy._wrap_result(result, step_name, step_name, elapsed_ms)

        return wrapper

    def _make_groupby_wrapper(self, method_name: str, method: Any) -> Any:
        proxy = self

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            start = time.perf_counter()
            gb_result = method(*args, **kwargs)
            label = _summarize_groupby(method_name, args, kwargs)
            return _patch_groupby(
                gb_result, method_name, label, start, proxy._wrap_result
            )

        return wrapper


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def unwrap(obj: Any) -> Any:
    """Extract the real frame from a flowview proxy, or return *obj* as-is.

    Use this when handing a traced frame to code that inspects ``type()``
    instead of using ``isinstance()``, e.g. ``pl.concat([fv.unwrap(df)])``.
    """
    if type(obj) is TracedDataFrame:
        return object.__getattribute__(obj, "_frame")
    if type(obj) is TracedLazyFrame:
        return object.__getattribute__(obj, "_frame")
    return obj


def _clean_call_args(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Unwrap any proxies so Polars receives real frames."""
    return tuple(unwrap(a) for a in args), {k: unwrap(v) for k, v in kwargs.items()}


def _record_step(
    trace: Trace,
    df: pl.DataFrame,
    step_name: str,
    elapsed_ms: float,
    sample_rows: int,
    lazy: bool = False,
) -> StepSnapshot:
    """Capture *df* as a step and append it to *trace*."""
    snapshot = capture_snapshot(
        df,
        step_name=step_name,
        execution_time_ms=elapsed_ms,
        sample_rows=sample_rows,
        previous=_get_previous(trace),
        lazy=lazy,
    )
    trace.steps.append(snapshot)
    return snapshot


def _get_previous(trace: Trace) -> StepSnapshot | None:
    """Return the most recent snapshot for diffing against."""
    if trace.steps:
        return trace.steps[-1]
    if trace.input_snapshot:
        return trace.input_snapshot
    return None


def _patch_groupby(
    gb: Any,
    method_name: str,
    label: str,
    start: float,
    wrap_result: Any,
) -> Any:
    """Patch the frame-producing methods of a GroupBy object for tracing.

    Covers ``agg`` (and therefore every shortcut such as ``.sum()`` or
    ``.len()``, which delegate to it), ``head``/``tail``/``map_groups``
    which bypass ``agg``, and ``having`` which returns a *new* GroupBy.
    """
    for terminal in _GROUPBY_TERMINALS:
        original = getattr(gb, terminal, None)
        if original is None:
            continue
        traced = _make_groupby_terminal(
            original, method_name, terminal, label, start, wrap_result
        )
        with contextlib.suppress(AttributeError):  # defensive: read-only attrs
            setattr(gb, terminal, traced)

    original_having = getattr(gb, "having", None)
    if original_having is not None:

        def traced_having(*args: Any, **kwargs: Any) -> Any:
            new_gb = original_having(*args, **kwargs)
            parts = [_strip_brackets(_safe_repr_expr(a)) for a in args]
            parts += [f"{k}={_safe_repr(v, 20)}" for k, v in kwargs.items()]
            predicate = _join_names(parts)
            suffix = f".having({predicate})" if predicate else ".having"
            return _patch_groupby(
                new_gb, method_name, label + suffix, start, wrap_result
            )

        with contextlib.suppress(AttributeError):  # defensive: read-only attrs
            gb.having = traced_having

    return gb


def _make_groupby_terminal(
    original: Any,
    method_name: str,
    terminal: str,
    label: str,
    start: float,
    wrap_result: Any,
) -> Any:
    """Build a traced replacement for one frame-producing GroupBy method."""

    def wrapper(*args: Any, **kwargs: Any) -> Any:
        clean_args, clean_kwargs = _clean_call_args(args, kwargs)
        result = original(*clean_args, **clean_kwargs)
        elapsed_ms = (time.perf_counter() - start) * 1000
        step_name = _summarize_groupby_terminal(
            label, terminal, clean_args, clean_kwargs
        )
        return wrap_result(result, f"{method_name}.{terminal}", step_name, elapsed_ms)

    return wrapper


def _lazy_step_name(method_name: str, pending: tuple[_LazyOp, ...]) -> str:
    """Name a collected lazy step after the operations it contains."""
    if not pending:
        return method_name
    return _truncate(f"{method_name}({' -> '.join(op.method for op in pending)})")


# ------------------------------------------------------------------
# Expression summarizer
# ------------------------------------------------------------------

_MAX_STEP_NAME_LEN = 60
_MAX_ARG_LEN = 45


def _truncate(s: str, max_len: int = _MAX_STEP_NAME_LEN) -> str:
    """Truncate a string with ``...`` suffix if it exceeds *max_len*."""
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


def _safe_repr(obj: Any, max_len: int = _MAX_ARG_LEN) -> str:
    """Return ``repr(obj)`` truncated, never raising."""
    try:
        return _truncate(repr(obj), max_len)
    except Exception:
        return "?"


def _expr_name(expr: pl.Expr) -> str:
    """Best-effort output-column name for an expression."""
    try:
        name = expr.meta.output_name(raise_if_undetermined=False)
    except Exception:
        name = None
    if name:
        return str(name)
    return _strip_brackets(_safe_repr_expr(expr))


def _safe_repr_expr(expr: Any) -> str:
    try:
        return _truncate(str(expr), _MAX_ARG_LEN)
    except Exception:
        return "?"


def _strip_brackets(text: str) -> str:
    """Clean up ``str(expr)`` for display.

    Polars wraps binary expressions in outer ``[]`` and tags untyped
    literals as ``dyn int: 1`` — neither helps when reading a step name.
    """
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    for noise in ("dyn int: ", "dyn float: ", "dyn str: "):
        text = text.replace(noise, "")
    return text


def _flatten_names(values: Iterable[Any]) -> list[str]:
    """Flatten column-ish arguments (str, Expr, Series, dict, list) to names."""
    names: list[str] = []
    for value in values:
        if value is None:
            continue
        if isinstance(value, str):
            names.append(value)
        elif isinstance(value, pl.Expr):
            names.append(_expr_name(value))
        elif isinstance(value, pl.Series):
            names.append(value.name)
        elif isinstance(value, dict):
            names.extend(str(k) for k in value)
        elif isinstance(value, (list, tuple, set, frozenset)):
            names.extend(_flatten_names(value))
        else:
            names.append(_safe_repr(value, 20))
    return names


def _constraint_names(kwargs: dict[str, Any]) -> list[str]:
    """Keyword arguments where the key *is* the output/constraint name."""
    return list(kwargs)


def _join_names(names: Iterable[str]) -> str:
    return ", ".join(names)


def _expr_output_names(args: tuple[Any, ...], kwargs: dict[str, Any]) -> list[str]:
    """Collect output column names from expression args and kwargs.

    Shared by ``with_columns``, ``select``, and ``group_by().agg()``.
    """
    return _flatten_names(args) + _constraint_names(kwargs)


def _with_args(method_name: str, parts: Iterable[str]) -> str:
    """``method(a, b)`` or a bare ``method`` when there is nothing to show."""
    rendered = _join_names(p for p in parts if p)
    if not rendered:
        return method_name
    return f"{method_name}({rendered})"


# -- Method-specific summarizers -----------------------------------------


def _summarize_filter(
    method_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """``filter(col("status") == "active")``, ``remove(...)``."""
    parts = [_strip_brackets(_safe_repr_expr(a)) for a in args]
    parts += [f"{k}={_safe_repr(v, 20)}" for k, v in kwargs.items()]
    return _with_args(method_name, parts)


def _summarize_exprs(
    method_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """``with_columns(revenue)``, ``select(status, price)`` (and ``*_seq``)."""
    return _with_args(method_name, _expr_output_names(args, kwargs))


def _summarize_drop(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    return _with_args("drop", _flatten_names(args))


def _summarize_rename(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    mapping = args[0] if args else kwargs.get("mapping")
    if isinstance(mapping, dict):
        pairs = [f"{old}->{new}" for old, new in mapping.items()]
        return _truncate(f"rename({', '.join(pairs)})")
    if callable(mapping):
        return f"rename({getattr(mapping, '__name__', 'fn')})"
    return "rename"


def _summarize_sort(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    names = _flatten_names(args) + _flatten_names([kwargs.get("by")])
    descending = kwargs.get("descending", False)
    if names:
        if descending is True:
            names = [f"{n} desc" for n in names]
        elif isinstance(descending, (list, tuple)):
            names = [
                f"{n} desc" if desc else n
                for n, desc in zip(names, descending, strict=False)
            ] + names[len(descending) :]
    return _with_args("sort", names)


def _summarize_numeric(
    method_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """``head(5)``, ``tail(n=10)``, ``slice(0, 10)``, ``sample(fraction=0.1)``."""
    parts = [str(a) for a in args if isinstance(a, (int, float))]
    parts += [
        f"{k}={v}" for k, v in kwargs.items() if isinstance(v, (int, float, bool))
    ]
    return _with_args(method_name, parts)


def _summarize_top_k(
    method_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """``top_k(5, by=revenue)``."""
    parts: list[str] = []
    k = args[0] if args else kwargs.get("k")
    if isinstance(k, (int, float)) and not isinstance(k, bool):
        parts.append(str(k))
    by = _flatten_names([kwargs.get("by"), *args[1:]])
    if by:
        parts.append(f"by={_join_names(by)}")
    return _with_args(method_name, parts)


def _summarize_unique(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    subset = kwargs.get("subset") if "subset" in kwargs else (args[0] if args else None)
    names = _flatten_names([subset])
    keep = kwargs.get("keep")
    parts = list(names)
    if keep is not None and keep != "any":
        parts.append(f"keep={keep}")
    return _with_args("unique", parts)


def _summarize_join(
    method_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """``join(on=id, how=left)`` — ``on``/``how`` may be positional."""
    parts: list[str] = []

    if method_name == "join_where":
        raw_preds: list[Any] = []
        for arg in args[1:]:
            if isinstance(arg, (list, tuple)):
                raw_preds.extend(arg)
            else:
                raw_preds.append(arg)
        parts.extend(_strip_brackets(_safe_repr_expr(p)) for p in raw_preds)
        return _with_args(method_name, parts)

    if method_name == "merge_sorted":
        key = kwargs.get("key", args[1] if len(args) > 1 else None)
        key_names = _flatten_names([key])
        if key_names:
            parts.append(f"key={_join_names(key_names)}")
        return _with_args(method_name, parts)

    # Signature: join(other, on=None, how='inner', *, left_on, right_on, ...)
    on = kwargs.get("on", args[1] if len(args) > 1 else None)
    on_names = _flatten_names([on])
    if on_names:
        parts.append(f"on={_join_names(on_names)}")
    else:
        for side in ("left_on", "right_on"):
            names = _flatten_names([kwargs.get(side)])
            if names:
                parts.append(f"{side}={_join_names(names)}")

    if method_name == "join_asof":
        strategy = kwargs.get("strategy")
        if strategy is not None:
            parts.append(f"strategy={strategy}")
    else:
        how = kwargs.get("how", args[2] if len(args) > 2 else None)
        if how is not None:
            parts.append(f"how={how}")

    return _with_args(method_name, parts)


def _summarize_unpivot(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """``unpivot(on=jan, feb, index=product)`` — also covers legacy ``melt``."""
    parts: list[str] = []
    on = kwargs.get("on", args[0] if args else None)
    index = kwargs.get("index", kwargs.get("id_vars"))
    on_names = _flatten_names([on, kwargs.get("value_vars")])
    if on_names:
        parts.append(f"on={_join_names(on_names)}")
    index_names = _flatten_names([index])
    if index_names:
        parts.append(f"index={_join_names(index_names)}")
    return _with_args("unpivot", parts)


def _summarize_pivot(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """``pivot(on=month, index=product, values=sales)``."""
    parts: list[str] = []
    on = kwargs.get("on", args[0] if args else None)
    for key, value in (
        ("on", on),
        ("index", kwargs.get("index")),
        ("values", kwargs.get("values")),
    ):
        names = _flatten_names([value])
        if names:
            parts.append(f"{key}={_join_names(names)}")
    return _with_args("pivot", parts)


def _summarize_columns(
    method_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """``explode(tags)``, ``drop_nulls(email)``, ``unnest(meta)``."""
    names = _flatten_names(args) or _flatten_names([kwargs.get("subset")])
    return _with_args(method_name, names)


def _summarize_cast(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """``cast(price->Float64)`` or ``cast(Float64)``."""
    target = args[0] if args else kwargs.get("dtypes")
    if isinstance(target, dict):
        pairs = [f"{col}->{dtype}" for col, dtype in target.items()]
        return _truncate(f"cast({', '.join(pairs)})")
    if target is not None:
        return f"cast({_safe_repr(target, 20)})"
    return "cast"


def _summarize_fill(
    method_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """``fill_null(0)``, ``fill_null(strategy=forward)``."""
    parts = [_safe_repr(a, 20) for a in args]
    parts += [f"{k}={_safe_repr(v, 20)}" for k, v in kwargs.items() if v is not None]
    return _with_args(method_name, parts)


def _summarize_with_row_index(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    name = kwargs.get("name", args[0] if args else None)
    return _with_args("with_row_index", [str(name)] if name else [])


def _summarize_sql(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    query = kwargs.get("query", args[0] if args else None)
    if isinstance(query, str):
        return _truncate(f"sql({' '.join(query.split())})")
    return "sql"


# -- Dispatch table -------------------------------------------------------


def _bind(func: Any, method_name: str) -> Any:
    """Adapt a summarizer that takes the method name as its first argument."""

    def summarizer(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
        return func(method_name, args, kwargs)

    return summarizer


_SUMMARIZERS: dict[str, Any] = {
    "drop": _summarize_drop,
    "rename": _summarize_rename,
    "sort": _summarize_sort,
    "unique": _summarize_unique,
    "cast": _summarize_cast,
    "pivot": _summarize_pivot,
    "unpivot": _summarize_unpivot,
    "melt": _summarize_unpivot,
    "with_row_index": _summarize_with_row_index,
    "sql": _summarize_sql,
}

for _name in ("filter", "remove"):
    _SUMMARIZERS[_name] = _bind(_summarize_filter, _name)

for _name in ("with_columns", "with_columns_seq", "select", "select_seq"):
    _SUMMARIZERS[_name] = _bind(_summarize_exprs, _name)

for _name in ("head", "tail", "limit", "slice", "sample", "gather_every", "shift"):
    _SUMMARIZERS[_name] = _bind(_summarize_numeric, _name)

for _name in ("top_k", "bottom_k"):
    _SUMMARIZERS[_name] = _bind(_summarize_top_k, _name)

for _name in ("join", "join_asof", "join_where", "merge_sorted", "update"):
    _SUMMARIZERS[_name] = _bind(_summarize_join, _name)

for _name in ("explode", "drop_nulls", "drop_nans", "unnest", "to_dummies"):
    _SUMMARIZERS[_name] = _bind(_summarize_columns, _name)

for _name in ("fill_null", "fill_nan"):
    _SUMMARIZERS[_name] = _bind(_summarize_fill, _name)

del _name


def _summarize_step(
    method_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """Generate a readable step name from a method call.

    Fallback chain:
    1. Method-specific summarizer
    2. ``method_name(str(args[0]))`` truncated
    3. Bare method name
    """
    try:
        summarizer = _SUMMARIZERS.get(method_name)
        if summarizer is not None:
            return _truncate(summarizer(args, kwargs))
        if args:
            return _truncate(f"{method_name}({_safe_repr(args[0])})")
        return method_name
    except Exception:
        return method_name


def _summarize_groupby(
    method_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """``group_by(category)``, ``rolling(ts)``, ``group_by_dynamic(ts)``."""
    try:
        names = _flatten_names(args)
        for key in ("by", "index_column"):
            if key in kwargs:
                names.extend(_flatten_names([kwargs[key]]))
        names.extend(k for k in kwargs if k not in _GROUPBY_RESERVED_KWARGS)
        return _truncate(_with_args(method_name, names))
    except Exception:
        return method_name


def _summarize_groupby_terminal(
    label: str,
    terminal: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """``group_by(category).agg(total_revenue, orders)``."""
    try:
        if terminal == "agg":
            names = _expr_output_names(args, kwargs)
            return _truncate(f"{label}.{_with_args('agg', names)}")
        if terminal in ("head", "tail"):
            return _truncate(f"{label}.{_summarize_numeric(terminal, args, kwargs)}")
        if terminal == "map_groups":
            fn = args[0] if args else None
            name = getattr(fn, "__name__", "fn")
            return _truncate(f"{label}.map_groups({name})")
        return _truncate(f"{label}.{terminal}")
    except Exception:
        return f"{label}.{terminal}"
