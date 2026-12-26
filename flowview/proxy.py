"""Proxy wrappers for transparent DataFrame/LazyFrame method chain tracing."""

from __future__ import annotations

import contextlib
import functools
import inspect
import time
import warnings
from dataclasses import dataclass
from typing import Any

import polars as pl

from flowview.collector import capture_snapshot
from flowview.models import StepSnapshot, Trace
from flowview.summarizer import (
    _join_names,
    _safe_repr,
    _safe_repr_expr,
    _strip_brackets,
    _summarize_groupby,
    _summarize_groupby_terminal,
    _summarize_step,
    _truncate,
)

#: Methods that return a GroupBy-like object instead of a frame.
_GROUPBY_METHODS = frozenset({"group_by", "group_by_dynamic", "rolling"})

#: GroupBy methods that produce a frame and therefore need tracing.
_GROUPBY_TERMINALS = ("agg", "head", "tail", "map_groups")

#: ``collect()`` keyword arguments that ``pl.collect_all()`` also accepts.
_COLLECT_ALL_KWARGS = frozenset(
    {
        "type_coercion",
        "predicate_pushdown",
        "projection_pushdown",
        "simplify_expression",
        "no_optimization",
        "slice_pushdown",
        "comm_subplan_elim",
        "comm_subexpr_elim",
        "cluster_with_columns",
        "collapse_joins",
        "optimizations",
        "engine",
    }
)


@dataclass(frozen=True)
class _LazyOp:
    """One operation recorded while a lazy plan is being built."""

    method: str  # bare method name, e.g. "filter"
    label: str  # full summary, e.g. 'filter(col("a") > 0)'
    frame: pl.LazyFrame  # the plan up to and including this operation


class _BaseTracedFrame:
    """Shared proxy machinery for DataFrame and LazyFrame wrappers.

    Subclasses provide the real frame as ``_frame`` and implement
    :meth:`_wrap_result` to record or accumulate each operation.
    """

    _frame: Any
    _trace: Trace
    _sample_rows: int
    _lazy_steps: bool

    def __init__(
        self,
        frame: Any,
        trace: Trace,
        sample_rows: int = 5,
        lazy_steps: bool = False,
    ) -> None:
        # Do not name this ``_df``: Polars stores its Rust handle there, so
        # shadowing it makes pl.concat/vstack/equals reject the proxy.
        object.__setattr__(self, "_frame", frame)
        object.__setattr__(self, "_trace", trace)
        object.__setattr__(self, "_sample_rows", sample_rows)
        object.__setattr__(self, "_lazy_steps", lazy_steps)

    # ------------------------------------------------------------------
    # Type transparency
    # ------------------------------------------------------------------

    def __setattr__(self, name: str, value: Any) -> None:
        """Prevent attribute assignment on the proxy."""
        raise AttributeError(
            f"{type(self).__name__} does not support attribute assignment. "
            "Use Polars methods like .rename() instead."
        )

    # ------------------------------------------------------------------
    # Dunder methods (not intercepted by __getattr__)
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        return repr(self._frame)

    def __str__(self) -> str:
        return str(self._frame)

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
        call_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        raise NotImplementedError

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

            if inspect.isawaitable(result):
                # e.g. LazyFrame.collect_async(): the work happens on await.
                async def await_result() -> Any:
                    await_start = time.perf_counter()
                    resolved = await result
                    elapsed_ms = (time.perf_counter() - await_start) * 1000
                    step_name = _summarize_step(method_name, clean_args, clean_kwargs)
                    return proxy._wrap_result(
                        resolved,
                        method_name,
                        step_name,
                        elapsed_ms,
                        clean_kwargs,
                    )

                return await_result()

            elapsed_ms = (time.perf_counter() - start) * 1000
            step_name = _summarize_step(method_name, clean_args, clean_kwargs)
            return proxy._wrap_result(
                result, method_name, step_name, elapsed_ms, clean_kwargs
            )

        return wrapper

    # ------------------------------------------------------------------
    # Pipe wrapper
    # ------------------------------------------------------------------

    def _make_pipe_wrapper(self) -> Any:
        """Wrap ``.pipe()`` using the function name as step label."""
        proxy = self

        def wrapper(function: Any, *args: Any, **kwargs: Any) -> Any:
            step_name = _callable_name(function)
            clean_args, clean_kwargs = _clean_call_args(args, kwargs)

            start = time.perf_counter()
            result = function(proxy._frame, *clean_args, **clean_kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000

            return proxy._wrap_result(
                result, step_name, step_name, elapsed_ms, clean_kwargs
            )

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


class TracedDataFrame(_BaseTracedFrame):
    """Proxy that intercepts DataFrame method calls for tracing.

    Wraps a real ``pl.DataFrame`` and records a :class:`StepSnapshot`
    each time a method returns a new DataFrame.  Non-DataFrame results
    and attribute accesses are delegated transparently to the underlying
    DataFrame.  Methods returning a ``pl.LazyFrame`` (such as ``.lazy()``)
    return a :class:`TracedLazyFrame` so tracing survives the switch.
    """

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        """Make ``isinstance(proxy, pl.DataFrame)`` return ``True``."""
        return pl.DataFrame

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
        start = time.perf_counter()
        result = self._frame[key]
        elapsed_ms = (time.perf_counter() - start) * 1000
        step_name = _truncate(f"__getitem__({_format_getitem_key(key)})")
        return self._wrap_result(result, "__getitem__", step_name, elapsed_ms)

    def _wrap_result(
        self,
        result: Any,
        method_name: str,
        step_name: str,
        elapsed_ms: float,
        call_kwargs: dict[str, Any] | None = None,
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


class TracedLazyFrame(_BaseTracedFrame):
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

    _pending: tuple[_LazyOp, ...]

    def __init__(
        self,
        lf: pl.LazyFrame,
        trace: Trace,
        sample_rows: int = 5,
        lazy_steps: bool = False,
        pending: tuple[_LazyOp, ...] = (),
    ) -> None:
        super().__init__(lf, trace, sample_rows, lazy_steps)
        object.__setattr__(self, "_pending", pending)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        """Make ``isinstance(proxy, pl.LazyFrame)`` return ``True``."""
        return pl.LazyFrame

    def _wrap_result(
        self,
        result: Any,
        method_name: str,
        step_name: str,
        elapsed_ms: float,
        call_kwargs: dict[str, Any] | None = None,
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
                self._record_intermediate_steps(self._pending[:-1], call_kwargs or {})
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

    def _record_intermediate_steps(
        self,
        pending: tuple[_LazyOp, ...],
        collect_kwargs: dict[str, Any],
    ) -> None:
        """Collect the pending plans so each lazy op becomes its own step."""
        if not pending:
            return
        kwargs = {
            key: value
            for key, value in collect_kwargs.items()
            if key in _COLLECT_ALL_KWARGS
        }
        try:
            frames = pl.collect_all([op.frame for op in pending], **kwargs)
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


def _format_getitem_key(key: Any) -> str:
    """Format a ``df[...]`` key for a step name (``df[:5]`` -> ``:5``)."""
    if isinstance(key, slice):
        start = "" if key.start is None else str(key.start)
        stop = "" if key.stop is None else str(key.stop)
        step = "" if key.step is None else f":{key.step}"
        return f"{start}:{stop}{step}"
    return _safe_repr(key)


def _callable_name(function: Any) -> str:
    """Best-effort readable name for a callable used with ``.pipe()``."""
    if isinstance(function, functools.partial):
        return _callable_name(function.func)
    name = getattr(function, "__name__", None)
    if name:
        return str(name)
    return str(function)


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
