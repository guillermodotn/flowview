"""Proxy wrappers for transparent DataFrame/LazyFrame method chain tracing."""

from __future__ import annotations

import asyncio
import inspect
import time
import warnings
from dataclasses import dataclass
from typing import Any

import polars as pl
from polars.dataframe.group_by import GroupBy
from polars.lazyframe.group_by import LazyGroupBy

from flowview.collector import capture_snapshot
from flowview.models import StepSnapshot, Trace
from flowview.summarizer import (
    _callable_name,
    _safe_repr,
    _summarize_groupby,
    _summarize_groupby_terminal,
    _summarize_predicates,
    _summarize_step,
    _truncate,
)

#: Methods that return a GroupBy-like object instead of a frame.
_GROUPBY_METHODS = frozenset({"group_by", "group_by_dynamic", "rolling"})

#: Concrete Polars GroupBy types (used for ``isinstance`` checks).
_GROUPBY_TYPES = (GroupBy, LazyGroupBy)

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
    frame: pl.LazyFrame | None = None  # only kept when lazy_steps=True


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

    def __bool__(self) -> bool:
        # Match Polars: ``bool(df)`` / ``bool(lf)`` are ambiguous and raise.
        return bool(self._frame)

    def __contains__(self, item: Any) -> bool:
        return item in self._frame

    def __eq__(self, other: Any) -> Any:
        return self._frame == unwrap(other)

    def __ne__(self, other: Any) -> Any:
        return self._frame != unwrap(other)

    def __getitem__(self, key: Any) -> Any:
        start = time.perf_counter()
        result = self._frame[key]
        if not isinstance(result, (pl.DataFrame, pl.LazyFrame)):
            return result
        elapsed_ms = (time.perf_counter() - start) * 1000
        step_name = _truncate(f"__getitem__({_format_getitem_key(key)})")
        return self._wrap_result(result, "__getitem__", step_name, elapsed_ms)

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

    async def _wrap_result_async(
        self,
        result: Any,
        method_name: str,
        step_name: str,
        elapsed_ms: float,
        call_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Async counterpart of :meth:`_wrap_result` for awaited results."""
        return self._wrap_result(
            result, method_name, step_name, elapsed_ms, call_kwargs
        )

    def _wrap_awaitable(
        self,
        awaitable: Any,
        method_name: str,
        step_name: str,
        start: float,
        call_kwargs: dict[str, Any] | None,
    ) -> Any:
        """Wrap an awaitable result so tracing resumes when it is awaited."""
        proxy = self

        async def await_result() -> Any:
            resolved = await awaitable
            elapsed_ms = (time.perf_counter() - start) * 1000
            return await proxy._wrap_result_async(
                resolved, method_name, step_name, elapsed_ms, call_kwargs
            )

        return await_result()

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
                # e.g. LazyFrame.collect_async(): work starts at call time.
                step_name = _summarize_step(method_name, clean_args, clean_kwargs)
                return proxy._wrap_awaitable(
                    result, method_name, step_name, start, clean_kwargs
                )

            if not isinstance(result, (pl.DataFrame, pl.LazyFrame)):
                return result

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

            if inspect.isawaitable(result):
                return proxy._wrap_awaitable(result, step_name, step_name, start, None)

            if not isinstance(result, (pl.DataFrame, pl.LazyFrame)):
                return result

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
            clean_args, clean_kwargs = _clean_call_args(args, kwargs)
            gb_result = method(*clean_args, **clean_kwargs)
            label = _summarize_groupby(method_name, clean_args, clean_kwargs)
            return _TracedGroupBy(gb_result, proxy, label)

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

    def __iter__(self) -> Any:
        return iter(self._frame)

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
                (
                    *self._pending,
                    _LazyOp(
                        method_name,
                        step_name,
                        lf if self._lazy_steps else None,
                    ),
                ),
            )

        if isinstance(result, pl.DataFrame):
            df = unwrap(result)
            pending, final_name, collect_kwargs = self._materializer_steps(
                method_name, step_name, call_kwargs
            )
            self._record_intermediate_steps(pending, collect_kwargs)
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

    async def _wrap_result_async(
        self,
        result: Any,
        method_name: str,
        step_name: str,
        elapsed_ms: float,
        call_kwargs: dict[str, Any] | None = None,
    ) -> Any:
        """Async materialization path; intermediate plans run off-thread."""
        if not isinstance(result, pl.DataFrame):
            return self._wrap_result(
                result, method_name, step_name, elapsed_ms, call_kwargs
            )

        df = unwrap(result)
        pending, final_name, collect_kwargs = self._materializer_steps(
            method_name, step_name, call_kwargs
        )
        await self._arecord_intermediate_steps(pending, collect_kwargs)
        _record_step(
            self._trace,
            df,
            step_name=final_name,
            elapsed_ms=elapsed_ms,
            sample_rows=self._sample_rows,
            lazy=True,
        )
        return TracedDataFrame(df, self._trace, self._sample_rows, self._lazy_steps)

    def _materializer_steps(
        self,
        method_name: str,
        step_name: str,
        call_kwargs: dict[str, Any] | None,
    ) -> tuple[tuple[_LazyOp, ...], str, dict[str, Any]]:
        """Split a materializing call into intermediate steps and a final name."""
        if method_name in {"collect", "collect_async"}:
            if self._lazy_steps and self._pending:
                # The last pending op is the plan that was just collected, so
                # it carries the real timing.
                return self._pending[:-1], self._pending[-1].label, call_kwargs or {}
            return (), _lazy_step_name(step_name, self._pending), {}

        # describe(), fetch(), pipe(), ... execute the plan but are not the
        # collect() the user wrote; keep their own name for the result.
        if self._lazy_steps and self._pending:
            return self._pending, step_name, {}
        return (), _lazy_step_name(step_name, self._pending), {}

    def _record_intermediate_steps(
        self,
        pending: tuple[_LazyOp, ...],
        collect_kwargs: dict[str, Any],
    ) -> None:
        """Collect the pending plans so each lazy op becomes its own step."""
        if not pending:
            return
        frames_to_collect = [op.frame for op in pending]
        if any(frame is None for frame in frames_to_collect):
            return
        try:
            frames = pl.collect_all(
                [frame for frame in frames_to_collect if frame is not None],
                **_collect_all_kwargs(collect_kwargs),
            )
        except Exception as e:  # pragma: no cover - depends on the user's plan
            warnings.warn(
                f"flowview: could not collect intermediate lazy steps: {e}",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        self._record_collected_frames(pending, frames)

    async def _arecord_intermediate_steps(
        self,
        pending: tuple[_LazyOp, ...],
        collect_kwargs: dict[str, Any],
    ) -> None:
        """Async version of :meth:`_record_intermediate_steps`."""
        if not pending:
            return
        frames_to_collect = [op.frame for op in pending]
        if any(frame is None for frame in frames_to_collect):
            return
        lazy_frames = [frame for frame in frames_to_collect if frame is not None]
        kwargs = _collect_all_kwargs(collect_kwargs)
        try:
            frames = await asyncio.to_thread(
                lambda: pl.collect_all(lazy_frames, **kwargs)
            )
        except Exception as e:  # pragma: no cover - depends on the user's plan
            warnings.warn(
                f"flowview: could not collect intermediate lazy steps: {e}",
                RuntimeWarning,
                stacklevel=2,
            )
            return

        self._record_collected_frames(pending, frames)

    def _record_collected_frames(
        self,
        pending: tuple[_LazyOp, ...],
        frames: list[pl.DataFrame],
    ) -> None:
        for op, frame in zip(pending, frames, strict=True):
            _record_step(
                self._trace,
                frame,
                step_name=op.label,
                elapsed_ms=0.0,
                sample_rows=self._sample_rows,
                lazy=True,
            )


class _TracedGroupBy:
    """Proxy for Polars ``GroupBy``/``LazyGroupBy`` objects.

    Avoids mutating Polars' own objects: frame-producing methods are traced
    through the parent frame proxy, and ``having()`` returns a new
    ``_TracedGroupBy`` with the predicate appended to the label.
    """

    def __init__(self, gb: Any, parent: _BaseTracedFrame, label: str) -> None:
        object.__setattr__(self, "_gb", gb)
        object.__setattr__(self, "_parent", parent)
        object.__setattr__(self, "_label", label)

    @property  # type: ignore[misc]
    def __class__(self) -> type:
        """Keep ``isinstance(proxy, GroupBy)`` working."""
        return type(self._gb)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("TracedGroupBy does not support attribute assignment.")

    def __repr__(self) -> str:
        return repr(self._gb)

    def __str__(self) -> str:
        return str(self._gb)

    def __iter__(self) -> Any:
        return iter(self._gb)

    def __getattr__(self, name: str) -> Any:
        attr = getattr(self._gb, name)

        if not callable(attr):
            return attr

        if name == "having":
            return self._make_having_wrapper(attr)

        return self._make_terminal_wrapper(name, attr)

    def _make_having_wrapper(self, method: Any) -> Any:
        parent = self._parent
        label = self._label

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            clean_args, clean_kwargs = _clean_call_args(args, kwargs)
            new_gb = method(*clean_args, **clean_kwargs)
            predicate = _summarize_predicates(clean_args, clean_kwargs)
            suffix = f".having({predicate})" if predicate else ".having"
            return _TracedGroupBy(new_gb, parent, label + suffix)

        return wrapper

    def _make_terminal_wrapper(self, method_name: str, method: Any) -> Any:
        parent = self._parent
        label = self._label

        def wrapper(*args: Any, **kwargs: Any) -> Any:
            clean_args, clean_kwargs = _clean_call_args(args, kwargs)
            start = time.perf_counter()
            result = method(*clean_args, **clean_kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000

            if isinstance(result, (pl.DataFrame, pl.LazyFrame)):
                step_name = _summarize_groupby_terminal(
                    label, method_name, clean_args, clean_kwargs
                )
                return parent._wrap_result(
                    result,
                    f"group_by.{method_name}",
                    step_name,
                    elapsed_ms,
                )
            if isinstance(result, _GROUPBY_TYPES):
                return _TracedGroupBy(result, parent, label)
            return result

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


def _format_getitem_key(key: Any) -> str:
    """Format a ``df[...]`` key for a step name (``df[:5]`` -> ``:5``)."""
    if isinstance(key, slice):
        start = "" if key.start is None else str(key.start)
        stop = "" if key.stop is None else str(key.stop)
        step = "" if key.step is None else f":{key.step}"
        return f"{start}:{stop}{step}"
    if isinstance(key, tuple):
        return f"({', '.join(_format_getitem_key(item) for item in key)})"
    return _safe_repr(key)


def _collect_all_kwargs(collect_kwargs: dict[str, Any]) -> dict[str, Any]:
    """Keep only kwargs accepted by ``pl.collect_all``."""
    return {
        key: value
        for key, value in collect_kwargs.items()
        if key in _COLLECT_ALL_KWARGS
    }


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


def _lazy_step_name(method_name: str, pending: tuple[_LazyOp, ...]) -> str:
    """Name a collected lazy step after the operations it contains."""
    if not pending:
        return method_name
    return _truncate(f"{method_name}({' -> '.join(op.method for op in pending)})")
