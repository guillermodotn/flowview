"""Core @trace decorator that wraps frames in a tracing proxy."""

from __future__ import annotations

import functools
import inspect
import os
import time
import warnings
from collections.abc import Awaitable, Callable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, ParamSpec, Protocol, TypeVar, overload

import polars as pl

from flowview.collector import capture_snapshot
from flowview.models import Trace
from flowview.proxy import TracedDataFrame, TracedLazyFrame, unwrap
from flowview.renderer import render_trace
from flowview.summarizer import _callable_name

P = ParamSpec("P")
R = TypeVar("R")
R_co = TypeVar("R_co", covariant=True)


class TracedCallable(Protocol[P, R_co]):
    """A traced function that also exposes its most recent trace."""

    last_trace: Trace | None

    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R_co: ...


class _RecordDecorator(Protocol):
    """Overloaded decorator returned by ``@record(...)``."""

    # Async must be listed first; mypy sees the sync overload as overlapping.
    @overload
    def __call__(  # type: ignore[overload-overlap]
        self, fn: Callable[P, Awaitable[R]]
    ) -> Callable[P, Awaitable[tuple[R, Trace]]]: ...

    @overload
    def __call__(self, fn: Callable[P, R]) -> Callable[P, tuple[R, Trace]]: ...


#: Environment variable that turns tracing off process-wide.
DISABLE_ENV_VAR = "FLOWVIEW_DISABLE"

_globally_enabled = True
_disabled_ctx: ContextVar[bool] = ContextVar("flowview_disabled", default=False)


def enable() -> None:
    """Re-enable flowview tracing process-wide."""
    global _globally_enabled
    _globally_enabled = True


def disable() -> None:
    """Turn flowview tracing off process-wide (decorators become no-ops)."""
    global _globally_enabled
    _globally_enabled = False


def is_enabled() -> bool:
    """Whether tracing is currently active.

    Tracing is off when :func:`disable` was called, inside a :func:`disabled`
    block, or when the ``FLOWVIEW_DISABLE`` environment variable is set to a
    truthy value.
    """
    if not _globally_enabled or _disabled_ctx.get():
        return False
    return os.environ.get(DISABLE_ENV_VAR, "").strip().lower() not in {
        "1",
        "true",
        "yes",
        "on",
    }


@contextmanager
def disabled() -> Iterator[None]:
    """Context manager that temporarily disables tracing."""
    token = _disabled_ctx.set(True)
    try:
        yield
    finally:
        _disabled_ctx.reset(token)


def _build_hooks(
    func: Callable[..., Any],
    *,
    sample_rows: int,
    show_sample: bool,
    show_schema: bool,
    show_nulls: bool,
    show_memory: bool,
    lazy_steps: bool,
    render: bool,
    on_trace: Callable[[Trace], None] | None,
) -> tuple[
    Callable[
        [tuple[Any, ...], dict[str, Any]], tuple[Trace, tuple[Any, ...], dict[str, Any]]
    ],
    Callable[[Any, Trace, float], Any],
]:
    """Create the per-call setup and finish hooks shared by ``trace`` and ``record``."""
    config = {
        "sample_rows": sample_rows,
        "show_sample": show_sample,
        "show_schema": show_schema,
        "show_nulls": show_nulls,
        "show_memory": show_memory,
    }

    def _setup(
        args: tuple[Any, ...], kwargs: dict[str, Any]
    ) -> tuple[Trace, tuple[Any, ...], dict[str, Any]]:
        current_trace = Trace(function_name=_callable_name(func))

        input_df = _find_frame_arg(args, kwargs)
        if isinstance(input_df, pl.DataFrame):
            current_trace.input_snapshot = capture_snapshot(
                unwrap(input_df),
                step_name="input",
                sample_rows=sample_rows,
            )

        new_args, new_kwargs = _replace_frame_arg(
            args, kwargs, current_trace, sample_rows, lazy_steps
        )
        return current_trace, new_args, new_kwargs

    def _finish(result: Any, current_trace: Trace, elapsed_ms: float) -> Any:
        current_trace.total_time_ms = elapsed_ms
        result = _unwrap_result(result)

        if render:
            try:
                render_trace(current_trace, config)
            except Exception as e:
                warnings.warn(
                    f"flowview: failed to render trace: {e}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if on_trace is not None:
            try:
                on_trace(current_trace)
            except Exception as e:
                warnings.warn(
                    f"flowview: on_trace callback failed: {e}",
                    RuntimeWarning,
                    stacklevel=2,
                )

        return result

    return _setup, _finish


@overload
def trace(fn: Callable[P, R]) -> TracedCallable[P, R]: ...


@overload
def trace(
    *,
    sample_rows: int = 5,
    show_sample: bool = True,
    show_schema: bool = False,
    show_nulls: bool = False,
    show_memory: bool = False,
    lazy_steps: bool = False,
    enabled: bool = True,
    render: bool = True,
    on_trace: Callable[[Trace], None] | None = None,
) -> Callable[[Callable[P, R]], TracedCallable[P, R]]: ...


def trace(
    fn: Callable[..., Any] | None = None,
    *,
    sample_rows: int = 5,
    show_sample: bool = True,
    show_schema: bool = False,
    show_nulls: bool = False,
    show_memory: bool = False,
    lazy_steps: bool = False,
    enabled: bool = True,
    render: bool = True,
    on_trace: Callable[[Trace], None] | None = None,
) -> Any:
    """Decorator that traces the Polars operations inside a function.

    Can be used with or without arguments:

        @fv.trace
        def process(df): ...

        @fv.trace(sample_rows=3, show_schema=True)
        def process(df): ...

    The last trace of a decorated function is available programmatically
    as ``process.last_trace``.

    Args:
        sample_rows: Number of sample rows to capture at each step.
        show_sample: Whether to display sample data in the output.
        show_schema: Whether to display the full schema at each step.
        show_nulls: Whether to display per-column null counts.
        show_memory: Whether to display the estimated size of each step.
        lazy_steps: Trace every operation of a lazy chain individually
            instead of a single ``collect()`` step.  This re-executes the
            intermediate plans, so it costs extra work.
        enabled: Set to ``False`` to make the decorator a no-op.
        render: Set to ``False`` to collect the trace without printing it.
        on_trace: Callback invoked with the :class:`~flowview.models.Trace`
            once the function returns — useful for tests, logging or
            custom rendering.
    """

    def decorator(func: Callable[P, R]) -> Any:
        _setup, _finish = _build_hooks(
            func,
            sample_rows=sample_rows,
            show_sample=show_sample,
            show_schema=show_schema,
            show_nulls=show_nulls,
            show_memory=show_memory,
            lazy_steps=lazy_steps,
            render=render,
            on_trace=on_trace,
        )

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                if not (enabled and is_enabled()):
                    async_wrapper.last_trace = None  # type: ignore[attr-defined]
                    return await func(*args, **kwargs)
                current_trace, new_args, new_kwargs = _setup(args, kwargs)
                # Expose the partial trace even if the function raises.
                async_wrapper.last_trace = current_trace  # type: ignore[attr-defined]
                start = time.perf_counter()
                result = await func(*new_args, **new_kwargs)
                elapsed_ms = (time.perf_counter() - start) * 1000
                return _finish(result, current_trace, elapsed_ms)

            async_wrapper.last_trace = None  # type: ignore[attr-defined]
            return async_wrapper

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            if not (enabled and is_enabled()):
                wrapper.last_trace = None  # type: ignore[attr-defined]
                return func(*args, **kwargs)
            current_trace, new_args, new_kwargs = _setup(args, kwargs)
            # Expose the partial trace even if the function raises.
            wrapper.last_trace = current_trace  # type: ignore[attr-defined]
            start = time.perf_counter()
            result = func(*new_args, **new_kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            return _finish(result, current_trace, elapsed_ms)

        wrapper.last_trace = None  # type: ignore[attr-defined]
        return wrapper

    if fn is not None:
        # Called as @trace without parentheses
        return decorator(fn)

    # Called as @trace(...) with arguments
    return decorator


# Async must be listed first; mypy sees the sync overload as overlapping.
@overload
def record(  # type: ignore[overload-overlap]
    fn: Callable[P, Awaitable[R]],
) -> Callable[P, Awaitable[tuple[R, Trace]]]: ...


@overload
def record(fn: Callable[P, R]) -> Callable[P, tuple[R, Trace]]: ...


@overload
def record(
    *,
    sample_rows: int = 5,
    show_sample: bool = True,
    show_schema: bool = False,
    show_nulls: bool = False,
    show_memory: bool = False,
    lazy_steps: bool = False,
    enabled: bool = True,
    render: bool = False,
    on_trace: Callable[[Trace], None] | None = None,
) -> _RecordDecorator: ...


def record(
    fn: Callable[..., Any] | None = None,
    *,
    sample_rows: int = 5,
    show_sample: bool = True,
    show_schema: bool = False,
    show_nulls: bool = False,
    show_memory: bool = False,
    lazy_steps: bool = False,
    enabled: bool = True,
    render: bool = False,
    on_trace: Callable[[Trace], None] | None = None,
) -> Any:
    """Trace a function and return ``(result, trace)`` instead of printing.

    Convenience wrapper around :func:`trace` for tests, logging and custom
    rendering:

        @fv.record
        def process(df): ...

        result, trace = process(df)
        assert trace.steps[-1].row_count == 42

    When tracing is disabled (via ``enabled=False``, :func:`disable`,
    :func:`disabled`, or ``FLOWVIEW_DISABLE``), the wrapped function runs
    without proxying and an empty :class:`~flowview.models.Trace` is returned.
    """

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        _setup, _finish = _build_hooks(
            func,
            sample_rows=sample_rows,
            show_sample=show_sample,
            show_schema=show_schema,
            show_nulls=show_nulls,
            show_memory=show_memory,
            lazy_steps=lazy_steps,
            render=render,
            on_trace=on_trace,
        )

        if inspect.iscoroutinefunction(func):

            @functools.wraps(func)
            async def async_wrapper(*args: Any, **kwargs: Any) -> tuple[Any, Trace]:
                if not (enabled and is_enabled()):
                    return await func(*args, **kwargs), Trace(
                        function_name=_callable_name(func)
                    )
                current_trace, new_args, new_kwargs = _setup(args, kwargs)
                start = time.perf_counter()
                result = await func(*new_args, **new_kwargs)
                elapsed_ms = (time.perf_counter() - start) * 1000
                return _finish(result, current_trace, elapsed_ms), current_trace

            return async_wrapper

        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> tuple[Any, Trace]:
            if not (enabled and is_enabled()):
                return func(*args, **kwargs), Trace(function_name=_callable_name(func))
            current_trace, new_args, new_kwargs = _setup(args, kwargs)
            start = time.perf_counter()
            result = func(*new_args, **new_kwargs)
            elapsed_ms = (time.perf_counter() - start) * 1000
            return _finish(result, current_trace, elapsed_ms), current_trace

        return wrapper

    if fn is not None:
        return decorator(fn)
    return decorator


def _unwrap_result(result: Any) -> Any:
    """Strip flowview proxies from a return value, including containers.

    Containers are rebuilt only when they actually contain a proxy, so
    unrelated data keeps its identity.  Cyclic ``list``/``dict`` containers
    are recreated with their cycle intact, and ``pl.Schema``/``NamedTuple``
    types are preserved.
    """
    proxy_containers: set[int] = set()
    _collect_proxy_containers(result, set(), proxy_containers)
    if not proxy_containers and not _is_proxy(result):
        return result
    return _unwrap_value(result, {}, proxy_containers)


def _is_proxy(value: Any) -> bool:
    return type(value) in (TracedDataFrame, TracedLazyFrame)


def _is_unwrappable_container(value: Any) -> bool:
    if type(value) in (dict, list, tuple):
        return True
    return isinstance(value, tuple) and hasattr(type(value), "_fields")


def _collect_proxy_containers(
    value: Any,
    seen: set[int],
    result: set[int],
) -> bool:
    """Mark ids of containers that (transitively) hold a proxy."""
    if _is_proxy(value):
        return True
    if not _is_unwrappable_container(value):
        return False
    value_id = id(value)
    if value_id in seen:
        return value_id in result
    seen.add(value_id)
    items = value.values() if type(value) is dict else value
    found = False
    for item in items:
        if _collect_proxy_containers(item, seen, result):
            found = True
    if found:
        result.add(value_id)
    return found


def _unwrap_value(
    value: Any,
    memo: dict[int, Any],
    proxy_containers: set[int],
) -> Any:
    """Rebuild only the containers marked as holding a proxy."""
    if _is_proxy(value):
        return unwrap(value)
    if not _is_unwrappable_container(value):
        return value

    value_id = id(value)
    if value_id not in proxy_containers:
        return value
    if value_id in memo:
        return memo[value_id]

    if type(value) is dict:
        new_dict: dict[Any, Any] = {}
        memo[value_id] = new_dict
        for key, item in value.items():
            new_dict[key] = _unwrap_value(item, memo, proxy_containers)
        return new_dict

    if type(value) is list:
        new_list: list[Any] = []
        memo[value_id] = new_list
        for item in value:
            new_list.append(_unwrap_value(item, memo, proxy_containers))
        return new_list

    # Tuples cannot be created before their children; mark the original as
    # visited to break indirect cycles, then replace it if anything changed.
    memo[value_id] = value
    items = [_unwrap_value(item, memo, proxy_containers) for item in value]
    if hasattr(type(value), "_fields"):
        rebuilt: Any = type(value)(*items)
    else:
        rebuilt = type(value)(items)
    memo[value_id] = rebuilt
    return rebuilt


def _find_frame_arg(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> pl.DataFrame | pl.LazyFrame | None:
    """Find the first DataFrame or LazyFrame in the arguments."""
    for value in (*args, *kwargs.values()):
        if isinstance(value, (pl.DataFrame, pl.LazyFrame)):
            return unwrap(value)
    return None


def _wrap_frame(
    frame: pl.DataFrame | pl.LazyFrame,
    current_trace: Trace,
    sample_rows: int,
    lazy_steps: bool,
) -> Any:
    """Wrap a frame in the matching proxy, unwrapping any existing proxy."""
    real = unwrap(frame)
    if isinstance(real, pl.LazyFrame):
        return TracedLazyFrame(real, current_trace, sample_rows, lazy_steps)
    return TracedDataFrame(real, current_trace, sample_rows, lazy_steps)


def _replace_frame_arg(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    current_trace: Trace,
    sample_rows: int,
    lazy_steps: bool = False,
) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """Replace the first DataFrame/LazyFrame in args/kwargs with a proxy."""
    new_args = list(args)
    for i, arg in enumerate(new_args):
        if isinstance(arg, (pl.DataFrame, pl.LazyFrame)):
            new_args[i] = _wrap_frame(arg, current_trace, sample_rows, lazy_steps)
            return tuple(new_args), kwargs

    new_kwargs = dict(kwargs)
    for key, val in new_kwargs.items():
        if isinstance(val, (pl.DataFrame, pl.LazyFrame)):
            new_kwargs[key] = _wrap_frame(val, current_trace, sample_rows, lazy_steps)
            return args, new_kwargs

    return args, kwargs
