"""Human-readable summaries of Polars method calls.

The tracing proxies use these helpers to label steps, e.g.
``filter((col("status")) == ("active"))`` or ``group_by(category).agg(total)``.
"""

from __future__ import annotations

import functools
from collections.abc import Iterable, Mapping
from typing import Any

import polars as pl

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

_MAX_STEP_NAME_LEN = 60
_MAX_ARG_LEN = 45


def _truncate(s: str, max_len: int = _MAX_STEP_NAME_LEN) -> str:
    """Truncate a string with ``...`` suffix if it exceeds *max_len*."""
    if len(s) <= max_len:
        return s
    return s[: max_len - 3] + "..."


def _callable_name(function: Any) -> str:
    """Best-effort readable name for a callable used with ``.pipe()``."""
    if isinstance(function, functools.partial):
        return _callable_name(function.func)
    name = getattr(function, "__name__", None)
    if name:
        return str(name)
    return str(function)


def _safe_repr(obj: Any, max_len: int = _MAX_ARG_LEN) -> str:
    """Return ``repr(obj)`` truncated, never raising."""
    if isinstance(obj, pl.Series):
        return _truncate(f"Series({obj.name!r})", max_len)
    try:
        text = repr(obj).replace("\n", " ").replace("\r", " ").replace("\t", " ")
        return _truncate(text, max_len)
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
    return _safe_repr_expr(expr)


def _safe_repr_expr(expr: Any) -> str:
    try:
        return _truncate(_strip_brackets(str(expr)), _MAX_ARG_LEN)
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


def _flatten_predicates(values: Iterable[Any]) -> list[Any]:
    """Flatten ``filter([expr1, expr2])`` style predicate arguments."""
    predicates: list[Any] = []
    for value in values:
        if isinstance(value, (list, tuple)):
            predicates.extend(_flatten_predicates(value))
        else:
            predicates.append(value)
    return predicates


def _summarize_predicates(
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    parts = [_safe_repr_expr(predicate) for predicate in _flatten_predicates(args)]
    parts += [f"{k}={_safe_repr(v, 20)}" for k, v in kwargs.items()]
    return _join_names(parts)


# -- Method-specific summarizers -----------------------------------------


def _summarize_filter(
    method_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """``filter(col("status") == "active")``, ``remove(...)``."""
    return _with_args(method_name, [_summarize_predicates(args, kwargs)])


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
    if isinstance(mapping, Mapping):
        pairs = [f"{old}->{new}" for old, new in mapping.items()]
        return _truncate(f"rename({', '.join(pairs)})")
    if callable(mapping):
        return f"rename({_callable_name(mapping)})"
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
        parts.extend(_safe_repr_expr(p) for p in raw_preds)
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


def _summarize_unpivot(
    method_name: str,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    """``unpivot(on=jan, feb, index=product)`` — also covers legacy ``melt``.

    ``melt`` takes ``(id_vars, value_vars)`` positionally, the opposite order
    from ``unpivot(on, *, index=...)``.
    """
    parts: list[str] = []
    if method_name == "melt":
        index = kwargs.get("index", kwargs.get("id_vars", args[0] if args else None))
        on = kwargs.get(
            "on",
            kwargs.get("value_vars", args[1] if len(args) > 1 else None),
        )
        on_names = _flatten_names([on])
    else:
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
    columns = kwargs.get("columns", kwargs.get("subset"))
    names = _flatten_names(args) or _flatten_names([columns])
    return _with_args(method_name, names)


def _summarize_cast(args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """``cast(price->Float64)`` or ``cast(Float64)``."""
    target = args[0] if args else kwargs.get("dtypes")
    if isinstance(target, Mapping):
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
    "with_row_index": _summarize_with_row_index,
    "sql": _summarize_sql,
}

for _name in ("unpivot", "melt"):
    _SUMMARIZERS[_name] = _bind(_summarize_unpivot, _name)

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
            fn = args[0] if args else kwargs.get("function")
            name = "fn" if fn is None else _callable_name(fn)
            return _truncate(f"{label}.map_groups({name})")
        parts = [_safe_repr(a, 20) for a in args]
        parts += [f"{k}={_safe_repr(v, 20)}" for k, v in kwargs.items()]
        if not parts:
            return _truncate(f"{label}.{terminal}()")
        return _truncate(f"{label}.{_with_args(terminal, parts)}")
    except Exception:
        return f"{label}.{terminal}"
