"""Tests for expression summarizer functions in flowview.summarizer."""

import polars as pl
import polars.selectors as cs

from flowview.summarizer import (
    _expr_output_names,
    _safe_repr,
    _summarize_groupby,
    _summarize_groupby_terminal,
    _summarize_step,
    _truncate,
)

# ------------------------------------------------------------------
# _truncate
# ------------------------------------------------------------------


class TestTruncate:
    def test_short_string_unchanged(self):
        assert _truncate("hello", 60) == "hello"

    def test_exact_length_unchanged(self):
        s = "a" * 60
        assert _truncate(s, 60) == s

    def test_long_string_truncated(self):
        s = "a" * 80
        result = _truncate(s, 60)
        assert len(result) == 60
        assert result.endswith("...")

    def test_custom_max_len(self):
        result = _truncate("abcdefghij", 7)
        assert result == "abcd..."


# ------------------------------------------------------------------
# _safe_repr
# ------------------------------------------------------------------


class TestSafeRepr:
    def test_string(self):
        assert _safe_repr("hello") == "'hello'"

    def test_int(self):
        assert _safe_repr(42) == "42"

    def test_long_repr_truncated(self):
        result = _safe_repr("x" * 100, 20)
        assert len(result) <= 20
        assert result.endswith("...")


# ------------------------------------------------------------------
# _expr_output_names
# ------------------------------------------------------------------


class TestExprOutputNames:
    def test_string_args(self):
        names = _expr_output_names(("status", "price"), {})
        assert names == ["status", "price"]

    def test_expr_args(self):
        e = (pl.col("price") * pl.col("quantity")).alias("revenue")
        names = _expr_output_names((e,), {})
        assert names == ["revenue"]

    def test_kwargs_keys(self):
        names = _expr_output_names((), {"doubled": pl.col("x") * 2})
        assert names == ["doubled"]

    def test_mixed_args_and_kwargs(self):
        e = pl.col("price").alias("p")
        names = _expr_output_names((e,), {"extra": pl.col("x")})
        assert names == ["p", "extra"]

    def test_list_arg(self):
        """with_columns([expr1, expr2]) passes a list as first arg."""
        e1 = pl.col("a").alias("aa")
        e2 = pl.col("b").alias("bb")
        names = _expr_output_names(([e1, e2],), {})
        assert names == ["aa", "bb"]

    def test_string_in_list(self):
        names = _expr_output_names((["status", "price"],), {})
        assert names == ["status", "price"]


# ------------------------------------------------------------------
# _summarize_step — method-specific
# ------------------------------------------------------------------


class TestSummarizeFilter:
    def test_simple_equality(self):
        expr = pl.col("status") == "active"
        result = _summarize_step("filter", (expr,), {})
        assert result == 'filter((col("status")) == ("active"))'

    def test_strips_outer_brackets(self):
        expr = pl.col("price") > 100
        result = _summarize_step("filter", (expr,), {})
        # str(expr) is [(col("price")) > (dyn int: 100)]
        # outer [] should be stripped
        assert result.startswith("filter(")
        assert not result.startswith("filter([")

    def test_no_args_fallback(self):
        result = _summarize_step("filter", (), {})
        assert result == "filter"


class TestSummarizeWithColumns:
    def test_single_expr(self):
        e = (pl.col("price") * pl.col("quantity")).alias("revenue")
        result = _summarize_step("with_columns", (e,), {})
        assert result == "with_columns(revenue)"

    def test_named_kwargs(self):
        result = _summarize_step("with_columns", (), {"doubled": pl.col("x") * 2})
        assert result == "with_columns(doubled)"

    def test_multiple_exprs(self):
        e1 = pl.col("a").alias("aa")
        e2 = pl.col("b").alias("bb")
        result = _summarize_step("with_columns", (e1, e2), {})
        assert result == "with_columns(aa, bb)"


class TestSummarizeSelect:
    def test_string_args(self):
        result = _summarize_step("select", ("status", "price"), {})
        assert result == "select(status, price)"

    def test_expr_args(self):
        result = _summarize_step("select", (pl.col("price") * 2,), {})
        assert result == "select(price)"


class TestSummarizeDrop:
    def test_string_args(self):
        result = _summarize_step("drop", ("status", "category"), {})
        assert result == "drop(status, category)"


class TestSummarizeRename:
    def test_dict_mapping(self):
        result = _summarize_step("rename", ({"price": "unit_price"},), {})
        assert result == "rename(price->unit_price)"

    def test_multiple_renames(self):
        result = _summarize_step("rename", ({"a": "x", "b": "y"},), {})
        assert result == "rename(a->x, b->y)"


class TestSummarizeSort:
    def test_single_column(self):
        result = _summarize_step("sort", ("price",), {})
        assert result == "sort(price)"

    def test_descending_marked(self):
        result = _summarize_step("sort", ("price",), {"descending": True})
        assert result == "sort(price desc)"

    def test_by_kwarg(self):
        result = _summarize_step("sort", (), {"by": ["price", "quantity"]})
        assert result == "sort(price, quantity)"

    def test_multiple_columns(self):
        result = _summarize_step("sort", ("price", "quantity"), {})
        assert result == "sort(price, quantity)"


class TestSummarizeNumeric:
    def test_head(self):
        assert _summarize_step("head", (10,), {}) == "head(10)"

    def test_tail(self):
        assert _summarize_step("tail", (5,), {}) == "tail(5)"

    def test_slice(self):
        assert _summarize_step("slice", (0, 10), {}) == "slice(0, 10)"

    def test_no_args(self):
        assert _summarize_step("head", (), {}) == "head"


class TestSummarizeUnique:
    def test_subset_kwarg_list(self):
        result = _summarize_step("unique", (), {"subset": ["id"]})
        assert result == "unique(id)"

    def test_subset_kwarg_string(self):
        result = _summarize_step("unique", (), {"subset": "id"})
        assert result == "unique(id)"

    def test_subset_positional(self):
        result = _summarize_step("unique", (["id", "name"],), {})
        assert result == "unique(id, name)"

    def test_no_subset(self):
        result = _summarize_step("unique", (), {})
        assert result == "unique"


class TestSummarizeJoin:
    def test_on_and_how(self):
        other = pl.DataFrame({"id": [1]})
        result = _summarize_step("join", (other,), {"on": "id", "how": "left"})
        assert result == "join(on=id, how=left)"

    def test_on_list(self):
        other = pl.DataFrame({"a": [1], "b": [2]})
        result = _summarize_step("join", (other,), {"on": ["a", "b"], "how": "inner"})
        assert result == "join(on=a, b, how=inner)"

    def test_left_on(self):
        other = pl.DataFrame({"id": [1]})
        result = _summarize_step("join", (other,), {"left_on": "id", "how": "left"})
        assert result == "join(left_on=id, how=left)"

    def test_left_on_right_on(self):
        other = pl.DataFrame({"other_id": [1]})
        result = _summarize_step(
            "join",
            (other,),
            {"left_on": "id", "right_on": "other_id", "how": "left"},
        )
        assert result == "join(left_on=id, right_on=other_id, how=left)"

    def test_right_on_list(self):
        other = pl.DataFrame({"a": [1], "b": [2]})
        result = _summarize_step(
            "join",
            (other,),
            {"left_on": ["x", "y"], "right_on": ["a", "b"], "how": "inner"},
        )
        assert result == "join(left_on=x, y, right_on=a, b, how=inner)"

    def test_join_asof(self):
        other = pl.DataFrame({"id": [1]})
        result = _summarize_step("join_asof", (other,), {"on": "ts"})
        assert result == "join_asof(on=ts)"


# ------------------------------------------------------------------
# _summarize_step — fallback and truncation
# ------------------------------------------------------------------


class TestSummarizeStepFallback:
    def test_unknown_method_with_args(self):
        """Unknown method shows first arg repr."""
        result = _summarize_step("transpose", ("tags",), {})
        assert result == "transpose('tags')"

    def test_unknown_method_no_args(self):
        result = _summarize_step("clear", (), {})
        assert result == "clear"

    def test_truncation_at_max_len(self):
        """Very long step name is truncated to 60 chars."""
        result = _summarize_step("select", tuple(f"col{i}" for i in range(50)), {})
        assert len(result) <= 60
        assert result.endswith("...")

    def test_graceful_error_handling(self):
        """Bad arg types don't crash — fall back to method name."""

        class BadRepr:
            def __repr__(self):
                raise RuntimeError("boom")

        result = _summarize_step("unknown", (BadRepr(),), {})
        # Should not raise — falls back gracefully
        assert isinstance(result, str)


# ------------------------------------------------------------------
# _summarize_groupby
# ------------------------------------------------------------------


def _groupby_agg(
    method: str, args: tuple, kwargs: dict, agg_args: tuple, agg_kwargs: dict
) -> str:
    label = _summarize_groupby(method, args, kwargs)
    return _summarize_groupby_terminal(label, "agg", agg_args, agg_kwargs)


class TestSummarizeGroupby:
    def test_single_group_col(self):
        e = pl.col("val").sum().alias("total")
        result = _groupby_agg("group_by", ("cat",), {}, (e,), {})
        assert result == "group_by(cat).agg(total)"

    def test_multiple_group_cols(self):
        e = pl.col("val").mean().alias("avg")
        result = _groupby_agg("group_by", ("a", "b"), {}, (e,), {})
        assert result == "group_by(a, b).agg(avg)"

    def test_multiple_agg_exprs(self):
        e1 = pl.col("val").sum().alias("total")
        e2 = pl.col("val").count().alias("cnt")
        result = _groupby_agg("group_by", ("cat",), {}, (e1, e2), {})
        assert result == "group_by(cat).agg(total, cnt)"

    def test_no_agg_exprs(self):
        result = _groupby_agg("group_by", ("cat",), {}, (), {})
        assert result == "group_by(cat).agg"

    def test_named_by_kwarg(self):
        """polars 1.x allows group_by(key=expr) — the kwarg names the group."""
        result = _summarize_groupby("group_by", (), {"key": pl.col("cat")})
        assert result == "group_by(key)"

    def test_maintain_order_is_not_a_group_key(self):
        result = _summarize_groupby("group_by", ("cat",), {"maintain_order": True})
        assert result == "group_by(cat)"

    def test_rolling_uses_index_column(self):
        result = _summarize_groupby(
            "rolling", (), {"index_column": "ts", "period": "2i"}
        )
        assert result == "rolling(ts)"

    def test_group_by_dynamic_uses_index_column(self):
        result = _summarize_groupby(
            "group_by_dynamic", (), {"index_column": "ts", "every": "1d"}
        )
        assert result == "group_by_dynamic(ts)"

    def test_terminal_head(self):
        label = _summarize_groupby("group_by", ("cat",), {})
        assert _summarize_groupby_terminal(label, "head", (2,), {}) == (
            "group_by(cat).head(2)"
        )

    def test_terminal_map_groups(self):
        def shrink(df):
            return df

        label = _summarize_groupby("group_by", ("cat",), {})
        assert _summarize_groupby_terminal(label, "map_groups", (shrink,), {}) == (
            "group_by(cat).map_groups(shrink)"
        )

    def test_terminal_map_groups_without_function(self):
        label = "group_by(cat)"
        assert _summarize_groupby_terminal(label, "map_groups", (), {}) == (
            "group_by(cat).map_groups(fn)"
        )

    def test_truncation(self):
        """Very long groupby step name is truncated."""
        cols = tuple(f"col{i}" for i in range(20))
        e = pl.col("v").sum().alias("total")
        result = _groupby_agg("group_by", cols, {}, (e,), {})
        assert len(result) <= 60
        assert result.endswith("...")


# ------------------------------------------------------------------
# _summarize_step — argument forms that used to be missed
# ------------------------------------------------------------------


class TestSummarizeArgumentForms:
    def test_drop_with_list(self):
        assert _summarize_step("drop", (["a", "b"],), {}) == "drop(a, b)"

    def test_drop_with_selector(self):
        result = _summarize_step("drop", (cs.numeric(),), {})
        assert result.startswith("drop(")

    def test_head_with_kwarg(self):
        assert _summarize_step("head", (), {"n": 5}) == "head(n=5)"

    def test_sample_with_fraction(self):
        result = _summarize_step("sample", (), {"fraction": 0.1})
        assert result == "sample(fraction=0.1)"

    def test_filter_multiple_predicates(self):
        result = _summarize_step("filter", (pl.col("a") > 0, pl.col("b") < 5), {})
        assert result.startswith("filter(")
        assert "," in result

    def test_filter_constraint_kwarg(self):
        assert _summarize_step("filter", (), {"status": "active"}) == (
            "filter(status='active')"
        )

    def test_filter_strips_dyn_literal_noise(self):
        result = _summarize_step("filter", (pl.col("a") > 1,), {})
        assert "dyn int" not in result
        assert result == 'filter((col("a")) > (1))'

    def test_series_repr_is_compact(self):
        assert _safe_repr(pl.Series("idx", [0, 2])) == "Series('idx')"

    def test_long_filter_strips_outer_brackets_before_truncating(self):
        expr = (pl.col("status") == "active") & (pl.col("price") > 100)
        result = _summarize_step("filter", (expr,), {})

        assert not result.startswith("filter([")
        assert "dyn int" not in result
        assert "..." in result

    def test_filter_accepts_list_of_predicates(self):
        result = _summarize_step("filter", ([pl.col("a") > 1, pl.col("b") < 2],), {})
        assert result == 'filter((col("a")) > (1), (col("b")) < (2))'

    def test_remove_accepts_list_of_predicates(self):
        result = _summarize_step("remove", ([pl.col("a") > 1],), {})
        assert result == 'remove((col("a")) > (1))'

    def test_join_positional_on_and_how(self):
        result = _summarize_step("join", (None, "id", "left"), {})
        assert result == "join(on=id, how=left)"

    def test_join_left_and_right_on(self):
        result = _summarize_step(
            "join", (None,), {"left_on": "a", "right_on": "b", "how": "inner"}
        )
        assert result == "join(left_on=a, right_on=b, how=inner)"

    def test_unique_with_keep(self):
        result = _summarize_step("unique", (), {"subset": ["a"], "keep": "first"})
        assert result == "unique(a, keep=first)"

    def test_rename_with_callable(self):
        def upper(name: str) -> str:
            return name.upper()

        assert _summarize_step("rename", (upper,), {}) == "rename(upper)"

    def test_fill_null_with_strategy(self):
        result = _summarize_step("fill_null", (), {"strategy": "forward"})
        assert result == "fill_null(strategy='forward')"

    def test_drop_nulls_subset(self):
        assert _summarize_step("drop_nulls", ("email",), {}) == "drop_nulls(email)"

    def test_explode_columns_keyword(self):
        assert _summarize_step("explode", (), {"columns": "tags"}) == "explode(tags)"

    def test_unnest_columns_keyword(self):
        assert _summarize_step("unnest", (), {"columns": ["meta"]}) == "unnest(meta)"

    def test_melt_is_summarized_as_unpivot(self):
        result = _summarize_step("melt", (), {"id_vars": "a", "value_vars": ["b"]})
        assert result == "unpivot(on=b, index=a)"

    def test_melt_positional_id_vars_and_value_vars(self):
        result = _summarize_step("melt", ("product", ["jan", "feb"]), {})
        assert result == "unpivot(on=jan, feb, index=product)"

    def test_join_where_single_predicate(self):
        other = pl.DataFrame({"b": [1]})
        result = _summarize_step("join_where", (other, pl.col("a") > pl.col("b")), {})
        assert result == 'join_where((col("a")) > (col("b")))'

    def test_join_where_multiple_predicates(self):
        other = pl.DataFrame({"b": [1]})
        result = _summarize_step(
            "join_where",
            (other, pl.col("a") > pl.col("b"), pl.col("c") < 5),
            {},
        )
        assert result == 'join_where((col("a")) > (col("b")), (col("c")) < (5))'

    def test_merge_sorted_key(self):
        other = pl.DataFrame({"id": [1]})
        assert _summarize_step("merge_sorted", (other, "id"), {}) == (
            "merge_sorted(key=id)"
        )
        assert _summarize_step("merge_sorted", (other,), {"key": "id"}) == (
            "merge_sorted(key=id)"
        )

    def test_join_asof_strategy(self):
        other = pl.DataFrame({"ts": [1]})
        result = _summarize_step(
            "join_asof", (other,), {"on": "ts", "strategy": "forward"}
        )
        assert result == "join_asof(on=ts, strategy=forward)"

    def test_remove_keeps_method_name(self):
        result = _summarize_step("remove", (pl.col("a") > 1,), {})
        assert result == 'remove((col("a")) > (1))'

    def test_seq_methods_keep_own_names(self):
        assert _summarize_step("select_seq", ("a", "b"), {}) == "select_seq(a, b)"
        assert (
            _summarize_step("with_columns_seq", (pl.col("a").alias("x"),), {})
            == "with_columns_seq(x)"
        )

    def test_top_k_with_k_kwarg(self):
        result = _summarize_step("top_k", (), {"k": 5, "by": "revenue"})
        assert result == "top_k(5, by=revenue)"

    def test_sort_descending_sequence(self):
        result = _summarize_step(
            "sort", ("price", "quantity"), {"descending": [True, False]}
        )
        assert result == "sort(price desc, quantity)"
