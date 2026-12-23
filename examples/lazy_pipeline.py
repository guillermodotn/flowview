"""LazyFrame example: tracing a lazy query, step by step."""

import polars as pl

import flowview as fv


@fv.trace
def collapsed(df: pl.DataFrame) -> pl.DataFrame:
    """By default the whole lazy chain is a single collect() step."""
    return (
        df.lazy()
        .filter(pl.col("status") == "active")
        .with_columns((pl.col("price") * pl.col("quantity")).alias("revenue"))
        .group_by("category")
        .agg(pl.col("revenue").sum().alias("total_revenue"))
        .sort("total_revenue", descending=True)
        .collect()
    )


@fv.trace(lazy_steps=True)
def per_operation(df: pl.DataFrame) -> pl.DataFrame:
    """With lazy_steps=True every lazy operation becomes its own step.

    flowview collects the intermediate plans with pl.collect_all(), so this
    re-executes the query — use it while debugging, not in production.
    """
    return (
        df.lazy()
        .filter(pl.col("status") == "active")
        .with_columns((pl.col("price") * pl.col("quantity")).alias("revenue"))
        .group_by("category")
        .agg(pl.col("revenue").sum().alias("total_revenue"))
        .sort("total_revenue", descending=True)
        .collect()
    )


def main():
    df = pl.DataFrame(
        {
            "category": ["Electronics", "Books", "Electronics", "Clothing", "Books"]
            * 200,
            "status": ["active", "active", "inactive", "active", "active"] * 200,
            "price": [299.99, 14.99, 599.99, 49.99, 29.99] * 200,
            "quantity": [2, 5, 1, 3, 4] * 200,
        }
    )

    collapsed(df)
    result = per_operation(df)

    print("\nFinal result:")
    print(result)


if __name__ == "__main__":
    main()
