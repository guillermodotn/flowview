"""Basic example: tracing Polars transformations with flowview."""

import polars as pl

import flowview as fv


def clean_names(df: pl.DataFrame) -> pl.DataFrame:
    """Normalize column names to lowercase — reused via .pipe()."""
    return df.rename({col: col.lower().replace(" ", "_") for col in df.columns})


@fv.trace
def process_sales(df: pl.DataFrame) -> pl.DataFrame:
    """Sales processing: a method chain with one reusable .pipe() step."""
    return (
        df.pipe(clean_names)
        .filter(pl.col("status") == "active")
        .with_columns((pl.col("price") * pl.col("quantity")).alias("revenue"))
        .group_by("category")
        .agg(
            pl.col("revenue").sum().alias("total_revenue"),
            pl.len().alias("order_count"),
        )
        .sort("total_revenue", descending=True)
    )


def main():
    # Create sample data
    df = pl.DataFrame(
        {
            "Category": ["Electronics", "Books", "Electronics", "Clothing", "Books"]
            * 200,
            "Status": ["active", "active", "inactive", "active", "active"] * 200,
            "Price": [299.99, 14.99, 599.99, 49.99, 29.99] * 200,
            "Quantity": [2, 5, 1, 3, 4] * 200,
        }
    )

    result = process_sales(df)
    print("\nFinal result:")
    print(result)


if __name__ == "__main__":
    main()
