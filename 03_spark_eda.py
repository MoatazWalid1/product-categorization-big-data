from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


DATA = Path(__file__).resolve().parent / "data"


def main():
    spark = (
        SparkSession.builder.appName("ProductCategorization_EDA")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    clean_path = str(DATA / "cleaned_products.parquet")
    summary_out = str(DATA / "eda_category_summary")
    brands_out = str(DATA / "eda_top_brands")
    stats_out = str(DATA / "eda_overall_stats")

    df = spark.read.parquet(clean_path)

    # Add text and brand features for EDA.
    # Treat different capitalization as the same brand.
    enriched = (
        df.withColumn(
            "brand_clean",
            F.when(
                F.col("brand").isNull()
                | (F.trim(F.col("brand")) == "")
                | (F.lower(F.trim(F.col("brand"))) == "unknown"),
                F.lit("Unknown"),
            ).otherwise(F.upper(F.trim(F.col("brand")))),
        )
        .withColumn("char_len", F.length(F.col("product_text")))
        .withColumn(
            "word_count",
            F.size(F.split(F.trim(F.col("product_text")), r"\s+")),
        )
    )

    enriched.createOrReplaceTempView("products")

    total_rows = enriched.count()
    distinct_cats = enriched.select("category").distinct().count()

    # Exclude "Unknown" because it is not a real brand.
    distinct_brands = (
        enriched.filter(F.col("brand_clean") != "Unknown")
        .select("brand_clean")
        .distinct()
        .count()
    )

    print(f"Total products:    {total_rows:,}")
    print(f"Unique categories: {distinct_cats:,}")
    print(f"Unique brands:     {distinct_brands:,} (excluding Unknown)")

    print("\n--- Spark SQL: Categories with Avg Text Length & Brand Coverage ---")
    cat_stats = spark.sql("""
        SELECT
            category,
            COUNT(*) AS product_count,
            ROUND(COUNT(*) * 100.0 / SUM(COUNT(*)) OVER (), 2) AS pct_share,
            ROUND(AVG(word_count), 1) AS avg_words,
            ROUND(AVG(char_len), 1) AS avg_chars,
            ROUND(
                SUM(CASE WHEN brand_clean != 'Unknown' THEN 1 ELSE 0 END)
                * 100.0 / COUNT(*),
                1
            ) AS known_brand_pct
        FROM products
        GROUP BY category
        ORDER BY product_count DESC
    """)
    cat_stats.show(30, truncate=False)

    print("\n--- Spark SQL: Top 20 Most Frequent Brands (multi-category overlap) ---")
    top_brands = spark.sql("""
        SELECT
            brand_clean AS brand,
            COUNT(*) AS product_count,
            COUNT(DISTINCT category) AS categories_covered
        FROM products
        WHERE brand_clean != 'Unknown'
        GROUP BY brand_clean
        ORDER BY product_count DESC
        LIMIT 20
    """)
    top_brands.show(20, truncate=False)

    # Save the EDA results.
    cat_stats.coalesce(1).write.mode("overwrite").parquet(summary_out)
    top_brands.coalesce(1).write.mode("overwrite").parquet(brands_out)

    # Save overall counts without creating a Python worker.
    spark.range(1).select(
        F.lit(total_rows).alias("total_products"),
        F.lit(distinct_cats).alias("unique_categories"),
        F.lit(distinct_brands).alias("unique_brands"),
    ).coalesce(1).write.mode("overwrite").parquet(stats_out)

    print(f"\nSaved category summary to: {summary_out}")
    print(f"Saved top brands to:       {brands_out}")
    print(f"Saved overall stats to:    {stats_out}")

    spark.stop()


if __name__ == "__main__":
    main()