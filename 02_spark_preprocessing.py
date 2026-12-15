from pathlib import Path

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType

DATA = Path(__file__).resolve().parent / "data"


def main():
    spark = (
        SparkSession.builder.appName("CleanProductCategorization")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    data_dir = Path(__file__).resolve().parent / "data"

    raw_paths = [
        str(data_dir / "train.parquet"),
        str(data_dir / "validation.parquet"),
    ]
    out_path = str(data_dir / "cleaned_products.parquet")

    # Read only the original input files
    df = spark.read.parquet(*raw_paths)
    raw_count = df.count()

    # Extract the brand and category from the target JSON
    target_schema = StructType(
        [
            StructField("details_Brand", StringType(), True),
            StructField("L0_category", StringType(), True),
        ]
    )

    parsed = (
        df.withColumn("target_json", F.from_json(F.col("target"), target_schema))
        .withColumn("category", F.trim(F.col("target_json.L0_category")))
        .withColumn("brand", F.trim(F.col("target_json.details_Brand")))
        .withColumn(
            "product_text",
            F.regexp_replace(F.col("input"), r"^Classify product:\s*", ""),
        )
        .withColumn("product_text", F.trim(F.col("product_text")))
    )

    # Remove rows without text or category, then remove duplicate pairs.
    # Missing brands are kept here and labeled "Unknown" later in the EDA.
    cleaned = (
        parsed.select("product_text", "brand", "category")
        .filter(
            F.col("product_text").isNotNull()
            & (F.col("product_text") != "")
            & F.col("category").isNotNull()
            & (F.col("category") != "")
        )
        .dropDuplicates(["product_text", "category"])
    )

    # Save the cleaned dataset
    cleaned.write.mode("overwrite").parquet(out_path)

    # Reload the saved data and show basic checks
    verify_df = spark.read.parquet(out_path)
    cleaned_count = verify_df.count()

    print(f"\nRaw rows:     {raw_count:,}")
    print(f"Cleaned rows: {cleaned_count:,}")
    print(f"Removed rows: {raw_count - cleaned_count:,}")

    print("\nTop 15 categories:")
    verify_df.groupBy("category").count().orderBy(F.desc("count")).show(
        15, truncate=False
    )

    spark.stop()


if __name__ == "__main__":
    main()