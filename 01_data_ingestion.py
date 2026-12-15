from pathlib import Path
from pyspark.sql import SparkSession


PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data"

spark = (
    SparkSession.builder.appName("CheckAmazonData")
    .config("spark.driver.memory", "4g")
    .getOrCreate()
)

spark.sparkContext.setLogLevel("ERROR")

df = spark.read.parquet(
    str(DATA_DIR / "train.parquet"),
    str(DATA_DIR / "validation.parquet"),
)

print("Total rows:", df.count())
print("Columns:", df.columns)
df.printSchema()
df.show(3, truncate=60)

spark.stop()