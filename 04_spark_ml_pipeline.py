from pathlib import Path

from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from pyspark.ml.feature import (
    HashingTF,
    IDF,
    RegexTokenizer,
    StopWordsRemover,
    StringIndexer,
)
from pyspark.sql import SparkSession
from pyspark.sql import functions as F

DATA = Path(__file__).resolve().parent / "data"


def main():
    spark = (
        SparkSession.builder.appName("ProductCategorization_ML")
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "16")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")

    clean_path = str(DATA / "cleaned_products.parquet")
    pred_out = str(DATA / "model_predictions_sample")
    metrics_out = str(DATA / "model_metrics_by_category")
    overall_metrics_out = str(DATA / "model_overall_metrics")

    df = spark.read.parquet(clean_path)

    # Combine product text and brand so the classifier uses both
    prepared = df.withColumn(
        "text_input",
        F.concat_ws(
            " ",
            F.lower(F.col("product_text")),
            F.when(
                F.col("brand").isNotNull() & (F.trim(F.col("brand")) != ""),
                F.lower(F.trim(F.col("brand"))),
            ).otherwise(F.lit("")),
        ),
    ).select("text_input", "category")

    # Split the data into training and testing sets (80/20)
    train_df, test_df = prepared.randomSplit([0.8, 0.2], seed=42)

    # Build the PySpark text classification pipeline
    label_indexer = StringIndexer(
        inputCol="category",
        outputCol="label",
        handleInvalid="keep",
    )
    tokenizer = RegexTokenizer(
        inputCol="text_input",
        outputCol="tokens",
        pattern=r"\W+",
    )
    remover = StopWordsRemover(
        inputCol="tokens",
        outputCol="filtered_tokens",
    )
    hashing_tf = HashingTF(
        inputCol="filtered_tokens",
        outputCol="raw_features",
        numFeatures=2**16,
    )
    idf = IDF(
        inputCol="raw_features",
        outputCol="features",
    )
    lr = LogisticRegression(
        featuresCol="features",
        labelCol="label",
        maxIter=20,
        regParam=0.01,
        elasticNetParam=0.0,
    )

    pipeline = Pipeline(
        stages=[label_indexer, tokenizer, remover, hashing_tf, idf, lr]
    )

    print("Training PySpark LogisticRegression classifier on the 80% training split...")
    model = pipeline.fit(train_df)

    predictions = model.transform(test_df)

    acc_eval = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="accuracy",
    )
    f1_eval = MulticlassClassificationEvaluator(
        labelCol="label",
        predictionCol="prediction",
        metricName="f1",
    )

    accuracy = float(acc_eval.evaluate(predictions))
    weighted_f1 = float(f1_eval.evaluate(predictions))

    print(f"\nTest Accuracy:     {accuracy:.4f}")
    print(f"Test Weighted F1:  {weighted_f1:.4f}")

    # Save overall model metrics for the dashboard
    spark.range(1).select(
        F.lit(round(accuracy * 100, 2)).alias("accuracy_pct"),
        F.lit(round(weighted_f1 * 100, 2)).alias("weighted_f1_pct"),
    ).coalesce(1).write.mode("overwrite").parquet(overall_metrics_out)

    # Convert predicted label numbers back to category names
    labels = model.stages[0].labels
    label_map = F.create_map(
        [F.lit(value) for pair in enumerate(labels) for value in pair]
    )

    preds_named = predictions.withColumn(
        "predicted_category",
        label_map[F.col("prediction").cast("int")],
    ).withColumn(
        "is_correct",
        F.col("category") == F.col("predicted_category"),
    )

    print("\nSample predictions:")
    preds_named.select(
        "category",
        "predicted_category",
        "is_correct",
        "text_input",
    ).show(10, truncate=65)

    # Save accuracy for each category
    cat_perf = (
        preds_named.groupBy("category")
        .agg(
            F.count("*").alias("test_count"),
            F.round(
                F.avg(F.col("is_correct").cast("double")) * 100,
                2,
            ).alias("accuracy_pct"),
        )
        .orderBy(F.desc("test_count"))
    )
    cat_perf.coalesce(1).write.mode("overwrite").parquet(metrics_out)

    # Save a small sample of the predictions
    (
        preds_named.select("category", "predicted_category", "is_correct")
        .sample(fraction=0.05, seed=42)
        .coalesce(1)
        .write.mode("overwrite")
        .parquet(pred_out)
    )

    print(f"\nSaved per-category metrics to: {metrics_out}")
    print(f"Saved sample predictions to:  {pred_out}")
    print(f"Saved overall metrics to:     {overall_metrics_out}")

    spark.stop()


if __name__ == "__main__":
    main()