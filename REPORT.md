# Project Report: Product Categorization at Scale (Big Data & PySpark)

**Course Project:** Project #10 — Product Categorization

## Team Members

| Name | Student ID |
|---|---:|
| Omar Ali | 692400298 |
| Mohamed Abdelhamid | 692400313 |
| Youssef Raed | 692400308 |
| Karim Mahmoud | 692400310 |
| Moataz Walid | 692400303 |
| Marvy Sobhy | 692400322 |
| Malk Baligh | 692400136 |

## 1. Problem Statement

Large e-commerce platforms manage millions of product listings across many retail categories. Assigning or checking categories manually at this scale can be slow and inconsistent. This project builds a Big Data pipeline using Apache Spark and PySpark to clean and analyze product listings, classify products using their text and brand metadata, and present catalog findings through an interactive dashboard.

## 2. Dataset Description and Attribution

The project uses two prepared Parquet files, `train.parquet` and `validation.parquet`, containing **5,520,049** product records in total. Each record has two string fields: `input`, containing the product text, and `target`, containing JSON metadata with the product category (`L0_category`) and brand (`details_Brand`).

The prepared project files are derived from the [McAuley-Lab Amazon Reviews 2023 dataset](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023). The associated paper is Hou, Y. et al. (2024), [“Bridging Language and Items for Retrieval and Recommendation”](https://arxiv.org/abs/2403.03952).

The dataset contains **29 categories**. The local prepared Parquet files are shared separately from the GitHub code repository.

## 3. Methodology and Apache Spark / PySpark Usage

The project uses four Python scripts:

1. **Data ingestion (`01_data_ingestion.py`):** Reads the two Parquet inputs into a Spark DataFrame, checks the row count and schema, and displays sample records.
2. **Preprocessing (`02_spark_preprocessing.py`):** Parses the `target` JSON with an explicit `StructType` schema to extract category and brand. It removes the prompt prefix and trims product text, filters rows without text or category, removes duplicate `(product_text, category)` pairs, and writes `cleaned_products.parquet`. The observed cleaned row count was **5,520,049**, matching the input count.
3. **Exploratory analysis (`03_spark_eda.py`):** Adds word and character counts, normalizes brand names by trimming and uppercasing, and treats missing or “Unknown” brands as unknown. Spark SQL queries calculate category counts and shares, average text lengths, brand coverage, and brands that appear across multiple categories. The unique-brand count excludes “Unknown.”
4. **Machine learning (`04_spark_ml_pipeline.py`):** Combines product text and brand, splits the data into training and test sets with an 80/20 `randomSplit`, and builds a PySpark ML pipeline using `StringIndexer`, `RegexTokenizer`, `StopWordsRemover`, `HashingTF` with \(2^{16}\) features, `IDF`, and multiclass Logistic Regression (`maxIter=20`, `regParam=0.01`).

## 4. Results and Findings

- **Catalog size:** 5,520,049 product records across 29 categories.
- **Unique brands:** **423,417**, after brand names were uppercased and “Unknown” was excluded. This is the counting method used by the latest EDA script.
- **Category distribution:** The eight largest categories each contain between **619,039** and **699,319** products, or about **11.21%–12.67%** of the catalog. The remaining categories form a long tail of smaller groups.
- **Brand coverage:** Known-brand coverage varies by category. Automotive has **93.8%** known-brand coverage, while Toys & Games has **41.6%**.
- **Brand overlap:** The most frequent standardized brand is **GENERIC**, with **22,969** products across 20 categories. Other frequent brands include HP, DORMAN, ACDELCO, and 3DROSE.
- **Model evaluation:** On the held-out 20% test split, Logistic Regression achieved **89.78% accuracy** and **89.72% weighted F1**.

## 5. Interactive Dashboard

The Streamlit dashboard in `app.py` reads the Spark-generated Parquet summaries. It presents KPIs for total products, categories, unique brands, accuracy, and weighted F1. Users can filter categories and minimum product counts. The dashboard also displays category volumes, average listing word counts, brand coverage, category shares, model accuracy by category, brand overlap, and a category breakdown table.

## 6. Conclusion

PySpark supported data inspection, preprocessing, Spark SQL analysis, and machine learning across 5.52 million product listings. The Logistic Regression model combined text and brand information and achieved 89.78% test accuracy with 89.72% weighted F1. The Streamlit dashboard makes the catalog and model results available for interactive exploration.