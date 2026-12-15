# Product Categorization at Scale (Big Data & PySpark)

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

## Project Overview

This project uses Apache Spark and PySpark to clean and analyze Amazon product listings, explore category and brand patterns with Spark SQL, and train a multiclass product-category classifier using TF-IDF features and Logistic Regression. A Streamlit dashboard presents the findings and model results.

## Dataset and Attribution

The project uses `train.parquet` and `validation.parquet`, with 5,520,049 product records in total. These prepared project files contain product text and category/brand labels and are derived from the Amazon Reviews 2023 dataset by McAuley Lab.

- Upstream dataset: [McAuley-Lab Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)
- Dataset paper: Hou, Y. et al. (2024), [“Bridging Language and Items for Retrieval and Recommendation”](https://arxiv.org/abs/2403.03952)
- The prepared `train.parquet` and `validation.parquet` files are not stored in this GitHub repository. The team must share these files separately for a full pipeline run.

Put both Parquet files in the project’s `data` folder.

## Recommended Setup

- Python 3.11 or later; Python 3.12 is recommended.
- Java 17 or later for the Spark pipeline.
- Install the Python packages listed in `requirements.txt`.
- Windows full-pipeline runs also need Hadoop helper files: `winutils.exe` and `hadoop.dll`.

See the [PySpark installation guide](https://spark.apache.org/docs/latest/api/python/getting_started/install.html) for current Python and Java requirements.

## Quick Start: Dashboard Only

The dashboard needs the saved results under `data`. It does not run Spark itself. The repository should include these result folders:

- `eda_category_summary`
- `model_overall_metrics`
- `model_metrics_by_category`
- `eda_overall_stats`
- `eda_top_brands`

Create a virtual environment, install the packages, and launch the dashboard:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r .\requirements.txt
python -m streamlit run .\app.py
```

Streamlit opens the dashboard in a browser. Press **Ctrl+C** in the terminal to stop it.

## Full Pipeline: Windows

For a full run, place `train.parquet` and `validation.parquet` in `data`. Place the Hadoop `bin` folder in a sibling `hadoop` folder, so the helper files are at `..\hadoop\bin`. A computer with about 8 GB of RAM or more is recommended; model training may take a while.

Open PowerShell in the `AmazonProject` folder and run:

```powershell
$env:HADOOP_HOME = (Resolve-Path ..\hadoop).Path
$env:PATH = "$env:HADOOP_HOME\bin;$env:PATH"

if (-not (Test-Path .\.venv)) {
    python -m venv .venv
}

.\.venv\Scripts\Activate.ps1
$env:PYSPARK_PYTHON = (Resolve-Path .\.venv\Scripts\python.exe).Path
$env:PYSPARK_DRIVER_PYTHON = $env:PYSPARK_PYTHON
python -m pip install -r .\requirements.txt
```

Keep using the same terminal so it retains the Hadoop and Python settings. Run the scripts in this order:

```powershell
python .\01_data_ingestion.py
python .\02_spark_preprocessing.py
python .\03_spark_eda.py
python .\04_spark_ml_pipeline.py
python -m streamlit run .\app.py
```

Script 01 checks the raw data. Script 02 cleans it and reports row counts. Script 03 calculates the category and brand summaries. Script 04 trains and evaluates the classifier.

## Results from the Current Run

- Products processed: **5,520,049**
- Categories: **29**
- Unique brands, after uppercasing names and excluding “Unknown”: **423,417**
- Test accuracy: **89.78%**
- Weighted F1: **89.72%**

## Generated Results

Spark saves these Parquet results as folders under `data`:

- `cleaned_products.parquet` — cleaned product records
- `eda_category_summary` — category counts, shares, text lengths, and brand coverage
- `eda_top_brands` — frequent brands and category overlap
- `eda_overall_stats` — product, category, and unique-brand totals
- `model_overall_metrics` — test accuracy and weighted F1
- `model_metrics_by_category` — test accuracy by category
- `model_predictions_sample` — a sample of predictions

## Project Files

- `01_data_ingestion.py` — inspects the original input data
- `02_spark_preprocessing.py` — parses labels, cleans text, and saves the cleaned dataset
- `03_spark_eda.py` — runs Spark SQL analysis and saves EDA summaries
- `04_spark_ml_pipeline.py` — trains and evaluates the classifier
- `app.py` — interactive Streamlit dashboard
- `REPORT.md` — problem, dataset, methods, results, and conclusion