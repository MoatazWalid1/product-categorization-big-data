from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Amazon Product Categorization — Big Data Dashboard",
    layout="wide",
)

DATA = Path(__file__).resolve().parent / "data"
EDA_PATH = str(Path(__file__).resolve().parent / "data" / "eda_category_summary")
OVERALL_PATH = DATA / "model_overall_metrics"
PERCAT_PATH = DATA / "model_metrics_by_category"
BRANDS_PATH = DATA / "eda_top_brands"
STATS_PATH = DATA / "eda_overall_stats"


@st.cache_data
def load(path: str) -> pd.DataFrame:
    return pd.read_parquet(path)


# --- Header ---
st.title("🛒 Product Categorization at Scale (Big Data & PySpark)")
st.markdown(
    "Automated product classification and catalog analytics on Amazon product"
    " listings using **Apache Spark / PySpark**. Spark handles ingestion,"
    " cleaning, Spark SQL analysis, and a TF-IDF + Logistic Regression"
    " classifier. This dashboard presents the Spark-generated results."
)

# --- Check required results exist ---
required = {
    "eda_category_summary": EDA_PATH,
    "model_overall_metrics": OVERALL_PATH,
    "model_metrics_by_category": PERCAT_PATH,
}
missing = [name for name, p in required.items() if not p.exists()]
if missing:
    st.error(
        f"Missing results in the data folder: {', '.join(missing)}. "
        "Run scripts 02, 03 and 04 first (see README)."
    )
    st.stop()

df = (
    load(str(EDA_PATH))
    .sort_values("product_count", ascending=False)
    .reset_index(drop=True)
)
overall = load(str(OVERALL_PATH)).iloc[0]
cat_perf = load(str(PERCAT_PATH))

test_accuracy = float(overall["accuracy_pct"])
weighted_f1 = float(overall["weighted_f1_pct"])

stats = load(str(STATS_PATH)).iloc[0] if STATS_PATH.exists() else None
top_brands = load(str(BRANDS_PATH)) if BRANDS_PATH.exists() else None

# --- Sidebar Filters ---
st.sidebar.header("Filters")
all_categories = df["category"].tolist()
selected_categories = st.sidebar.multiselect(
    "Select Categories",
    options=all_categories,
    default=all_categories[:10],
)

min_products = int(df["product_count"].min())
max_products = int(df["product_count"].max())
count_threshold = st.sidebar.slider(
    "Minimum Product Count",
    min_value=min_products,
    max_value=max_products,
    value=min_products,
    step=1000,
)

filtered = df[
    (df["category"].isin(selected_categories))
    & (df["product_count"] >= count_threshold)
]
perf_filtered = cat_perf[
    cat_perf["category"].isin(filtered["category"])
]

# --- KPIs ---
total_catalog_products = int(df["product_count"].sum())
num_categories = int(len(df))

if stats is not None:
    k1, k2, k3, k4, k5 = st.columns(5)
    k3.metric("Unique Brands", f"{int(stats['unique_brands']):,}")
    k4.metric("LR Test Accuracy", f"{test_accuracy:.2f}%")
    k5.metric("LR Weighted F1", f"{weighted_f1:.2f}%")
else:
    k1, k2, k4, k5 = st.columns(4)
    k4.metric("LR Test Accuracy", f"{test_accuracy:.2f}%")
    k5.metric("LR Weighted F1", f"{weighted_f1:.2f}%")

k1.metric("Total Catalog Products", f"{total_catalog_products:,}")
k2.metric("Total Categories", f"{num_categories}")

st.divider()

# --- Charts: catalog ---
st.header("Catalog Analysis (Spark SQL)")
col1, col2 = st.columns(2)

with col1:
    st.subheader("Product Count by Category")
    if not filtered.empty:
        st.bar_chart(filtered.set_index("category")["product_count"], height=380)
    else:
        st.info("No categories match the current filter selection.")

with col2:
    st.subheader("Average Words per Product Listing")
    if not filtered.empty:
        st.bar_chart(filtered.set_index("category")["avg_words"], height=380)
    else:
        st.info("Select at least one category to view text length.")

col3, col4 = st.columns(2)

with col3:
    st.subheader("Known-Brand Coverage by Category (%)")
    if not filtered.empty:
        st.bar_chart(filtered.set_index("category")["known_brand_pct"], height=380)
    else:
        st.info("Select at least one category to view brand coverage.")

with col4:
    st.subheader("Category Share of Catalog (%)")
    if not filtered.empty:
        st.bar_chart(filtered.set_index("category")["pct_share"], height=380)
    else:
        st.info("Select at least one category to view share.")

st.divider()

# --- Model results ---
st.header("Model Results (PySpark Logistic Regression)")
st.subheader("Test Accuracy by Category")
if not perf_filtered.empty:
    st.bar_chart(perf_filtered.set_index("category")["accuracy_pct"], height=380)
else:
    st.info("Select at least one category to view model accuracy.")

st.divider()

# --- Key findings (computed from the Spark results) ---
st.header("Key Findings")
top8 = df.head(8)
best = cat_perf.loc[cat_perf["accuracy_pct"].idxmax()]
worst = cat_perf.loc[cat_perf["accuracy_pct"].idxmin()]
hi_brand = df.loc[df["known_brand_pct"].idxmax()]
lo_brand = df.loc[df["known_brand_pct"].idxmin()]

findings = f"""
* **Balanced top tier:** The 8 largest categories hold {int(top8['product_count'].min()):,}–{int(top8['product_count'].max()):,} listings each ({top8['pct_share'].min()}%–{top8['pct_share'].max()}% share), followed by a long tail of smaller categories.
* **Brand coverage gaps:** Known-brand coverage ranges from {lo_brand['known_brand_pct']}% ({lo_brand['category']}) to {hi_brand['known_brand_pct']}% ({hi_brand['category']}), so product text must be combined with brand tokens.
* **Classifier performance:** The PySpark pipeline (`RegexTokenizer` → `StopWordsRemover` → `HashingTF` → `IDF` → `LogisticRegression`) reached **{test_accuracy:.2f}% accuracy** and **{weighted_f1:.2f}% weighted F1** on the held-out 20% test split.
* **Best and weakest categories:** Highest accuracy is {best['category']} ({best['accuracy_pct']}%); lowest is {worst['category']} ({worst['accuracy_pct']}%).
"""
st.markdown(findings)

if top_brands is not None:
    st.subheader("Top Brands and Category Overlap")
    st.dataframe(top_brands)

st.subheader("Category Breakdown Table")
st.dataframe(filtered)