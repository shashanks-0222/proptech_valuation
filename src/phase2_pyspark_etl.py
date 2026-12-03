"""
Phase 2: Big Data ETL Pipeline (PySpark)
========================================
Extracts normalized Star Schema tables from the Spark SQL warehouse, joins Fact
and Dimension tables, and runs a leakage-free distributed preprocessing pipeline:
  1. Missing value imputation (PySpark Imputer + domain categorical mode)
  2. Price outlier removal using Interquartile Range (IQR)
  3. Categorical One-Hot Encoding (StringIndexer + OneHotEncoder)
  4. Amenity & neighborhood text vectorization (CountVectorizer + TF-IDF)
  5. Feature assembly & StandardScaler normalization (mean=0, std=1)

All stateful transformers are fit strictly on the training split and applied
to both training and test splits before persisting scaled Parquet matrices.
"""

from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd
from pyspark.ml import Pipeline
from pyspark.ml.feature import (
    CountVectorizer,
    HashingTF,
    IDF,
    Imputer,
    OneHotEncoder,
    RegexTokenizer,
    StandardScaler,
    StringIndexer,
    VectorAssembler,
)
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

from src.config import (
    ARTIFACTS_DIR,
    PROCESSED_DIR,
    RANDOM_SEED,
    TEST_FRACTION,
    WAREHOUSE_DIR,
    get_spark_session,
)


def _spark_df_to_pandas(sdf: DataFrame) -> pd.DataFrame:
    """Convert a Spark DataFrame to Pandas cleanly via PyArrow or Row records."""
    try:
        arrow_tbl = sdf.toArrow()
        return arrow_tbl.to_pandas()
    except Exception:
        return pd.DataFrame([row.asDict(recursive=True) for row in sdf.collect()])


def load_joined_warehouse(spark) -> DataFrame:
    """Mount Star Schema Parquet warehouse tables and execute the analytical join."""
    db_dir = WAREHOUSE_DIR / "real_estate_dw.db"
    for name in ("Fact_Property_Transactions", "Dim_Property", "Dim_Location", "Dim_Date"):
        path = (db_dir / name.lower() / f"{name.lower()}.parquet").resolve()
        spark.read.parquet(str(path)).createOrReplaceTempView(name)

    joined_df = spark.sql("""
        SELECT
            f.transaction_id,
            f.property_id,
            f.location_id,
            f.date_id,
            f.sale_price,
            f.price_per_sqft,
            p.property_type,
            CAST(p.sqft AS DOUBLE) AS sqft,
            CAST(p.lot_size_sqft AS DOUBLE) AS lot_size_sqft,
            CAST(p.bedrooms AS DOUBLE) AS bedrooms,
            CAST(p.bathrooms AS DOUBLE) AS bathrooms,
            CAST(p.property_age AS DOUBLE) AS property_age,
            p.condition_grade,
            CAST(p.has_pool AS DOUBLE) AS has_pool,
            CAST(p.has_garage AS DOUBLE) AS has_garage,
            CAST(p.has_solar AS DOUBLE) AS has_solar,
            p.amenities_list,
            CAST(p.amenities_score AS DOUBLE) AS amenities_score,
            p.neighborhood_description,
            l.city,
            l.neighborhood,
            CAST(l.latitude AS DOUBLE) AS latitude,
            CAST(l.longitude AS DOUBLE) AS longitude,
            CAST(l.school_rating AS DOUBLE) AS school_rating,
            CAST(l.transit_score AS DOUBLE) AS transit_score,
            CAST(l.walk_score AS DOUBLE) AS walk_score,
            CAST(l.crime_index AS DOUBLE) AS crime_index,
            CAST(d.year AS DOUBLE) AS year,
            CAST(d.month AS DOUBLE) AS month,
            CAST(d.is_weekend AS DOUBLE) AS is_weekend,
            d.season
        FROM Fact_Property_Transactions f
        JOIN Dim_Property p ON f.property_id = p.property_id
        JOIN Dim_Location l ON f.location_id = l.location_id
        JOIN Dim_Date d     ON f.date_id = d.date_id
    """)
    return joined_df


def remove_price_outliers_iqr(df: DataFrame) -> tuple[DataFrame, dict]:
    """Filter extreme sale_price and price_per_sqft anomalies using Spark approxQuantile IQR."""
    total_before = df.count()
    # Recompute price_per_sqft safely where sqft is non-null for IQR outlier detection
    df_with_ppsf = df.withColumn(
        "_eval_ppsf",
        F.when(F.col("sqft").isNotNull() & (F.col("sqft") > 0), F.col("sale_price") / F.col("sqft"))
        .otherwise(F.col("price_per_sqft")),
    )

    q1_p, q3_p = df_with_ppsf.approxQuantile("sale_price", [0.25, 0.75], 0.001)
    iqr_p = q3_p - q1_p
    lower_p = max(0.0, q1_p - 1.5 * iqr_p)
    upper_p = q3_p + 1.5 * iqr_p

    q1_ppsf, q3_ppsf = df_with_ppsf.approxQuantile("_eval_ppsf", [0.25, 0.75], 0.001)
    iqr_ppsf = q3_ppsf - q1_ppsf
    lower_ppsf = max(50.0, q1_ppsf - 1.5 * iqr_ppsf)
    upper_ppsf = q3_ppsf + 1.5 * iqr_ppsf

    filtered = (
        df_with_ppsf
        .filter((F.col("sale_price") >= lower_p) & (F.col("sale_price") <= upper_p))
        .filter(
            F.col("_eval_ppsf").isNull()
            | ((F.col("_eval_ppsf") >= lower_ppsf) & (F.col("_eval_ppsf") <= upper_ppsf))
        )
        .drop("_eval_ppsf")
    )
    total_after = filtered.count()
    stats = {
        "rows_before_iqr": int(total_before),
        "rows_after_iqr": int(total_after),
        "outliers_removed": int(total_before - total_after),
        "q1": round(float(q1_p), 2),
        "q3": round(float(q3_p), 2),
        "iqr": round(float(iqr_p), 2),
        "lower_bound": round(float(lower_p), 2),
        "upper_bound": round(float(upper_p), 2),
        "ppsf_lower_bound": round(float(lower_ppsf), 2),
        "ppsf_upper_bound": round(float(upper_ppsf), 2),
    }
    return filtered, stats


def build_etl_pipeline() -> Pipeline:
    """Construct the PySpark ML preprocessing pipeline ending in StandardScaler."""
    numeric_to_impute = ["sqft", "lot_size_sqft", "bathrooms", "property_age", "amenities_score"]
    imputed_cols = [f"{c}_imp" for c in numeric_to_impute]
    imputer = Imputer(inputCols=numeric_to_impute, outputCols=imputed_cols, strategy="median")

    categorical_cols = ["property_type", "condition_grade", "city", "neighborhood", "season"]
    indexers = [
        StringIndexer(inputCol=c, outputCol=f"{c}_idx", handleInvalid="keep")
        for c in categorical_cols
    ]
    encoder = OneHotEncoder(
        inputCols=[f"{c}_idx" for c in categorical_cols],
        outputCols=[f"{c}_ohe" for c in categorical_cols],
        dropLast=False,
    )

    # Unstructured amenities & neighborhood text feature extraction
    amen_tok = RegexTokenizer(inputCol="amenities_list", outputCol="amen_tokens", pattern="\\|")
    amen_cv = CountVectorizer(inputCol="amen_tokens", outputCol="amen_vec", vocabSize=15, minDF=5)

    desc_tok = RegexTokenizer(inputCol="neighborhood_description", outputCol="desc_tokens", pattern="\\W+")
    desc_tf = HashingTF(inputCol="desc_tokens", outputCol="desc_tf", numFeatures=24)
    desc_idf = IDF(inputCol="desc_tf", outputCol="desc_tfidf")

    numeric_passthrough = [
        "bedrooms",
        "has_pool",
        "has_garage",
        "has_solar",
        "latitude",
        "longitude",
        "school_rating",
        "transit_score",
        "walk_score",
        "crime_index",
        "year",
        "month",
        "is_weekend",
    ]
    assembled_inputs = (
        imputed_cols
        + numeric_passthrough
        + [f"{c}_ohe" for c in categorical_cols]
        + ["amen_vec", "desc_tfidf"]
    )
    assembler = VectorAssembler(inputCols=assembled_inputs, outputCol="raw_features", handleInvalid="skip")

    # StandardScaler with mean centering & unit variance so Euclidean KNN is scale-invariant
    scaler = StandardScaler(
        inputCol="raw_features",
        outputCol="scaled_features",
        withMean=True,
        withStd=True,
    )

    stages = [imputer] + indexers + [encoder, amen_tok, amen_cv, desc_tok, desc_tf, desc_idf, assembler, scaler]
    return Pipeline(stages=stages)


def _export_scaled_split(sdf: DataFrame, out_path) -> tuple[int, int]:
    """Convert Spark DataFrame with VectorUDT scaled_features into tabular Parquet."""
    meta_cols = [
        "transaction_id",
        "property_id",
        "city",
        "neighborhood",
        "property_type",
        "condition_grade",
        "sqft",
        "bedrooms",
        "bathrooms",
        "property_age",
        "amenities_score",
        "sale_price",
        "price_per_sqft",
    ]
    # Collect lightweight metadata + dense float list cleanly
    rows = sdf.select(*meta_cols, "scaled_features").collect()
    meta_records = []
    vectors = []
    for r in rows:
        meta_records.append({c: r[c] for c in meta_cols})
        vectors.append(r["scaled_features"].toArray().astype(np.float32))

    feat_mat = np.vstack(vectors)
    n_rows, n_dims = feat_mat.shape
    feat_cols = [f"f_{i:03d}" for i in range(n_dims)]
    out_df = pd.concat(
        [pd.DataFrame(meta_records), pd.DataFrame(feat_mat, columns=feat_cols)],
        axis=1,
    )
    out_df.to_parquet(out_path, index=False)
    return n_rows, n_dims


def run_phase2() -> dict:
    """Execute the end-to-end PySpark ETL pipeline."""
    t0 = time.perf_counter()
    spark = get_spark_session("Phase2_BigData_ETL")
    try:
        print("[Phase 2] Extracting and joining Star Schema tables from warehouse...")
        raw_df = load_joined_warehouse(spark)
        null_sqft = raw_df.filter(F.col("sqft").isNull()).count()
        null_cond = raw_df.filter(F.col("condition_grade").isNull()).count()
        print(f"  Raw joined rows: {raw_df.count():,} | Null sqft: {null_sqft:,} | Null condition: {null_cond:,}")

        # Handle categorical & text nulls before pipeline
        cleaned_df = raw_df.fillna({
            "condition_grade": "Good",
            "amenities_list": "hardwood_floors",
            "neighborhood_description": "residential neighborhood",
        })

        # Remove sale_price outliers via IQR
        iqr_df, iqr_stats = remove_price_outliers_iqr(cleaned_df)
        print(
            f"[Phase 2] IQR Outlier Removal: {iqr_stats['rows_before_iqr']:,} -> "
            f"{iqr_stats['rows_after_iqr']:,} rows (removed {iqr_stats['outliers_removed']:,} "
            f"outside [${iqr_stats['lower_bound']:,.0f}, ${iqr_stats['upper_bound']:,.0f}])"
        )

        # Deterministic train/test split prior to fitting stateful scalers/encoders
        train_raw, test_raw = iqr_df.randomSplit([1.0 - TEST_FRACTION, TEST_FRACTION], seed=RANDOM_SEED)
        print("[Phase 2] Fitting PySpark ETL Pipeline (Imputer -> OHE -> TF-IDF -> StandardScaler)...")
        pipeline = build_etl_pipeline()
        etl_model = pipeline.fit(train_raw)

        train_tx = etl_model.transform(train_raw)
        test_tx = etl_model.transform(test_raw)

        # Refresh sqft & price_per_sqft from imputed sqft_imp for downstream reporting
        train_tx = (
            train_tx
            .withColumn("sqft", F.col("sqft_imp"))
            .withColumn("bathrooms", F.col("bathrooms_imp"))
            .withColumn("property_age", F.col("property_age_imp"))
            .withColumn("amenities_score", F.col("amenities_score_imp"))
            .withColumn("price_per_sqft", F.round(F.col("sale_price") / F.col("sqft_imp"), 2))
        )
        test_tx = (
            test_tx
            .withColumn("sqft", F.col("sqft_imp"))
            .withColumn("bathrooms", F.col("bathrooms_imp"))
            .withColumn("property_age", F.col("property_age_imp"))
            .withColumn("amenities_score", F.col("amenities_score_imp"))
            .withColumn("price_per_sqft", F.round(F.col("sale_price") / F.col("sqft_imp"), 2))
        )

        n_train, n_dims = _export_scaled_split(train_tx, PROCESSED_DIR / "etl_train.parquet")
        n_test, _ = _export_scaled_split(test_tx, PROCESSED_DIR / "etl_test.parquet")
    finally:
        spark.stop()

    elapsed = time.perf_counter() - t0
    metrics = {
        **iqr_stats,
        "null_sqft_repaired": int(null_sqft),
        "null_condition_repaired": int(null_cond),
        "train_rows": int(n_train),
        "test_rows": int(n_test),
        "raw_feature_dim": int(n_dims),
        "etl_time_sec": round(elapsed, 2),
    }
    with open(ARTIFACTS_DIR / "phase2_etl_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"[Phase 2] Done in {elapsed:.2f}s | Train={n_train:,}, Test={n_test:,}, "
        f"Scaled Feature Dim={n_dims}"
    )
    return metrics


if __name__ == "__main__":
    run_phase2()
