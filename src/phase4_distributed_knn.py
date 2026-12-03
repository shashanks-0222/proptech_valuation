"""
Phase 4: Distributed KNN & Approximate Nearest Neighbor Search (Spark MLlib + FAISS)
====================================================================================
Evaluates automated property valuation (KNN regression, k=5, inverse-distance
weighted) and Top-5 comparable property similarity search across:
  1. Scikit-Learn Exact KNN on Raw Scaled Features (~114-D baseline)
  2. Scikit-Learn Exact KNN on 16-D Autoencoder Embeddings
  3. PySpark MLlib BucketedRandomProjectionLSH on 16-D Embeddings (Distributed ANN)
  4. FAISS IndexIVFFlat on 16-D Embeddings (High-throughput In-Memory ANN)

Computes RMSE ($), MAE ($), R^2, single-query latency (ms), and batch throughput
latency (ms/query), and exports Top-5 comparable properties for sample listings.
"""

from __future__ import annotations

import json
import time

import faiss
import numpy as np
import pandas as pd
from pyspark.ml.feature import BucketedRandomProjectionLSH
from pyspark.ml.linalg import Vectors, VectorUDT
from pyspark.sql import Window
from pyspark.sql import functions as F
from pyspark.sql.types import DoubleType
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.neighbors import KNeighborsRegressor

from src.config import (
    ARTIFACTS_DIR,
    EMBEDDING_DIM,
    KNN_K,
    LSH_BUCKET_LENGTH,
    LSH_NUM_HASH_TABLES,
    PROCESSED_DIR,
    RANDOM_SEED,
    get_spark_session,
)


def _eval_regression(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _inverse_distance_predict(distances: np.ndarray, neighbor_prices: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    weights = 1.0 / (distances + eps)
    return np.sum(weights * neighbor_prices, axis=1) / np.sum(weights, axis=1)


def benchmark_sklearn_knn(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    y_test: np.ndarray,
    label: str,
    n_single_queries: int = 100,
) -> dict:
    """Fit and benchmark exact scikit-learn KNN regression (batch + single-query latency)."""
    knn = KNeighborsRegressor(n_neighbors=KNN_K, weights="distance", algorithm="brute", metric="euclidean")
    t_fit0 = time.perf_counter()
    knn.fit(x_train, y_train)
    fit_sec = time.perf_counter() - t_fit0

    # Batch inference across full test set
    t_batch0 = time.perf_counter()
    y_pred = knn.predict(x_test)
    batch_ms_total = (time.perf_counter() - t_batch0) * 1000.0
    batch_ms_per_query = batch_ms_total / len(x_test)

    # Single-query latency (simulating real-time API lookup)
    single_times = []
    for i in range(min(n_single_queries, len(x_test))):
        q = x_test[i : i + 1]
        t0 = time.perf_counter()
        _ = knn.predict(q)
        single_times.append((time.perf_counter() - t0) * 1000.0)

    metrics = _eval_regression(y_test, y_pred)
    metrics.update({
        "model": label,
        "feature_dim": int(x_train.shape[1]),
        "fit_time_sec": round(fit_sec, 3),
        "single_query_latency_ms": round(float(np.mean(single_times)), 3),
        "single_query_p95_ms": round(float(np.percentile(single_times, 95)), 3),
        "batch_latency_ms_per_query": round(batch_ms_per_query, 3),
        "evaluated_queries": int(len(x_test)),
    })
    return metrics


def benchmark_faiss_ivf(
    emb_train: np.ndarray,
    y_train: np.ndarray,
    emb_test: np.ndarray,
    y_test: np.ndarray,
    n_single_queries: int = 200,
) -> dict:
    """Build a FAISS IndexIVFFlat ANN index on 16-D embeddings and benchmark valuation."""
    xb = np.ascontiguousarray(emb_train, dtype=np.float32)
    xq = np.ascontiguousarray(emb_test, dtype=np.float32)
    d = xb.shape[1]

    nlist = 128
    quantizer = faiss.IndexFlatL2(d)
    index = faiss.IndexIVFFlat(quantizer, d, nlist, faiss.METRIC_L2)

    t_fit0 = time.perf_counter()
    index.train(xb)
    index.add(xb)
    index.nprobe = 12
    fit_sec = time.perf_counter() - t_fit0

    t_batch0 = time.perf_counter()
    dists_sq, indices = index.search(xq, KNN_K)
    batch_ms_total = (time.perf_counter() - t_batch0) * 1000.0
    dists = np.sqrt(np.maximum(dists_sq, 0.0))
    y_pred = _inverse_distance_predict(dists, y_train[indices])

    single_times = []
    for i in range(min(n_single_queries, len(xq))):
        q = xq[i : i + 1]
        t0 = time.perf_counter()
        d_sq, idx = index.search(q, KNN_K)
        _ = _inverse_distance_predict(np.sqrt(np.maximum(d_sq, 0.0)), y_train[idx])
        single_times.append((time.perf_counter() - t0) * 1000.0)

    metrics = _eval_regression(y_test, y_pred)
    metrics.update({
        "model": "FAISS IndexIVFFlat (16-D Embeddings)",
        "feature_dim": int(d),
        "fit_time_sec": round(fit_sec, 3),
        "single_query_latency_ms": round(float(np.mean(single_times)), 3),
        "single_query_p95_ms": round(float(np.percentile(single_times, 95)), 3),
        "batch_latency_ms_per_query": round(batch_ms_total / len(xq), 4),
        "evaluated_queries": int(len(xq)),
    })
    return metrics


def benchmark_spark_lsh(
    emb_train_df: pd.DataFrame,
    emb_test_df: pd.DataFrame,
    emb_cols: list[str],
    n_batch_queries: int = 1500,
    n_single_queries: int = 20,
) -> tuple[dict, list[dict]]:
    """
    Run distributed KNN regression and Top-5 comparable property similarity search
    using PySpark MLlib BucketedRandomProjectionLSH on 16-D embeddings.
    """
    spark = get_spark_session("Phase4_Spark_LSH_KNN")
    try:
        # Prepare lightweight Spark DataFrames with VectorUDT embedding column
        to_vec_udf = F.udf(lambda arr: Vectors.dense(arr), VectorUDT())

        train_records = emb_train_df[
            ["transaction_id", "property_id", "city", "neighborhood", "property_type", "sqft", "bedrooms", "bathrooms", "sale_price"]
            + emb_cols
        ].copy()
        test_records = emb_test_df[
            ["transaction_id", "property_id", "city", "neighborhood", "property_type", "sqft", "bedrooms", "bathrooms", "sale_price"]
            + emb_cols
        ].copy()

        # Sample a deterministic evaluation batch for distributed approxSimilarityJoin
        rng = np.random.default_rng(RANDOM_SEED)
        batch_idx = rng.choice(len(test_records), size=min(n_batch_queries, len(test_records)), replace=False)
        test_batch_pdf = test_records.iloc[batch_idx].reset_index(drop=True)

        train_sdf = spark.createDataFrame(
            train_records.assign(emb_arr=train_records[emb_cols].values.tolist()).drop(columns=emb_cols)
        ).withColumn("embedding", to_vec_udf(F.col("emb_arr"))).drop("emb_arr").cache()

        test_sdf = spark.createDataFrame(
            test_batch_pdf.assign(emb_arr=test_batch_pdf[emb_cols].values.tolist()).drop(columns=emb_cols)
        ).withColumn("embedding", to_vec_udf(F.col("emb_arr"))).drop("emb_arr").cache()

        # Materialize cached RDDs before timing fit & search
        _ = train_sdf.count()
        _ = test_sdf.count()

        # Calibrate LSH bucketLength & threshold from a small sample's 5-NN distance distribution
        xb_np = np.ascontiguousarray(train_records[emb_cols].to_numpy(dtype=np.float32))
        xq_sample = np.ascontiguousarray(test_batch_pdf[emb_cols].iloc[:250].to_numpy(dtype=np.float32))
        cal_idx = faiss.IndexFlatL2(len(emb_cols))
        cal_idx.add(xb_np)
        cal_d_sq, _ = cal_idx.search(xq_sample, KNN_K)
        kth_dists = np.sqrt(np.maximum(cal_d_sq[:, -1], 0.0))
        cal_bucket_len = round(float(max(0.4, np.percentile(kth_dists, 50) * 1.8)), 3)
        cal_threshold = round(float(max(1.0, np.percentile(kth_dists, 99) * 1.35)), 3)

        brp = BucketedRandomProjectionLSH(
            inputCol="embedding",
            outputCol="hashes",
            bucketLength=cal_bucket_len,
            numHashTables=LSH_NUM_HASH_TABLES,
            seed=RANDOM_SEED,
        )
        t_fit0 = time.perf_counter()
        lsh_model = brp.fit(train_sdf)
        train_hashed = lsh_model.transform(train_sdf).cache()
        test_hashed = lsh_model.transform(test_sdf).cache()
        _ = train_hashed.count()
        _ = test_hashed.count()
        fit_sec = time.perf_counter() - t_fit0

        # Distributed Batch KNN Regression via approxSimilarityJoin
        t_batch0 = time.perf_counter()
        sim_join = lsh_model.approxSimilarityJoin(
            test_hashed.select("transaction_id", "sale_price", "embedding", "hashes"),
            train_hashed.select("transaction_id", "sale_price", "embedding", "hashes"),
            threshold=cal_threshold,
            distCol="dist",
        )
        ranked = (
            sim_join
            .select(
                F.col("datasetA.transaction_id").alias("query_txn_id"),
                F.col("datasetA.sale_price").alias("actual_price"),
                F.col("datasetB.sale_price").alias("nbr_price"),
                F.col("dist"),
            )
            .withColumn("rn", F.row_number().over(Window.partitionBy("query_txn_id").orderBy(F.col("dist").asc())))
            .filter(F.col("rn") <= KNN_K)
            .withColumn("inv_w", 1.0 / (F.col("dist") + F.lit(1e-6)))
        )

        preds_sdf = (
            ranked
            .groupBy("query_txn_id", "actual_price")
            .agg(
                (F.sum(F.col("inv_w") * F.col("nbr_price")) / F.sum("inv_w")).alias("pred_price"),
                F.count("*").alias("num_nbrs"),
            )
        )
        preds_pdf = pd.DataFrame([r.asDict() for r in preds_sdf.collect()])
        batch_ms_total = (time.perf_counter() - t_batch0) * 1000.0

        y_true = preds_pdf["actual_price"].to_numpy(dtype=np.float64)
        y_pred = preds_pdf["pred_price"].to_numpy(dtype=np.float64)
        coverage = len(preds_pdf) / len(test_batch_pdf)

        # Single-query latency benchmark using approxNearestNeighbors
        single_times = []
        for i in range(min(n_single_queries, len(test_batch_pdf))):
            q_vec = Vectors.dense(test_batch_pdf.iloc[i][emb_cols].to_numpy(dtype=np.float64))
            t0 = time.perf_counter()
            nbrs = lsh_model.approxNearestNeighbors(train_hashed, q_vec, KNN_K).select("sale_price", "distCol").collect()
            _ = _inverse_distance_predict(
                np.array([[r["distCol"] for r in nbrs]], dtype=np.float64),
                np.array([[r["sale_price"] for r in nbrs]], dtype=np.float64),
            )
            single_times.append((time.perf_counter() - t0) * 1000.0)

        # Top-5 Comparable Properties Similarity Search for 3 diverse sample properties
        sample_queries = []
        for ptype in ("Single-Family", "Condo", "Townhouse"):
            subset = emb_test_df[emb_test_df["property_type"] == ptype]
            if len(subset) > 0:
                sample_queries.append(subset.iloc[0])

        comp_results = []
        for q_row in sample_queries:
            q_vec = Vectors.dense(q_row[emb_cols].to_numpy(dtype=np.float64))
            nbrs_rows = (
                lsh_model.approxNearestNeighbors(train_hashed, q_vec, KNN_K)
                .select(
                    "property_id",
                    "city",
                    "neighborhood",
                    "property_type",
                    "sqft",
                    "bedrooms",
                    "bathrooms",
                    "sale_price",
                    "distCol",
                )
                .collect()
            )
            nbr_dists = np.array([[r["distCol"] for r in nbrs_rows]], dtype=np.float64)
            nbr_prices = np.array([[r["sale_price"] for r in nbrs_rows]], dtype=np.float64)
            est_price = float(_inverse_distance_predict(nbr_dists, nbr_prices)[0])

            comp_results.append({
                "query_property": {
                    "property_id": q_row["property_id"],
                    "city": q_row["city"],
                    "neighborhood": q_row["neighborhood"],
                    "property_type": q_row["property_type"],
                    "sqft": float(q_row["sqft"]),
                    "bedrooms": int(q_row["bedrooms"]),
                    "bathrooms": float(q_row["bathrooms"]),
                    "actual_sale_price": round(float(q_row["sale_price"]), 2),
                    "lsh_predicted_price": round(est_price, 2),
                    "pct_error": round(abs(est_price - float(q_row["sale_price"])) / float(q_row["sale_price"]) * 100.0, 2),
                },
                "top_5_comparables": [
                    {
                        "rank": rank + 1,
                        "property_id": r["property_id"],
                        "city": r["city"],
                        "neighborhood": r["neighborhood"],
                        "property_type": r["property_type"],
                        "sqft": float(r["sqft"]),
                        "bedrooms": int(r["bedrooms"]),
                        "bathrooms": float(r["bathrooms"]),
                        "sale_price": round(float(r["sale_price"]), 2),
                        "embedding_l2_distance": round(float(r["distCol"]), 4),
                    }
                    for rank, r in enumerate(nbrs_rows)
                ],
            })

        metrics = _eval_regression(y_true, y_pred)
        metrics.update({
            "model": "PySpark BucketedRandomProjectionLSH (16-D Embeddings)",
            "feature_dim": int(EMBEDDING_DIM),
            "fit_time_sec": round(fit_sec, 3),
            "single_query_latency_ms": round(float(np.mean(single_times)), 3),
            "single_query_p95_ms": round(float(np.percentile(single_times, 95)), 3),
            "batch_latency_ms_per_query": round(batch_ms_total / len(test_batch_pdf), 3),
            "evaluated_queries": int(len(preds_pdf)),
            "lsh_recall_coverage": round(coverage, 4),
        })
        return metrics, comp_results
    finally:
        spark.stop()


def run_phase4() -> dict:
    """Run all Phase 4 KNN / ANN benchmarks and similarity searches."""
    print("[Phase 4] Loading raw scaled features and 16-D deep embeddings...")
    etl_train = pd.read_parquet(PROCESSED_DIR / "etl_train.parquet")
    etl_test = pd.read_parquet(PROCESSED_DIR / "etl_test.parquet")
    emb_train_df = pd.read_parquet(PROCESSED_DIR / "embeddings_train.parquet")
    emb_test_df = pd.read_parquet(PROCESSED_DIR / "embeddings_test.parquet")

    raw_cols = [c for c in etl_train.columns if c.startswith("f_")]
    emb_cols = [c for c in emb_train_df.columns if c.startswith("emb_")]

    x_raw_train = etl_train[raw_cols].to_numpy(dtype=np.float32)
    x_raw_test = etl_test[raw_cols].to_numpy(dtype=np.float32)
    x_emb_train = emb_train_df[emb_cols].to_numpy(dtype=np.float32)
    x_emb_test = emb_test_df[emb_cols].to_numpy(dtype=np.float32)

    y_train = etl_train["sale_price"].to_numpy(dtype=np.float64)
    y_test = etl_test["sale_price"].to_numpy(dtype=np.float64)

    print("[Phase 4] 1/4 Benchmarking Scikit-Learn Exact KNN on Raw Scaled Features...")
    sk_raw = benchmark_sklearn_knn(
        x_raw_train, y_train, x_raw_test, y_test,
        label=f"Scikit-Learn Exact KNN (Raw {x_raw_train.shape[1]}-D)",
    )

    print("[Phase 4] 2/4 Benchmarking Scikit-Learn Exact KNN on 16-D Embeddings...")
    sk_emb = benchmark_sklearn_knn(
        x_emb_train, y_train, x_emb_test, y_test,
        label="Scikit-Learn Exact KNN (16-D Embeddings)",
    )

    print("[Phase 4] 3/4 Benchmarking FAISS IndexIVFFlat on 16-D Embeddings...")
    faiss_metrics = benchmark_faiss_ivf(x_emb_train, y_train, x_emb_test, y_test)

    print("[Phase 4] 4/4 Benchmarking PySpark BucketedRandomProjectionLSH (Regression + Top-5 Comps)...")
    spark_lsh_metrics, comp_results = benchmark_spark_lsh(emb_train_df, emb_test_df, emb_cols)

    all_benchmarks = [sk_raw, sk_emb, spark_lsh_metrics, faiss_metrics]
    output = {
        "benchmarks": all_benchmarks,
        "comparable_property_searches": comp_results,
    }
    with open(ARTIFACTS_DIR / "phase4_knn_benchmarks.json", "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    print("\n[Phase 4] Benchmark Comparison Summary:")
    summary_df = pd.DataFrame(all_benchmarks)[
        ["model", "feature_dim", "rmse", "mae", "r2", "single_query_latency_ms", "batch_latency_ms_per_query"]
    ]
    print(summary_df.to_string(index=False))

    print("\n[Phase 4] Sample Top-5 Comparable Property Search (First Query):")
    if comp_results:
        first = comp_results[0]
        qp = first["query_property"]
        print(
            f"  Query: {qp['property_id']} | {qp['city']} - {qp['neighborhood']} | "
            f"{qp['property_type']} | {qp['sqft']:.0f} sqft | Actual=${qp['actual_sale_price']:,.0f} | "
            f"LSH Predicted=${qp['lsh_predicted_price']:,.0f} ({qp['pct_error']}% err)"
        )
        print(pd.DataFrame(first["top_5_comparables"]).to_string(index=False))

    return output


if __name__ == "__main__":
    run_phase4()
