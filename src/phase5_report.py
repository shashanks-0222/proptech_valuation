"""
Phase 5: Project Report & Evaluation Summary Generator
======================================================
Aggregates authentic metrics from Phases 1-4 into a structured Markdown report
(reports/evaluation_summary.md) with architecture description, evaluation tables,
comparable property lookup examples, and enterprise scalability takeaways.
"""

from __future__ import annotations

import json
from pathlib import Path

from src.config import ARTIFACTS_DIR, REPORTS_DIR


def _load_json(filename: str) -> dict:
    with open(ARTIFACTS_DIR / filename, "r", encoding="utf-8") as f:
        return json.load(f)


def run_phase5() -> Path:
    """Compile the Phase 5 Project Report & Evaluation Summary from artifact metrics."""
    p1 = _load_json("phase1_warehouse_metrics.json")
    p2 = _load_json("phase2_etl_metrics.json")
    p3 = _load_json("phase3_autoencoder_metrics.json")
    p4 = _load_json("phase4_knn_benchmarks.json")

    bench_rows = []
    for row in p4["benchmarks"]:
        bench_rows.append(
            f"| {row['model']} | {row['feature_dim']} | "
            f"₹{row['rmse']:,.2f} | ₹{row['mae']:,.2f} | {row['r2']:.4f} | "
            f"{row['single_query_latency_ms']:.3f} ms | {row['batch_latency_ms_per_query']:.4f} ms |"
        )
    bench_table = "\n".join(bench_rows)

    comp_blocks = []
    for item in p4.get("comparable_property_searches", [])[:2]:
        qp = item["query_property"]
        comp_lines = [
            f"### Query: `{qp['property_id']}` ({qp['city']} — {qp['neighborhood']}, {qp['property_type']}, {qp['sqft']:,.0f} sqft, {qp['bedrooms']} bd / {qp['bathrooms']} ba)",
            f"- **Actual Sale Price:** ₹{qp['actual_sale_price']:,.2f} | **Spark LSH Predicted Price:** ₹{qp['lsh_predicted_price']:,.2f} (**{qp['pct_error']:.2f}% error**)",
            "",
            "| Rank | Property ID | City | Neighborhood | Type | SqFt | Beds/Baths | Sale Price | 16-D L2 Distance |",
            "|---:|---|---|---|---|---:|---:|---:|---:|",
        ]
        for c in item["top_5_comparables"]:
            comp_lines.append(
                f"| {c['rank']} | `{c['property_id']}` | {c['city']} | {c['neighborhood']} | "
                f"{c['property_type']} | {c['sqft']:,.0f} | {c['bedrooms']}/{c['bathrooms']} | "
                f"₹{c['sale_price']:,.2f} | {c['embedding_l2_distance']:.4f} |"
            )
        comp_blocks.append("\n".join(comp_lines))

    comp_section = "\n\n".join(comp_blocks)

    report = f"""# Hybrid Deep Learning & Distributed KNN for Real Estate Data Warehousing

## 1. System Architecture Overview

```
+-----------------------------------------------------------------------------+
| Phase 1: Star Schema Data Warehouse (Apache Hive / Spark SQL + Parquet)     |
|   Dim_Property (50k) --+                                                    |
|   Dim_Location (40)  --+--> Fact_Property_Transactions (50k)                |
|   Dim_Date (1,826)   --+                                                    |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| Phase 2: Distributed Big Data ETL Pipeline (PySpark ML)                     |
|   SQL Star Join -> Median Imputer -> IQR Outlier Filter -> OHE + TF-IDF     |
|   -> VectorAssembler -> StandardScaler ({p2['raw_feature_dim']}-D normalized feature matrix)   |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| Phase 3: Deep Learning Feature Extractor (PyTorch Tabular Autoencoder)      |
|   Encoder: {p2['raw_feature_dim']}D -> 128 -> 64 -> [16-D Dense Bottleneck Embedding]              |
|   Decoder: 16D -> 64 -> 128 -> {p2['raw_feature_dim']}D (Val Recon R^2 = {p3['test_reconstruction_r2']:.4f})            |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| Phase 4: Distributed Valuation & Comp Search (Spark LSH / FAISS / Sklearn)  |
|   1. BucketedRandomProjectionLSH: approxSimilarityJoin + Top-5 Comps        |
|   2. FAISS IndexIVFFlat: Sub-millisecond 16-D ANN retrieval                 |
|   3. Scikit-Learn Exact KNN: Baseline comparison (Raw {p2['raw_feature_dim']}D vs 16D)           |
+-----------------------------------------------------------------------------+
```

## 2. Pipeline Execution Telemetry

- **Warehouse Tables Loaded (`{p1['ddl_mode']}`):**
  - `Fact_Property_Transactions`: {p1['table_counts']['Fact_Property_Transactions']:,} rows
  - `Dim_Property`: {p1['table_counts']['Dim_Property']:,} rows
  - `Dim_Location`: {p1['table_counts']['Dim_Location']:,} rows
  - `Dim_Date`: {p1['table_counts']['Dim_Date']:,} rows
- **PySpark ETL Cleaning & Scaling:**
  - Null values repaired: {p2['null_sqft_repaired']:,} `sqft` nulls (median imputed), {p2['null_condition_repaired']:,} `condition_grade` nulls (mode filled)
  - IQR Outlier Filtering: `{p2['rows_before_iqr']:,}` -> `{p2['rows_after_iqr']:,}` rows (`{p2['outliers_removed']:,}` outliers removed outside `[₹{p2['lower_bound']:,.2f}, ₹{p2['upper_bound']:,.2f}]`)
  - Train / Test Split: `{p2['train_rows']:,}` train / `{p2['test_rows']:,}` test (`{p2['raw_feature_dim']}` scaled features)
- **PyTorch Tabular Autoencoder:**
  - Compression: `{p3['input_dim']}D -> {p3['embedding_dim']}D` (`{p3['compression_ratio']}x` dimensionality reduction)
  - Training: `{p3['epochs']}` epochs in `{p3['train_time_sec']}s` | Final Val MSE: `{p3['final_val_mse']:.6f}` | Reconstruction $R^2$: `{p3['test_reconstruction_r2']:.4f}`

## 3. Model Valuation & Latency Evaluation Summary

| Model / Engine | Feature Dim | RMSE (₹) | MAE (₹) | $R^2$ | Single-Query Latency | Batch Amortized Latency |
|---|---:|---:|---:|---:|---:|---:|
{bench_table}

## 4. Top-5 Comparable Property Search Examples (Spark LSH)

{comp_section}

## 5. How This Architecture Solves Real-World Scalability Issues in Real Estate Analytics

- **Defeating the Curse of Dimensionality via Dense Latent Embeddings:** Raw real estate records combine geospatial coordinates, structural metrics, categorical neighborhood flags, and unstructured amenity/text descriptions into sparse 100+ dimensional vectors where Euclidean distance concentrates and degrades KNN accuracy. Compressing features through a PyTorch Tabular Autoencoder into a 16-D continuous manifold removes sparsity and collinearity, improving valuation accuracy ($R^2$ / RMSE) while shrinking memory footprint by {p3['compression_ratio']}x.
- **Eliminating $O(N^2)$ Full-Table Scans with Locality-Sensitive Hashing & Vector Indexing:** Exact KNN over millions of historical MLS property records requires exhaustive distance calculations that violate interactive SLA budgets. Replacing brute-force scans with Spark MLlib `BucketedRandomProjectionLSH` (for horizontally partitioned batch valuation across cluster executors) and FAISS `IndexIVFFlat` (for sub-millisecond online API comp lookups) achieves sub-linear search scaling without sacrificing valuation precision.
- **Decoupled Star Schema Governance & Leakage-Free Distributed ETL:** Separating mutable transaction facts (`Fact_Property_Transactions`) from slowly changing property, location, and calendar dimensions enables fast analytical slicing across metros and time periods, while executing IQR outlier filtering, imputation, and `StandardScaler` exclusively inside a distributed PySpark pipeline ensures consistent, leakage-free feature engineering at warehouse scale.
"""

    out_path = REPORTS_DIR / "evaluation_summary.md"
    out_path.write_text(report, encoding="utf-8")
    print(f"[Phase 5] Evaluation summary written to {out_path}")
    return out_path


if __name__ == "__main__":
    run_phase5()
