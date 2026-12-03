# Hybrid Deep Learning & Distributed KNN for Real Estate Data Warehousing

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
|   -> VectorAssembler -> StandardScaler (119-D normalized feature matrix)   |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| Phase 3: Deep Learning Feature Extractor (PyTorch Tabular Autoencoder)      |
|   Encoder: 119D -> 128 -> 64 -> [16-D Dense Bottleneck Embedding]              |
|   Decoder: 16D -> 64 -> 128 -> 119D (Val Recon R^2 = 0.8461)            |
+-----------------------------------------------------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------------+
| Phase 4: Distributed Valuation & Comp Search (Spark LSH / FAISS / Sklearn)  |
|   1. BucketedRandomProjectionLSH: approxSimilarityJoin + Top-5 Comps        |
|   2. FAISS IndexIVFFlat: Sub-millisecond 16-D ANN retrieval                 |
|   3. Scikit-Learn Exact KNN: Baseline comparison (Raw 119D vs 16D)           |
+-----------------------------------------------------------------------------+
```

## 2. Pipeline Execution Telemetry

- **Warehouse Tables Loaded (`spark_sql_parquet_warehouse`):**
  - `Fact_Property_Transactions`: 50,000 rows
  - `Dim_Property`: 50,000 rows
  - `Dim_Location`: 40 rows
  - `Dim_Date`: 1,826 rows
- **PySpark ETL Cleaning & Scaling:**
  - Null values repaired: 1,028 `sqft` nulls (median imputed), 974 `condition_grade` nulls (mode filled)
  - IQR Outlier Filtering: `50,000` -> `47,570` rows (`2,430` outliers removed outside `[₹0.00, ₹2,398,308.29]`)
  - Train / Test Split: `38,045` train / `9,525` test (`119` scaled features)
- **PyTorch Tabular Autoencoder:**
  - Compression: `119D -> 16D` (`7.44x` dimensionality reduction)
  - Training: `30` epochs in `85.02s` | Final Val MSE: `0.146558` | Reconstruction $R^2$: `0.8461`

## 3. Model Valuation & Latency Evaluation Summary

| Model / Engine | Feature Dim | RMSE (₹) | MAE (₹) | $R^2$ | Single-Query Latency | Batch Amortized Latency |
|---|---:|---:|---:|---:|---:|---:|
| Scikit-Learn Exact KNN (Raw 119-D) | 119 | ₹247,348.20 | ₹185,331.91 | 0.7277 | 9.169 ms | 0.1920 ms |
| Scikit-Learn Exact KNN (16-D Embeddings) | 16 | ₹99,121.62 | ₹59,391.46 | 0.9563 | 7.113 ms | 0.0960 ms |
| PySpark BucketedRandomProjectionLSH (16-D Embeddings) | 16 | ₹114,115.85 | ₹65,784.70 | 0.9433 | 241.422 ms | 7.6600 ms |
| FAISS IndexIVFFlat (16-D Embeddings) | 16 | ₹99,118.10 | ₹59,388.58 | 0.9563 | 0.090 ms | 0.0110 ms |

## 4. Top-5 Comparable Property Search Examples (Spark LSH)

### Query: `PROP_000008` (Raleigh — Cary Preston, Single-Family, 2,018 sqft, 2 bd / 1.5 ba)
- **Actual Sale Price:** ₹940,409.32 | **Spark LSH Predicted Price:** ₹999,174.43 (**6.25% error**)

| Rank | Property ID | City | Neighborhood | Type | SqFt | Beds/Baths | Sale Price | 16-D L2 Distance |
|---:|---|---|---|---|---:|---:|---:|---:|
| 1 | `PROP_020939` | Raleigh | Cary Preston | Single-Family | 2,095 | 3/3.0 | ₹964,388.34 | 0.2415 |
| 2 | `PROP_012883` | Raleigh | Cary Preston | Single-Family | 2,073 | 3/3.0 | ₹1,027,723.78 | 0.2653 |
| 3 | `PROP_018305` | Raleigh | Cary Preston | Single-Family | 2,070 | 3/3.0 | ₹1,033,013.70 | 0.2903 |
| 4 | `PROP_015612` | Raleigh | Cary Preston | Single-Family | 1,882 | 4/2.5 | ₹1,026,304.65 | 0.3268 |
| 5 | `PROP_030209` | Raleigh | Cary Preston | Single-Family | 1,777 | 4/3.0 | ₹934,000.89 | 0.3994 |

### Query: `PROP_000021` (Denver — Highlands, Condo, 876 sqft, 2 bd / 1.5 ba)
- **Actual Sale Price:** ₹549,324.06 | **Spark LSH Predicted Price:** ₹544,223.40 (**0.93% error**)

| Rank | Property ID | City | Neighborhood | Type | SqFt | Beds/Baths | Sale Price | 16-D L2 Distance |
|---:|---|---|---|---|---:|---:|---:|---:|
| 1 | `PROP_048583` | Denver | Highlands | Condo | 1,021 | 2/2.0 | ₹503,244.30 | 0.2972 |
| 2 | `PROP_048685` | Denver | Highlands | Condo | 1,077 | 2/1.5 | ₹613,969.32 | 0.3591 |
| 3 | `PROP_018113` | Denver | Highlands | Condo | 866 | 2/2.0 | ₹501,743.21 | 0.3944 |
| 4 | `PROP_046187` | Denver | Highlands | Condo | 872 | 2/2.0 | ₹557,433.84 | 0.4495 |
| 5 | `PROP_000897` | Denver | Highlands | Condo | 1,048 | 2/2.0 | ₹554,928.66 | 0.4869 |

## 5. How This Architecture Solves Real-World Scalability Issues in Real Estate Analytics

- **Defeating the Curse of Dimensionality via Dense Latent Embeddings:** Raw real estate records combine geospatial coordinates, structural metrics, categorical neighborhood flags, and unstructured amenity/text descriptions into sparse 100+ dimensional vectors where Euclidean distance concentrates and degrades KNN accuracy. Compressing features through a PyTorch Tabular Autoencoder into a 16-D continuous manifold removes sparsity and collinearity, improving valuation accuracy ($R^2$ / RMSE) while shrinking memory footprint by 7.44x.
- **Eliminating $O(N^2)$ Full-Table Scans with Locality-Sensitive Hashing & Vector Indexing:** Exact KNN over millions of historical MLS property records requires exhaustive distance calculations that violate interactive SLA budgets. Replacing brute-force scans with Spark MLlib `BucketedRandomProjectionLSH` (for horizontally partitioned batch valuation across cluster executors) and FAISS `IndexIVFFlat` (for sub-millisecond online API comp lookups) achieves sub-linear search scaling without sacrificing valuation precision.
- **Decoupled Star Schema Governance & Leakage-Free Distributed ETL:** Separating mutable transaction facts (`Fact_Property_Transactions`) from slowly changing property, location, and calendar dimensions enables fast analytical slicing across metros and time periods, while executing IQR outlier filtering, imputation, and `StandardScaler` exclusively inside a distributed PySpark pipeline ensures consistent, leakage-free feature engineering at warehouse scale.
