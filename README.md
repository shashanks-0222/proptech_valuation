# Hybrid Deep Learning & Distributed KNN for Real Estate Data Warehousing

An end-to-end Data Engineering & Machine Learning mini-project combining **Star Schema Data Warehousing (Apache Hive / Spark SQL)**, **Distributed Big Data ETL (PySpark ML)**, **Deep Tabular Representation Learning (PyTorch Autoencoder)**, and **Approximate Nearest Neighbor Valuation & Comparable Search (PySpark `BucketedRandomProjectionLSH` + FAISS + Scikit-Learn benchmarks)**.

## Project Structure

```text
.
├── sql/
│   └── star_schema.sql               # Phase 1: Hive / Spark SQL Star Schema DDL
├── src/
│   ├── config.py                     # Central paths, hyperparameters, Spark/JDK setup
│   ├── phase1_generate_and_load.py   # Phase 1: 50k synthetic real estate data + DW load
│   ├── phase2_pyspark_etl.py         # Phase 2: Imputation, IQR filtering, OHE/TF-IDF, StandardScaler
│   ├── phase3_autoencoder.py         # Phase 3: PyTorch Tabular Autoencoder (16-D bottleneck)
│   ├── phase4_distributed_knn.py     # Phase 4: Spark LSH, FAISS, & sklearn KNN benchmarks
│   └── phase5_report.py              # Phase 5: Evaluation report compiler
├── run_pipeline.py                   # Full 5-phase orchestrator
├── requirements.txt                  # Python dependencies
└── reports/
    └── evaluation_summary.md         # Auto-generated Phase 5 metrics & summary
```

## Architecture & Phases

1. **Phase 1 — Data Warehouse Architecture (Star Schema)** (`sql/star_schema.sql`, `src/phase1_generate_and_load.py`):
   - `Fact_Property_Transactions` (`transaction_id`, `property_id`, `location_id`, `date_id`, `sale_price`, `price_per_sqft`)
   - `Dim_Property` (physical attributes, amenities list/score, neighborhood description)
   - `Dim_Location` (40 neighborhoods across 5 US metros with lat/lon, school, transit, walk, and crime scores)
   - `Dim_Date` (calendar attributes & seasonality)
   - Generates 50,000 synthetic transactions (including controlled ~2% nulls and ~1.5% price anomalies) and persists them as Snappy Parquet Star Schema tables.

2. **Phase 2 — Big Data ETL Pipeline (PySpark)** (`src/phase2_pyspark_etl.py`):
   - Joins all four Star Schema tables via Spark SQL.
   - Repairs missing values with `Imputer(strategy="median")` and domain mode defaults.
   - Filters extreme `sale_price` and `price_per_sqft` outliers via Spark `approxQuantile` IQR bounds.
   - Splits `80/20` before fitting `StringIndexer`, `OneHotEncoder`, `CountVectorizer`, `HashingTF` + `IDF`, `VectorAssembler`, and `StandardScaler(withMean=True, withStd=True)` strictly on the training split.

3. **Phase 3 — Deep Learning Feature Extractor (PyTorch)** (`src/phase3_autoencoder.py`):
   - Compresses the high-dimensional scaled matrix (`~119D`) through a symmetric `TabularAutoencoder` (`Encoder -> 16-D bottleneck -> Decoder`) with an auxiliary training-only price head so the 16-D manifold avoids sparse-feature distance dilution.

4. **Phase 4 — Distributed KNN & ANN Search (Spark MLlib / FAISS / Scikit-Learn)** (`src/phase4_distributed_knn.py`):
   - Evaluates automated property valuation (`k=5`, inverse-distance weighted KNN regression) and Top-5 comparable property similarity search using `BucketedRandomProjectionLSH` (`approxSimilarityJoin` and `approxNearestNeighbors`), benchmarked against `FAISS IndexIVFFlat` and exact `scikit-learn` KNN (both raw `~119D` and `16D` embeddings).

5. **Phase 5 — Project Report & Evaluation Summary** (`src/phase5_report.py`, `reports/evaluation_summary.md`):
   - Compiles the verified experimental metrics (`RMSE`, `MAE`, `R²`, single-query & batch latency), Top-5 comparable property lookups, and architectural scalability takeaways.

## Quickstart

```powershell
# 1. Activate virtual environment (or create with Python 3.11 and pip install -r requirements.txt)
.\.venv\Scripts\Activate.ps1

# 2. Run the full 5-phase pipeline end-to-end
python run_pipeline.py

# 3. Launch the interactive web dashboard (http://127.0.0.1:8000)
python app.py
```

Or run individual phases sequentially:
```powershell
python -m src.phase1_generate_and_load
python -m src.phase2_pyspark_etl
python -m src.phase3_autoencoder
python -m src.phase4_distributed_knn
python -m src.phase5_report
```
