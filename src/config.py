"""Central configuration for the Hybrid Deep Learning & Distributed KNN project."""

from __future__ import annotations

import os
from pathlib import Path

# Project directory structure
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
WAREHOUSE_DIR = DATA_DIR / "warehouse"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
SQL_DIR = PROJECT_ROOT / "sql"

for _dir in (RAW_DATA_DIR, WAREHOUSE_DIR, PROCESSED_DIR, ARTIFACTS_DIR, REPORTS_DIR):
    _dir.mkdir(parents=True, exist_ok=True)

# Reproducibility & dataset sizing
RANDOM_SEED = 42
NUM_TRANSACTIONS = 50_000
TEST_FRACTION = 0.20

# Autoencoder hyperparameters
EMBEDDING_DIM = 16
AE_EPOCHS = 30
AE_BATCH_SIZE = 256
AE_LEARNING_RATE = 1e-3

# KNN & LSH hyperparameters
KNN_K = 5
LSH_BUCKET_LENGTH = 0.65
LSH_NUM_HASH_TABLES = 5


def configure_spark_env() -> None:
    """Ensure compatible Java (JDK 21 if available) and Python binaries for PySpark on Windows."""
    import sys
    import pyspark

    jdk21 = Path(r"C:\Program Files\Java\jdk-21.0.12")
    if jdk21.exists():
        os.environ["JAVA_HOME"] = str(jdk21)
        os.environ["PATH"] = f"{jdk21 / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"

    os.environ.setdefault("SPARK_HOME", str(Path(pyspark.__file__).resolve().parent))
    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable


def get_spark_session(app_name: str = "RealEstateHybridKNN"):
    """Create a configured local SparkSession backed by a local Spark SQL warehouse."""
    configure_spark_env()
    from pyspark.sql import SparkSession

    warehouse_uri = WAREHOUSE_DIR.as_uri()
    spark = (
        SparkSession.builder
        .appName(app_name)
        .master("local[*]")
        .config("spark.sql.warehouse.dir", warehouse_uri)
        .config("spark.driver.memory", "4g")
        .config("spark.sql.shuffle.partitions", "8")
        .config("spark.ui.showConsoleProgress", "false")
        .config("spark.log.level", "ERROR")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark
