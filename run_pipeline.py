"""End-to-end orchestrator running Phases 1 through 5 sequentially."""

from __future__ import annotations

import time

from src.phase1_generate_and_load import run_phase1
from src.phase2_pyspark_etl import run_phase2
from src.phase3_autoencoder import run_phase3
from src.phase4_distributed_knn import run_phase4
from src.phase5_report import run_phase5


def main() -> None:
    t0 = time.perf_counter()
    print("=" * 78)
    print("Hybrid Deep Learning & Distributed KNN for Real Estate Data Warehousing")
    print("=" * 78)
    run_phase1()
    run_phase2()
    run_phase3()
    run_phase4()
    run_phase5()
    print("=" * 78)
    print(f"Full 5-Phase Pipeline Completed in {time.perf_counter() - t0:.2f}s")
    print("=" * 78)


if __name__ == "__main__":
    main()
