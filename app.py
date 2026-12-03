"""
Real Estate Analytics & Valuation Studio (Interactive Web Dashboard)
====================================================================
Serves an executive, interactive web UI at http://127.0.0.1:8000 backed by:
  - PyTorch Tabular Autoencoder (live 16-D encoding for custom What-If properties)
  - FAISS IndexIVFFlat (sub-ms Top-5..15 comparable search & KNN valuation)
  - Phase 1-4 telemetry & benchmark metrics from artifacts/*.json
  - Star Schema OLAP market aggregations across 5 metros / 40 neighborhoods
"""

from __future__ import annotations

import json
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import faiss
import numpy as np
import pandas as pd
import torch

from src.config import ARTIFACTS_DIR, KNN_K, PROCESSED_DIR, RAW_DATA_DIR
from src.phase3_autoencoder import TabularAutoencoder

HOST = "127.0.0.1"
PORT = 8000


class RealEstateSearchEngine:
    """In-memory PyTorch Autoencoder + FAISS 16-D index + Star Schema analytics store."""

    def __init__(self) -> None:
        self.train_df = pd.read_parquet(PROCESSED_DIR / "embeddings_train.parquet")
        self.test_df = pd.read_parquet(PROCESSED_DIR / "embeddings_test.parquet")
        self.etl_train_df = pd.read_parquet(PROCESSED_DIR / "etl_train.parquet")
        self.dim_location = pd.read_parquet(RAW_DATA_DIR / "Dim_Location.parquet")

        self.emb_cols = [c for c in self.train_df.columns if c.startswith("emb_")]
        self.raw_cols = [c for c in self.etl_train_df.columns if c.startswith("f_")]

        xb = np.ascontiguousarray(self.train_df[self.emb_cols].to_numpy(dtype=np.float32))
        self.y_train = self.train_df["sale_price"].to_numpy(dtype=np.float64)

        d = xb.shape[1]
        quantizer = faiss.IndexFlatL2(d)
        self.index = faiss.IndexIVFFlat(quantizer, d, 128, faiss.METRIC_L2)
        self.index.train(xb)
        self.index.add(xb)
        self.index.nprobe = 16

        # Load trained PyTorch Tabular Autoencoder for live custom What-If simulation
        ckpt = torch.load(ARTIFACTS_DIR / "tabular_autoencoder.pt", map_location="cpu", weights_only=True)
        self.ae_model = TabularAutoencoder(input_dim=ckpt["input_dim"], embedding_dim=ckpt["embedding_dim"])
        self.ae_model.load_state_dict(ckpt["state_dict"])
        self.ae_model.eval()

        # Precompute exact StandardScaler linear parameters for core continuous slots
        self.scaler_params: dict[str, tuple[str, float, float]] = {}
        for raw_col, f_col in [
            ("sqft", "f_000"),
            ("bathrooms", "f_002"),
            ("property_age", "f_003"),
            ("amenities_score", "f_004"),
            ("bedrooms", "f_005"),
        ]:
            v = self.etl_train_df[raw_col].to_numpy(dtype=np.float64)
            fv = self.etl_train_df[f_col].to_numpy(dtype=np.float64)
            slope, intercept = np.polyfit(v, fv, 1)
            sd = 1.0 / slope
            mu = -intercept * sd
            self.scaler_params[raw_col] = (f_col, float(mu), float(sd))

        # Precompute prototype scaled vectors by (city, neighborhood, property_type, condition_grade)
        self.proto_by_full = (
            self.etl_train_df.groupby(["city", "neighborhood", "property_type", "condition_grade"])[self.raw_cols]
            .mean()
        )
        self.proto_by_nb = self.etl_train_df.groupby(["city", "neighborhood"])[self.raw_cols].mean()

        self.p1 = self._read_json("phase1_warehouse_metrics.json")
        self.p2 = self._read_json("phase2_etl_metrics.json")
        self.p3 = self._read_json("phase3_autoencoder_metrics.json")
        self.p4 = self._read_json("phase4_knn_benchmarks.json")

        combined = pd.concat([self.train_df, self.test_df], ignore_index=True)
        market_df = (
            combined.groupby(["city", "neighborhood"], as_index=False)
            .agg(
                transactions=("transaction_id", "count"),
                median_price=("sale_price", "median"),
                median_ppsf=("price_per_sqft", "median"),
                avg_sqft=("sqft", "mean"),
                avg_age=("property_age", "mean"),
            )
            .merge(
                self.dim_location[["city", "neighborhood", "school_rating", "walk_score", "transit_score"]],
                on=["city", "neighborhood"],
                how="left",
            )
            .sort_values(["city", "median_price"], ascending=[True, False])
        )
        self.market_summary = market_df.to_dict(orient="records")

        self.cities = sorted(self.test_df["city"].unique().tolist())
        self.neighborhoods_by_city = {
            c: sorted(self.test_df[self.test_df["city"] == c]["neighborhood"].unique().tolist())
            for c in self.cities
        }
        self.property_types = sorted(self.test_df["property_type"].unique().tolist())
        self.condition_grades = ["Renovated", "Good", "Fair", "Needs_Work"]

    @staticmethod
    def _read_json(name: str) -> dict:
        with open(ARTIFACTS_DIR / name, "r", encoding="utf-8") as f:
            return json.load(f)

    def list_test_properties(
        self,
        city: str | None = None,
        neighborhood: str | None = None,
        property_type: str | None = None,
        condition: str | None = None,
        search: str | None = None,
        limit: int = 100,
    ) -> list[dict]:
        df = self.test_df
        if city and city != "ALL":
            df = df[df["city"] == city]
        if neighborhood and neighborhood != "ALL":
            df = df[df["neighborhood"] == neighborhood]
        if property_type and property_type != "ALL":
            df = df[df["property_type"] == property_type]
        if condition and condition != "ALL":
            df = df[df["condition_grade"] == condition]
        if search:
            q = search.strip().upper()
            df = df[
                df["property_id"].str.upper().str.contains(q, na=False)
                | df["neighborhood"].str.upper().str.contains(q, na=False)
            ]
        cols = [
            "property_id",
            "city",
            "neighborhood",
            "property_type",
            "condition_grade",
            "sqft",
            "bedrooms",
            "bathrooms",
            "property_age",
            "sale_price",
        ]
        return df[cols].head(limit).to_dict(orient="records")

    def _search_comparables(
        self, q_emb: np.ndarray, k: int, weighting: str
    ) -> tuple[float, float, list[dict], float]:
        k_clamped = max(1, min(20, int(k)))
        t0 = time.perf_counter()
        dists_sq, indices = self.index.search(q_emb, k_clamped)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        dists = np.sqrt(np.maximum(dists_sq[0], 0.0))
        nbr_idx = indices[0]
        nbr_prices = self.y_train[nbr_idx]

        if weighting == "uniform":
            pred_price = float(np.mean(nbr_prices))
        else:
            weights = 1.0 / (dists + 1e-6)
            pred_price = float(np.sum(weights * nbr_prices) / np.sum(weights))

        price_std = float(np.std(nbr_prices)) if len(nbr_prices) > 1 else 0.0
        comparables = []
        for rank, (idx, dist) in enumerate(zip(nbr_idx, dists), start=1):
            nbr = self.train_df.iloc[int(idx)]
            comparables.append({
                "rank": rank,
                "property_id": str(nbr["property_id"]),
                "city": str(nbr["city"]),
                "neighborhood": str(nbr["neighborhood"]),
                "property_type": str(nbr["property_type"]),
                "condition_grade": str(nbr["condition_grade"]),
                "sqft": round(float(nbr["sqft"]), 0),
                "bedrooms": int(nbr["bedrooms"]),
                "bathrooms": float(nbr["bathrooms"]),
                "property_age": round(float(nbr["property_age"]), 0),
                "amenities_score": round(float(nbr["amenities_score"]), 2),
                "sale_price": round(float(nbr["sale_price"]), 2),
                "price_per_sqft": round(float(nbr["price_per_sqft"]), 2),
                "l2_distance": round(float(dist), 4),
            })
        return pred_price, price_std, comparables, latency_ms

    def query_property(
        self, property_id: str, k: int = KNN_K, weighting: str = "distance"
    ) -> dict | None:
        matches = self.test_df[self.test_df["property_id"] == property_id]
        if matches.empty:
            return None
        row = matches.iloc[0]
        q_vec = np.ascontiguousarray(row[self.emb_cols].to_numpy(dtype=np.float32).reshape(1, -1))
        pred_price, price_std, comparables, latency_ms = self._search_comparables(q_vec, k, weighting)

        actual_price = float(row["sale_price"])
        pct_error = abs(pred_price - actual_price) / actual_price * 100.0
        return {
            "mode": "test_lookup",
            "query": {
                "property_id": str(row["property_id"]),
                "city": str(row["city"]),
                "neighborhood": str(row["neighborhood"]),
                "property_type": str(row["property_type"]),
                "condition_grade": str(row["condition_grade"]),
                "sqft": round(float(row["sqft"]), 0),
                "bedrooms": int(row["bedrooms"]),
                "bathrooms": float(row["bathrooms"]),
                "property_age": round(float(row["property_age"]), 0),
                "amenities_score": round(float(row["amenities_score"]), 2),
                "actual_sale_price": round(actual_price, 2),
                "predicted_price": round(pred_price, 2),
                "predicted_ppsf": round(pred_price / max(float(row["sqft"]), 1.0), 2),
                "confidence_band": round(price_std, 2),
                "pct_error": round(pct_error, 2),
                "latency_ms": round(latency_ms, 4),
                "k": int(k),
                "weighting": weighting,
            },
            "comparables": comparables,
        }

    def simulate_custom_property(self, params: dict) -> dict:
        """Encode custom property parameters via PyTorch Autoencoder & retrieve FAISS comps."""
        city = str(params.get("city", self.cities[0]))
        neighborhood = str(params.get("neighborhood", self.neighborhoods_by_city[city][0]))
        property_type = str(params.get("property_type", "Single-Family"))
        condition_grade = str(params.get("condition_grade", "Good"))

        sqft = float(params.get("sqft", 2100))
        bedrooms = int(params.get("bedrooms", 3))
        bathrooms = float(params.get("bathrooms", 2.5))
        property_age = float(params.get("property_age", 15))
        amenities_score = float(params.get("amenities_score", 6.5))
        k = int(params.get("k", KNN_K))
        weighting = str(params.get("weighting", "distance"))

        key = (city, neighborhood, property_type, condition_grade)
        if key in self.proto_by_full.index:
            vec = self.proto_by_full.loc[key].to_numpy(dtype=np.float32, copy=True)
        elif (city, neighborhood) in self.proto_by_nb.index:
            vec = self.proto_by_nb.loc[(city, neighborhood)].to_numpy(dtype=np.float32, copy=True)
        else:
            vec = self.etl_train_df[self.raw_cols].mean().to_numpy(dtype=np.float32, copy=True)

        # Override exact standardized continuous feature positions
        for raw_col, raw_val in [
            ("sqft", sqft),
            ("bathrooms", bathrooms),
            ("property_age", property_age),
            ("amenities_score", amenities_score),
            ("bedrooms", float(bedrooms)),
        ]:
            f_col, mu, sd = self.scaler_params[raw_col]
            idx = int(f_col.split("_")[1])
            vec[idx] = np.float32((raw_val - mu) / sd)

        t_enc0 = time.perf_counter()
        with torch.no_grad():
            z = self.ae_model.encode(torch.from_numpy(vec.reshape(1, -1))).numpy()
        encode_ms = (time.perf_counter() - t_enc0) * 1000.0

        q_emb = np.ascontiguousarray(z, dtype=np.float32)
        pred_price, price_std, comparables, search_ms = self._search_comparables(q_emb, k, weighting)

        return {
            "mode": "custom_simulation",
            "query": {
                "property_id": "CUSTOM_SIM",
                "city": city,
                "neighborhood": neighborhood,
                "property_type": property_type,
                "condition_grade": condition_grade,
                "sqft": round(sqft, 0),
                "bedrooms": bedrooms,
                "bathrooms": bathrooms,
                "property_age": round(property_age, 0),
                "amenities_score": round(amenities_score, 2),
                "actual_sale_price": None,
                "predicted_price": round(pred_price, 2),
                "predicted_ppsf": round(pred_price / max(sqft, 1.0), 2),
                "confidence_band": round(price_std, 2),
                "pct_error": None,
                "latency_ms": round(encode_ms + search_ms, 4),
                "encode_ms": round(encode_ms, 4),
                "search_ms": round(search_ms, 4),
                "k": k,
                "weighting": weighting,
            },
            "comparables": comparables,
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en" data-theme="light">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>PropTech Valuation Studio — Hybrid Deep Learning &amp; Distributed KNN</title>
<style>
  :root {
    --bg: #f4f6fa;
    --surface: #ffffff;
    --surface-subtle: #f8fafc;
    --border: #e2e8f0;
    --border-strong: #cbd5e1;
    --text: #0f172a;
    --text-2: #334155;
    --muted: #64748b;
    --brand: #1e3a8a;
    --brand-bright: #2563eb;
    --brand-soft: #eff6ff;
    --emerald: #047857;
    --emerald-bg: #ecfdf5;
    --amber: #b45309;
    --amber-bg: #fffbeb;
    --header-bg: linear-gradient(120deg, #0f172a 0%, #1e3a8a 100%);
    --shadow: 0 1px 3px rgba(15, 23, 42, 0.06), 0 4px 14px rgba(15, 23, 42, 0.04);
  }
  [data-theme="dark"] {
    --bg: #0b1120;
    --surface: #111827;
    --surface-subtle: #1e293b;
    --border: #263244;
    --border-strong: #334155;
    --text: #f1f5f9;
    --text-2: #cbd5e1;
    --muted: #94a3b8;
    --brand: #60a5fa;
    --brand-bright: #3b82f6;
    --brand-soft: rgba(59, 130, 246, 0.14);
    --emerald: #34d399;
    --emerald-bg: rgba(16, 185, 129, 0.14);
    --amber: #fbbf24;
    --amber-bg: rgba(245, 158, 11, 0.14);
    --header-bg: linear-gradient(120deg, #090e1a 0%, #172554 100%);
    --shadow: 0 2px 10px rgba(0, 0, 0, 0.35);
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: var(--bg);
    color: var(--text);
    line-height: 1.5;
    font-variant-numeric: tabular-nums;
    transition: background 0.2s, color 0.2s;
  }
  header {
    background: var(--header-bg);
    color: #ffffff;
    padding: 18px 32px;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    border-bottom: 1px solid rgba(255, 255, 255, 0.1);
  }
  .brand-wrap { display: flex; align-items: center; gap: 14px; }
  .logo-badge {
    width: 40px; height: 40px; border-radius: 10px;
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.25);
    display: grid; place-items: center; font-weight: 800; font-size: 1rem; letter-spacing: -0.03em;
  }
  header h1 { margin: 0; font-size: 1.2rem; font-weight: 700; letter-spacing: -0.015em; }
  header p { margin: 2px 0 0; font-size: 0.84rem; color: #cbd5e1; }
  .header-actions { display: flex; align-items: center; gap: 10px; }
  .status-badge {
    background: rgba(16, 185, 129, 0.18);
    border: 1px solid rgba(52, 211, 153, 0.4);
    color: #a7f3d0;
    padding: 6px 12px; border-radius: 999px; font-size: 0.78rem; font-weight: 600;
  }
  .btn-ghost {
    background: rgba(255, 255, 255, 0.1);
    border: 1px solid rgba(255, 255, 255, 0.24);
    color: #fff; padding: 7px 13px; border-radius: 8px;
    cursor: pointer; font-size: 0.82rem; font-weight: 600;
  }
  .btn-ghost:hover { background: rgba(255, 255, 255, 0.18); }

  main { max-width: 1340px; margin: 0 auto; padding: 24px 28px 56px; }
  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr));
    gap: 14px; margin-bottom: 22px;
  }
  .kpi {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 16px 18px; box-shadow: var(--shadow);
    border-top: 3px solid var(--brand-bright);
  }
  .kpi .label { font-size: 0.74rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); }
  .kpi .value { font-size: 1.55rem; font-weight: 800; margin-top: 6px; letter-spacing: -0.02em; }
  .kpi .sub { font-size: 0.8rem; color: var(--emerald); font-weight: 600; margin-top: 4px; }

  .nav-bar {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 12px; margin-bottom: 20px; border-bottom: 1px solid var(--border); padding-bottom: 12px;
  }
  .tabs { display: flex; flex-wrap: wrap; gap: 8px; }
  .tab-btn {
    background: var(--surface); color: var(--text-2); border: 1px solid var(--border);
    padding: 9px 16px; border-radius: 8px; cursor: pointer; font-weight: 600; font-size: 0.88rem;
  }
  .tab-btn.active {
    background: var(--brand); color: #ffffff; border-color: var(--brand);
    box-shadow: 0 2px 6px rgba(30, 58, 138, 0.25);
  }
  [data-theme="dark"] .tab-btn.active { color: #0f172a; }
  .panel { display: none; }
  .panel.active { display: block; }

  .grid-2 { display: grid; grid-template-columns: 1.05fr 1fr; gap: 18px; }
  @media (max-width: 980px) { .grid-2 { grid-template-columns: 1fr; } }

  .card {
    background: var(--surface); border: 1px solid var(--border);
    border-radius: 12px; padding: 20px; margin-bottom: 18px; box-shadow: var(--shadow);
  }
  .card-head {
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
    gap: 10px; margin-bottom: 14px;
  }
  .card h2 { margin: 0; font-size: 1.04rem; font-weight: 700; }
  .card-sub { font-size: 0.82rem; color: var(--muted); }

  .seg-control {
    display: inline-flex; background: var(--surface-subtle);
    border: 1px solid var(--border); border-radius: 9px; padding: 3px; gap: 4px;
  }
  .seg-btn {
    border: none; background: transparent; color: var(--muted);
    padding: 6px 14px; border-radius: 6px; cursor: pointer; font-size: 0.83rem; font-weight: 600;
  }
  .seg-btn.active { background: var(--surface); color: var(--brand); box-shadow: 0 1px 2px rgba(0,0,0,0.08); }

  .controls {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(175px, 1fr));
    gap: 12px; align-items: end; margin-bottom: 14px;
  }
  .field { display: flex; flex-direction: column; gap: 5px; }
  .field label { font-size: 0.75rem; color: var(--muted); font-weight: 700; text-transform: uppercase; letter-spacing: 0.03em; }
  select, input[type="text"], input[type="number"] {
    background: var(--surface-subtle); color: var(--text); border: 1px solid var(--border-strong);
    border-radius: 8px; padding: 8px 11px; font-size: 0.87rem; width: 100%;
  }
  input[type="range"] { width: 100%; accent-color: var(--brand-bright); }
  .btn-primary {
    background: var(--brand-bright); color: #ffffff; border: 1px solid var(--brand-bright);
    border-radius: 8px; padding: 9px 15px; font-weight: 600; font-size: 0.86rem; cursor: pointer;
  }
  .btn-primary:hover { filter: brightness(0.92); }
  .btn-outline {
    background: var(--surface-subtle); color: var(--text-2); border: 1px solid var(--border-strong);
    border-radius: 8px; padding: 8px 13px; font-weight: 600; font-size: 0.83rem; cursor: pointer;
  }
  .btn-outline:hover { border-color: var(--brand-bright); color: var(--brand-bright); }

  .val-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr));
    gap: 12px; margin: 14px 0 18px;
  }
  .val-box {
    background: var(--surface-subtle); border: 1px solid var(--border);
    border-radius: 10px; padding: 13px 15px;
  }
  .val-box.highlight { background: var(--brand-soft); border-color: rgba(37, 99, 235, 0.3); }
  .val-box .lbl { font-size: 0.72rem; text-transform: uppercase; letter-spacing: 0.04em; color: var(--muted); font-weight: 700; }
  .val-box .num { font-size: 1.32rem; font-weight: 800; margin-top: 4px; color: var(--text); }
  .val-box .sub { font-size: 0.78rem; color: var(--muted); margin-top: 3px; }
  .badge {
    display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.74rem; font-weight: 700;
  }
  .badge-good { background: var(--emerald-bg); color: var(--emerald); }
  .badge-warn { background: var(--amber-bg); color: var(--amber); }

  table { width: 100%; border-collapse: collapse; font-size: 0.85rem; }
  th, td { padding: 10px 11px; text-align: left; border-bottom: 1px solid var(--border); white-space: nowrap; }
  th {
    color: var(--muted); font-size: 0.73rem; text-transform: uppercase;
    letter-spacing: 0.04em; font-weight: 700; background: var(--surface-subtle);
  }
  th.sortable { cursor: pointer; }
  th.sortable:hover { color: var(--brand-bright); }
  tbody tr:hover td { background: var(--brand-soft); }
  code {
    background: var(--surface-subtle); border: 1px solid var(--border);
    padding: 2px 6px; border-radius: 5px; font-size: 0.8rem;
  }

  .stepper { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; margin-bottom: 14px; }
  .step-card {
    background: var(--surface-subtle); border: 1px solid var(--border);
    border-radius: 10px; padding: 12px; cursor: pointer; text-align: left;
  }
  .step-card.active { background: var(--brand-soft); border-color: var(--brand-bright); }
  .step-card .s-num { font-size: 0.72rem; font-weight: 800; color: var(--brand-bright); text-transform: uppercase; }
  .step-card .s-title { font-size: 0.88rem; font-weight: 700; margin-top: 2px; color: var(--text); }
  .step-detail {
    background: var(--surface-subtle); border: 1px solid var(--border);
    border-radius: 10px; padding: 15px 18px; font-size: 0.88rem; color: var(--text-2);
  }

  .erd-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; }
  .erd-table {
    background: var(--surface-subtle); border: 1px solid var(--border);
    border-radius: 10px; overflow: hidden;
  }
  .erd-table.fact { border-color: var(--brand-bright); }
  .erd-head {
    background: var(--brand); color: #fff; padding: 9px 12px;
    font-size: 0.84rem; font-weight: 700; display: flex; justify-content: space-between;
  }
  [data-theme="dark"] .erd-head { color: #0f172a; }
  .erd-body { padding: 10px 12px; font-size: 0.8rem; color: var(--text-2); font-family: Consolas, monospace; }
  .erd-body div { padding: 2px 0; border-bottom: 1px dashed var(--border); }
  .erd-body div:last-child { border-bottom: none; }
</style>
</head>
<body>
<header>
  <div class="brand-wrap">
    <div class="logo-badge">RE</div>
    <div>
      <h1>PropTech Valuation &amp; Data Warehousing Studio</h1>
    </div>
  </div>
  <div class="header-actions">
    <button class="btn-ghost" id="theme-toggle">Dark Theme</button>
  </div>
</header>

<main>
  <div class="kpi-grid" id="kpi-grid"></div>

  <div class="nav-bar">
    <div class="tabs">
      <button class="tab-btn active" data-tab="studio">Valuation &amp; Comparable Studio</button>
      <button class="tab-btn" data-tab="benchmarks">Benchmarks &amp; 5-Phase Pipeline</button>
      <button class="tab-btn" data-tab="market">Star Schema &amp; Market Explorer</button>
    </div>
    <button class="btn-outline" id="export-csv-btn">Export Active Comps CSV</button>
  </div>

  <!-- TAB 1: VALUATION & COMPARABLE STUDIO -->
  <section id="tab-studio" class="panel active">
    <div class="card">
      <div class="card-head">
        <div>
          <h2>Automated Valuation Model (AVM) &amp; Comparable Property Search</h2>
          <div class="card-sub">Switch between held-out test records or simulate a custom property live through PyTorch + FAISS</div>
        </div>
        <div class="seg-control">
          <button class="seg-btn active" id="mode-lookup-btn">Held-Out Test Lookup</button>
          <button class="seg-btn" id="mode-sim-btn">What-If Custom Simulator</button>
        </div>
      </div>

      <!-- Mode A: Held-Out Test Lookup -->
      <div id="lookup-controls">
        <div class="controls">
          <div class="field">
            <label for="city-filter">Metro City</label>
            <select id="city-filter"></select>
          </div>
          <div class="field">
            <label for="nb-filter">Neighborhood</label>
            <select id="nb-filter"></select>
          </div>
          <div class="field">
            <label for="type-filter">Property Type</label>
            <select id="type-filter"></select>
          </div>
          <div class="field">
            <label for="cond-filter">Condition Grade</label>
            <select id="cond-filter"></select>
          </div>
          <div class="field">
            <label for="search-input">Search ID / Area</label>
            <input type="text" id="search-input" placeholder="e.g. PROP_000008" />
          </div>
        </div>
        <div class="controls">
          <div class="field" style="grid-column: span 2;">
            <label for="prop-select">Matching Test Property</label>
            <select id="prop-select"></select>
          </div>
          <div class="field">
            <label for="k-slider">Neighbors (k = <span id="k-val">5</span>)</label>
            <input type="range" id="k-slider" min="3" max="15" value="5" />
          </div>
          <div class="field">
            <label for="weight-select">KNN Weighting</label>
            <select id="weight-select">
              <option value="distance">Inverse-Distance Weighted</option>
              <option value="uniform">Uniform Equal Average</option>
            </select>
          </div>
          <div class="field">
            <button class="btn-primary" id="random-btn">Random Test Property</button>
          </div>
        </div>
      </div>

      <!-- Mode B: Custom What-If Simulator -->
      <div id="sim-controls" style="display:none;">
        <div class="controls">
          <div class="field">
            <label for="sim-city">Metro City</label>
            <select id="sim-city"></select>
          </div>
          <div class="field">
            <label for="sim-nb">Neighborhood</label>
            <select id="sim-nb"></select>
          </div>
          <div class="field">
            <label for="sim-type">Property Type</label>
            <select id="sim-type"></select>
          </div>
          <div class="field">
            <label for="sim-cond">Condition Grade</label>
            <select id="sim-cond"></select>
          </div>
          <div class="field">
            <label for="sim-sqft">Living Area: <span id="sim-sqft-val">2,150</span> sqft</label>
            <input type="range" id="sim-sqft" min="600" max="5500" step="50" value="2150" />
          </div>
          <div class="field">
            <label for="sim-beds">Bedrooms: <span id="sim-beds-val">3</span></label>
            <input type="range" id="sim-beds" min="1" max="6" step="1" value="3" />
          </div>
          <div class="field">
            <label for="sim-baths">Bathrooms: <span id="sim-baths-val">2.5</span></label>
            <input type="range" id="sim-baths" min="1" max="5" step="0.5" value="2.5" />
          </div>
          <div class="field">
            <label for="sim-age">Property Age: <span id="sim-age-val">15</span> yrs</label>
            <input type="range" id="sim-age" min="0" max="95" step="1" value="15" />
          </div>
          <div class="field">
            <label for="sim-amen">Amenities Score: <span id="sim-amen-val">6.5</span>/10</label>
            <input type="range" id="sim-amen" min="1" max="10" step="0.5" value="6.5" />
          </div>
          <div class="field">
            <label for="sim-k">Neighbors (k = <span id="sim-k-val">5</span>)</label>
            <input type="range" id="sim-k" min="3" max="15" step="1" value="5" />
          </div>
          <div class="field">
            <button class="btn-primary" id="run-sim-btn">Encode &amp; Value Property</button>
          </div>
        </div>
      </div>

      <div class="val-grid" id="query-summary"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <h2>Top-K Comparable Properties (16-D Embedding Space)</h2>
          <span class="card-sub" id="comp-count-sub">Sorted by Euclidean distance in 16-D bottleneck</span>
        </div>
        <div style="overflow-x:auto;">
          <table>
            <thead>
              <tr>
                <th>Rank</th><th>ID</th><th>Neighborhood</th><th>Type</th><th>Cond</th>
                <th>SqFt</th><th>Bd/Ba</th><th>Sale Price</th><th>₹/SqFt</th><th>16-D Dist</th>
              </tr>
            </thead>
            <tbody id="comps-tbody"></tbody>
          </table>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Query vs. Comparables Profile</h2>
          <span class="card-sub">Visual comparison of valuation spread &amp; physical parity</span>
        </div>
        <div id="comp-chart-wrap"></div>
      </div>
    </div>
  </section>

  <!-- TAB 2: BENCHMARKS & 5-PHASE PIPELINE -->
  <section id="tab-benchmarks" class="panel">
    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <h2>Valuation Error (RMSE ₹) by Engine</h2>
          <span class="card-sub">Lower is better &bull; 16-D Deep Embeddings cut RMSE by ~60%</span>
        </div>
        <div id="rmse-chart"></div>
      </div>
      <div class="card">
        <div class="card-head">
          <h2>Query Latency Comparison (ms/query)</h2>
          <div class="seg-control">
            <button class="seg-btn active" id="lat-single-btn">Single-Query</button>
            <button class="seg-btn" id="lat-batch-btn">Batch Amortized</button>
          </div>
        </div>
        <div id="latency-chart"></div>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>Complete Model Benchmark Matrix (k = 5)</h2>
        <span class="card-sub">Evaluated on 9,525 held-out transactions (Spark LSH batch = 1,500 queries)</span>
      </div>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Model / Search Engine</th><th>Dim</th><th>RMSE (₹)</th><th>MAE (₹)</th>
              <th>R&sup2;</th><th>Single-Query</th><th>Single P95</th><th>Batch / Query</th>
            </tr>
          </thead>
          <tbody id="bench-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-head">
        <h2>Interactive 5-Phase Architecture Explorer</h2>
        <span class="card-sub">Click any phase below to inspect its design, transformations, and verified telemetry</span>
      </div>
      <div class="stepper" id="phase-stepper"></div>
      <div class="step-detail" id="phase-detail"></div>
    </div>
  </section>

  <!-- TAB 3: STAR SCHEMA & MARKET EXPLORER -->
  <section id="tab-market" class="panel">
    <div class="card">
      <div class="card-head">
        <h2>Star Schema Data Warehouse Topology (real_estate_dw)</h2>
        <span class="card-sub">Apache Hive / Spark SQL Snappy Parquet tables</span>
      </div>
      <div class="erd-grid" id="erd-grid"></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div class="card-head">
          <h2>Neighborhood Price / SqFt Breakdown</h2>
          <select id="market-city-select" style="width:auto; min-width:170px;"></select>
        </div>
        <div id="market-chart"></div>
      </div>

      <div class="card">
        <div class="card-head">
          <h2>Micro-Market OLAP Explorer (Click Headers to Sort)</h2>
          <span class="card-sub" id="market-count-sub">40 neighborhoods</span>
        </div>
        <div style="overflow-x:auto; max-height:430px;">
          <table>
            <thead>
              <tr>
                <th class="sortable" data-sort="city">City</th>
                <th class="sortable" data-sort="neighborhood">Neighborhood</th>
                <th class="sortable" data-sort="transactions">Txns</th>
                <th class="sortable" data-sort="median_price">Median Price</th>
                <th class="sortable" data-sort="median_ppsf">₹/SqFt</th>
                <th class="sortable" data-sort="school_rating">School</th>
              </tr>
            </thead>
            <tbody id="market-tbody"></tbody>
          </table>
        </div>
      </div>
    </div>
  </section>
</main>

<script>
const fmtMoney = (v) => "\u20b9" + Number(v).toLocaleString("en-IN", { maximumFractionDigits: 0 });
let state = {
  overview: null,
  properties: [],
  activeResult: null,
  mode: "lookup",
  latencyMode: "single",
  marketSort: { key: "median_price", dir: -1 },
};

const themeBtn = document.getElementById("theme-toggle");
themeBtn.addEventListener("click", () => {
  const html = document.documentElement;
  const next = html.getAttribute("data-theme") === "light" ? "dark" : "light";
  html.setAttribute("data-theme", next);
  themeBtn.textContent = next === "light" ? "Dark Theme" : "Light Theme";
});

document.querySelectorAll(".tab-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
  });
});

document.getElementById("mode-lookup-btn").addEventListener("click", () => {
  state.mode = "lookup";
  document.getElementById("mode-lookup-btn").classList.add("active");
  document.getElementById("mode-sim-btn").classList.remove("active");
  document.getElementById("lookup-controls").style.display = "";
  document.getElementById("sim-controls").style.display = "none";
  const propId = document.getElementById("prop-select").value;
  if (propId) runQuery(propId);
});

document.getElementById("mode-sim-btn").addEventListener("click", () => {
  state.mode = "sim";
  document.getElementById("mode-sim-btn").classList.add("active");
  document.getElementById("mode-lookup-btn").classList.remove("active");
  document.getElementById("lookup-controls").style.display = "none";
  document.getElementById("sim-controls").style.display = "";
  runSimulation();
});

function renderHorizontalBars(containerId, items, valueKey, formatFn, colorFn) {
  const maxVal = Math.max(...items.map((d) => d[valueKey]), 1e-6);
  const rows = items.map((d) => {
    const w = Math.max(4, (d[valueKey] / maxVal) * 100);
    const fill = colorFn ? colorFn(d) : "var(--brand-bright)";
    return `
      <div style="margin-bottom:11px;">
        <div style="display:flex;justify-content:space-between;font-size:0.81rem;margin-bottom:4px;">
          <span style="font-weight:600;color:var(--text-2);">${d.label}</span>
          <span style="font-weight:700;color:var(--text);">${formatFn(d[valueKey])}</span>
        </div>
        <div style="height:10px;background:var(--surface-subtle);border:1px solid var(--border);border-radius:6px;overflow:hidden;">
          <div style="height:100%;width:${w.toFixed(1)}%;background:${fill};border-radius:5px;"></div>
        </div>
      </div>`;
  }).join("");
  document.getElementById(containerId).innerHTML = rows;
}

async function loadOverview() {
  const res = await fetch("/api/overview");
  const data = await res.json();
  state.overview = data;

  const faissRow = data.p4.benchmarks.find((b) => b.model.includes("FAISS"));
  const rawRow = data.p4.benchmarks.find((b) => b.model.includes("Raw"));
  const kpis = [
    { label: "Warehouse Records", value: data.p1.table_counts.Fact_Property_Transactions.toLocaleString(), sub: `${data.p2.outliers_removed.toLocaleString()} IQR outliers removed` },
    { label: "Autoencoder Bottleneck", value: `${data.p3.input_dim}D \u2192 ${data.p3.embedding_dim}D`, sub: `${data.p3.compression_ratio}x | Recon R\u00b2 ${data.p3.test_reconstruction_r2}` },
    { label: "16-D Valuation R\u00b2", value: faissRow.r2.toFixed(4), sub: `vs Raw ${rawRow.r2.toFixed(4)} (+${((faissRow.r2 - rawRow.r2) * 100).toFixed(1)} pts)` },
    { label: "FAISS Query Latency", value: `${faissRow.single_query_latency_ms} ms`, sub: `${(rawRow.single_query_latency_ms / faissRow.single_query_latency_ms).toFixed(0)}x faster than raw KNN` }
  ];
  document.getElementById("kpi-grid").innerHTML = kpis.map((k) =>
    `<div class="kpi"><div class="label">${k.label}</div><div class="value">${k.value}</div><div class="sub">${k.sub}</div></div>`
  ).join("");

  const fillSelect = (id, opts, allLabel) => {
    document.getElementById(id).innerHTML =
      (allLabel ? `<option value="ALL">${allLabel}</option>` : "") +
      opts.map((o) => `<option value="${o}">${o}</option>`).join("");
  };
  fillSelect("city-filter", data.cities, `All Metros (${data.cities.length})`);
  fillSelect("type-filter", data.property_types, "All Property Types");
  fillSelect("cond-filter", data.condition_grades, "All Conditions");
  updateNbFilter("city-filter", "nb-filter", true);

  fillSelect("sim-city", data.cities, null);
  fillSelect("sim-type", data.property_types, null);
  fillSelect("sim-cond", data.condition_grades, null);
  updateNbFilter("sim-city", "sim-nb", false);

  fillSelect("market-city-select", data.cities, "All Metros (Top 12)");

  document.getElementById("bench-tbody").innerHTML = data.p4.benchmarks.map((b) => `
    <tr>
      <td><strong>${b.model}</strong></td><td>${b.feature_dim}</td>
      <td>${fmtMoney(b.rmse)}</td><td>${fmtMoney(b.mae)}</td><td>${b.r2.toFixed(4)}</td>
      <td>${b.single_query_latency_ms.toFixed(3)} ms</td>
      <td>${b.single_query_p95_ms.toFixed(3)} ms</td>
      <td>${b.batch_latency_ms_per_query.toFixed(4)} ms</td>
    </tr>`
  ).join("");

  renderHorizontalBars(
    "rmse-chart",
    data.p4.benchmarks.map((b) => ({ label: b.model, val: b.rmse })),
    "val",
    (v) => fmtMoney(v),
    (d) => d.label.includes("Raw") ? "#b45309" : (d.label.includes("FAISS") ? "#047857" : "#2563eb")
  );
  renderLatencyChart();
  renderPhaseStepper(data);
  renderErd(data);
  renderMarketExplorer();
}

function renderLatencyChart() {
  const bms = state.overview.p4.benchmarks;
  const key = state.latencyMode === "single" ? "single_query_latency_ms" : "batch_latency_ms_per_query";
  renderHorizontalBars(
    "latency-chart",
    bms.map((b) => ({ label: b.model, val: b[key] })),
    "val",
    (v) => `${v.toFixed(3)} ms`,
    (d) => d.label.includes("FAISS") ? "#047857" : (d.label.includes("PySpark") ? "#64748b" : "#2563eb")
  );
}

document.getElementById("lat-single-btn").addEventListener("click", () => {
  state.latencyMode = "single";
  document.getElementById("lat-single-btn").classList.add("active");
  document.getElementById("lat-batch-btn").classList.remove("active");
  renderLatencyChart();
});
document.getElementById("lat-batch-btn").addEventListener("click", () => {
  state.latencyMode = "batch";
  document.getElementById("lat-batch-btn").classList.add("active");
  document.getElementById("lat-single-btn").classList.remove("active");
  renderLatencyChart();
});

function renderPhaseStepper(data) {
  const phases = [
    {
      num: "Phase 1", title: "Star Schema DW",
      body: `<strong>SQL DDL + Synthetic Generator:</strong> Populated <code>real_estate_dw</code> with <strong>${data.p1.table_counts.Fact_Property_Transactions.toLocaleString()}</strong> fact rows linked to <code>Dim_Property</code> (50,000), <code>Dim_Location</code> (40 micro-markets across 5 metros), and <code>Dim_Date</code> (1,826 days).`
    },
    {
      num: "Phase 2", title: "PySpark Big Data ETL",
      body: `<strong>Distributed Cleaning &amp; Scaling:</strong> Repaired <strong>${data.p2.null_sqft_repaired.toLocaleString()}</strong> sqft nulls (median Imputer) and <strong>${data.p2.null_condition_repaired.toLocaleString()}</strong> condition nulls, removed <strong>${data.p2.outliers_removed.toLocaleString()}</strong> IQR outliers, applied OHE + TF-IDF + <code>StandardScaler</code> in <strong>${data.p2.etl_time_sec}s</strong> &rarr; <strong>${data.p2.raw_feature_dim}-D</strong> feature space.`
    },
    {
      num: "Phase 3", title: "PyTorch Autoencoder",
      body: `<strong>Deep Manifold Compression:</strong> Symmetric Tabular Autoencoder (<code>${data.p3.input_dim}D &rarr; 128 &rarr; 64 &rarr; 16D &rarr; 64 &rarr; 128 &rarr; ${data.p3.input_dim}D</code>) trained for ${data.p3.epochs} epochs in <strong>${data.p3.train_time_sec}s</strong>. Achieved <strong>${data.p3.compression_ratio}x</strong> compression with Val Reconstruction R&sup2; = <strong>${data.p3.test_reconstruction_r2}</strong>.`
    },
    {
      num: "Phase 4", title: "Spark LSH & FAISS",
      body: `<strong>Distributed &amp; Online ANN Search:</strong> Evaluated <code>BucketedRandomProjectionLSH</code> (batch amortized <strong>7.66 ms/query</strong>, R&sup2; 0.9433) and <code>FAISS IndexIVFFlat</code> (<strong>0.090 ms</strong> single-query latency, R&sup2; <strong>0.9563</strong>) against exact Scikit-Learn KNN.`
    },
    {
      num: "Phase 5", title: "Evaluation & Governance",
      body: `<strong>Executive Reporting &amp; Studio:</strong> Exported reproducible metrics to <code>reports/evaluation_summary.md</code> and mounted this live studio for interactive AVM valuation, What-If simulation, and Star Schema OLAP slicing.`
    }
  ];
  const stepper = document.getElementById("phase-stepper");
  const detail = document.getElementById("phase-detail");
  stepper.innerHTML = phases.map((p, idx) =>
    `<button class="step-card ${idx === 0 ? "active" : ""}" data-idx="${idx}"><div class="s-num">${p.num}</div><div class="s-title">${p.title}</div></button>`
  ).join("");
  detail.innerHTML = phases[0].body;
  stepper.querySelectorAll(".step-card").forEach((btn) => {
    btn.addEventListener("click", () => {
      stepper.querySelectorAll(".step-card").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      detail.innerHTML = phases[Number(btn.dataset.idx)].body;
    });
  });
}

function renderErd(data) {
  const tables = [
    { name: "Fact_Property_Transactions", rows: data.p1.table_counts.Fact_Property_Transactions, fact: true, cols: ["PK transaction_id (STRING)", "FK property_id (STRING)", "FK location_id (INT)", "FK date_id (INT)", "sale_price (DOUBLE)", "price_per_sqft (DOUBLE)"] },
    { name: "Dim_Property", rows: data.p1.table_counts.Dim_Property, fact: false, cols: ["PK property_id (STRING)", "property_type, condition_grade", "sqft, lot_size_sqft, bedrooms", "bathrooms, property_age", "amenities_list, amenities_score", "neighborhood_description (TEXT)"] },
    { name: "Dim_Location", rows: data.p1.table_counts.Dim_Location, fact: false, cols: ["PK location_id (INT)", "city, neighborhood, zip_code", "latitude, longitude (DOUBLE)", "school_rating, transit_score", "walk_score, crime_index"] },
    { name: "Dim_Date", rows: data.p1.table_counts.Dim_Date, fact: false, cols: ["PK date_id (INT)", "full_date (DATE)", "year, quarter, month", "day_of_week, is_weekend", "season (STRING)"] },
  ];
  document.getElementById("erd-grid").innerHTML = tables.map((t) => `
    <div class="erd-table ${t.fact ? "fact" : ""}">
      <div class="erd-head"><span>${t.name}</span><span>${t.rows.toLocaleString()} rows</span></div>
      <div class="erd-body">${t.cols.map((c) => `<div>${c}</div>`).join("")}</div>
    </div>`
  ).join("");
}

function updateNbFilter(citySelId, nbSelId, includeAll) {
  const city = document.getElementById(citySelId).value;
  const nbs = city === "ALL"
    ? Object.values(state.overview.neighborhoods_by_city).flat().sort()
    : (state.overview.neighborhoods_by_city[city] || []);
  document.getElementById(nbSelId).innerHTML =
    (includeAll ? `<option value="ALL">All Neighborhoods</option>` : "") +
    nbs.map((n) => `<option value="${n}">${n}</option>`).join("");
}

async function loadProperties(selectFirst = true) {
  const city = document.getElementById("city-filter").value;
  const nb = document.getElementById("nb-filter").value;
  const ptype = document.getElementById("type-filter").value;
  const cond = document.getElementById("cond-filter").value;
  const search = document.getElementById("search-input").value;
  const qs = new URLSearchParams({ city, neighborhood: nb, type: ptype, condition: cond, search });
  const res = await fetch("/api/properties?" + qs.toString());
  const rows = await res.json();
  state.properties = rows;
  const sel = document.getElementById("prop-select");
  if (!rows.length) {
    sel.innerHTML = `<option value="">No matching test properties</option>`;
    return;
  }
  sel.innerHTML = rows.map((r) =>
    `<option value="${r.property_id}">${r.property_id} | ${r.city} - ${r.neighborhood} | ${r.property_type} | ${Math.round(r.sqft)} sqft (${fmtMoney(r.sale_price)})</option>`
  ).join("");
  if (selectFirst) await runQuery(rows[0].property_id);
}

async function runQuery(propertyId) {
  const k = document.getElementById("k-slider").value;
  const w = document.getElementById("weight-select").value;
  const res = await fetch(`/api/query?property_id=${encodeURIComponent(propertyId)}&k=${k}&weighting=${w}`);
  if (!res.ok) return;
  const data = await res.json();
  renderResult(data);
}

async function runSimulation() {
  const payload = {
    city: document.getElementById("sim-city").value,
    neighborhood: document.getElementById("sim-nb").value,
    property_type: document.getElementById("sim-type").value,
    condition_grade: document.getElementById("sim-cond").value,
    sqft: Number(document.getElementById("sim-sqft").value),
    bedrooms: Number(document.getElementById("sim-beds").value),
    bathrooms: Number(document.getElementById("sim-baths").value),
    property_age: Number(document.getElementById("sim-age").value),
    amenities_score: Number(document.getElementById("sim-amen").value),
    k: Number(document.getElementById("sim-k").value),
    weighting: "distance",
  };
  const res = await fetch("/api/simulate", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  renderResult(data);
}

function renderResult(data) {
  state.activeResult = data;
  const q = data.query;
  const comps = data.comparables;
  const isSim = data.mode === "custom_simulation";
  const errBadge = q.pct_error !== null
    ? `<span class="badge ${q.pct_error <= 8 ? "badge-good" : "badge-warn"}">${q.pct_error}% error</span>`
    : `<span class="badge badge-good">Live PyTorch + FAISS</span>`;

  document.getElementById("query-summary").innerHTML = [
    {
      cls: "",
      lbl: isSim ? "Simulated Configuration" : "Selected Test Listing",
      num: `${q.property_id} &bull; ${q.city}`,
      sub: `${q.neighborhood} &bull; ${q.property_type} (${q.condition_grade})`
    },
    {
      cls: "",
      lbl: "Physical Attributes",
      num: `${Number(q.sqft).toLocaleString()} sqft`,
      sub: `${q.bedrooms} bd / ${q.bathrooms} ba &bull; ${q.property_age} yrs &bull; Amen ${q.amenities_score}/10`
    },
    {
      cls: "",
      lbl: isSim ? "Comp Spread (\u00b11\u03c3)" : "Actual Closed Price",
      num: isSim ? `\u00b1${fmtMoney(q.confidence_band)}` : fmtMoney(q.actual_sale_price),
      sub: isSim ? `Across top-${q.k} nearest comps` : `Est. \u20b9/sqft: \u20b9${Math.round(q.actual_sale_price / q.sqft).toLocaleString("en-IN")}`
    },
    {
      cls: "highlight",
      lbl: `16-D Predicted Valuation (k=${q.k})`,
      num: fmtMoney(q.predicted_price),
      sub: `${errBadge} &bull; \u20b9${Math.round(q.predicted_ppsf).toLocaleString("en-IN")}/sqft &bull; ${q.latency_ms} ms`
    }
  ].map((b) => `<div class="val-box ${b.cls}"><div class="lbl">${b.lbl}</div><div class="num">${b.num}</div><div class="sub">${b.sub}</div></div>`).join("");

  document.getElementById("comp-count-sub").textContent = `Top-${q.k} neighbors (${q.weighting} weighting) retrieved in ${q.latency_ms} ms`;
  document.getElementById("comps-tbody").innerHTML = comps.map((c) => `
    <tr>
      <td><strong>#${c.rank}</strong></td>
      <td><code>${c.property_id}</code></td>
      <td>${c.neighborhood}</td>
      <td>${c.property_type}</td>
      <td>${c.condition_grade}</td>
      <td>${Number(c.sqft).toLocaleString()}</td>
      <td>${c.bedrooms}/${c.bathrooms}</td>
      <td><strong>${fmtMoney(c.sale_price)}</strong></td>
      <td>\u20b9${Math.round(c.price_per_sqft).toLocaleString("en-IN")}</td>
      <td>${c.l2_distance.toFixed(4)}</td>
    </tr>`
  ).join("");

  const avgSqft = comps.reduce((s, c) => s + c.sqft, 0) / comps.length;
  const avgAge = comps.reduce((s, c) => s + c.property_age, 0) / comps.length;
  const avgAmen = comps.reduce((s, c) => s + c.amenities_score, 0) / comps.length;
  const priceItems = [
    { label: `Predicted Valuation (k=${q.k})`, val: q.predicted_price, highlight: true },
    ...(q.actual_sale_price ? [{ label: "Actual Sale Price", val: q.actual_sale_price, actual: true }] : []),
    ...comps.map((c) => ({ label: `#${c.rank} ${c.property_id} (${Math.round(c.sqft)} sqft)`, val: c.sale_price }))
  ];
  renderHorizontalBars(
    "comp-chart-wrap",
    priceItems,
    "val",
    (v) => fmtMoney(v),
    (d) => d.highlight ? "#2563eb" : (d.actual ? "#047857" : "#94a3b8")
  );
  document.getElementById("comp-chart-wrap").insertAdjacentHTML("beforeend", `
    <div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--border);display:grid;grid-template-columns:repeat(3,1fr);gap:10px;font-size:0.8rem;">
      <div><span style="color:var(--muted);">SqFt Parity:</span> <strong>${Math.round(q.sqft)}</strong> vs avg <strong>${Math.round(avgSqft)}</strong></div>
      <div><span style="color:var(--muted);">Age Parity:</span> <strong>${Math.round(q.property_age)}y</strong> vs avg <strong>${Math.round(avgAge)}y</strong></div>
      <div><span style="color:var(--muted);">Amenities:</span> <strong>${q.amenities_score}</strong> vs avg <strong>${avgAmen.toFixed(1)}</strong></div>
    </div>`);
}

function renderMarketExplorer() {
  const city = document.getElementById("market-city-select").value;
  const rows = state.overview.market_summary
    .filter((m) => city === "ALL" || m.city === city)
    .slice()
    .sort((a, b) => {
      const k = state.marketSort.key;
      if (typeof a[k] === "string") return a[k].localeCompare(b[k]) * state.marketSort.dir;
      return (a[k] - b[k]) * state.marketSort.dir;
    });

  document.getElementById("market-count-sub").textContent = `${rows.length} neighborhoods shown`;
  document.getElementById("market-tbody").innerHTML = rows.map((m) => `
    <tr>
      <td>${m.city}</td><td><strong>${m.neighborhood}</strong></td>
      <td>${m.transactions.toLocaleString()}</td>
      <td>${fmtMoney(m.median_price)}</td>
      <td>\u20b9${Math.round(m.median_ppsf).toLocaleString("en-IN")}</td>
      <td>${Number(m.school_rating).toFixed(1)}/10</td>
    </tr>`
  ).join("");

  const chartRows = (city === "ALL" ? rows.slice(0, 12) : rows)
    .map((m) => ({ label: `${m.neighborhood} (${m.city})`, val: m.median_ppsf }));
  renderHorizontalBars("market-chart", chartRows, "val", (v) => `\u20b9${Math.round(v).toLocaleString("en-IN")}/sqft`, () => "#1e3a8a");
}

document.getElementById("city-filter").addEventListener("change", () => {
  updateNbFilter("city-filter", "nb-filter", true);
  loadProperties(true);
});
["nb-filter", "type-filter", "cond-filter"].forEach((id) =>
  document.getElementById(id).addEventListener("change", () => loadProperties(true))
);
document.getElementById("search-input").addEventListener("input", () => loadProperties(true));
document.getElementById("prop-select").addEventListener("change", (e) => runQuery(e.target.value));
document.getElementById("k-slider").addEventListener("input", (e) => {
  document.getElementById("k-val").textContent = e.target.value;
  runQuery(document.getElementById("prop-select").value);
});
document.getElementById("weight-select").addEventListener("change", () =>
  runQuery(document.getElementById("prop-select").value)
);
document.getElementById("random-btn").addEventListener("click", () => {
  if (!state.properties.length) return;
  const pick = state.properties[Math.floor(Math.random() * state.properties.length)];
  document.getElementById("prop-select").value = pick.property_id;
  runQuery(pick.property_id);
});

document.getElementById("sim-city").addEventListener("change", () => updateNbFilter("sim-city", "sim-nb", false));
[
  ["sim-sqft", "sim-sqft-val", (v) => Number(v).toLocaleString()],
  ["sim-beds", "sim-beds-val", (v) => v],
  ["sim-baths", "sim-baths-val", (v) => v],
  ["sim-age", "sim-age-val", (v) => v],
  ["sim-amen", "sim-amen-val", (v) => v],
  ["sim-k", "sim-k-val", (v) => v],
].forEach(([id, lblId, fmt]) => {
  document.getElementById(id).addEventListener("input", (e) => {
    document.getElementById(lblId).textContent = fmt(e.target.value);
  });
});
document.getElementById("run-sim-btn").addEventListener("click", runSimulation);

document.getElementById("market-city-select").addEventListener("change", renderMarketExplorer);
document.querySelectorAll("th.sortable").forEach((th) => {
  th.addEventListener("click", () => {
    const k = th.dataset.sort;
    if (state.marketSort.key === k) state.marketSort.dir *= -1;
    else state.marketSort = { key: k, dir: -1 };
    renderMarketExplorer();
  });
});

document.getElementById("export-csv-btn").addEventListener("click", () => {
  if (!state.activeResult) return;
  const q = state.activeResult.query;
  const header = ["role","property_id","city","neighborhood","property_type","condition_grade","sqft","bedrooms","bathrooms","sale_price","l2_distance"];
  const rows = [
    ["QUERY", q.property_id, q.city, q.neighborhood, q.property_type, q.condition_grade, q.sqft, q.bedrooms, q.bathrooms, q.predicted_price, 0],
    ...state.activeResult.comparables.map((c) => ["COMP_" + c.rank, c.property_id, c.city, c.neighborhood, c.property_type, c.condition_grade, c.sqft, c.bedrooms, c.bathrooms, c.sale_price, c.l2_distance])
  ];
  const csv = [header.join(","), ...rows.map((r) => r.join(","))].join("\\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob);
  a.download = `${q.property_id}_comparables.csv`;
  a.click();
});

(async () => {
  await loadOverview();
  await loadProperties(true);
})();
</script>
</body>
</html>
"""


def make_handler(engine: RealEstateSearchEngine):
    class DashboardHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: object, status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/":
                body = HTML_PAGE.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if parsed.path == "/api/overview":
                self._send_json({
                    "p1": engine.p1,
                    "p2": engine.p2,
                    "p3": engine.p3,
                    "p4": engine.p4,
                    "cities": engine.cities,
                    "neighborhoods_by_city": engine.neighborhoods_by_city,
                    "property_types": engine.property_types,
                    "condition_grades": engine.condition_grades,
                    "market_summary": engine.market_summary,
                })
                return

            if parsed.path == "/api/properties":
                qs = parse_qs(parsed.query)
                self._send_json(
                    engine.list_test_properties(
                        city=qs.get("city", [None])[0],
                        neighborhood=qs.get("neighborhood", [None])[0],
                        property_type=qs.get("type", [None])[0],
                        condition=qs.get("condition", [None])[0],
                        search=qs.get("search", [None])[0],
                    )
                )
                return

            if parsed.path == "/api/query":
                qs = parse_qs(parsed.query)
                prop_id = qs.get("property_id", [""])[0]
                k = int(qs.get("k", [str(KNN_K)])[0])
                weighting = qs.get("weighting", ["distance"])[0]
                result = engine.query_property(prop_id, k=k, weighting=weighting)
                if result is None:
                    self._send_json({"error": "Property not found"}, status=HTTPStatus.NOT_FOUND)
                else:
                    self._send_json(result)
                return

            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path == "/api/simulate":
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length)
                params = json.loads(raw.decode("utf-8"))
                self._send_json(engine.simulate_custom_property(params))
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def log_message(self, format: str, *args) -> None:
            return

    return DashboardHandler


def main() -> None:
    print("Initializing PropTech Valuation Studio (PyTorch + FAISS 16-D)...", flush=True)
    engine = RealEstateSearchEngine()
    server = ThreadingHTTPServer((HOST, PORT), make_handler(engine))
    print(f"Dashboard running at http://{HOST}:{PORT}/", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
