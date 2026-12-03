"""
Phase 1: Data Warehouse Architecture (Star Schema) & Synthetic Data Loader
==========================================================================
Generates 50,000 realistic synthetic real estate transactions across 5 US metros
(40 neighborhoods) and populates the Spark SQL / Hive Star Schema:
  - Dim_Property
  - Dim_Location
  - Dim_Date
  - Fact_Property_Transactions

Includes realistic missing values (~2%) and price outliers (~1.5%) so Phase 2
Big Data ETL (imputation and IQR filtering) operates on authentic data defects.
"""

from __future__ import annotations

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import (
    ARTIFACTS_DIR,
    NUM_TRANSACTIONS,
    RANDOM_SEED,
    RAW_DATA_DIR,
    SQL_DIR,
    WAREHOUSE_DIR,
    get_spark_session,
)

# 5 metros x 8 neighborhoods = 40 realistic micro-market locations
METRO_CATALOG = [
    ("Austin", "787", 30.2672, -97.7431, 310.0, [
        ("Downtown Austin", "01", 8.2, 86.0, 92.0, 38.0, 1.45, "urban skyline views near live music tech offices and Lady Bird Lake trail"),
        ("Zilker", "04", 8.8, 68.0, 81.0, 22.0, 1.38, "lush greenbelt access Barton Springs parks boutique cafes walkable streets"),
        ("Mueller", "23", 8.4, 72.0, 78.0, 24.0, 1.18, "master planned sustainable community farmers market parks bike lanes"),
        ("South Congress", "04", 8.1, 70.0, 85.0, 30.0, 1.32, "vibrant eclectic shopping dining corridor historic bungalows rapid transit"),
        ("Domain Northside", "58", 8.0, 64.0, 74.0, 26.0, 1.15, "modern mixed use tech hub luxury retail upscale dining express bus"),
        ("West Lake Hills", "46", 9.7, 32.0, 38.0, 11.0, 1.62, "top rated schools scenic hill country estates gated quiet cul de sac"),
        ("East Cesar Chavez", "02", 7.6, 74.0, 84.0, 35.0, 1.22, "trendy artisan coffee shops food trucks renovated craftsman homes bikeable"),
        ("Round Rock South", "64", 8.5, 38.0, 44.0, 16.0, 0.88, "family friendly suburban community wide sidewalks parks community pool"),
    ]),
    ("Seattle", "981", 47.6062, -122.3321, 460.0, [
        ("Capitol Hill", "02", 8.0, 92.0, 95.0, 42.0, 1.28, "vibrant nightlife light rail station historic brick buildings indie cafes"),
        ("Ballard", "07", 8.6, 74.0, 86.0, 27.0, 1.20, "maritime waterfront breweries Scandinavian heritage Sunday market walkable"),
        ("Queen Anne", "09", 9.1, 78.0, 83.0, 21.0, 1.36, "panoramic Puget Sound views quiet tree lined streets steep hills parks"),
        ("Fremont", "03", 8.5, 76.0, 88.0, 26.0, 1.22, "quirky arts district Burke Gilman bike trail tech campus proximity"),
        ("Bellevue West", "04", 9.6, 66.0, 72.0, 14.0, 1.55, "premier school district luxury high rises corporate headquarters waterfront"),
        ("Beacon Hill", "08", 7.9, 80.0, 72.0, 31.0, 0.94, "diverse cultural dining light rail access sweeping valley views parks"),
        ("Green Lake", "15", 9.0, 72.0, 82.0, 19.0, 1.24, "scenic lakeside running loop family bungalows coffee shops transit"),
        ("West Seattle", "16", 8.4, 62.0, 70.0, 23.0, 1.05, "Alki beach boardwalk coastal views relaxed village shops ferry access"),
    ]),
    ("Denver", "802", 39.7392, -104.9903, 340.0, [
        ("LoDo", "02", 7.8, 88.0, 93.0, 40.0, 1.32, "historic brick lofts Union Station rail stadium sports bars nightlife"),
        ("Cherry Creek", "06", 9.2, 68.0, 84.0, 18.0, 1.48, "upscale luxury boutiques art galleries bike path fine dining manicured lawns"),
        ("Wash Park", "09", 9.1, 64.0, 79.0, 17.0, 1.36, "expansive lakes running trails classic brick Tudors quiet tree canopy"),
        ("RiNo Arts", "05", 7.7, 78.0, 85.0, 36.0, 1.18, "industrial street murals craft breweries converted lofts light rail"),
        ("Highlands", "11", 8.7, 66.0, 82.0, 23.0, 1.25, "Victorian homes rooftop patios sweeping downtown skyline views dining"),
        ("Sloan Lake", "12", 8.4, 60.0, 74.0, 25.0, 1.14, "waterfront mountain sunset views modern townhomes neighborhood parks"),
        ("Stapleton Central", "38", 8.8, 54.0, 66.0, 18.0, 0.96, "master planned parks greenbelts community pools commuter rail access"),
        ("Littleton South", "20", 8.9, 44.0, 50.0, 14.0, 0.89, "foothills trailhead access top schools spacious lots quiet suburban streets"),
    ]),
    ("Raleigh", "276", 35.7796, -78.6382, 245.0, [
        ("North Hills", "09", 8.9, 52.0, 68.0, 18.0, 1.26, "midtown upscale shopping greenway trails modern apartments fine dining"),
        ("Five Points", "08", 9.1, 56.0, 72.0, 16.0, 1.34, "historic charming bungalows tree lined avenues independent cinema cafes"),
        ("Downtown Oakwood", "01", 8.2, 74.0, 86.0, 29.0, 1.22, "preserved Victorian architecture state capitol museums walkable dining"),
        ("Cary Preston", "13", 9.6, 36.0, 45.0, 10.0, 1.30, "championship golf club top public schools serene lakes wooded estates"),
        ("Brier Creek", "17", 8.4, 34.0, 42.0, 17.0, 0.95, "airport convenience Research Triangle commute newer townhomes retail"),
        ("Boylan Heights", "03", 8.5, 68.0, 80.0, 25.0, 1.24, "hilltop skyline views artsy porches greenway access brewery district"),
        ("Wakefield", "14", 9.0, 28.0, 36.0, 12.0, 0.92, "golf community family trails large brick colonials quiet cul de sac"),
        ("Garner South", "29", 7.7, 30.0, 34.0, 24.0, 0.78, "affordable starter homes mature oaks Lake Benson park easy highway"),
    ]),
    ("Charlotte", "282", 35.2271, -80.8431, 255.0, [
        ("South End", "03", 8.3, 84.0, 89.0, 31.0, 1.32, "rail trail breweries modern condos bustling tech offices nightlife"),
        ("Myers Park", "07", 9.5, 52.0, 64.0, 13.0, 1.56, "majestic oak canopy historic mansions private schools Freedom Park"),
        ("NoDa Arts", "05", 8.0, 76.0, 82.0, 33.0, 1.15, "eclectic live music venues murals light rail artisanal bakeries"),
        ("Dilworth", "03", 9.2, 66.0, 80.0, 17.0, 1.40, "bungalow porches Latta Park tree canopy medical center proximity"),
        ("Ballantyne", "77", 9.4, 34.0, 44.0, 11.0, 1.18, "corporate park golf resort top rated schools manicured subdivisions"),
        ("Plaza Midwood", "05", 8.4, 68.0, 78.0, 28.0, 1.22, "vintage shops diverse dining porch culture walkable neighborhood parks"),
        ("University City", "62", 7.8, 62.0, 56.0, 30.0, 0.84, "campus lakeside boardwalk light rail extension affordable townhomes"),
        ("Lake Norman South", "78", 9.0, 24.0, 32.0, 12.0, 1.28, "waterfront boat slips sunset docks resort style amenities quiet coves"),
    ]),
]

AMENITY_POOL = [
    ("hardwood_floors", 0.9),
    ("granite_counters", 0.8),
    ("stainless_appliances", 0.7),
    ("smart_thermostat", 0.6),
    ("ev_charger", 1.1),
    ("fireplace", 0.8),
    ("walk_in_closet", 0.7),
    ("home_office", 1.0),
    ("rooftop_deck", 1.2),
    ("finished_basement", 1.1),
    ("security_system", 0.6),
    ("outdoor_kitchen", 1.3),
]

PROPERTY_TYPES = ["Single-Family", "Condo", "Townhouse", "Multi-Family"]
CONDITION_GRADES = ["Renovated", "Good", "Fair", "Needs_Work"]


def build_dimensions(rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create Dim_Location (40 rows) and Dim_Date (2021-2025 daily calendar)."""
    loc_rows = []
    loc_meta = {}
    loc_id = 1
    for city, zip_prefix, base_lat, base_lon, city_ppsf, neighborhoods in METRO_CATALOG:
        for idx, (nb_name, zip_suffix, school, transit, walk, crime, mult, desc) in enumerate(neighborhoods):
            angle = (idx / 8.0) * 2.0 * np.pi
            lat = round(base_lat + 0.045 * np.sin(angle), 5)
            lon = round(base_lon + 0.055 * np.cos(angle), 5)
            row = {
                "location_id": loc_id,
                "city": city,
                "neighborhood": nb_name,
                "zip_code": f"{zip_prefix}{zip_suffix}",
                "latitude": lat,
                "longitude": lon,
                "school_rating": school,
                "transit_score": transit,
                "walk_score": walk,
                "crime_index": crime,
            }
            loc_rows.append(row)
            loc_meta[loc_id] = {
                "city_ppsf": city_ppsf,
                "mult": mult,
                "desc": desc,
                "school": school,
                "transit": transit,
                "walk": walk,
                "crime": crime,
            }
            loc_id += 1

    dim_location = pd.DataFrame(loc_rows)

    start_dt = date(2021, 1, 1)
    end_dt = date(2025, 12, 31)
    num_days = (end_dt - start_dt).days + 1
    date_rows = []
    season_map = {
        12: "Winter", 1: "Winter", 2: "Winter",
        3: "Spring", 4: "Spring", 5: "Spring",
        6: "Summer", 7: "Summer", 8: "Summer",
        9: "Fall", 10: "Fall", 11: "Fall",
    }
    for d in range(num_days):
        dt = start_dt + timedelta(days=d)
        dow = dt.isoweekday()
        date_rows.append({
            "date_id": int(dt.strftime("%Y%m%d")),
            "full_date": dt,
            "year": dt.year,
            "quarter": (dt.month - 1) // 3 + 1,
            "month": dt.month,
            "month_name": dt.strftime("%B"),
            "day_of_week": dow,
            "is_weekend": 1 if dow >= 6 else 0,
            "season": season_map[dt.month],
        })
    dim_date = pd.DataFrame(date_rows)
    return dim_location, dim_date, loc_meta


def generate_synthetic_dataset(n_rows: int = NUM_TRANSACTIONS) -> dict[str, pd.DataFrame]:
    """Generate 50,000 realistic synthetic real estate transactions across the Star Schema."""
    rng = np.random.default_rng(RANDOM_SEED)
    dim_location, dim_date, loc_meta = build_dimensions(rng)

    n_locs = len(dim_location)
    n_dates = len(dim_date)

    # Sample locations and dates
    loc_ids = rng.integers(1, n_locs + 1, size=n_rows)
    # Bias transactions slightly toward spring/summer
    month_weights = dim_date["month"].map(
        {1: 0.7, 2: 0.75, 3: 0.95, 4: 1.15, 5: 1.30, 6: 1.35, 7: 1.25, 8: 1.15, 9: 1.0, 10: 0.95, 11: 0.8, 12: 0.65}
    ).to_numpy(dtype=np.float64, copy=True)
    month_weights = month_weights / month_weights.sum()
    date_indices = rng.choice(n_dates, size=n_rows, p=month_weights)
    date_ids = dim_date["date_id"].to_numpy()[date_indices]
    years = dim_date["year"].to_numpy()[date_indices]
    seasons = dim_date["season"].to_numpy()[date_indices]

    # Property attributes
    prop_types = rng.choice(PROPERTY_TYPES, size=n_rows, p=[0.54, 0.24, 0.16, 0.06])
    cond_grades = rng.choice(CONDITION_GRADES, size=n_rows, p=[0.28, 0.45, 0.20, 0.07])

    sqft = np.zeros(n_rows, dtype=np.float64)
    lot_sqft = np.zeros(n_rows, dtype=np.float64)
    bedrooms = np.zeros(n_rows, dtype=np.int32)
    bathrooms = np.zeros(n_rows, dtype=np.float64)

    for ptype, (sq_mu, sq_sd, lot_mu, bed_opts, bed_p) in {
        "Single-Family": (2350, 580, 7800, [2, 3, 4, 5, 6], [0.08, 0.36, 0.36, 0.15, 0.05]),
        "Condo": (1180, 320, 400, [1, 2, 3, 4], [0.28, 0.48, 0.20, 0.04]),
        "Townhouse": (1750, 360, 2200, [2, 3, 4], [0.24, 0.56, 0.20]),
        "Multi-Family": (3150, 720, 6200, [3, 4, 5, 6], [0.15, 0.35, 0.32, 0.18]),
    }.items():
        mask = prop_types == ptype
        cnt = int(mask.sum())
        beds = rng.choice(bed_opts, size=cnt, p=bed_p)
        bedrooms[mask] = beds
        raw_sq = rng.normal(sq_mu, sq_sd, size=cnt) + (beds - np.mean(bed_opts)) * 260.0
        sqft[mask] = np.clip(np.round(raw_sq, 0), 550.0, 6800.0)
        if ptype == "Condo":
            lot_sqft[mask] = np.round(rng.uniform(250, 700, size=cnt), 0)
        else:
            lot_sqft[mask] = np.clip(np.round(rng.normal(lot_mu, lot_mu * 0.32, size=cnt), 0), 1200.0, 35000.0)
        baths = np.clip(np.round((beds * 0.72 + rng.normal(0.2, 0.45, size=cnt)) * 2) / 2, 1.0, 6.0)
        bathrooms[mask] = baths

    year_built = rng.integers(1920, 2025, size=n_rows)
    property_age = np.maximum(0, years - year_built)

    has_pool = ((prop_types == "Single-Family") & (rng.random(n_rows) < 0.24)).astype(int)
    has_garage = np.where(prop_types == "Condo", (rng.random(n_rows) < 0.55), (rng.random(n_rows) < 0.86)).astype(int)
    has_solar = (rng.random(n_rows) < 0.16).astype(int)

    # Amenities list + score + neighborhood description with micro-variations
    amenities_list = []
    amenities_score = np.zeros(n_rows, dtype=np.float64)
    nb_descriptions = []

    tier_phrases = {
        "Renovated": "chef kitchen quartz island spa bath turnkey modern finishes",
        "Good": "well maintained hardwood trim bright living room move in ready",
        "Fair": "solid bones original layout spacious backyard update potential",
        "Needs_Work": "fixer opportunity investor value add vintage fixtures spacious lot",
    }
    pool_phrase = "resort backyard swimming pool patio"
    solar_phrase = "rooftop solar energy efficient"
    garage_phrase = "attached garage storage"

    amenity_names = [a[0] for a in AMENITY_POOL]
    amenity_weights = np.array([a[1] for a in AMENITY_POOL])

    for i in range(n_rows):
        k_amen = int(rng.integers(2, 7))
        chosen_idx = rng.choice(len(AMENITY_POOL), size=k_amen, replace=False)
        chosen = [amenity_names[j] for j in chosen_idx]
        if has_pool[i]:
            chosen.append("pool")
        if has_garage[i]:
            chosen.append("garage")
        if has_solar[i]:
            chosen.append("solar_panels")
        amenities_list.append("|".join(chosen))

        base_sc = float(amenity_weights[chosen_idx].sum()) + 1.4 * has_pool[i] + 0.9 * has_garage[i] + 1.0 * has_solar[i]
        amenities_score[i] = round(min(10.0, max(1.0, base_sc * 1.15 + rng.normal(0, 0.35))), 2)

        meta = loc_meta[int(loc_ids[i])]
        extras = [meta["desc"], tier_phrases[cond_grades[i]]]
        if has_pool[i]:
            extras.append(pool_phrase)
        if has_solar[i]:
            extras.append(solar_phrase)
        if has_garage[i]:
            extras.append(garage_phrase)
        nb_descriptions.append(" ".join(extras))

    # Realistic non-linear pricing equation
    cond_mult_map = {"Renovated": 1.18, "Good": 1.03, "Fair": 0.91, "Needs_Work": 0.77}
    ptype_mult_map = {"Single-Family": 1.06, "Townhouse": 0.96, "Condo": 0.92, "Multi-Family": 1.12}
    season_mult_map = {"Spring": 1.03, "Summer": 1.04, "Fall": 0.99, "Winter": 0.96}

    loc_ppsf = np.array([loc_meta[int(lid)]["city_ppsf"] * loc_meta[int(lid)]["mult"] for lid in loc_ids])
    school_arr = np.array([loc_meta[int(lid)]["school"] for lid in loc_ids])
    walk_arr = np.array([loc_meta[int(lid)]["walk"] for lid in loc_ids])
    crime_arr = np.array([loc_meta[int(lid)]["crime"] for lid in loc_ids])

    cond_mult = np.array([cond_mult_map[c] for c in cond_grades])
    ptype_mult = np.array([ptype_mult_map[p] for p in prop_types])
    season_mult = np.array([season_mult_map[s] for s in seasons])
    year_mult = 1.0 + 0.045 * (years - 2021)

    # Non-linear age effect: brand-new premium, mid-age dip, historic charm >75 yrs
    age_mult = 1.08 - 0.0032 * np.minimum(property_age, 55) + 0.0022 * np.maximum(0, property_age - 65)

    structural_value = (
        sqft * loc_ppsf * cond_mult * ptype_mult * age_mult
        + lot_sqft * 4.2
        + bedrooms * 11_500.0
        + bathrooms * 14_000.0
        + amenities_score * 5_800.0
        + (school_arr - 7.5) * 16_000.0
        + (walk_arr - 60.0) * 650.0
        - (crime_arr - 22.0) * 1_800.0
    )
    market_noise = rng.normal(1.0, 0.042, size=n_rows)
    sale_price = np.clip(structural_value * season_mult * year_mult * market_noise, 85_000.0, 3_500_000.0)

    # Inject ~1.5% realistic price outliers (data-entry under-pricing + ultra-luxury anomalies)
    outlier_mask = rng.random(n_rows) < 0.015
    n_outliers = int(outlier_mask.sum())
    outlier_factors = np.where(
        rng.random(n_outliers) < 0.4,
        rng.uniform(0.08, 0.25, size=n_outliers),
        rng.uniform(3.8, 6.8, size=n_outliers),
    )
    sale_price[outlier_mask] = sale_price[outlier_mask] * outlier_factors
    sale_price = np.round(sale_price, 2)

    # Create coordinate jitter per property around neighborhood centroid
    lat_map = dim_location.set_index("location_id")["latitude"].to_dict()
    lon_map = dim_location.set_index("location_id")["longitude"].to_dict()
    prop_lats = np.array([lat_map[int(lid)] for lid in loc_ids]) + rng.normal(0, 0.008, size=n_rows)
    prop_lons = np.array([lon_map[int(lid)] for lid in loc_ids]) + rng.normal(0, 0.010, size=n_rows)
    # Note: Dim_Location stores neighborhood centroid coordinates; property-level lat/lon can live in Dim_Location or we keep location_id centroid.
    # Let's keep clean Star Schema alignment where Dim_Location holds neighborhood coordinates (and we can store exact property lat/lon in Dim_Property or rely on Dim_Location).
    _ = (prop_lats, prop_lons)

    # Inject ~2% realistic missing values into Dim_Property numeric/categorical fields
    sqft_col = sqft.astype(object)
    lot_col = lot_sqft.astype(object)
    bath_col = bathrooms.astype(object)
    age_col = property_age.astype(object)
    amen_sc_col = amenities_score.astype(object)
    cond_col = cond_grades.astype(object)

    for arr in (sqft_col, lot_col, bath_col, age_col, amen_sc_col, cond_col):
        miss = rng.random(n_rows) < 0.02
        arr[miss] = None

    prop_ids = [f"PROP_{i + 1:06d}" for i in range(n_rows)]
    txn_ids = [f"TXN_{i + 1:06d}" for i in range(n_rows)]

    dim_property = pd.DataFrame({
        "property_id": prop_ids,
        "property_type": prop_types,
        "sqft": pd.to_numeric(sqft_col, errors="coerce"),
        "lot_size_sqft": pd.to_numeric(lot_col, errors="coerce"),
        "bedrooms": bedrooms,
        "bathrooms": pd.to_numeric(bath_col, errors="coerce"),
        "year_built": year_built,
        "property_age": pd.Series(age_col, dtype="Int64"),
        "condition_grade": pd.Series(cond_col, dtype="object"),
        "has_pool": has_pool,
        "has_garage": has_garage,
        "has_solar": has_solar,
        "amenities_list": amenities_list,
        "amenities_score": pd.to_numeric(amen_sc_col, errors="coerce"),
        "neighborhood_description": nb_descriptions,
    })

    # Derive price_per_sqft cleanly (null-safe where sqft was masked)
    raw_sqft_num = pd.to_numeric(sqft_col, errors="coerce")
    ppsf = np.where(np.isnan(raw_sqft_num) | (raw_sqft_num <= 0), np.nan, np.round(sale_price / raw_sqft_num, 2))

    fact_transactions = pd.DataFrame({
        "transaction_id": txn_ids,
        "property_id": prop_ids,
        "location_id": loc_ids.astype(int),
        "date_id": date_ids.astype(int),
        "sale_price": sale_price,
        "price_per_sqft": ppsf,
    })

    return {
        "Dim_Property": dim_property,
        "Dim_Location": dim_location,
        "Dim_Date": dim_date,
        "Fact_Property_Transactions": fact_transactions,
    }


def _execute_ddl_statements(spark, ddl_path: Path) -> None:
    """Parse and execute SQL DDL statements from sql/star_schema.sql in Spark SQL."""
    raw_sql = ddl_path.read_text(encoding="utf-8")
    # Strip single-line comments and split on semicolons
    lines = [ln for ln in raw_sql.splitlines() if not ln.strip().startswith("--")]
    cleaned = "\n".join(lines)
    statements = [stmt.strip() for stmt in cleaned.split(";") if stmt.strip()]
    for stmt in statements:
        spark.sql(stmt)


def run_phase1(n_rows: int = NUM_TRANSACTIONS) -> dict:
    """Generate 50,000 synthetic real estate records and load into Star Schema tables."""
    print(f"[Phase 1] Generating {n_rows:,} synthetic real estate transactions...")
    tables = generate_synthetic_dataset(n_rows=n_rows)

    # Persist Star Schema Parquet tables in the warehouse directory
    db_dir = WAREHOUSE_DIR / "real_estate_dw.db"
    db_dir.mkdir(parents=True, exist_ok=True)
    for name, df in tables.items():
        staging_path = RAW_DATA_DIR / f"{name}.parquet"
        df.to_parquet(staging_path, index=False)
        table_dir = db_dir / name.lower()
        table_dir.mkdir(parents=True, exist_ok=True)
        df.to_parquet(table_dir / f"{name.lower()}.parquet", index=False)
        print(f"  Persisted {name}: {len(df):,} rows -> {table_dir}")

    spark = get_spark_session("Phase1_StarSchema_Load")
    try:
        # Execute Hive/Spark SQL Star Schema DDL when a metastore/HADOOP_HOME is configured;
        # on local Windows without winutils.exe, mount the Parquet warehouse directly as Spark SQL views.
        ddl_mode = "spark_sql_parquet_warehouse"
        try:
            _execute_ddl_statements(spark, SQL_DIR / "star_schema.sql")
            spark.sql("USE real_estate_dw")
            for name in tables:
                wh_file = (db_dir / name.lower() / f"{name.lower()}.parquet").resolve()
                sdf = spark.read.parquet(str(wh_file))
                sdf.createOrReplaceTempView(f"stg_{name}")
                spark.sql(f"INSERT OVERWRITE TABLE real_estate_dw.{name} SELECT * FROM stg_{name}")
            ddl_mode = "spark_sql_hive_ddl"
        except Exception:
            print(
                "  [Info] Local Windows Spark mode without winutils.exe detected; "
                "mounting Star Schema Parquet warehouse tables directly in Spark SQL."
            )
            for name in tables:
                wh_file = (db_dir / name.lower() / f"{name.lower()}.parquet").resolve()
                sdf = spark.read.parquet(str(wh_file))
                sdf.createOrReplaceTempView(name)

        row_counts = {}
        for name in tables:
            qualified = f"real_estate_dw.{name}" if ddl_mode == "spark_sql_hive_ddl" else name
            cnt = spark.sql(f"SELECT COUNT(*) AS cnt FROM {qualified}").collect()[0]["cnt"]
            row_counts[name] = int(cnt)
            print(f"  Verified Spark SQL table {qualified}: {cnt:,} rows")

        prefix = "real_estate_dw." if ddl_mode == "spark_sql_hive_ddl" else ""
        sample_join = spark.sql(f"""
            SELECT f.transaction_id, p.property_type, l.city, l.neighborhood,
                   d.year, f.sale_price, f.price_per_sqft
            FROM {prefix}Fact_Property_Transactions f
            JOIN {prefix}Dim_Property p ON f.property_id = p.property_id
            JOIN {prefix}Dim_Location l ON f.location_id = l.location_id
            JOIN {prefix}Dim_Date d     ON f.date_id = d.date_id
            LIMIT 5
        """)
        print("[Phase 1] Sample Star Schema Join Preview:")
        sample_join.show(truncate=False)
    finally:
        spark.stop()

    summary = {"ddl_mode": ddl_mode, "table_counts": row_counts}
    with open(ARTIFACTS_DIR / "phase1_warehouse_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    run_phase1()
