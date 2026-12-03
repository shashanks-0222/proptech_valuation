-- ============================================================================
-- Real Estate Data Warehouse: Star Schema DDL (Apache Hive / Spark SQL)
-- Project: Hybrid Deep Learning & Distributed KNN for Real Estate Data Warehousing
-- ============================================================================

CREATE DATABASE IF NOT EXISTS real_estate_dw
COMMENT 'Real Estate Analytics Star Schema Data Warehouse';

USE real_estate_dw;

-- ----------------------------------------------------------------------------
-- Dimension 1: Dim_Property
-- Grain: One row per unique physical property
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS real_estate_dw.Dim_Property (
    property_id               STRING        COMMENT 'PK: Unique property identifier',
    property_type             STRING        COMMENT 'Single-Family, Condo, Townhouse, Multi-Family',
    sqft                      DOUBLE        COMMENT 'Interior living area in square feet',
    lot_size_sqft             DOUBLE        COMMENT 'Lot size in square feet',
    bedrooms                  INT           COMMENT 'Number of bedrooms',
    bathrooms                 DOUBLE        COMMENT 'Number of bathrooms',
    year_built                INT           COMMENT 'Construction year',
    property_age              INT           COMMENT 'Age of property at listing (years)',
    condition_grade           STRING        COMMENT 'Renovated, Good, Fair, Needs_Work',
    has_pool                  INT           COMMENT 'Binary flag: 1 if swimming pool present',
    has_garage                INT           COMMENT 'Binary flag: 1 if garage present',
    has_solar                 INT           COMMENT 'Binary flag: 1 if solar panels present',
    amenities_list            STRING        COMMENT 'Pipe-delimited list of property amenities',
    amenities_score           DOUBLE        COMMENT 'Composite amenity richness index (0-10)',
    neighborhood_description  STRING        COMMENT 'Unstructured text describing local surroundings'
)
COMMENT 'Property physical attributes and unstructured amenity/neighborhood metadata'
STORED AS PARQUET
TBLPROPERTIES ('parquet.compression' = 'SNAPPY');

-- ----------------------------------------------------------------------------
-- Dimension 2: Dim_Location
-- Grain: One row per neighborhood / micro-market zone
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS real_estate_dw.Dim_Location (
    location_id               INT           COMMENT 'PK: Surrogate location identifier',
    city                      STRING        COMMENT 'Metropolitan city name',
    neighborhood              STRING        COMMENT 'Neighborhood or district name',
    zip_code                  STRING        COMMENT '5-digit postal ZIP code',
    latitude                  DOUBLE        COMMENT 'Centroid/property latitude',
    longitude                 DOUBLE        COMMENT 'Centroid/property longitude',
    school_rating             DOUBLE        COMMENT 'Local school district rating (1.0-10.0)',
    transit_score             DOUBLE        COMMENT 'Public transit accessibility score (0-100)',
    walk_score                DOUBLE        COMMENT 'Neighborhood walkability index (0-100)',
    crime_index               DOUBLE        COMMENT 'Normalized safety/crime index (lower is safer)'
)
COMMENT 'Geospatial and socio-economic neighborhood attributes'
STORED AS PARQUET
TBLPROPERTIES ('parquet.compression' = 'SNAPPY');

-- ----------------------------------------------------------------------------
-- Dimension 3: Dim_Date
-- Grain: One row per calendar date
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS real_estate_dw.Dim_Date (
    date_id                   INT           COMMENT 'PK: YYYYMMDD integer surrogate key',
    full_date                 DATE          COMMENT 'Calendar date',
    year                      INT           COMMENT 'Calendar year',
    quarter                   INT           COMMENT 'Calendar quarter (1-4)',
    month                     INT           COMMENT 'Calendar month (1-12)',
    month_name                STRING        COMMENT 'Month name',
    day_of_week               INT           COMMENT 'Day of week (1=Mon .. 7=Sun)',
    is_weekend                INT           COMMENT 'Binary flag: 1 if Saturday/Sunday',
    season                    STRING        COMMENT 'Spring, Summer, Fall, Winter'
)
COMMENT 'Calendar dimension supporting temporal seasonality analytics'
STORED AS PARQUET
TBLPROPERTIES ('parquet.compression' = 'SNAPPY');

-- ----------------------------------------------------------------------------
-- Fact Table: Fact_Property_Transactions
-- Grain: One row per closed real estate sale transaction
-- ----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS real_estate_dw.Fact_Property_Transactions (
    transaction_id            STRING        COMMENT 'PK: Unique transaction identifier',
    property_id               STRING        COMMENT 'FK -> Dim_Property.property_id',
    location_id               INT           COMMENT 'FK -> Dim_Location.location_id',
    date_id                   INT           COMMENT 'FK -> Dim_Date.date_id',
    sale_price                DOUBLE        COMMENT 'Final closed transaction price in USD',
    price_per_sqft            DOUBLE        COMMENT 'Derived measure: sale_price / sqft'
)
COMMENT 'Central fact table recording real estate sale transactions and valuation metrics'
STORED AS PARQUET
TBLPROPERTIES ('parquet.compression' = 'SNAPPY');
