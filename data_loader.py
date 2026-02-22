"""
data_loader.py
--------------
Loads and merges all raw data sources into a single enriched DataFrame.

Data sources:
  - Two meter CSVs (Sept + Oct 2025): 15-minute interval energy readings
  - Weather CSV: hourly conditions at OSU main campus
  - Building metadata CSV: physical attributes (size, age, location)

The output `merged_df` is the single source of truth used by all downstream modules.
"""

import pandas as pd
import numpy as np
from pathlib import Path

# ---------------------------------------------------------------------------
# File paths — adjust if CSVs live somewhere other than ~/Downloads
# ---------------------------------------------------------------------------
DOWNLOADS = Path.home() / "Downloads"

METER_SEPT = DOWNLOADS / "meter-data-sept-2025.csv"
METER_OCT  = DOWNLOADS / "meter-data-oct-2025.csv"
WEATHER    = DOWNLOADS / "weather-sept-oct-2025.csv"
BUILDINGS  = DOWNLOADS / "building_metadata.csv"

# Utilities we want to model — energy-over-time types only.
# We exclude instantaneous power/rate utilities (ELECTRICAL_POWER, STEAMRATE,
# COOLING_POWER) because they measure demand rate, not total consumption.
# COOLING is excluded because Sept/Oct is shoulder season → low, noisy signal.
ENERGY_UTILITIES = {"ELECTRICITY", "HEAT", "GAS", "STEAM"}

# Buildings with more than this fraction of missing readings are dropped from
# regression but still shown in the UI with a data-quality warning.
MISSING_THRESHOLD = 0.20


def load_meter_data() -> pd.DataFrame:
    """
    Load and concatenate the Sept and Oct meter CSVs.
    Standardise column names to lowercase for consistency.
    """
    print("Loading meter data...")
    sept = pd.read_csv(METER_SEPT, low_memory=False)
    oct_ = pd.read_csv(METER_OCT,  low_memory=False)

    # Both files share the same schema — safe to stack vertically
    df = pd.concat([sept, oct_], ignore_index=True)

    # Normalise all column names to lowercase so we never have case-mismatch bugs
    df.columns = df.columns.str.lower()

    # Keep only energy utilities (drop power/rate types)
    df = df[df["utility"].isin(ENERGY_UTILITIES)].copy()

    # Parse readingtime to datetime — needed for the weather join and time-series analysis
    df["readingtime"] = pd.to_datetime(df["readingtime"])

    # Create an hour-truncated timestamp for joining to hourly weather data
    df["readingtime_hour"] = df["readingtime"].dt.floor("h")

    # simscode is the SIMS building number — stored as float (e.g. 338.0) in CSV,
    # so we must convert to int first then str to get "338" not "338.0"
    df["simscode"] = (
        pd.to_numeric(df["simscode"], errors="coerce")
        .dropna()  # only affects the column in place via the next line
    )
    # Re-assign after conversion: coerce to int, then str
    df["simscode"] = df["simscode"].apply(
        lambda x: str(int(x)) if pd.notna(x) else None
    )

    # Derived date columns for daily aggregation
    df["date"] = df["readingtime"].dt.date

    print(f"  Loaded {len(df):,} meter readings across {df['siteid'].nunique()} sites.")
    return df


def load_weather_data() -> pd.DataFrame:
    """
    Load the hourly weather CSV and parse timestamps.
    All campus buildings share the same weather station, so no spatial join is needed.
    """
    print("Loading weather data...")
    weather = pd.read_csv(WEATHER, low_memory=False)
    weather.columns = weather.columns.str.lower()

    # Parse the date column — it may contain timezone info (+00:00)
    weather["date"] = pd.to_datetime(weather["date"], utc=True)

    # Strip timezone so we can join against naive meter timestamps
    weather["date"] = weather["date"].dt.tz_localize(None)

    # Create the join key: truncate to hour to match `readingtime_hour` in meter data
    weather["readingtime_hour"] = weather["date"].dt.floor("h")

    print(f"  Loaded {len(weather):,} hourly weather records.")
    return weather


def load_building_metadata() -> pd.DataFrame:
    """
    Load building metadata. Key fields used downstream:
      - buildingnumber: join key to meter data via simscode
      - grossarea: used to normalise energy consumption (kWh/sqft)
      - constructiondate: used to compute building age (vintage)
      - latitude/longitude: available for future map visualisations
    """
    print("Loading building metadata...")
    bldg = pd.read_csv(BUILDINGS, low_memory=False)
    bldg.columns = bldg.columns.str.lower()

    # Ensure join key is a clean string integer (e.g. "356", not "356.0")
    bldg["buildingnumber"] = pd.to_numeric(bldg["buildingnumber"], errors="coerce").apply(
        lambda x: str(int(x)) if pd.notna(x) else None
    )

    # Parse construction date and derive vintage_age
    # Some dates may be missing or malformed — coerce to NaT and handle below
    bldg["constructiondate"] = pd.to_datetime(bldg["constructiondate"], errors="coerce")
    bldg["construction_year"] = bldg["constructiondate"].dt.year
    bldg["vintage_age"] = 2025 - bldg["construction_year"]

    # grossarea of 0 or NaN is unusable for normalisation — mark as missing
    bldg.loc[bldg["grossarea"] <= 0, "grossarea"] = np.nan

    print(f"  Loaded {len(bldg):,} building records.")
    return bldg


def merge_all() -> pd.DataFrame:
    """
    Merge meter readings with weather conditions and building metadata.

    Join logic (from the hackathon schema joins table):
      meter ← building  : meter.simscode == building.buildingnumber  (direct)
      meter ← weather   : meter.readingtime_hour == weather.readingtime_hour (direct)

    Returns a single DataFrame with one row per 15-minute meter reading,
    enriched with weather conditions and building physical attributes.
    """
    meter   = load_meter_data()
    weather = load_weather_data()
    bldg    = load_building_metadata()

    # --- Join 1: Attach building metadata to meter readings ---
    # Left join: keep all meter readings even if building metadata is missing
    # (we can still compute energy signals without metadata, just can't normalise by sqft)
    weather_cols = [
        "readingtime_hour",
        "temperature_2m", "apparent_temperature", "relative_humidity_2m",
        "precipitation", "cloud_cover", "direct_radiation",
        "dew_point_2m", "wind_speed_10m"
    ]
    weather_slim = weather[weather_cols].drop_duplicates("readingtime_hour")

    merged = meter.merge(weather_slim, on="readingtime_hour", how="left")

    # --- Join 2: Attach weather to the merged frame ---
    bldg_cols = [
        "buildingnumber", "buildingname", "grossarea",
        "floorsaboveground", "vintage_age", "construction_year",
        "latitude", "longitude", "address", "campusname"
    ]
    bldg_slim = bldg[bldg_cols].drop_duplicates("buildingnumber")

    merged = merged.merge(
        bldg_slim,
        left_on="simscode",
        right_on="buildingnumber",
        how="left"
    )

    # Flag buildings with excessive missing data
    # missingwindowreadings / expectedwindowreadings gives the fraction of missing intervals
    merged["missing_frac"] = (
        merged["missingwindowreadings"] / merged["expectedwindowreadings"].replace(0, np.nan)
    ).fillna(0)
    merged["data_quality_ok"] = merged["missing_frac"] < MISSING_THRESHOLD

    print(f"\nMerge complete: {len(merged):,} rows | "
          f"{merged['simscode'].nunique()} sites | "
          f"{merged['utility'].value_counts().to_dict()}")

    return merged


def get_daily_building_summary(merged: pd.DataFrame) -> pd.DataFrame:
    """
    Aggregate 15-minute readings to daily totals per building per utility.

    This is the foundation for regression modelling and signal computation.
    Each row = one building + one utility + one calendar date.

    IMPORTANT: Each row in the meter CSV represents a DAILY window summary
    (expectedwindowreadings = 96, i.e. all 96 15-min slots).
    `readingvalue` is a single-interval sample — NOT the daily total.
    `readingwindowsum` is the sum of all readings in that daily window and
    is therefore the correct daily energy total to use.
    """
    daily = (
        merged.groupby(["simscode", "sitename", "utility", "date",
                        "grossarea", "vintage_age", "buildingname",
                        "construction_year", "floorsaboveground",
                        "campusname", "address"])
        .agg(
            daily_kwh=("readingwindowsum", "sum"),    # true daily total (sum of all 96 intervals)
            missing_frac=("missing_frac", "mean"),    # average data quality for the day
            # Daily-averaged weather (for regression)
            temp_avg=("temperature_2m", "mean"),
            apparent_temp_avg=("apparent_temperature", "mean"),
            humidity_avg=("relative_humidity_2m", "mean"),
            precip_sum=("precipitation", "sum"),
            cloud_avg=("cloud_cover", "mean"),
            radiation_avg=("direct_radiation", "mean"),
        )
        .reset_index()
    )

    # --- Outlier removal: per-building IQR clipping (3×IQR fence) ---
    # Removes extreme single-day readings (e.g. sensor faults, unit mismatches like Wh logged as kWh)
    # before any regression or scoring. Applied per building+utility so each building's own
    # distribution sets its own bounds — a large building isn't penalised vs a small one.
    def _iqr_clip(group):
        q1, q3 = group["daily_kwh"].quantile([0.25, 0.75])
        iqr = q3 - q1
        if iqr == 0:
            return group  # all values identical — nothing to clip
        return group[
            (group["daily_kwh"] >= q1 - 3 * iqr) &
            (group["daily_kwh"] <= q3 + 3 * iqr)
        ]

    n_before = len(daily)
    daily = daily.groupby(["simscode", "utility"], group_keys=False).apply(_iqr_clip).reset_index(drop=True)
    n_removed = n_before - len(daily)
    if n_removed > 0:
        print(f"  IQR clipping removed {n_removed:,} outlier days ({n_removed/n_before:.1%} of total)")

    # Normalised intensity: kWh per square foot per day
    # Only meaningful if grossarea is known and positive
    daily["daily_kwh_per_sqft"] = daily["daily_kwh"] / daily["grossarea"]

    return daily


if __name__ == "__main__":
    # Quick standalone test: load, merge, and print shape/sample
    merged = merge_all()
    daily = get_daily_building_summary(merged)
    print(f"\nDaily summary: {len(daily):,} rows | "
          f"{daily['simscode'].nunique()} buildings")
    print(daily.head())
