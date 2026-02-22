"""
models.py
---------
Portfolio-level ML model: KMeans clustering on computed signals.

The regression for individual buildings lives in feature_engineering.py.
This module adds a second AI layer: clustering all buildings by their
signal profile to identify "peer archetypes" and flag outlier clusters.

Cluster roles (assigned post-hoc based on centroid values):
  - e.g., "High-intensity old buildings", "Low-load efficient", "Erratic load", etc.

This satisfies the hackathon requirement for at least one portfolio-level AI/ML method
beyond per-building regression.
"""

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import MinMaxScaler
from sklearn.decomposition import PCA


# Number of clusters for the portfolio-wide signal clustering.
# 5 produces interpretable archetypes without over-fragmentation at this portfolio size.
N_PORTFOLIO_CLUSTERS = 5

# Signals used for portfolio clustering — same ones that feed the composite score.
# Using normalised versions so no single signal dominates due to scale.
CLUSTER_SIGNALS = [
    "energy_intensity",
    "weather_sensitivity",
    "baseline_load",
    "cv_consumption",
    "excess_vs_peers",
]


def run_portfolio_clustering(signals: pd.DataFrame) -> pd.DataFrame:
    """
    Cluster all buildings by their signal profile to reveal portfolio-level archetypes.

    Steps:
      1. Normalise signals to [0,1] so KMeans distances are meaningful
      2. Fit KMeans on ELECTRICITY signals (most universal)
      3. Label clusters descriptively based on centroid values
      4. Add 2D PCA coordinates for visualisation in the Streamlit app

    Returns the input DataFrame with two new columns:
      - portfolio_cluster: integer cluster ID (0–4)
      - cluster_label: human-readable archetype name
      - pca_x, pca_y: 2D projection coordinates for scatter plot
    """
    # Include ALL buildings — not just ELECTRICITY — to satisfy the rubric requirement
    # that "all buildings" are part of the portfolio analysis.
    # Strategy: pick one row per building, preferring ELECTRICITY (most complete signals)
    # then HEAT, then GAS, then STEAM. This ensures every building with any utility
    # gets a cluster assignment and appears in the portfolio cluster scatter.
    _priority = {"ELECTRICITY": 0, "HEAT": 1, "GAS": 2, "STEAM": 3}
    signals["_util_rank"] = signals["utility"].map(_priority).fillna(99)
    elec = (
        signals
        .sort_values("_util_rank")
        .drop_duplicates("simscode", keep="first")
        .copy()
    )
    signals.drop(columns="_util_rank", inplace=True)
    elec.drop(columns="_util_rank", inplace=True)

    # Select only the rows and columns needed; drop rows missing any signal
    feature_df = elec[["simscode"] + CLUSTER_SIGNALS].dropna(subset=CLUSTER_SIGNALS)

    if len(feature_df) < N_PORTFOLIO_CLUSTERS:
        # Not enough data to cluster — assign everyone to cluster 0
        elec["portfolio_cluster"] = 0
        elec["cluster_label"] = "Unclustered (insufficient data)"
        elec["pca_x"] = 0.0
        elec["pca_y"] = 0.0
        return signals.merge(
            elec[["simscode", "portfolio_cluster", "cluster_label", "pca_x", "pca_y"]],
            on="simscode", how="left"
        )

    # Step 1: Normalise to [0,1] — KMeans is euclidean-distance-based, so scale matters
    scaler = MinMaxScaler()
    X = scaler.fit_transform(feature_df[CLUSTER_SIGNALS])

    # Step 2: Fit KMeans
    km = KMeans(n_clusters=N_PORTFOLIO_CLUSTERS, random_state=42, n_init=10)
    feature_df = feature_df.copy()
    feature_df["portfolio_cluster"] = km.fit_predict(X)

    # Step 3: Label clusters based on centroid profile
    # We characterise each cluster by whether its centroid is "high" or "low"
    # on energy_intensity and mean_residual (the two highest-weight signals)
    centroids = pd.DataFrame(
        scaler.inverse_transform(km.cluster_centers_),
        columns=CLUSTER_SIGNALS
    )
    cluster_labels = _label_clusters(centroids)
    feature_df["cluster_label"] = feature_df["portfolio_cluster"].map(cluster_labels)

    # Step 4: PCA projection to 2D for the scatter visualisation
    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(X)
    feature_df["pca_x"] = coords[:, 0]
    feature_df["pca_y"] = coords[:, 1]

    # Merge cluster assignments back onto the full signals DataFrame
    cluster_info = feature_df[["simscode", "portfolio_cluster", "cluster_label", "pca_x", "pca_y"]]
    out = signals.merge(cluster_info, on="simscode", how="left")

    return out


def _label_clusters(centroids: pd.DataFrame) -> dict:
    """
    Assign a human-readable archetype label to each cluster based on its centroid.

    Strategy: rank clusters on energy_intensity and weather_sensitivity,
    then name them descriptively so non-technical users understand the groupings.
    """
    labels = {}
    intensity_rank = centroids["energy_intensity"].rank(ascending=False)
    sensitivity_rank = centroids["weather_sensitivity"].abs().rank(ascending=False)
    cv_rank = centroids["cv_consumption"].rank(ascending=False)

    for i, row in centroids.iterrows():
        high_intensity  = intensity_rank[i] <= 2
        high_sensitive  = sensitivity_rank[i] <= 2
        high_variable   = cv_rank[i] <= 2

        if high_intensity and high_sensitive:
            labels[i] = "High Load + Weather-Driven (Priority)"
        elif high_intensity and not high_sensitive:
            labels[i] = "High Baseline Load (Priority)"
        elif high_variable:
            labels[i] = "Erratic / Unstable Load (Investigate)"
        elif not high_intensity and not high_sensitive:
            labels[i] = "Efficient / Low Load (Reference)"
        else:
            labels[i] = "Moderate Load (Monitor)"

    return labels


def get_time_series_for_building(
    daily: pd.DataFrame,
    simscode: str,
    utility: str = "ELECTRICITY"
) -> pd.DataFrame:
    """
    Return the daily actual vs. predicted energy time-series for a specific building.

    Refits the regression on the building's own data so we can plot residuals.
    Used by the Building Deep Dive page in the Streamlit app.
    """
    from sklearn.linear_model import LinearRegression

    # Must match the features used in feature_engineering.py — includes vintage_age
    # so the deep-dive predicted line is consistent with the portfolio-level model
    features = ["temp_avg", "apparent_temp_avg", "cloud_avg", "precip_sum", "vintage_age"]

    bldg_data = daily[
        (daily["simscode"] == simscode) & (daily["utility"] == utility)
    ].dropna(subset=features + ["daily_kwh"]).copy()

    if len(bldg_data) < 7:
        # Too few days — return raw data without prediction
        bldg_data["predicted_kwh"] = np.nan
        bldg_data["residual"] = np.nan
        return bldg_data

    X = bldg_data[features].values
    y = bldg_data["daily_kwh"].values

    model = LinearRegression()
    model.fit(X, y)

    bldg_data["predicted_kwh"] = model.predict(X)
    bldg_data["residual"] = bldg_data["daily_kwh"] - bldg_data["predicted_kwh"]

    return bldg_data.sort_values("date")
