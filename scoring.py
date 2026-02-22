"""
scoring.py
----------
Computes the composite investment priority score for each building.

The score combines five normalised signals with user-configurable weights:
  1. energy_intensity      (default 30%) — kWh/sqft — headline efficiency metric
  2. mean_residual         (default 25%) — persistent overconsumption vs. weather model
  3. excess_vs_peers       (default 20%) — outlier status within peer group
  4. weather_sensitivity   (default 15%) — HVAC-driven load (absolute value)
  5. cv_consumption        (default 10%) — load variability / instability

All signals are normalised to [0, 1] before weighting so they contribute
proportionally to the composite score.

The weight sliders in the Streamlit UI let non-technical users explore how
rankings change under different priorities — satisfying the hackathon requirement
to "demonstrate how rankings change under alternative assumptions."
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler


# Default weights — these sum to 1.0
DEFAULT_WEIGHTS = {
    "energy_intensity":    0.30,
    "mean_residual":       0.25,
    "excess_vs_peers":     0.20,
    "weather_sensitivity": 0.15,
    "cv_consumption":      0.10,
}

# Maximum score (cosmetically scaled to 100 for readability in the UI)
MAX_SCORE = 100


def normalise_signals(signals: pd.DataFrame, utility: str = "ELECTRICITY") -> pd.DataFrame:
    """
    Min-max normalise each signal to [0,1] within a single utility type.

    We normalise per utility because kWh values for HEAT and GAS are on
    different absolute scales than ELECTRICITY and should not be compared directly.

    For signals where a higher raw value = worse performance (e.g. high energy_intensity),
    the normalised value is already "higher = worse = higher priority score."

    For weather_sensitivity, we use the absolute value because both strong
    heating and strong cooling sensitivity signal poor HVAC efficiency.

    For excess_vs_peers (a z-score that can be negative), we clip at 0
    before normalising — a building that is *below* its peers is not a priority.
    """
    df = signals[signals["utility"] == utility].copy()

    if df.empty:
        return df

    # Exclude infrastructure buildings (substations, chiller plants, etc.) from the
    # min-max normalization scale. Without this, a substation with 1000× higher intensity
    # sets the ceiling, compressing all campus building scores into a narrow band near 0.
    from utils import is_infrastructure
    infra_mask = df.apply(is_infrastructure, axis=1)
    df = df[~infra_mask].copy()

    if df.empty:
        return df

    # Absolute value of weather_sensitivity — both directions indicate sensitivity
    df["weather_sensitivity_abs"] = df["weather_sensitivity"].abs()

    # Clip peer excess at 0 — we only penalise buildings above their peer group mean
    df["excess_vs_peers_pos"] = df["excess_vs_peers"].clip(lower=0)

    # mean_residual is now RMSE (kWh/sqft/day) — always >= 0, no clip needed.
    # Higher RMSE = energy behaviour less explained by weather = more unexplained deviation.
    # We keep the column name as mean_residual for backwards compatibility with the rest of the app.

    # Columns to normalise and their source signal names
    normalise_map = {
        "energy_intensity_norm":    "energy_intensity",
        "mean_residual_norm":       "mean_residual",   # RMSE — already non-negative
        "excess_vs_peers_norm":     "excess_vs_peers_pos",
        "weather_sensitivity_norm": "weather_sensitivity_abs",
        "cv_consumption_norm":      "cv_consumption",
    }

    for norm_col, raw_col in normalise_map.items():
        col = df[raw_col]
        col_min = col.min()
        col_max = col.max()
        if col_max > col_min:
            df[norm_col] = (col - col_min) / (col_max - col_min)
        else:
            # All values are identical — assign 0.5 (neutral) to avoid all-zero scores
            df[norm_col] = 0.5

    return df


def compute_composite_score(
    signals: pd.DataFrame,
    weights: dict = None,
    utility: str = "ELECTRICITY"
) -> pd.DataFrame:
    """
    Compute the composite investment priority score for each building.

    Parameters
    ----------
    signals : DataFrame from feature_engineering.build_signals()
    weights : dict of {signal_name: weight} — must sum to 1.0
              Defaults to DEFAULT_WEIGHTS if None
    utility : which utility to score (one at a time)

    Returns the input DataFrame with added columns:
      - <signal>_norm : normalised [0,1] version of each signal
      - composite_score : weighted sum, scaled to 0–100
      - priority_rank : rank within this utility (1 = highest priority)
      - action_recommendation : plain-language suggested next step
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS.copy()

    # Validate weights sum to approximately 1.0
    total = sum(weights.values())
    if abs(total - 1.0) > 0.01:
        # Re-normalise if user accidentally changed weights to not sum to 1
        weights = {k: v / total for k, v in weights.items()}

    df = normalise_signals(signals, utility=utility)

    if df.empty:
        return df

    # Weighted composite — each normalised signal multiplied by its weight
    df["composite_score"] = MAX_SCORE * (
        weights["energy_intensity"]    * df["energy_intensity_norm"]
      + weights["mean_residual"]       * df["mean_residual_norm"]
      + weights["excess_vs_peers"]     * df["excess_vs_peers_norm"]
      + weights["weather_sensitivity"] * df["weather_sensitivity_norm"]
      + weights["cv_consumption"]      * df["cv_consumption_norm"]
    )

    # Rank buildings: 1 = highest priority investment candidate
    # Use Int64 (nullable integer) to handle any NaN values in composite_score
    df["priority_rank"] = (
        df["composite_score"]
        .rank(ascending=False, method="min", na_option="bottom")
        .astype("Int64")
    )

    # Assign a plain-language action recommendation based on score + confidence
    df["action_recommendation"] = df.apply(_recommend_action, axis=1)

    return df.sort_values("priority_rank")


def _recommend_action(row: pd.Series) -> str:
    """
    Rule-based action framing for the non-technical user.

    Maps score + confidence tier to one of three recommended next steps.
    This avoids diagnosing equipment faults (not our role) while still
    giving decision-makers concrete guidance on what to do with the ranking.
    """
    score = row.get("composite_score", 0)
    confidence = row.get("confidence", "Low")

    if score >= 70 and confidence in ("High", "Medium"):
        return "Recommend: Full Energy Audit"
    elif score >= 50:
        return "Recommend: Targeted Investigation"
    elif score >= 30:
        return "Recommend: Monitor — Review in Next Cycle"
    else:
        return "No Immediate Action — Performing Within Norms"


def generate_why_text(row: pd.Series) -> str:
    """
    Generate a data-driven plain-English explanation for why a building is ranked highly.

    This is a rule-based template approach — no LLM required.
    Each trigger condition checks whether a specific signal is notably elevated,
    then appends a human-readable sentence explaining what that means.

    The resulting text appears in the "Why this building?" expander in the UI.
    """
    lines = []

    bldg = row.get("buildingname") or row.get("sitename", "This building")

    # Signal 1: Energy intensity
    intensity = row.get("energy_intensity_daily")
    if pd.notna(intensity) and row.get("energy_intensity_norm", 0) > 0.7:
        lines.append(
            f"**High energy intensity**: {bldg} uses approximately "
            f"{intensity:.3f} kWh/sqft/day — well above the campus average. "
            f"This indicates relatively high overall consumption for its size."
        )

    # Signal 2: RMSE (unexplained deviation from weather model, in kWh/sqft/day)
    residual = row.get("mean_residual")
    if pd.notna(residual) and row.get("mean_residual_norm", 0) > 0.6:
        lines.append(
            f"**High unexplained deviation**: This building's daily energy use deviates "
            f"from our weather-based model by an average of {residual:.4f} kWh/sqft/day (RMSE). "
            f"A high deviation means weather conditions alone do not explain this building's "
            f"consumption pattern — pointing to non-weather factors like equipment, controls, "
            f"or occupancy patterns."
        )

    # Signal 3: Peer excess
    peer_z = row.get("excess_vs_peers")
    if pd.notna(peer_z) and peer_z > 1.5:
        lines.append(
            f"**Above peer group**: Compared to buildings of similar size and vintage, "
            f"this facility's energy use is {peer_z:.1f} standard deviations above its "
            f"peer group average — a statistically notable outlier."
        )

    # Signal 4: Weather sensitivity
    sensitivity = row.get("weather_sensitivity")
    if pd.notna(sensitivity) and row.get("weather_sensitivity_norm", 0) > 0.7:
        lines.append(
            f"**High weather sensitivity**: Energy consumption changes by "
            f"{abs(sensitivity):.1f} kWh per °F of temperature variation. "
            f"This suggests the HVAC system may be under-performing or the building "
            f"envelope is poorly insulated."
        )

    # Signal 5: Variability
    cv = row.get("cv_consumption")
    if pd.notna(cv) and row.get("cv_consumption_norm", 0) > 0.7:
        lines.append(
            f"**Unstable load pattern**: Daily energy use varies significantly "
            f"(CV = {cv:.2f}), which may indicate equipment cycling issues, "
            f"inconsistent occupancy patterns, or control system problems."
        )

    # Confidence caveat
    confidence = row.get("confidence", "Low")
    if confidence == "Low":
        lines.append(
            f"_Note: Data coverage for this building is limited — "
            f"interpret this ranking with caution._"
        )

    if not lines:
        lines.append(
            f"{bldg} shows moderate signals across multiple dimensions. "
            f"No single dominant inefficiency was detected."
        )

    return "\n\n".join(lines)


def rank_across_utilities(signals: pd.DataFrame, weights: dict = None) -> pd.DataFrame:
    """
    Compute scores for each utility separately, then produce a combined building-level ranking.

    For buildings with multiple utilities (e.g., both ELECTRICITY and HEAT),
    we average their per-utility composite scores to get one overall building score.

    This approach satisfies the hackathon requirement to "analyze all available buildings"
    while respecting the guidance that "utilities should generally be analyzed separately."
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    utility_frames = []
    for utility in signals["utility"].unique():
        scored = compute_composite_score(signals, weights=weights, utility=utility)
        if not scored.empty:
            utility_frames.append(scored)

    if not utility_frames:
        return pd.DataFrame()

    all_scored = pd.concat(utility_frames, ignore_index=True)

    # Building-level aggregate: average composite score across utilities
    # confidence is NOT a groupby key — we take the "best" (most data-rich) confidence level
    # across utilities so buildings aren't split into multiple rows
    conf_order = {"High": 0, "Medium": 1, "Low": 2}
    all_scored["conf_rank"] = all_scored["confidence"].map(conf_order).fillna(3)

    building_summary = (
        all_scored.groupby(["simscode", "sitename", "buildingname",
                            "grossarea", "vintage_age", "campusname",
                            "address"])
        .agg(
            avg_composite_score=("composite_score", "mean"),
            utilities_available=("utility", lambda x: ", ".join(sorted(x.unique()))),
            n_utilities=("utility", "nunique"),
            # Pick the best (lowest rank number) confidence across utilities for this building
            confidence=("conf_rank", lambda x: ["High", "Medium", "Low", "Unknown"][int(x.min())]),
        )
        .reset_index()
    )

    building_summary["overall_rank"] = (
        building_summary["avg_composite_score"]
        .rank(ascending=False, method="min", na_option="bottom")
        .astype("Int64")
    )

    return building_summary.sort_values("overall_rank")
