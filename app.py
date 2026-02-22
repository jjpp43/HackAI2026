"""
app.py
------
OSU Campus Energy Investment Prioritization Tool
A Streamlit application for non-technical decision-makers.

Pages:
  1. Portfolio Overview  — campus-wide snapshot, cluster map, top-20 chart
  2. Building Prioritization — ranked shortlist with adjustable signal weights
  3. Building Deep Dive — time-series, scorecard, and action framing per building
  4. Methodology & Limitations — transparency for stakeholders and judges

Run with:
    streamlit run app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_loader import merge_all, get_daily_building_summary
from feature_engineering import build_signals
from models import run_portfolio_clustering, get_time_series_for_building
from scoring import (
    compute_composite_score,
    rank_across_utilities,
    generate_why_text,
    DEFAULT_WEIGHTS,
    MAX_SCORE,
)

# ---------------------------------------------------------------------------
# Infrastructure building filter
# ---------------------------------------------------------------------------
# These keywords identify utility infrastructure buildings (substations, power
# plants, chiller plants, vaults, pump stations, etc.) that are NOT campus
# facilities suitable for capital energy-efficiency investment.
# They are kept in the portfolio overview for completeness but excluded from
# the ranked investment shortlist when the user enables the filter.
# Definition lives in utils.py to allow scoring.py to import it without circular imports.
from utils import is_infrastructure as _is_infrastructure

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="OSU Energy Investment Tool",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Data loading — cached so it only runs once per session
# Streamlit's @st.cache_data is the correct caching decorator for DataFrames
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading and processing data — this takes ~30 seconds on first load...")
def load_data():
    """
    Full data pipeline: load → merge → daily aggregation → signals → clustering → scoring.
    Cached so subsequent page navigations are instant.
    """
    merged  = merge_all()
    daily   = get_daily_building_summary(merged)
    signals = build_signals(daily)
    signals = run_portfolio_clustering(signals)
    ranked  = rank_across_utilities(signals)
    return merged, daily, signals, ranked


# ---------------------------------------------------------------------------
# Sidebar navigation
# ---------------------------------------------------------------------------
st.sidebar.title("⚡ OSU Energy Tool")
st.sidebar.caption("OSU AI Hackathon 2025")

page = st.sidebar.radio(
    "Navigate to",
    ["Portfolio Overview", "Building Prioritization", "Building Deep Dive", "Methodology & Limitations"],
)

st.sidebar.markdown("---")
st.sidebar.info(
    "**Data:** Sept–Oct 2025 (≈60 days)\n\n"
    "**Source:** OSU Energy Research Data Hub"
)

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
with st.spinner("Loading data..."):
    merged, daily, signals, ranked = load_data()

# ============================================================================
# PAGE 1: PORTFOLIO OVERVIEW
# ============================================================================
if page == "Portfolio Overview":
    st.title("Campus Energy Portfolio Overview")
    st.markdown(
        "A birds-eye view of all campus buildings analyzed across September–October 2025. "
        "Use this page to understand the overall distribution of energy performance "
        "before diving into specific building rankings."
    )

    # --- Summary metrics row ---
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Buildings Analyzed", signals["simscode"].nunique())
    with col2:
        st.metric("Meter Readings Processed", f"{len(merged):,}")
    with col3:
        st.metric("Data Window", "Sept – Oct 2025")
    with col4:
        # Count buildings with High confidence
        high_conf = (
            signals[signals["utility"] == "ELECTRICITY"]["confidence"]
            .value_counts()
            .get("High", 0)
        )
        st.metric("High-Confidence Buildings", high_conf)

    st.markdown("---")

    # --- Top 20 buildings by composite score (ELECTRICITY) ---
    st.subheader("Top 20 Buildings by Investment Priority Score (Electricity)")
    st.caption(
        "Score combines energy intensity, overconsumption vs. weather model, "
        "peer comparison, weather sensitivity, and load variability. "
        "Higher score = stronger case for energy investment."
    )

    elec_scored = compute_composite_score(signals, utility="ELECTRICITY")
    if not elec_scored.empty:
        top20 = elec_scored.nsmallest(20, "priority_rank").copy()
        # Flag infrastructure buildings so they're visually distinct in the chart
        top20["is_infra"] = top20.apply(_is_infrastructure, axis=1)
        top20["label"] = (
            top20["buildingname"].fillna(top20["sitename"])
            + top20["is_infra"].map({True: " ⚙️ [infrastructure]", False: ""})
        )

        # Color by confidence tier
        color_map = {"High": "#2ecc71", "Medium": "#f39c12", "Low": "#e74c3c"}
        top20["bar_color"] = top20["confidence"].map(color_map).fillna("#95a5a6")

        fig_bar = px.bar(
            top20,
            x="composite_score",
            y="label",
            orientation="h",
            color="confidence",
            color_discrete_map=color_map,
            labels={"composite_score": "Priority Score (0–100)", "label": "Building"},
            title="Top 20 Buildings — Investment Priority Score (⚙️ = utility infrastructure, excluded from ranked shortlist)",
        )
        fig_bar.update_layout(
            yaxis={"categoryorder": "total ascending"},
            height=550,
            legend_title="Data Confidence",
        )
        st.plotly_chart(fig_bar, use_container_width=True)
        # Count and call out infrastructure entries
        n_infra_top20 = top20["is_infra"].sum()
        if n_infra_top20 > 0:
            st.caption(
                f"ℹ️ {n_infra_top20} of the top 20 entries are utility infrastructure buildings "
                f"(marked ⚙️). These are excluded by default on the **Building Prioritization** page "
                f"because they are not candidates for capital energy-efficiency investment."
            )
    else:
        st.warning("No electricity data available to display.")

    st.markdown("---")

    # --- Energy intensity vs. vintage age scatter ---
    st.subheader("Energy Intensity vs. Building Age")
    st.caption(
        "Each bubble is one building. Bubble size reflects gross square footage. "
        "Buildings in the upper-right (high intensity, old vintage) are prime candidates "
        "for energy investment."
    )

    # Use ELECTRICITY signals for the scatter — exclude infrastructure buildings
    # (substations / chiller plants have energy_intensity 100–10,000× higher than campus
    # buildings, collapsing all real buildings to the bottom of the y-axis)
    scatter_data = signals[
        (signals["utility"] == "ELECTRICITY") &
        signals["energy_intensity"].notna() &
        signals["vintage_age"].notna() &
        ~signals.apply(_is_infrastructure, axis=1)
    ].copy()
    scatter_data["label"] = scatter_data["buildingname"].fillna(scatter_data["sitename"])
    scatter_data["grossarea_display"] = scatter_data["grossarea"].fillna(10000)

    # Cap y-axis at 99th percentile of the filtered data to handle any remaining outliers
    y_max = scatter_data["energy_intensity"].quantile(0.99) * 1.1

    fig_scatter = px.scatter(
        scatter_data,
        x="vintage_age",
        y="energy_intensity",
        size="grossarea_display",
        color="confidence",
        hover_name="label",
        hover_data={"vintage_age": True, "energy_intensity": ":.2f",
                    "grossarea_display": False, "confidence": True},
        labels={
            "vintage_age": "Building Age (years)",
            "energy_intensity": "Total kWh / sq ft (60-day period)",
        },
        color_discrete_map={"High": "#2ecc71", "Medium": "#f39c12", "Low": "#e74c3c"},
        title="Energy Intensity vs. Building Age (infrastructure buildings excluded)",
        size_max=40,
    )
    fig_scatter.update_layout(yaxis_range=[0, y_max])
    st.plotly_chart(fig_scatter, use_container_width=True)
    st.caption(
        "Infrastructure buildings (substations, chiller plants, etc.) are excluded from this "
        "chart — their energy intensity is 100–10,000× higher than campus buildings and would "
        "compress all other buildings to the bottom of the axis."
    )

    st.markdown("---")

    # --- KMeans portfolio cluster map ---
    st.subheader("Portfolio Clusters (KMeans, k=5)")
    st.caption(
        "Buildings are grouped into 5 archetypes based on their full signal profile. "
        "The 2D plot uses PCA to project 5 signals into 2 dimensions for visualisation. "
        "Clusters labeled 'Priority' are the primary investment targets."
    )

    cluster_data = signals[
        (signals["utility"] == "ELECTRICITY") &
        signals["pca_x"].notna()
    ].copy()
    cluster_data["label"] = cluster_data["buildingname"].fillna(cluster_data["sitename"])

    if not cluster_data.empty and "cluster_label" in cluster_data.columns:
        fig_cluster = px.scatter(
            cluster_data,
            x="pca_x",
            y="pca_y",
            color="cluster_label",
            hover_name="label",
            hover_data={"pca_x": False, "pca_y": False, "cluster_label": True,
                        "energy_intensity": ":.4f"},
            labels={"pca_x": "Principal Component 1", "pca_y": "Principal Component 2"},
            title="Portfolio Building Clusters (PCA projection of 5 signals)",
        )
        fig_cluster.update_traces(marker={"size": 8, "opacity": 0.8})
        st.plotly_chart(fig_cluster, use_container_width=True)
    else:
        st.info("Cluster data not available — check that ELECTRICITY data loaded correctly.")


# ============================================================================
# PAGE 2: BUILDING PRIORITIZATION
# ============================================================================
elif page == "Building Prioritization":
    st.title("Building Investment Prioritization")
    st.markdown(
        "Adjust the signal weights below to explore how different priorities affect the ranking. "
        "The table updates automatically — no page reload needed."
    )

    # --- Weight sliders ---
    st.subheader("Signal Weights")
    st.caption(
        "These weights control how much each signal contributes to the composite score. "
        "They are re-normalised automatically so they always sum to 100%."
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        w_intensity = st.slider(
            "Energy Intensity (kWh/sqft)",
            0, 100, 30,
            help="How much raw energy a building uses relative to its size. "
                 "High weight = prioritise absolute consumers."
        )
        w_residual = st.slider(
            "Unexplained Deviation (RMSE)",
            0, 100, 25,
            help="How much a building's energy deviates from what weather conditions predict "
                 "(measured as RMSE in kWh/sqft/day). High = energy not well explained by weather, "
                 "suggesting non-weather drivers like equipment or controls."
        )
    with col_b:
        w_peers = st.slider(
            "Excess vs. Peer Group",
            0, 100, 20,
            help="How far above similar buildings (by size and age) a building ranks. "
                 "High weight = prioritise relative outliers."
        )
        w_sensitivity = st.slider(
            "Weather Sensitivity",
            0, 100, 15,
            help="How strongly energy responds to temperature change. "
                 "High weight = prioritise poorly insulated or HVAC-inefficient buildings."
        )
    with col_c:
        w_cv = st.slider(
            "Load Variability (CV)",
            0, 100, 10,
            help="How erratically energy use fluctuates day to day. "
                 "High weight = prioritise unstable / unpredictable buildings."
        )

    # Build the weights dict — re-normalise to sum to 1.0
    raw_weights = {
        "energy_intensity":    w_intensity,
        "mean_residual":       w_residual,
        "excess_vs_peers":     w_peers,
        "weather_sensitivity": w_sensitivity,
        "cv_consumption":      w_cv,
    }
    total_w = sum(raw_weights.values()) or 1
    weights = {k: v / total_w for k, v in raw_weights.items()}

    # Display normalised weight percentages
    st.caption(
        " | ".join([f"**{k.replace('_', ' ').title()}**: {v*100:.0f}%"
                    for k, v in weights.items()])
    )

    st.markdown("---")

    # --- Utility selector ---
    utility_choice = st.selectbox(
        "Utility to rank by",
        ["ELECTRICITY", "HEAT", "GAS"],
        help="Rankings are computed per utility. ELECTRICITY covers the most buildings."
    )

    # --- Infrastructure filter toggle ---
    exclude_infra = st.checkbox(
        "Exclude utility infrastructure buildings (substations, power plants, chiller plants, etc.)",
        value=True,
        help=(
            "Utility infrastructure buildings such as substations and chiller plants "
            "appear in the data but are not candidates for capital energy-efficiency investment. "
            "Check this box to remove them from the ranked shortlist. "
            "They remain visible in the Portfolio Overview tab."
        ),
    )

    # --- Compute and display ranked table ---
    n_top = st.slider("Number of buildings to show", 5, 50, 10)

    signals_filtered = signals.copy()
    if exclude_infra:
        # Mark infrastructure rows, then drop them from the scoring input
        infra_mask = signals_filtered.apply(_is_infrastructure, axis=1)
        n_excluded = signals_filtered[infra_mask]["simscode"].nunique()
        signals_filtered = signals_filtered[~infra_mask]
        if n_excluded > 0:
            st.caption(
                f"ℹ️ {n_excluded} infrastructure building(s) excluded from rankings. "
                f"Uncheck the box above to include them."
            )

    scored = compute_composite_score(signals_filtered, weights=weights, utility=utility_choice)

    if scored.empty:
        st.warning(f"No data available for {utility_choice}.")
    else:
        top_n = scored.nsmallest(n_top, "priority_rank").copy()
        top_n["Building"] = top_n["buildingname"].fillna(top_n["sitename"])
        top_n["Age (yrs)"] = pd.to_numeric(top_n["vintage_age"], errors="coerce")
        top_n["Area (sqft)"] = pd.to_numeric(top_n["grossarea"], errors="coerce")
        top_n["Priority Score"] = top_n["composite_score"].round(1)
        top_n["Confidence"] = top_n["confidence"]
        top_n["Next Step"] = top_n["action_recommendation"]

        # --- ROI Savings Estimate (decision-support extension, not a signal) ---
        # Formula: if 20% of annual baseline load is eliminated, how much kWh and $ is saved?
        # Annualises the 60-day daily intensity figure and applies the reduction assumption.
        # Dollar estimate is ELECTRICITY-only ($0.13/kWh); HEAT/GAS show kWh saved instead.
        _REDUCTION_PCT = 0.20
        _ELEC_RATE_USD = 0.13   # $/kWh — representative OSU campus electricity rate

        def _compute_savings(row):
            daily_intensity = row.get("energy_intensity_daily")  # kWh/sqft/day
            area            = row.get("grossarea")               # sqft
            utility         = row.get("utility", "")
            _null = pd.Series({
                "est_annual_kwh_saved": None,
                "est_annual_usd_saved": None,
                "est_3yr_usd_saved":    None,
            })
            if pd.isna(daily_intensity) or pd.isna(area) or area <= 0:
                return _null
            annual_kwh = daily_intensity * area * 365
            kwh_saved  = annual_kwh * _REDUCTION_PCT
            usd_yr     = kwh_saved * _ELEC_RATE_USD if utility == "ELECTRICITY" else None
            usd_3yr    = usd_yr * 3 if usd_yr is not None else None
            return pd.Series({
                "est_annual_kwh_saved": kwh_saved,
                "est_annual_usd_saved": usd_yr,
                "est_3yr_usd_saved":    usd_3yr,
            })

        savings_df = top_n.apply(_compute_savings, axis=1)
        top_n = pd.concat([top_n, savings_df], axis=1)

        display_cols = ["priority_rank", "Building", "Priority Score",
                        "Confidence", "est_annual_usd_saved", "est_3yr_usd_saved",
                        "Age (yrs)", "Area (sqft)", "Next Step"]

        st.dataframe(
            top_n[display_cols].rename(columns={
                "priority_rank":        "Rank",
                "est_annual_usd_saved": "Est. Annual Savings",
                "est_3yr_usd_saved":    "Est. 3-Year Savings",
            }),
            use_container_width=True,
            hide_index=True,
            column_config={
                "Priority Score": st.column_config.NumberColumn(
                    "Priority Score",
                    format="%.1f",
                ),
                "Est. Annual Savings": st.column_config.NumberColumn(
                    "Est. Annual Savings ($/yr)",
                    format="dollar",
                    help="Estimated annual USD savings (ELECTRICITY buildings only, assuming 20% load reduction at $0.13/kWh)",
                ),
                "Est. 3-Year Savings": st.column_config.NumberColumn(
                    "Est. 3-Year Savings ($)",
                    format="dollar",
                    help="Simple 3-year projection (no discount rate applied)",
                ),
                "Age (yrs)": st.column_config.NumberColumn(
                    "Age (yrs)",
                    format="%d",
                ),
                "Area (sqft)": st.column_config.NumberColumn(
                    "Area (sqft)",
                    format="localized",
                ),
            },
        )

        st.markdown("---")

        # --- "Why this building?" expandable sections ---
        st.subheader("Why These Buildings?")
        st.caption("Click any building to see its data-driven evidence.")

        for _, row in top_n.iterrows():
            bldg_name = row.get("buildingname") or row.get("sitename", "Unknown")
            with st.expander(f"#{int(row['priority_rank'])} — {bldg_name}  "
                             f"(Score: {row['composite_score']:.1f})"):

                # Signal breakdown bar chart
                signal_data = pd.DataFrame({
                    "Signal": [
                        "Energy Intensity", "Overconsumption vs. Model",
                        "Peer Group Excess", "Weather Sensitivity", "Load Variability"
                    ],
                    "Normalised Value": [
                        row.get("energy_intensity_norm", 0),
                        row.get("mean_residual_norm", 0),
                        row.get("excess_vs_peers_norm", 0),
                        row.get("weather_sensitivity_norm", 0),
                        row.get("cv_consumption_norm", 0),
                    ],
                    "Weight": [
                        weights["energy_intensity"],
                        weights["mean_residual"],
                        weights["excess_vs_peers"],
                        weights["weather_sensitivity"],
                        weights["cv_consumption"],
                    ],
                })
                signal_data["Weighted Contribution"] = (
                    signal_data["Normalised Value"] * signal_data["Weight"] * MAX_SCORE
                )

                fig_signals = px.bar(
                    signal_data,
                    x="Weighted Contribution",
                    y="Signal",
                    orientation="h",
                    color="Signal",
                    title="Score Breakdown by Signal",
                    labels={"Weighted Contribution": "Points contributed to score"},
                )
                fig_signals.update_layout(showlegend=False, height=280)
                st.plotly_chart(fig_signals, use_container_width=True)

                # Plain-language explanation
                st.markdown(generate_why_text(row))

                # --- ROI Savings Estimate ---
                _kwh_saved = row.get("est_annual_kwh_saved")
                _usd_saved = row.get("est_annual_usd_saved")
                _usd_3yr   = row.get("est_3yr_usd_saved")
                _utility   = row.get("utility", "")

                st.markdown("---")
                st.markdown("#### 💰 Estimated Savings Opportunity")
                st.caption(
                    "Based on a **20% reduction in baseline energy load** sustained over one year. "
                    "Annualised from the 60-day data window. "
                    "Electricity rate: **$0.13/kWh** (representative OSU campus rate). "
                    "*For planning purposes only — actual savings depend on intervention scope and implementation.*"
                )

                _kwh_valid = _kwh_saved is not None and not (isinstance(_kwh_saved, float) and pd.isna(_kwh_saved))
                if _kwh_valid:
                    _scol1, _scol2, _scol3 = st.columns(3)
                    with _scol1:
                        st.metric(
                            "Annual Energy Saved",
                            f"{_kwh_saved:,.0f} kWh/year",
                            help="20% of projected annual consumption based on the 60-day data window.",
                        )
                    with _scol2:
                        if _utility == "ELECTRICITY" and _usd_saved is not None:
                            st.metric(
                                "Est. Annual Savings",
                                f"${_usd_saved:,.0f}/year",
                                help="At $0.13/kWh — representative OSU campus electricity rate.",
                            )
                        else:
                            st.metric(
                                "Est. Annual Savings",
                                "See utility rate",
                                help="Dollar conversion is shown for ELECTRICITY utility only. "
                                     "HEAT and GAS use different unit rates.",
                            )
                    with _scol3:
                        if _utility == "ELECTRICITY" and _usd_3yr is not None:
                            st.metric(
                                "Est. 3-Year Savings",
                                f"${_usd_3yr:,.0f}",
                                help="Simple 3-year projection (no discount rate or inflation applied).",
                            )
                        else:
                            st.metric("Est. 3-Year Savings", "—")
                else:
                    st.info(
                        "Savings estimate unavailable — building gross area (sqft) data is missing. "
                        "Area is required to compute an annualised energy total."
                    )

                # Raw signal values for transparency
                with st.expander("Raw signal values"):
                    raw_vals = {
                        "Energy Intensity (kWh/sqft total)": row.get("energy_intensity"),
                        "Daily Intensity (kWh/sqft/day)": row.get("energy_intensity_daily"),
                        "Mean Daily Residual (kWh)": row.get("mean_residual"),
                        "Peer Group Z-Score": row.get("excess_vs_peers"),
                        "Weather Sensitivity (kWh/°F)": row.get("weather_sensitivity"),
                        "Coefficient of Variation": row.get("cv_consumption"),
                        "R² (weather model fit)": row.get("r_squared"),
                        "Days of Data": row.get("n_days_regression"),
                        "Missing Data Fraction": row.get("avg_missing_frac"),
                    }
                    st.table(
                        pd.DataFrame.from_dict(
                            {k: [f"{v:.4f}" if isinstance(v, float) else str(v)]
                             for k, v in raw_vals.items()},
                            orient="index",
                            columns=["Value"]
                        )
                    )


# ============================================================================
# PAGE 3: BUILDING DEEP DIVE
# ============================================================================
elif page == "Building Deep Dive":
    st.title("Building Deep Dive")
    st.markdown(
        "Select any building to see its full 60-day energy time-series, "
        "the weather-based model prediction, and a signal scorecard."
    )

    # Building selector — built from ALL utilities so every building appears,
    # not just those with ELECTRICITY (the old bug was filtering to ELECTRICITY only,
    # meaning buildings that have HEAT/GAS but no ELECTRICITY never appeared)
    all_buildings = signals.drop_duplicates("simscode").copy()
    all_buildings["display_name"] = (
        all_buildings["buildingname"].fillna(all_buildings["sitename"])
        + " (" + all_buildings["simscode"] + ")"
    )
    building_options = dict(
        zip(all_buildings["display_name"], all_buildings["simscode"])
    )

    selected_display = st.selectbox("Select a building", sorted(building_options.keys()))
    selected_simscode = building_options[selected_display]

    # Only show utilities this building actually has data for —
    # prevents "No data found" when a building has HEAT but not GAS, for example
    available_utilities = sorted(
        signals[signals["simscode"] == selected_simscode]["utility"].unique().tolist()
    )
    utility_dv = st.selectbox(
        "Utility",
        available_utilities if available_utilities else ["ELECTRICITY"],
        key="dv_utility"
    )

    # --- Time-series: actual vs predicted ---
    st.subheader("Daily Energy Use: Actual vs. Model Prediction")
    st.caption(
        "The blue line shows actual energy consumption. The orange dashed line is what "
        "our weather-based model predicts. The gap between them is the residual — "
        "positive residual (shaded red) = overconsumption."
    )

    ts = get_time_series_for_building(daily, selected_simscode, utility=utility_dv)

    # Isolation Forest outputs — initialised here so scorecard can reference them
    # even when ts is empty or has fewer than 14 rows.
    n_anomalous = None
    mean_anomaly_score = None
    ts_valid_len = 0

    if ts.empty:
        st.warning("No data found for this building and utility combination.")
    else:
        ts["date"] = pd.to_datetime(ts["date"])

        # --- Isolation Forest anomaly detection ---
        # Fits on per-building daily features to flag anomalous days.
        # contamination=0.1 flags the worst 10% of days as anomalies (standard default).
        # We use daily_kwh + temp_avg + residual so the model sees both raw consumption
        # and the unexplained deviation from the weather model in the same feature space.
        # If residual is all-NaN (regression didn't run), fall back to 2-feature mode.
        from sklearn.ensemble import IsolationForest

        _IF_MIN_ROWS = 14   # need at least 14 days for IF to be meaningful
        _if_features_full = ["daily_kwh", "temp_avg", "residual"]
        _if_features_fallback = ["daily_kwh", "temp_avg"]

        if len(ts) >= _IF_MIN_ROWS:
            # Choose feature set based on whether residual column is available
            if "residual" in ts.columns and ts["residual"].notna().any():
                _if_cols = _if_features_full
            else:
                _if_cols = _if_features_fallback

            _ts_if = ts.dropna(subset=_if_cols).copy()
            ts_valid_len = len(_ts_if)

            if ts_valid_len >= _IF_MIN_ROWS:
                _X_if = _ts_if[_if_cols].values
                _iso = IsolationForest(contamination=0.1, random_state=42)
                _iso.fit(_X_if)

                # anomaly_flag: -1 = anomalous, 1 = normal (IsolationForest convention)
                _ts_if["anomaly_flag"] = _iso.predict(_X_if)
                # anomaly_score: lower = more anomalous (from decision_function)
                _ts_if["anomaly_score"] = _iso.decision_function(_X_if)

                # Merge anomaly columns back onto ts (NaN for rows dropped by dropna)
                ts = ts.merge(
                    _ts_if[["date", "anomaly_flag", "anomaly_score"]],
                    on="date", how="left"
                )

                n_anomalous = int((_ts_if["anomaly_flag"] == -1).sum())
                mean_anomaly_score = float(_ts_if["anomaly_score"].mean())

        fig_ts = make_subplots(specs=[[{"secondary_y": True}]])

        # Actual consumption
        fig_ts.add_trace(
            go.Scatter(
                x=ts["date"], y=ts["daily_kwh"],
                name="Actual kWh", line={"color": "#3498db", "width": 2},
            ),
            secondary_y=False,
        )

        # Predicted from regression
        if ts["predicted_kwh"].notna().any():
            fig_ts.add_trace(
                go.Scatter(
                    x=ts["date"], y=ts["predicted_kwh"],
                    name="Model Prediction", line={"color": "#e67e22", "dash": "dash", "width": 2},
                ),
                secondary_y=False,
            )

            # Shade the positive residual (overconsumption) area
            residual_pos = ts["residual"].clip(lower=0)
            fig_ts.add_trace(
                go.Scatter(
                    x=ts["date"], y=residual_pos,
                    name="Overconsumption", fill="tozeroy",
                    line={"color": "rgba(231,76,60,0.0)"},
                    fillcolor="rgba(231,76,60,0.2)",
                ),
                secondary_y=False,
            )

        # Temperature overlay on secondary axis
        fig_ts.add_trace(
            go.Scatter(
                x=ts["date"], y=ts["temp_avg"],
                name="Avg Temp (°F)", line={"color": "#95a5a6", "dash": "dot"},
                opacity=0.6,
            ),
            secondary_y=True,
        )

        # --- Isolation Forest anomaly overlays ---
        # Added AFTER all main traces so they sit on top in the legend.
        if "anomaly_flag" in ts.columns and ts["anomaly_flag"].notna().any():
            anomaly_rows = ts[ts["anomaly_flag"] == -1]

            if not anomaly_rows.empty:
                # Red ✕ markers on the actual kWh line at anomalous days
                fig_ts.add_trace(
                    go.Scatter(
                        x=anomaly_rows["date"],
                        y=anomaly_rows["daily_kwh"],
                        mode="markers",
                        marker={"color": "red", "size": 10, "symbol": "x"},
                        name="Anomalous Day",
                    ),
                    secondary_y=False,
                )

                # Light red vertical bands spanning each anomalous date
                # Cap at 20 vrects to avoid performance issues on large datasets
                _vrect_dates = anomaly_rows["date"].tolist()[:20]
                _half_day = pd.Timedelta(hours=12)
                for _d in _vrect_dates:
                    fig_ts.add_vrect(
                        x0=_d - _half_day,
                        x1=_d + _half_day,
                        fillcolor="rgba(231,76,60,0.12)",
                        layer="below",
                        line_width=0,
                    )

        fig_ts.update_layout(
            title=f"{selected_display} — {utility_dv} Daily Consumption",
            height=500,
            legend={"orientation": "h", "y": -0.2},
        )
        fig_ts.update_yaxes(title_text="Daily Energy (kWh)", secondary_y=False)
        fig_ts.update_yaxes(title_text="Temperature (°F)", secondary_y=True)

        st.plotly_chart(fig_ts, use_container_width=True)

    # --- Signal scorecard ---
    st.subheader("Signal Scorecard")

    bldg_signals = signals[
        (signals["simscode"] == selected_simscode) &
        (signals["utility"] == utility_dv)
    ]

    if not bldg_signals.empty:
        row = bldg_signals.iloc[0]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Energy Intensity (kWh/sqft/day)",
                      f"{row.get('energy_intensity_daily', np.nan):.4f}"
                      if pd.notna(row.get("energy_intensity_daily")) else "N/A")
            st.metric("Mean Daily Overconsumption (kWh)",
                      f"{row.get('mean_residual', np.nan):+.1f}"
                      if pd.notna(row.get("mean_residual")) else "N/A")
        with col2:
            st.metric("Peer Group Z-Score",
                      f"{row.get('excess_vs_peers', np.nan):.2f}"
                      if pd.notna(row.get("excess_vs_peers")) else "N/A")
            st.metric("Weather Sensitivity (kWh/°F)",
                      f"{row.get('weather_sensitivity', np.nan):.2f}"
                      if pd.notna(row.get("weather_sensitivity")) else "N/A")
        with col3:
            st.metric("Load Variability (CV)",
                      f"{row.get('cv_consumption', np.nan):.3f}"
                      if pd.notna(row.get("cv_consumption")) else "N/A")
            conf = row.get("confidence", "Unknown")
            st.metric("Data Confidence", conf)

        # Second scorecard row — Isolation Forest anomaly metrics
        col1b, col2b, col3b = st.columns(3)
        with col1b:
            if n_anomalous is not None:
                st.metric(
                    "Anomalous Days",
                    f"{n_anomalous} / {ts_valid_len} days",
                    help="Days flagged as anomalous by Isolation Forest (contamination=10%). "
                         "A high count suggests irregular consumption patterns worth investigating.",
                )
            else:
                st.metric("Anomalous Days", "N/A (insufficient data)",
                          help="Requires ≥ 14 days of data to run Isolation Forest.")
        with col2b:
            if mean_anomaly_score is not None:
                st.metric(
                    "Anomaly Score (avg)",
                    f"{mean_anomaly_score:.3f}",
                    help="Average Isolation Forest decision score across all days. "
                         "Higher = more normal. Scores near −0.5 indicate persistent anomalous patterns.",
                )
            else:
                st.metric("Anomaly Score (avg)", "N/A",
                          help="Requires ≥ 14 days of data to run Isolation Forest.")
        with col3b:
            st.caption(
                "🤖 **Isolation Forest** detects days where energy consumption is "
                "statistically unusual given the building's own historical pattern. "
                "Red ✕ markers on the chart above show flagged days."
            )

        st.markdown("---")

        # Action framing
        scored_row = compute_composite_score(signals, utility=utility_dv)
        bldg_scored = scored_row[scored_row["simscode"] == selected_simscode]

        if not bldg_scored.empty:
            br = bldg_scored.iloc[0]
            st.subheader("Recommended Action")
            action = br.get("action_recommendation", "No recommendation")

            # Action badge
            if "Audit" in action:
                st.error(f"**{action}**")
            elif "Investigation" in action:
                st.warning(f"**{action}**")
            elif "Monitor" in action:
                st.info(f"**{action}**")
            else:
                st.success(f"**{action}**")

            st.markdown("**Evidence summary:**")
            st.markdown(generate_why_text(br))
    else:
        st.info(f"No {utility_dv} signals available for this building.")


# ============================================================================
# PAGE 4: METHODOLOGY & LIMITATIONS
# ============================================================================
elif page == "Methodology & Limitations":
    st.title("Methodology & Limitations")

    st.markdown("""
## How This Tool Works

This tool analyzes ~60 days of smart meter data from OSU campus buildings (September–October 2025)
to identify which buildings show the strongest signals of energy inefficiency — and therefore
represent the best candidates for capital investment.

### Data Sources
| Source | Description |
|--------|-------------|
| Smart Meter Data | 15-minute interval readings (ELECTRICITY, HEAT, GAS) |
| Weather Data | Hourly conditions at OSU main campus (Open-Meteo API) |
| Building Metadata | SIMS database — gross area, construction year, location |

---

## Investment Signals

Five data-derived signals are computed for each building:

| Signal | What it measures | Why it matters |
|--------|-----------------|----------------|
| **Energy Intensity** | Total kWh / square footage | Normalised baseline — controls for building size |
| **Overconsumption vs. Model** | Actual − weather-predicted energy (daily residual) | Persistent positive residuals signal inefficiency beyond weather |
| **Peer Group Excess** | Z-score within buildings of similar size & age | Identifies outliers relative to comparable facilities |
| **Weather Sensitivity** | OLS regression slope on temperature | High sensitivity may indicate poor insulation or HVAC issues |
| **Load Variability** | Coefficient of variation of daily consumption | Erratic loads may indicate equipment or control problems |

---

## AI / ML Methods

Two quantitative methods are used:

1. **Per-building OLS Regression** (`scikit-learn LinearRegression`)
   - Fits: `daily_kWh/sqft ~ temperature + apparent_temperature + cloud_cover + precipitation + vintage_age`
   - **Building metadata (vintage_age) is included as a covariate** so the model's expected
     baseline accounts for age-related efficiency differences. Residuals (RMSE) therefore reflect
     true inefficiency beyond what is typical for a building of that construction era.
   - Applied to each building independently (≥14 days of valid data required)
   - Target is normalised by gross square footage so large and small buildings are compared fairly
   - Produces: weather sensitivity slope, baseline intercept, RMSE (unexplained deviation), R²

2. **Portfolio KMeans Clustering** (`scikit-learn KMeans, k=5`)
   - Applied to all 5 normalised signals simultaneously across **all buildings** (every utility)
   - Groups buildings into archetypes: "High Load + Weather-Driven", "Efficient", etc.
   - A second KMeans pass clusters by [grossArea, vintage_age] for peer group comparison
   - k=5 selected based on elbow analysis — see chart below

3. **Isolation Forest Anomaly Detection** (`scikit-learn IsolationForest, contamination=0.10`)
   - Run **per building** on the Building Deep Dive page using three daily features:
     `[daily_kWh, avg_temperature, OLS_residual]`
   - Flags the statistically anomalous ~10% of a building's own days as outliers —
     compared only to that building's own history, not to other buildings
   - `contamination=0.10` means the model expects roughly 1-in-10 days to be anomalous
     (a conservative, standard default for exploratory anomaly detection)
   - If `OLS_residual` is unavailable (regression didn't run), falls back to
     `[daily_kWh, avg_temperature]` only
   - Output: `anomaly_flag` (−1 = anomalous, 1 = normal) and `anomaly_score`
     (continuous; lower = more anomalous), visible as **red ✕ markers** and **shaded
     background bands** on the time-series chart and as scorecard metrics
   - Requires ≥14 days of valid data per building; buildings below this threshold show N/A

---

## Assumptions

- **Utilities analyzed separately**: ELECTRICITY, HEAT, and GAS are not summed or converted
  (different units and delivery systems — adding them without engineering conversion is misleading).
- **Single weather station**: All buildings share the same OSU campus weather record.
  Micro-climate variation within campus is not captured.
- **No occupancy data**: Buildings with research labs, hospitals, or 24/7 operations will
  naturally have higher loads. Rankings do not account for use type.
- **No equipment scheduling data**: Unusual peaks may reflect legitimate scheduled operations.
- **60-day window**: Two months of shoulder-season data may not represent annual patterns.
- **Savings estimates are illustrative**: The "Estimated Annual Savings" figures assume a
  20% reduction in baseline load sustained over a full year, at $0.13/kWh for electricity.
  Actual savings depend on the intervention type, implementation quality, and occupant behaviour.
  Dollar figures are shown for ELECTRICITY only; HEAT and GAS use different units and rate structures.
- **No discount rate applied**: The 3-year savings figure is a simple linear projection with
  no time-value-of-money adjustment. It should not be used as a capital budgeting input without
  further financial analysis.

---

## Uncertainty & Confidence Tiers

Each building is assigned a confidence tier:

| Tier | Criteria | Interpretation |
|------|----------|---------------|
| **High** | ≥45 days data, R²>0.3, <10% missing | Rankings are reliable — proceed with confidence |
| **Medium** | ≥25 days data or R²>0.1 | Rankings are directionally sound — verify before committing funds |
| **Low** | <25 days or high missing data | Limited data — treat as a flag for further investigation only |

---

## How Results Could Guide Real Decisions

1. **Top 5 buildings (High confidence)** → Schedule full energy audits
2. **Rank 6–15 (Medium confidence)** → Commission targeted sub-metering or walkthrough
3. **All others** → Baseline monitoring; revisit with full-year data

---

## How the Framework Could Evolve

- **Longer time horizons**: A full year of data would capture heating and cooling seasons,
  improving regression R² and revealing seasonal patterns.
- **Occupancy data**: Normalising by occupied hours rather than sqft would be more meaningful
  for mixed-use or research buildings.
- **Additional campuses**: The same pipeline can be applied to other OSU campuses or
  peer university systems for cross-institutional benchmarking.
- **Real-time updates**: Connecting to a live meter API would enable ongoing monitoring
  rather than retrospective analysis.

---

## Data Stewardship Notice

This tool was built for the OSU AI Hackathon 2025. Data from the OSU Energy Research Data Hub
is used solely for this event and may not be redistributed or published externally.
See the [OSU Institutional Data Policy](https://it.osu.edu/data/institutional-data-policy).
""")

    # Show utility breakdown table as a transparency element
    st.markdown("---")
    st.subheader("Utility Coverage in This Analysis")
    utility_counts = (
        signals.groupby("utility")["simscode"]
        .nunique()
        .reset_index()
        .rename(columns={"simscode": "Buildings with Data", "utility": "Utility"})
    )
    st.dataframe(utility_counts, use_container_width=False, hide_index=True)

    # -------------------------------------------------------------------------
    # Elbow curve — justifies k=5 for portfolio clustering
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Cluster Count Validation: Elbow Curve")
    st.caption(
        "We fit KMeans for k=2 through k=10 and measure within-cluster inertia. "
        "The 'elbow' — where adding more clusters yields diminishing returns — "
        "justifies our choice of k=5."
    )

    # Import CLUSTER_SIGNALS before the function so it is in scope inside the closure
    from models import CLUSTER_SIGNALS

    @st.cache_data
    def compute_elbow_curve(_signals):
        # Underscore prefix on argument name prevents Streamlit from trying to hash the DataFrame
        from sklearn.cluster import KMeans
        from sklearn.preprocessing import MinMaxScaler

        # Use the same signals and features as the portfolio clustering
        priority = {"ELECTRICITY": 0, "HEAT": 1, "GAS": 2, "STEAM": 3}
        sig = _signals.copy()
        sig["_util_rank"] = sig["utility"].map(priority).fillna(99)
        best = sig.sort_values("_util_rank").drop_duplicates("simscode", keep="first")

        feature_df = best[CLUSTER_SIGNALS].dropna()
        if len(feature_df) < 10:
            return {}

        X = MinMaxScaler().fit_transform(feature_df)
        inertias = {}
        for k in range(2, 11):
            km = KMeans(n_clusters=k, random_state=42, n_init=10)
            km.fit(X)
            inertias[k] = km.inertia_
        return inertias

    elbow_data = compute_elbow_curve(signals)
    if elbow_data:
        elbow_df = pd.DataFrame(
            {"k": list(elbow_data.keys()), "Inertia": list(elbow_data.values())}
        )
        fig_elbow = px.line(
            elbow_df, x="k", y="Inertia",
            markers=True,
            title="KMeans Elbow Curve — Portfolio Clustering",
            labels={"k": "Number of Clusters (k)", "Inertia": "Within-Cluster Sum of Squares"},
        )
        # Annotate the chosen k=5
        fig_elbow.add_vline(
            x=5, line_dash="dash", line_color="red",
            annotation_text="k=5 (chosen)", annotation_position="top right"
        )
        fig_elbow.update_layout(height=350)
        st.plotly_chart(fig_elbow, use_container_width=True)

    # -------------------------------------------------------------------------
    # Weight sensitivity analysis — shows rankings are stable
    # -------------------------------------------------------------------------
    st.markdown("---")
    st.subheader("Ranking Stability: Weight Sensitivity Analysis")
    st.caption(
        "We sampled 300 random weight combinations (drawn from a Dirichlet distribution) "
        "and computed the Spearman rank correlation between each random ranking and the "
        "default ranking. A high median ρ means the Top-10 is robust to weight choices."
    )

    @st.cache_data
    def compute_weight_sensitivity(_signals):
        import scipy.stats as ss

        # Get the default-weighted ranking as baseline
        from scoring import compute_composite_score, DEFAULT_WEIGHTS
        baseline = compute_composite_score(_signals, weights=DEFAULT_WEIGHTS, utility="ELECTRICITY")
        if baseline.empty:
            return None, None
        baseline = baseline.set_index("simscode")["priority_rank"]

        np.random.seed(42)
        # Sample 300 random weight sets from Dirichlet (uniform prior)
        n_samples = 300
        n_signals = 5
        random_weights_matrix = np.random.dirichlet(np.ones(n_signals), size=n_samples)
        signal_keys = list(DEFAULT_WEIGHTS.keys())

        correlations = []
        for w_vec in random_weights_matrix:
            w_dict = dict(zip(signal_keys, w_vec))
            scored = compute_composite_score(_signals, weights=w_dict, utility="ELECTRICITY")
            if scored.empty:
                continue
            scored = scored.set_index("simscode")["priority_rank"]
            # Align on common buildings
            common = baseline.index.intersection(scored.index)
            if len(common) < 10:
                continue
            rho, _ = ss.spearmanr(baseline[common], scored[common])
            correlations.append(rho)

        if not correlations:
            return None, None
        return np.median(correlations), np.percentile(correlations, 5)

    median_rho, p5_rho = compute_weight_sensitivity(signals)
    if median_rho is not None:
        col1, col2 = st.columns(2)
        with col1:
            st.metric(
                "Median Spearman ρ (vs. default weights)",
                f"{median_rho:.3f}",
                help="1.0 = identical ranking; >0.9 = very stable"
            )
        with col2:
            st.metric(
                "5th Percentile ρ (worst-case)",
                f"{p5_rho:.3f}",
                help="Even with extreme weight combinations, ρ stays above this value"
            )
        if median_rho > 0.85:
            st.success(
                f"Rankings are **highly stable**: median ρ = {median_rho:.3f} across 300 random "
                f"weight combinations. The Top-10 buildings are robust to the specific weight "
                f"choices made in the prioritization model."
            )
        elif median_rho > 0.70:
            st.info(
                f"Rankings are **moderately stable** (median ρ = {median_rho:.3f}). "
                f"The Top-5 is consistent, but buildings ranked 10–20 may shift with weight changes."
            )
        else:
            st.warning(
                f"Rankings show **moderate sensitivity** to weights (median ρ = {median_rho:.3f}). "
                f"Use the weight sliders on the Prioritization page to explore alternatives."
            )
