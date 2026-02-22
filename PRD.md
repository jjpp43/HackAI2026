# Product Requirements Document
## OSU Campus Energy Investment Prioritization Tool

**Version:** 1.0
**Date:** February 2026
**Context:** OSU AI Hackathon 2025 — Strategic Energy Investment Prioritization Challenge
**Status:** Prototype / Hackathon Submission

---

## Table of Contents

1. [Purpose & Problem Statement](#1-purpose--problem-statement)
2. [Users & Stakeholders](#2-users--stakeholders)
3. [Data Sources](#3-data-sources)
4. [System Architecture](#4-system-architecture)
5. [Data Pipeline](#5-data-pipeline)
6. [Investment Signals](#6-investment-signals)
7. [AI & ML Methods](#7-ai--ml-methods)
8. [Scoring & Ranking](#8-scoring--ranking)
9. [Application — UI Pages](#9-application--ui-pages)
10. [Confidence & Uncertainty](#10-confidence--uncertainty)
11. [Infrastructure Filtering](#11-infrastructure-filtering)
12. [Assumptions & Limitations](#12-assumptions--limitations)
13. [Technology Stack](#13-technology-stack)
14. [Project Structure](#14-project-structure)
15. [Key Design Decisions](#15-key-design-decisions)

---

## 1. Purpose & Problem Statement

### The Challenge

Ohio State University manages over 280 campus buildings consuming energy across electricity, heat, gas, and steam utilities. With limited capital budgets for energy improvement projects, facilities managers face a recurring planning question:

> **Which buildings should be prioritized first for energy investment — and how can data justify that decision?**

Historically, decisions have been made reactively: responding to complaints, relying on anecdotal evidence, or selecting buildings based on familiarity rather than quantitative performance signals. This approach misses systematic inefficiencies and cannot be defended to stakeholders.

### The Solution

This tool replaces guesswork with a **data-driven ranked shortlist** of campus buildings, generated automatically from 60 days of smart meter readings. It does not diagnose specific equipment faults or prescribe exact retrofits. Instead, it performs **portfolio-level screening and prioritization**: surfacing which buildings consistently deviate from expected energy behavior, controlling for weather, building size, and building age.

### Goals

- Analyze all available buildings (280+) over the full data window using automated, scalable methods — zero manual inspection
- Produce a ranked shortlist of top investment candidates supported by quantitative evidence
- Explain clearly why each building ranks highly, in language a non-technical decision-maker can act on
- Communicate uncertainty honestly through confidence tiers
- Allow stakeholders to explore how rankings change under different priorities via adjustable signal weights
- Frame output in terms of actionable next steps, not diagnoses

---

## 2. Users & Stakeholders

| Role | How they use the tool |
|------|----------------------|
| **Facilities Manager** | Views ranked shortlist, reads "Why this building?" explanations, decides which buildings to schedule for audits |
| **Capital Planning Officer** | Adjusts signal weights to reflect current investment priorities (e.g., emphasize peer comparison over raw intensity), exports rankings for budget proposals |
| **Sustainability Analyst** | Drills into Building Deep Dive for specific buildings, inspects actual vs. predicted time-series, validates confidence tier |
| **Hackathon Judge / Evaluator** | Reviews Methodology page to assess AI rigor, validation evidence, and stated limitations |

---

## 3. Data Sources

Three data sources are joined programmatically. No manual data preparation is required.

### 3.1 Smart Meter Data

| Property | Value |
|----------|-------|
| **Source** | OSU Energy Research Data Hub (c3ntinel) |
| **Format** | CSV (two files: September 2025, October 2025) |
| **Volume** | ~1.28 million rows across 286 buildings |
| **Granularity** | One row per building per utility per day (daily window summary) |
| **Utilities included** | ELECTRICITY, HEAT, GAS, STEAM |
| **Date range** | September 1 – October 31, 2025 |

**Key columns used:**

| Column | Description |
|--------|-------------|
| `simscode` | SIMS building identifier (join key to building metadata) |
| `sitename` | Human-readable site name |
| `utility` | Energy type (ELECTRICITY, HEAT, GAS, STEAM) |
| `readingtime` | Timestamp of the reading window |
| `readingvalue` | Energy consumed in a single 15-minute interval |
| `readingwindowsum` | **Sum of all readings in the 24-hour window — used as the true daily total** |
| `expectedwindowreadings` | Number of 15-minute slots expected (96 per day) |
| `missingwindowreadings` | Count of missing slots — used to compute data quality fraction |

> **Critical engineering note:** Each row represents a full daily window (96 expected 15-minute readings). `readingvalue` is a single-interval sample; `readingwindowsum` is the correct daily total and is what the pipeline uses.

### 3.2 Weather Data

| Property | Value |
|----------|-------|
| **Source** | Open-Meteo Historical Forecast API |
| **Format** | CSV |
| **Granularity** | Hourly observations at OSU main campus (single weather station) |
| **Date range** | September 1 – October 31, 2025 |

**Key columns used:**

| Column | Description |
|--------|-------------|
| `temperature_2m` | Air temperature at 2m above ground (°F) |
| `apparent_temperature` | Feels-like temperature accounting for humidity and wind (°F) |
| `precipitation` | Total precipitation in the hour (mm) |
| `cloud_cover` | Fraction of sky covered by clouds (%) |
| `relative_humidity_2m` | Relative humidity at 2m (%) |
| `direct_radiation` | Direct solar radiation (W/m²) |

### 3.3 Building Metadata (SIMS)

| Property | Value |
|----------|-------|
| **Source** | OSU Space Information and Management System (SIMS) |
| **Format** | CSV |
| **Coverage** | 1,410 buildings on record; ~286 with active meter data |

**Key columns used:**

| Column | Description |
|--------|-------------|
| `buildingnumber` | Building identifier (join key to meter data `simscode`) |
| `buildingname` | Official building name |
| `grossarea` | Gross floor area in square feet — used for all per-sqft normalizations |
| `constructiondate` | Construction date — used to derive `vintage_age` |
| `floorsaboveground` | Number of floors above ground |
| `campusname` | Campus (e.g., Columbus) |
| `address` | Street address |
| `latitude` / `longitude` | Geographic coordinates |

---

## 4. System Architecture

The system is structured as a five-module Python pipeline feeding a Streamlit web application.

```
┌──────────────────────────────────────────────────────┐
│                     Raw Data Sources                  │
│  Meter CSVs (Sept + Oct)  │  Weather CSV  │  SIMS CSV │
└────────────────┬─────────────────────────────────────┘
                 │
         data_loader.py
         ─────────────
         • Concatenate months
         • Fix simscode type (float → str)
         • Join meter ← weather (on hour-truncated timestamp)
         • Join meter ← building metadata (on simscode/buildingnumber)
         • Derive vintage_age, daily_kwh_per_sqft, missing_frac
         • Aggregate to daily totals (readingwindowsum)
                 │
         feature_engineering.py
         ──────────────────────
         • Signal 1: energy_intensity (kWh / sqft)
         • Signal 2: weather_sensitivity (OLS slope)
         • Signal 3: baseline_load (OLS intercept)
         • Signal 4: mean_residual / RMSE (kWh/sqft/day)
         • Signal 5: cv_consumption (std / mean)
         • Signal 6: excess_vs_peers (z-score via KMeans peer groups)
         • Confidence tier assignment
                 │
            models.py
            ─────────
         • Portfolio KMeans clustering (k=5, all signals)
         • PCA 2D projection for visualization
         • Archetype label assignment
                 │
           scoring.py
           ──────────
         • Min-max normalization per utility
         • Weighted composite score (0–100)
         • Priority ranking
         • Action recommendation (rule-based)
         • "Why this building?" plain-language explanation
                 │
             app.py (Streamlit)
             ──────────────────
         • Page 1: Portfolio Overview
         • Page 2: Building Prioritization
         • Page 3: Building Deep Dive
         • Page 4: Methodology & Limitations
```

All data processing is cached with `@st.cache_data` so navigation between pages is instant after the initial ~30-second load.

---

## 5. Data Pipeline

### 5.1 Loading & Joining (`data_loader.py`)

1. **Concatenate** September and October meter CSVs into one DataFrame
2. **Filter** to energy utilities only: ELECTRICITY, HEAT, GAS, STEAM (excludes instantaneous power types like ELECTRICAL_POWER, COOLING_POWER, STEAMRATE)
3. **Fix join key**: `simscode` is stored as a float string (e.g., `"338.0"`) in the meter data; converted via `str(int(float(x)))` to match the integer-string format in the building metadata
4. **Parse timestamps**: `readingtime` → datetime; truncated to the hour for weather joining
5. **Join weather**: left join meter ← weather on hour-truncated timestamp (all buildings share the single OSU campus weather station)
6. **Join building metadata**: left join meter ← SIMS on `simscode` = `buildingnumber`
7. **Derive features**:
   - `vintage_age` = 2025 − construction year
   - `missing_frac` = missing readings ÷ expected readings (per daily window)
8. **Flag data quality**: buildings with `missing_frac > 0.20` are flagged as lower confidence; they remain in the analysis but receive a Low or Medium confidence tier

### 5.2 Daily Aggregation (`data_loader.py` → `get_daily_building_summary`)

Aggregates to one row per building × utility × calendar date:

- `daily_kwh` = sum of `readingwindowsum` (true daily energy total)
- `daily_kwh_per_sqft` = `daily_kwh` ÷ `grossarea` (normalized for regression target)
- Daily weather averages: `temp_avg`, `apparent_temp_avg`, `cloud_avg`, `precip_sum`
- `missing_frac`: daily average of the per-reading missing fraction

---

## 6. Investment Signals

Five quantitative signals are computed for each building × utility combination. Each signal captures a distinct dimension of energy inefficiency.

| # | Signal | Computation | Unit | Interpretation |
|---|--------|-------------|------|----------------|
| 1 | **Energy Intensity** | Total 60-day kWh ÷ gross square footage | kWh / sqft | Absolute baseline consumption normalized for building size. High = heavy consumer per square foot. |
| 2 | **Weather Sensitivity** | OLS regression coefficient on temperature (`temp_avg`) | kWh/sqft/°F | How strongly energy responds to outdoor temperature. High = HVAC-dominant load, likely poor insulation or controls. |
| 3 | **Baseline Load** | OLS regression intercept (energy at average weather) | kWh/sqft/day | Non-weather-driven energy floor. High = substantial always-on or plug loads. |
| 4 | **Unexplained Deviation (RMSE)** | Root mean squared error of OLS residuals | kWh/sqft/day | How much daily energy deviates from the weather-based prediction on average. High = energy behavior not well explained by weather → non-weather inefficiency. |
| 5 | **Load Variability (CV)** | Standard deviation ÷ mean of daily `daily_kwh` | dimensionless | Coefficient of variation. High = erratic, unstable consumption patterns suggesting equipment cycling issues, scheduling gaps, or control problems. |
| 6 | **Excess vs. Peers** | Z-score of energy intensity within KMeans peer group | std. deviations | Compares each building only to buildings of similar size and construction era. Positive = above peer average; z > 2 = statistical outlier. |

> Signals 2, 3, and 4 are derived from the same OLS regression model. Signal 6 uses a separate KMeans peer-grouping step. All signals are independently normalized to [0, 1] before being combined into the composite score.

---

## 7. AI & ML Methods

### 7.1 Per-Building OLS Regression

**Algorithm:** Ordinary Least Squares Linear Regression (`sklearn.linear_model.LinearRegression`)

**Applied to:** Each building × utility combination independently

**Regression equation:**

```
daily_kWh/sqft  =  β₀  +  β₁·temp_avg  +  β₂·apparent_temp_avg
                        +  β₃·cloud_avg  +  β₄·precip_sum
                        +  β₅·vintage_age  +  ε
```

**Target variable:** `daily_kwh_per_sqft` (not raw kWh) — normalized by gross area so that residuals represent proportional inefficiency rather than absolute consumption. This prevents large buildings from dominating the unexplained deviation signal.

**Why `vintage_age` is included as a covariate:** Older buildings are structurally expected to consume more energy per square foot due to older insulation standards, less efficient equipment, and legacy systems. Including construction era as a regression feature means the model's predicted baseline already accounts for age. The resulting RMSE residual therefore reflects inefficiency *beyond what is typical for a building of that vintage* — a much fairer comparison signal.

**Minimum data requirement:** ≥ 14 days of valid (non-missing) readings. Buildings below this threshold are scored on the other four signals but receive NaN for the regression-based signals (weather_sensitivity, baseline_load, RMSE) and a Low confidence tier.

**Outputs per building:**
- `weather_sensitivity`: temperature coefficient β₁ (primary sensitivity signal)
- `baseline_load`: intercept β₀ (non-weather energy floor)
- `mean_residual`: RMSE of (actual − predicted), always ≥ 0
- `r_squared`: model fit quality, used in confidence tier assignment

**Note on signed residuals:** The signed mean of OLS residuals is always mathematically zero by definition (OLS minimizes sum of squared residuals, which ensures they cancel out symmetrically). RMSE is used instead because it captures the magnitude of deviation regardless of sign.

---

### 7.2 KMeans Peer Clustering

**Algorithm:** KMeans (`sklearn.cluster.KMeans`, k=5, n_init=10, random_state=42)

**Applied to:** ELECTRICITY buildings with known `grossarea` and `vintage_age`

**Purpose:** Groups buildings into peer clusters of similar size and construction era, enabling fair within-group comparison. A 1920s dormitory is only benchmarked against other similarly-sized, similarly-aged buildings — not against a modern research facility.

**Process:**
1. Extract `[grossarea, vintage_age]` features for all ELECTRICITY buildings
2. Apply `StandardScaler` to equalize feature scales before clustering
3. Fit KMeans with k=5
4. Compute z-score of `energy_intensity` within each cluster using `groupby().transform()`
5. Clip z-scores at 0 before scoring (buildings *below* their peer mean are not investment priorities)

**Output:** `excess_vs_peers` — a z-score indicating how far above the building's peer group mean its energy intensity sits.

---

### 7.3 KMeans Portfolio Clustering

**Algorithm:** KMeans (`sklearn.cluster.KMeans`, k=5, n_init=10, random_state=42)

**Applied to:** All buildings across all utilities (one row per building, preferring ELECTRICITY > HEAT > GAS > STEAM)

**Purpose:** Groups buildings into portfolio archetypes based on their full signal profile, revealing structural patterns across the campus energy portfolio.

**Process:**
1. Select one representative row per building (utility priority order)
2. Apply `MinMaxScaler` to normalize all 5 signals to [0, 1]
3. Fit KMeans with k=5
4. Label clusters with human-readable archetype names based on centroid ranks
5. Apply PCA (2 components) to project 5D signal space to 2D for visualization

**Cluster archetypes (rule-based labeling from centroid values):**

| Archetype | Centroid Profile |
|-----------|-----------------|
| High Load + Weather-Driven (Priority) | High intensity AND high weather sensitivity |
| High Baseline Load (Priority) | High intensity AND low weather sensitivity |
| Erratic / Unstable Load (Investigate) | High coefficient of variation |
| Efficient / Low Load (Reference) | Low intensity AND low sensitivity |
| Moderate Load (Monitor) | No dominant characteristic |

**k=5 validation:** An elbow curve (KMeans inertia for k=2 through k=10) is displayed in the Methodology page of the application, confirming that k=5 sits at the inflection point where adding more clusters yields diminishing reduction in within-cluster variance.

---

### 7.4 Principal Component Analysis (PCA)

**Algorithm:** PCA (`sklearn.decomposition.PCA`, n_components=2)

**Applied to:** The MinMax-scaled 5-signal matrix from portfolio clustering

**Purpose:** Dimensionality reduction for visualization only. The 2D PCA coordinates (`pca_x`, `pca_y`) are used to render the portfolio cluster scatter plot in the app. PCA is not used in scoring or ranking.

---

### 7.5 Min-Max Normalization

**Algorithm:** `sklearn.preprocessing.MinMaxScaler` (and manual equivalents in `scoring.py`)

**Applied to:** All 5 signals before composite score computation, per utility

**Purpose:** Ensures no single signal dominates the weighted sum due to its raw scale. Normalization is computed within each utility group so that kWh values for HEAT and GAS are not compared directly against ELECTRICITY values.

**Special handling:**
- `weather_sensitivity`: absolute value taken first (both heating and cooling sensitivity indicate poor efficiency)
- `excess_vs_peers`: clipped at 0 before normalization (buildings below their peer group mean do not receive positive scores for this signal)
- `mean_residual` (RMSE): used directly; always non-negative

---

### 7.6 Spearman Rank Correlation (Validation)

**Algorithm:** `scipy.stats.spearmanr`

**Purpose:** Validates that the default weight choices produce stable rankings. 300 random weight combinations are sampled from a Dirichlet distribution (uniform prior over the 5-signal weight simplex). For each random weight set, the full ranking is recomputed and the Spearman ρ between that ranking and the default-weight ranking is calculated. The median ρ and 5th-percentile ρ are reported in the Methodology page.

A median ρ > 0.85 indicates that the top-10 investment shortlist is robust to the specific weight choices — the ranking reflects genuine signal structure in the data rather than an artifact of parameter tuning.

---

## 8. Scoring & Ranking

### 8.1 Composite Priority Score

Each building receives a composite score from 0 to 100 (higher = stronger investment case):

```
score = 100 × (
    w₁ × norm(energy_intensity)
  + w₂ × norm(mean_residual)
  + w₃ × norm(excess_vs_peers)
  + w₄ × |norm(weather_sensitivity)|
  + w₅ × norm(cv_consumption)
)
```

**Default weights:**

| Signal | Default Weight | Rationale |
|--------|---------------|-----------|
| Energy Intensity | 30% | Most direct, universal efficiency indicator |
| Unexplained Deviation (RMSE) | 25% | Captures non-weather inefficiency after controlling for conditions |
| Excess vs. Peer Group | 20% | Fairest comparative signal (controls for size and age) |
| Weather Sensitivity | 15% | HVAC and envelope efficiency indicator |
| Load Variability (CV) | 10% | Secondary signal for equipment/control issues |

Weights are user-adjustable via sliders in the application (0–100 scale per signal). The app automatically re-normalizes them to sum to 100% regardless of slider values.

### 8.2 Ranking

Buildings are ranked by composite score within each utility type (rank 1 = highest priority). For buildings measured on multiple utilities (e.g., both ELECTRICITY and HEAT), a cross-utility aggregate rank is computed by averaging composite scores across all available utilities.

### 8.3 Action Recommendations

A rule-based function maps (score, confidence tier) to one of four action levels:

| Score | Confidence | Recommendation |
|-------|-----------|----------------|
| ≥ 70 | High or Medium | **Full Energy Audit** |
| ≥ 50 | Any | **Targeted Investigation** |
| ≥ 30 | Any | **Monitor — Review in Next Cycle** |
| < 30 | Any | **No Immediate Action** |

### 8.4 "Why This Building?" Explanations

A rule-based template system generates plain-English explanations for each building's ranking. Trigger conditions:

- `energy_intensity_norm > 0.7` → "High energy intensity" with absolute kWh/sqft/day figure
- `mean_residual_norm > 0.6` → "High unexplained deviation" with RMSE value in kWh/sqft/day
- `excess_vs_peers > 1.5` standard deviations → "Above peer group"
- `weather_sensitivity_norm > 0.7` → "High weather sensitivity" with slope in kWh/°F
- `cv_consumption_norm > 0.7` → "Unstable load pattern" with CV value
- `confidence == "Low"` → caveat noting limited data reliability

No large language model is used. All explanations are deterministic and auditable.

---

## 9. Application — UI Pages

The application is a four-page Streamlit app with sidebar navigation. Data is loaded and cached once on startup; subsequent page navigation is instant.

### Page 1: Portfolio Overview

Provides a campus-wide snapshot of all analyzed buildings.

- **Summary metrics:** total buildings analyzed, total meter readings processed, data window, count of High-confidence buildings
- **Top 20 bar chart:** horizontal bar chart of buildings ranked by composite score (ELECTRICITY), color-coded by confidence tier (High=green, Medium=orange, Low=red). Infrastructure buildings marked with ⚙️ symbol
- **Energy Intensity vs. Building Age scatter:** bubble chart with vintage_age (x), energy_intensity (y), grossarea (bubble size), confidence (color). Y-axis capped at 99th percentile of non-infrastructure buildings to prevent scale collapse from substation outliers
- **Portfolio cluster scatter:** 2D PCA projection of portfolio KMeans clusters, colored by archetype label. Reveals structural groupings across the full portfolio

### Page 2: Building Prioritization

The primary decision-support page — a ranked shortlist with adjustable weights.

- **Signal weight sliders:** five sliders (0–100) for each signal, auto-renormalized to 100% total
- **Utility selector:** ELECTRICITY, HEAT, or GAS
- **Infrastructure filter checkbox:** checked by default; excludes substations, chiller plants, boiler plants, and other utility infrastructure from the investment shortlist
- **Top-N slider:** configurable from 5 to 50 buildings
- **Ranked table:** building name, priority score, confidence tier, age, area, recommended next step
- **"Why These Buildings?" expandable sections:** one per ranked building, each showing:
  - Signal breakdown horizontal bar chart (contribution of each signal to the total score)
  - Plain-language evidence summary
  - Raw signal values table (collapsible)

### Page 3: Building Deep Dive

Detailed per-building time-series analysis and scorecard.

- **Building selector:** all buildings with any utility data (not limited to ELECTRICITY)
- **Utility selector:** auto-populated with only the utilities available for the selected building
- **Dual-axis time-series chart:** actual daily kWh (blue line), weather model prediction (orange dashed), overconsumption area (red shading), temperature overlay (gray dotted, secondary axis)
- **Signal scorecard:** six key metrics displayed as st.metric widgets
- **Recommended action badge:** color-coded (red = Audit, orange = Investigate, blue = Monitor, green = No action)
- **Evidence summary:** generate_why_text() output in Markdown

### Page 4: Methodology & Limitations

Transparency page for stakeholders and evaluators.

- Full methodology narrative: data sources, signal definitions, model descriptions
- Investment signals table (what each measures and why it matters for capital prioritization)
- Stated assumptions (single weather station, no occupancy data, utilities not summed)
- Confidence tier criteria table
- Decision guidance (how to act on the ranked output)
- Framework evolution roadmap (what would improve the tool with more data)
- Data stewardship notice (hackathon-only data use)
- Utility coverage table (buildings per utility type)
- **KMeans elbow curve:** inertia vs. k (k=2 through k=10) with k=5 annotated — validates cluster count choice
- **Weight sensitivity analysis:** Spearman ρ distribution across 300 random weight sets — validates ranking stability

---

## 10. Confidence & Uncertainty

Every building is assigned one of three confidence tiers, displayed prominently throughout the UI.

| Tier | Criteria | Interpretation |
|------|----------|----------------|
| **High** | ≥ 45 days of data AND R² > 0.3 AND < 10% missing readings | Rankings are reliable; proceed with confidence |
| **Medium** | ≥ 25 days of data OR R² > 0.1 | Rankings are directionally sound; verify before committing major funds |
| **Low** | < 25 days OR high missing data fraction | Limited data; treat as a flag for further investigation only |

The confidence tier affects action recommendations (score ≥ 70 alone is not sufficient for a Full Audit recommendation — Medium or High confidence is also required) and is used as a visual signal in all charts and tables.

---

## 11. Infrastructure Filtering

Certain buildings in the meter data are utility infrastructure — substations, chiller plants, boiler plants, pump stations, and central plants. These buildings:

- Are legitimate energy consumers in the data
- Often show extremely high energy intensity (100–10,000× higher than campus buildings, since they serve as distribution nodes)
- Are **not** candidates for capital energy-efficiency investment in the same sense as occupied campus buildings

A keyword-based filter (`_is_infrastructure()` in `app.py`) identifies these buildings using terms such as "substation," "chiller," "boiler plant," "pump station," "central plant," and others. Infrastructure buildings are:

- **Included** in the Portfolio Overview (for completeness; tagged with ⚙️)
- **Excluded by default** from the Building Prioritization ranked shortlist (user can uncheck the filter to include them)
- **Excluded** from the Energy Intensity vs. Building Age scatter chart (to prevent y-axis scale collapse)

---

## 12. Assumptions & Limitations

### Assumptions

| Assumption | Implication |
|------------|-------------|
| All buildings share a single campus weather station | Micro-climate variation across the campus (e.g., shading, wind corridors) is not captured |
| Utilities are analyzed separately (not summed) | ELECTRICITY kWh and HEAT kWh are not directly comparable without engineering unit conversion; combining them would be misleading |
| `readingwindowsum` is the correct daily total | One row per building per day; summing `readingvalue` would give only a single 15-minute interval's worth of energy |
| `vintage_age` is a sufficient proxy for building efficiency era | Does not capture renovations, envelope upgrades, or major equipment replacements that may have occurred since construction |
| OLS regression is an appropriate weather model | A linear model may underfit buildings with non-linear weather responses; more flexible models (e.g., gradient boosting) could capture threshold effects |

### Limitations

- **60-day window (shoulder season only):** September–October is a transition period. The full heating season (winter) and cooling season (summer) — when weather-energy relationships are strongest — are not represented. Rankings based on this window may not fully reflect annual performance
- **No occupancy data:** Research labs, hospitals, and 24/7 operations will naturally have higher baseline loads. The model cannot distinguish between legitimate high-occupancy load and genuine inefficiency
- **No equipment or schedule data:** Unusual peaks may reflect legitimate scheduled operations (fume hood testing, laboratory protocols) rather than inefficiency
- **Meter may represent shared service:** A single meter may serve multiple buildings or an entire district system; it does not necessarily represent isolated equipment performance
- **Missing building metadata:** Buildings without `grossarea` in SIMS cannot be size-normalized; they are excluded from energy intensity computation and receive Low confidence
- **Peer group validity:** With only 286 buildings and k=5 peer groups, some groups may contain as few as 20–30 buildings, making z-scores less statistically robust for small clusters

---

## 13. Technology Stack

### Core Libraries

| Library | Version | Role |
|---------|---------|------|
| **Python** | 3.12 | Runtime |
| **Streamlit** | ≥ 1.35.0 | Web application framework (multi-page UI, caching, widgets) |
| **pandas** | ≥ 2.0.0 | Data loading, merging, aggregation, groupby operations |
| **NumPy** | ≥ 1.26.0 | Numerical computation (RMSE, z-scores, array operations) |
| **scikit-learn** | ≥ 1.4.0 | LinearRegression, KMeans, StandardScaler, MinMaxScaler, PCA |
| **Plotly** | ≥ 5.20.0 | Interactive charts (bar, scatter, line, dual-axis time-series) |
| **SciPy** | ≥ 1.13.0 | Spearman rank correlation (`scipy.stats.spearmanr`) |

### AI/ML Techniques Summary

| Technique | Library | Purpose |
|-----------|---------|---------|
| OLS Linear Regression | scikit-learn | Weather-adjusted expected energy baseline; residual = inefficiency |
| KMeans Clustering (peer) | scikit-learn | Peer grouping by size + age for fair z-score comparison |
| KMeans Clustering (portfolio) | scikit-learn | Portfolio archetypes across all 5 signals |
| Principal Component Analysis | scikit-learn | 2D projection of 5-signal space for visualization |
| Min-Max Normalization | scikit-learn | Signal normalization before composite scoring |
| Standard Scaling | scikit-learn | Feature scaling before peer clustering |
| Z-Score (within-group) | pandas | Per-peer-group energy intensity outlier detection |
| Weighted Linear Scoring | custom | Composite 0–100 investment priority score |
| Spearman Rank Correlation | SciPy | Ranking stability / weight sensitivity validation |
| Dirichlet Sampling | NumPy | Random weight generation for sensitivity analysis |

---

## 14. Project Structure

```
osu_energy/
├── app.py                    # Streamlit application (4-page UI, caching, infrastructure filter)
├── data_loader.py            # Data loading, joining, and daily aggregation pipeline
├── feature_engineering.py   # Five investment signal computations (OLS + KMeans peer grouping)
├── models.py                 # Portfolio KMeans clustering, PCA, cluster archetype labeling
├── scoring.py                # Composite score, normalization, ranking, action recommendations
├── requirements.txt          # Python dependency versions
├── build_slides.py           # Script to generate .pptx presentation (python-pptx)
└── PRD.md                    # This document
```

**Data files** (not committed; loaded from `~/Downloads/` at runtime):
- `meter-data-sept-2025.csv`
- `meter-data-oct-2025.csv`
- `weather-sept-oct-2025.csv`
- `building_metadata.csv`

---

## 15. Key Design Decisions

### Why OLS and not a more complex model?

The rubric explicitly states: *"Model sophistication is less important than appropriateness, clarity, and robustness."* OLS is interpretable — every coefficient has a direct physical meaning (kWh per °F, kWh per % cloud cover). The model's fit quality (R²) can be honestly reported and used to communicate uncertainty. A neural network or gradient-boosted ensemble would produce better fit statistics but would make the residual signal harder to explain to a non-technical audience.

### Why normalize by square footage?

Without area normalization, larger buildings would always rank higher — a 200,000 sqft building using 1,000 kWh/day excess "looks" 10× worse than a 20,000 sqft building using 100 kWh/day excess, even if both are equally inefficient per square foot. Normalizing by `grossarea` makes the comparison proportional and fair.

### Why use RMSE instead of mean residual?

The signed mean of OLS residuals is mathematically guaranteed to be zero (OLS minimizes the sum of squared residuals, causing positive and negative errors to cancel exactly). RMSE measures the average *magnitude* of deviation regardless of sign — a building with high RMSE has energy behavior that is consistently poorly explained by weather, which is a meaningful inefficiency signal.

### Why include `vintage_age` in the regression?

Without vintage age as a covariate, a 1920s building using more energy per sqft than a 2020 building would show a large positive residual — but this may simply reflect its era of construction, not inefficiency relative to what is achievable. Including vintage age in the regression model means the predicted baseline already accounts for the building's age. The RMSE then captures *excess beyond what is typical for buildings of that era* — a much fairer and more actionable signal.

### Why keep utilities separate?

Electricity (kWh), heat (kWh thermal), and gas (kWh equivalent) are measured in different units, serve different end uses, and respond differently to weather. Summing them without engineering unit conversion or normalization would produce a meaningless aggregate. Each utility is scored independently; the cross-utility composite is an average of per-utility scores for buildings that have multiple utilities metered.

### Why use a keyword filter for infrastructure buildings?

The meter dataset includes utility infrastructure (substations, chiller plants, boiler plants) that are energy *distribution* assets rather than occupied buildings where efficiency investments make sense. Their energy intensity is orders of magnitude higher than campus buildings, which would collapse the y-axis of any visualization and distort the ranking. A transparent, keyword-based filter — rather than a hardcoded exclusion list — is easier to audit, extend, and explain to stakeholders.
