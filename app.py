"""
Tornado Forecasting Dashboard
==============================
Streamlit app with 4 tabs:
  1. Executive Summary
  2. Data Visualization
  3. Model Reports
  4. SHAP Plots & Interactive Prediction
"""

import os, pickle, warnings
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import shap

warnings.filterwarnings("ignore")


def _nn_forward(X, nn_weights):
    """Pure-numpy forward pass for the saved MLP weights."""
    h = np.array(X)
    for i, (W, b) in enumerate(nn_weights):
        h = h @ W + b
        if i < len(nn_weights) - 1:
            h = np.maximum(0, h)
    return h.flatten()

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="🌪️ Tornado Forecasting Dashboard",
    page_icon="🌪️",
    layout="wide",
    initial_sidebar_state="expanded",
)

RESULTS_PATH = os.path.join(os.path.dirname(__file__), "pipeline_results.pkl")

# ---------------------------------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.main-header {
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    padding: 2rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
.main-header h1 {
    color: #fff;
    font-size: 2.4rem;
    font-weight: 700;
    margin: 0;
}
.main-header p {
    color: #b8b8d0;
    font-size: 1rem;
    margin: 0.4rem 0 0 0;
}

.metric-card {
    background: linear-gradient(135deg, #1e1e2f 0%, #2a2a40 100%);
    border: 1px solid rgba(255,255,255,0.08);
    padding: 1.3rem;
    border-radius: 14px;
    text-align: center;
    box-shadow: 0 4px 20px rgba(0,0,0,0.2);
    transition: transform 0.2s;
}
.metric-card:hover {
    transform: translateY(-3px);
}
.metric-card .value {
    font-size: 2rem;
    font-weight: 700;
    color: #64ffda;
}
.metric-card .label {
    font-size: 0.85rem;
    color: #999;
    margin-top: 0.3rem;
}

.model-winner {
    background: linear-gradient(135deg, #0d7377, #14ffec);
    padding: 1.2rem 1.6rem;
    border-radius: 14px;
    color: #000;
    font-weight: 600;
    font-size: 1rem;
    text-align: center;
    box-shadow: 0 4px 20px rgba(20,255,236,0.3);
}

div[data-testid="stTabs"] button {
    font-weight: 600;
    font-size: 1.0rem;
}
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# LOAD DATA
# ---------------------------------------------------------------------------

@st.cache_data
def load_results():
    if not os.path.exists(RESULTS_PATH):
        return None
    with open(RESULTS_PATH, "rb") as f:
        return pickle.load(f)

payload = load_results()

if payload is None:
    st.error("⚠️ Pipeline results not found. Run `python ml_pipeline.py` first.")
    st.stop()

results       = payload["results"]
trained_models = payload["trained_models"]
scalers       = payload["scalers"]
shap_results  = payload["shap_results"]
feature_names = payload["feature_names"]
X             = payload["X"]
y             = payload["y"]
raw_df        = payload["raw_df"]

# ---------------------------------------------------------------------------
# HEADER
# ---------------------------------------------------------------------------
st.markdown("""
<div class="main-header">
    <h1>🌪️ Tornado Forecasting Dashboard</h1>
    <p>US Tornado Dataset 1950 – 2021 &nbsp;|&nbsp; Machine Learning Analysis &nbsp;|&nbsp; SHAP Interpretability</p>
</div>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# TABS
# ---------------------------------------------------------------------------
tab1, tab2, tab3, tab4 = st.tabs([
    "📋 Executive Summary",
    "📊 Descriptive Analytics",
    "🤖 Model Performance",
    "🔍 Explainability & Interactive Prediction",
])

# ===== TAB 1 — EXECUTIVE SUMMARY ==========================================
with tab1:
    st.markdown("## Executive Summary")

    # ------------------------------------------------------------------
    # 1) Clear description of the dataset and prediction task
    # ------------------------------------------------------------------
    st.markdown("### Dataset & Prediction Task")
    st.markdown(f"""
This project uses the **U.S. Tornado Dataset (1950–2021)**, a publicly available
record of **{len(raw_df):,} documented tornado events** compiled from NOAA Storm
Prediction Center archives. Every row in the dataset represents a single tornado
and includes information such as the **year and month** of occurrence, the
**starting and ending geographic coordinates** (latitude/longitude), the
**path length** (in miles) and **path width** (in yards) of the tornado's track,
the **number of injuries and fatalities**, the **U.S. state** where it touched
down, and — most importantly — the tornado's **magnitude** on the Fujita /
Enhanced Fujita (EF) scale, which ranges from 0 (minor damage) to 5
(catastrophic destruction). The prediction task is a **regression problem**: given
the geographic, temporal, and physical characteristics of a tornado event, the
goal is to forecast its **EF-scale magnitude**. The features available to the
models include month of occurrence, start latitude and longitude, path length,
path width, a haversine-derived path distance, cyclical (sine/cosine) month
encodings, the decade of occurrence, and a regional grouping of states (Tornado
Alley, Southeast, Midwest, Northeast, West, or Other).
""")

    # ------------------------------------------------------------------
    # 2) Why this problem matters — the "so what"
    # ------------------------------------------------------------------
    st.markdown("### Why This Matters")
    st.markdown("""
Tornadoes are among the most destructive and deadly natural disasters in the
United States, causing an average of roughly **80 fatalities and over 1,500
injuries per year** while inflicting billions of dollars in property damage.
Despite advances in radar technology and weather modeling, predicting a
tornado's intensity remains extremely challenging because magnitude is
traditionally assessed only *after* the damage has been surveyed. If we can
build reliable models that estimate tornado severity from readily observable
atmospheric and geographic indicators, emergency managers could issue
**more targeted warnings**, allocate **rescue and relief resources** more
efficiently, and help communities in high-risk corridors **prepare more
effectively**. Beyond immediate life-safety benefits, better magnitude
forecasts support **insurance risk modeling**, **infrastructure planning**,
and long-term **climate-adaptation strategies** for regions where tornado
frequency or intensity may be changing over time.
""")

    # ------------------------------------------------------------------
    # 3) Overview of approach and key findings
    # ------------------------------------------------------------------
    st.markdown("### Approach & Key Findings")

    best_name = min(results, key=lambda k: results[k]["mean_RMSE"])
    best = results[best_name]

    st.markdown(f"""
To build the forecasting models, the raw dataset was first cleaned and enriched
with engineered features — a **haversine-based path distance**, **cyclical
month encoding** (sine and cosine transforms so the model understands that
December and January are close together), a **decade indicator**, and a **regional
grouping** of states. Six regression algorithms of increasing complexity were
then trained and evaluated using **5-fold cross-validation** to ensure the
results are robust and not dependent on a single train/test split. The models
ranged from simple linear approaches (Linear Regression, LASSO, Ridge) to
tree-based and ensemble methods (CART Decision Tree, Random Forest, LightGBM
gradient boosting).

Across all six models, **{best_name}** achieved the best overall performance
with an average **RMSE of {best['mean_RMSE']:.4f}** and an **R² of
{best['mean_R2']:.4f}**, meaning it explains about
**{best['mean_R2']*100:.1f}%** of the variance in tornado magnitude. SHAP
(SHapley Additive exPlanations) analysis revealed that **path width** and
**path length** are consistently the most influential predictors — wider and
longer tornado tracks tend to correspond to higher-magnitude events. Geographic
location (latitude, longitude, and region) and the decade of occurrence also
contribute meaningful signal, while the month of the year has a smaller but
still measurable effect. The interactive prediction tool on the
**"Explainability & Interactive Prediction"** tab lets users adjust these inputs in real time and see
both a predicted magnitude and the SHAP-based explanation behind that
prediction.
""")

    # ------------------------------------------------------------------
    # Key dataset statistics cards
    # ------------------------------------------------------------------
    st.markdown("### Key Dataset Statistics")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        st.markdown(f"""<div class="metric-card"><div class="value">{len(raw_df):,}</div><div class="label">Total Tornadoes</div></div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class="metric-card"><div class="value">{raw_df['yr'].min()} – {raw_df['yr'].max()}</div><div class="label">Year Range</div></div>""", unsafe_allow_html=True)
    with c3:
        top_state = raw_df["st"].value_counts().idxmax()
        st.markdown(f"""<div class="metric-card"><div class="value">{top_state}</div><div class="label">Most Tornadoes (State)</div></div>""", unsafe_allow_html=True)
    with c4:
        st.markdown(f"""<div class="metric-card"><div class="value">{raw_df['mag'].mean():.2f}</div><div class="label">Mean Magnitude</div></div>""", unsafe_allow_html=True)

    st.markdown("")

    # Best model callout
    st.markdown(f"""
<div class="model-winner">
🏆 Best Model: <b>{best_name}</b> &nbsp;—&nbsp; MAE {best['mean_MAE']:.4f} &nbsp;|&nbsp; RMSE {best['mean_RMSE']:.4f} &nbsp;|&nbsp; R² {best['mean_R2']:.4f}
</div>
""", unsafe_allow_html=True)

    st.markdown("### All Models — Quick Comparison")
    summary_rows = []
    for name, m in results.items():
        summary_rows.append({
            "Model": name,
            "MAE (mean±std)": f"{m['mean_MAE']:.4f} ± {m['std_MAE']:.4f}",
            "RMSE (mean±std)": f"{m['mean_RMSE']:.4f} ± {m['std_RMSE']:.4f}",
            "R² (mean±std)": f"{m['mean_R2']:.4f} ± {m['std_R2']:.4f}",
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)

# ===== TAB 2 — DESCRIPTIVE ANALYTICS =======================================
with tab2:
    st.markdown("## Descriptive Analytics")

    # ------------------------------------------------------------------
    # 1.1 — Dataset Overview (basic statistics)
    # ------------------------------------------------------------------
    st.markdown("### Dataset Overview")
    st.markdown(
        "Before modeling, it is important to understand the raw dataset. The table "
        "below summarises the key structural properties of the data."
    )
    num_cols_raw = raw_df.select_dtypes(include="number").columns.tolist()
    cat_cols_raw = raw_df.select_dtypes(exclude="number").columns.tolist()
    overview_data = {
        "Metric": [
            "Total observations (rows)",
            "Raw columns in CSV",
            "Numerical features",
            "Categorical features",
            "Engineered model features",
            "Target variable",
        ],
        "Value": [
            f"{len(raw_df):,}",
            str(len(raw_df.columns)),
            f"{len(num_cols_raw)} ({', '.join(num_cols_raw[:8])}{'…' if len(num_cols_raw) > 8 else ''})",
            f"{len(cat_cols_raw)} ({', '.join(cat_cols_raw[:5])}{'…' if len(cat_cols_raw) > 5 else ''})",
            str(len(feature_names)),
            "mag (EF-scale magnitude, 0–5)",
        ],
    }
    st.dataframe(pd.DataFrame(overview_data), use_container_width=True, hide_index=True)
    st.caption(
        "The raw CSV contains both numerical columns (year, month, coordinates, "
        "path dimensions, injuries, fatalities) and categorical columns (state "
        "abbreviation, timezone, etc.). After feature engineering the model uses "
        f"{len(feature_names)} input features to predict tornado magnitude."
    )

    # ------------------------------------------------------------------
    # 1.2 — Target Distribution
    # ------------------------------------------------------------------
    col_a, col_b = st.columns(2)

    with col_a:
        st.markdown("### Tornado Magnitude Distribution (Target Variable)")
        fig = px.histogram(raw_df, x="mag", nbins=6, color_discrete_sequence=["#7c4dff"],
                           labels={"mag": "Magnitude"}, template="plotly_dark")
        fig.update_layout(bargap=0.1, height=380, margin=dict(t=30, b=30))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "This histogram shows the distribution of the target variable — tornado "
            "magnitude on the EF scale (0–5). The distribution is heavily "
            "right-skewed: the vast majority of tornadoes are EF-0 or EF-1 while "
            "EF-4 and EF-5 events are extremely rare. This imbalance means the "
            "models will naturally learn more about low-magnitude tornadoes. We "
            "address this by using error metrics (RMSE, MAE) that penalise large "
            "errors on rare high-magnitude events, and by evaluating predicted-vs-"
            "actual plots across the full magnitude range to confirm the models do "
            "not simply predict the mean."
        )

    # --- Tornadoes by Year ---
    with col_b:
        st.markdown("### Tornadoes per Year")
        yearly = raw_df.groupby("yr").size().reset_index(name="count")
        fig = px.line(yearly, x="yr", y="count", template="plotly_dark",
                      labels={"yr": "Year", "count": "Count"},
                      color_discrete_sequence=["#00e5ff"])
        fig.update_layout(height=380, margin=dict(t=30, b=30))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "This line chart tracks the annual count of reported tornadoes from "
            "1950 to 2021. The sharp upward trend beginning in the mid-1990s is "
            "largely attributed to improved detection technology (Doppler radar "
            "deployment) and expanded reporting rather than a true increase in "
            "tornado frequency, an important caveat when interpreting the data."
        )

    # ------------------------------------------------------------------
    # 1.3 — Feature Distributions and Relationships
    # ------------------------------------------------------------------
    col_c, col_d = st.columns(2)

    # --- Tornadoes by Month ---
    with col_c:
        st.markdown("### Tornadoes by Month")
        monthly = raw_df.groupby("mo").size().reset_index(name="count")
        month_labels = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        monthly["month_name"] = monthly["mo"].apply(lambda m: month_labels[m-1])
        fig = px.bar(monthly, x="month_name", y="count", template="plotly_dark",
                     labels={"month_name": "Month", "count": "Count"},
                     color="count", color_continuous_scale="Viridis")
        fig.update_layout(height=380, margin=dict(t=30, b=30))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Tornado activity in the U.S. is highly seasonal, peaking sharply "
            "in May and June when warm, moist Gulf air collides with cool, dry "
            "air masses. Winter months (November through February) experience "
            "significantly fewer tornadoes, which motivated the use of cyclical "
            "month encoding in the feature-engineering step."
        )

    # --- Top 15 States ---
    with col_d:
        st.markdown("### Top 15 States by Tornado Count")
        top_states = raw_df["st"].value_counts().head(15).reset_index()
        top_states.columns = ["State", "Count"]
        fig = px.bar(top_states, x="State", y="Count", template="plotly_dark",
                     color="Count", color_continuous_scale="Magma")
        fig.update_layout(height=380, margin=dict(t=30, b=30))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Texas leads all states by a wide margin, followed by Kansas and "
            "Oklahoma, the heart of Tornado Alley. This geographic concentration "
            "is why region was included as an engineered feature: location is a "
            "strong proxy for the atmospheric conditions that drive tornado formation."
        )

    # --- Bivariate: Boxplot of Magnitude by Region ---
    col_e, col_f = st.columns(2)

    with col_e:
        st.markdown("### Tornado Magnitude by Region (Box Plot)")
        region_df = raw_df.copy()
        # Import the region mapping from ml_pipeline logic
        _region_map = {
            "Tornado Alley": ["TX", "OK", "KS", "NE", "SD", "ND", "IA"],
            "Southeast": ["AL", "MS", "TN", "GA", "SC", "NC", "FL", "LA", "AR"],
            "Midwest": ["IL", "IN", "OH", "MI", "MO", "WI", "MN", "KY", "WV"],
            "Northeast": ["NY", "PA", "NJ", "CT", "MA", "NH", "VT", "ME", "RI", "MD", "DE", "VA", "DC"],
            "West": ["CA", "OR", "WA", "CO", "WY", "MT", "NM", "AZ", "UT", "NV", "ID", "HI", "AK"],
        }
        def _st_to_region(st_code):
            for r, states in _region_map.items():
                if st_code in states:
                    return r
            return "Other"
        region_df["region"] = region_df["st"].apply(_st_to_region)
        fig = px.box(
            region_df, x="region", y="mag", template="plotly_dark",
            color="region",
            labels={"region": "Region", "mag": "Magnitude"},
            category_orders={"region": ["Tornado Alley", "Southeast", "Midwest", "Northeast", "West", "Other"]},
        )
        fig.update_layout(height=420, margin=dict(t=30, b=30), showlegend=False)
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "This box plot breaks down tornado magnitude by geographic region, "
            "revealing how the target variable relates to location. Tornado Alley "
            "and the Southeast show slightly higher median magnitudes and wider "
            "interquartile ranges than the West or Northeast, confirming that the "
            "region feature carries predictive signal for magnitude."
        )

    # --- Bivariate: Violin Plot of Magnitude by Month ---
    with col_f:
        st.markdown("### Tornado Magnitude by Month (Violin Plot)")
        month_mag_df = raw_df.copy()
        month_mag_df["month_name"] = month_mag_df["mo"].apply(lambda m: month_labels[m-1])
        fig = px.violin(
            month_mag_df, x="month_name", y="mag", template="plotly_dark",
            color_discrete_sequence=["#7c4dff"], box=True,
            labels={"month_name": "Month", "mag": "Magnitude"},
            category_orders={"month_name": month_labels},
        )
        fig.update_layout(height=420, margin=dict(t=30, b=30))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            "Violin plots combine a box plot with a density estimate, showing both "
            "the median/IQR and the full shape of the distribution. Peak-season "
            "months (April–June) display a broader spread of magnitudes including "
            "more high-EF events, while winter months are tightly concentrated at "
            "low magnitudes. This pattern supports including month as a model feature."
        )

    # --- Geographic Scatter ---
    st.markdown("### Geographic Distribution of Tornadoes")
    sample_geo = raw_df.sample(n=min(5000, len(raw_df)), random_state=42)
    fig = px.scatter_mapbox(
        sample_geo, lat="slat", lon="slon", color="mag",
        color_continuous_scale="Turbo", size_max=6, zoom=3,
        mapbox_style="carto-darkmatter",
        labels={"slat": "Latitude", "slon": "Longitude", "mag": "Magnitude"},
        height=520,
    )
    fig.update_layout(margin=dict(t=10, b=10, l=10, r=10))
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Each point represents a tornado event, colored by its EF-scale magnitude. "
        "The map reveals a dense corridor stretching from central Texas northward "
        "through the Great Plains (classic Tornado Alley), along with a "
        "secondary concentration across the Southeast. Higher-magnitude events "
        "(warmer colors) cluster within these same corridors."
    )

    # ------------------------------------------------------------------
    # 1.4 — Correlation Heatmap
    # ------------------------------------------------------------------
    st.markdown("### Correlation Heatmap (Numeric Features)")
    numeric_cols = ["yr", "mo", "mag", "inj", "fat", "slat", "slon", "len", "wid"]
    corr = raw_df[numeric_cols].corr()
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", ax=ax,
                linewidths=0.5, square=True)
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout()
    st.pyplot(fig)
    st.caption(
        "This heatmap displays Pearson correlation coefficients between the numeric "
        "features in the dataset. Magnitude (mag) shows moderate positive correlations "
        "with path length (len ≈ 0.50) and path width (wid ≈ 0.52), the two strongest "
        "predictors. Injuries and fatalities also correlate with magnitude but were "
        "excluded from the model features because they are outcomes of the tornado, "
        "not information available before or during the event."
    )

# ===== TAB 3 — MODEL PERFORMANCE ==========================================
with tab3:
    st.markdown("## Model Performance")
    st.markdown(
        "All six regression models were evaluated using **5-fold cross-validation** "
        "to provide robust, unbiased performance estimates. The sections below "
        "present comparison charts, per-fold metric tables, hyperparameter "
        "settings, and predicted-vs-actual scatter plots for every model."
    )

    # ------------------------------------------------------------------
    # Model Comparison Table
    # ------------------------------------------------------------------
    st.markdown("### Model Comparison Table")
    model_names = list(results.keys())
    summary_rows = []
    for name, m in results.items():
        summary_rows.append({
            "Model": name,
            "MAE (mean ± std)": f"{m['mean_MAE']:.4f} ± {m['std_MAE']:.4f}",
            "RMSE (mean ± std)": f"{m['mean_RMSE']:.4f} ± {m['std_RMSE']:.4f}",
            "R² (mean ± std)": f"{m['mean_R2']:.4f} ± {m['std_R2']:.4f}",
        })
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)
    st.caption(
        "This table summarises each model's average MAE, RMSE, and R² across all "
        "five cross-validation folds, along with the standard deviation to indicate "
        "consistency. Lower MAE/RMSE and higher R² indicate better performance."
    )

    # ------------------------------------------------------------------
    # Bar charts — MAE & RMSE, then R²
    # ------------------------------------------------------------------
    st.markdown("### Performance Bar Charts")

    maes  = [results[n]["mean_MAE"] for n in model_names]
    rmses = [results[n]["mean_RMSE"] for n in model_names]
    r2s   = [results[n]["mean_R2"] for n in model_names]

    fig = go.Figure()
    fig.add_trace(go.Bar(name="MAE", x=model_names, y=maes, marker_color="#7c4dff"))
    fig.add_trace(go.Bar(name="RMSE", x=model_names, y=rmses, marker_color="#00e5ff"))
    fig.update_layout(
        barmode="group", template="plotly_dark", height=420,
        title="Model Comparison — MAE & RMSE (lower is better)",
        margin=dict(t=50, b=30),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption(
        "Grouped bar chart comparing Mean Absolute Error (MAE) and Root Mean "
        "Squared Error (RMSE) for every model. Tree-based ensemble methods "
        "(Random Forest, LightGBM) consistently achieve the lowest error values, "
        "while the simple linear models show higher error but greater stability."
    )

    fig_r2 = px.bar(x=model_names, y=r2s, template="plotly_dark",
                    labels={"x": "Model", "y": "R²"},
                    color=r2s, color_continuous_scale="Viridis",
                    title="R² Score (higher is better)")
    fig_r2.update_layout(height=380, margin=dict(t=50, b=30))
    st.plotly_chart(fig_r2, use_container_width=True)
    st.caption(
        "R² (coefficient of determination) measures the proportion of variance in "
        "tornado magnitude explained by each model. A value of 1.0 would indicate "
        "perfect prediction; values closer to 0 indicate the model does little "
        "better than predicting the mean."
    )

    # ------------------------------------------------------------------
    # Hyperparameters Table
    # ------------------------------------------------------------------
    st.markdown("### Best Hyperparameters per Model")
    st.markdown(
        "The table below reports the hyperparameter settings used for each model. "
        "These values were chosen based on domain knowledge and preliminary "
        "experimentation."
    )
    hyperparam_rows = []
    for name, model in trained_models.items():
        if name == "Neural Network":
            # Keras model — list architecture manually
            display_str = "layers=[128 ReLU, 64 ReLU, 1 Linear], optimizer=Adam, loss=MSE, epochs=100, batch=256"
            hyperparam_rows.append({"Model": name, "Hyperparameters": display_str})
            continue
        params = model.get_params()
        if name == "Linear Regression":
            display_params = {"fit_intercept": params.get("fit_intercept")}
        elif name == "LASSO":
            display_params = {"alpha": params.get("alpha"), "max_iter": params.get("max_iter")}
        elif name == "Ridge":
            display_params = {"alpha": params.get("alpha")}
        elif name == "CART":
            display_params = {"max_depth": params.get("max_depth"), "random_state": params.get("random_state")}
        elif name == "Random Forest":
            display_params = {
                "n_estimators": params.get("n_estimators"),
                "max_depth": params.get("max_depth"),
                "random_state": params.get("random_state"),
                "n_jobs": params.get("n_jobs"),
            }
        elif name == "LightGBM":
            display_params = {
                "n_estimators": params.get("n_estimators"),
                "max_depth": params.get("max_depth"),
                "learning_rate": params.get("learning_rate"),
                "random_state": params.get("random_state"),
            }
        else:
            display_params = params
        hyperparam_rows.append({
            "Model": name,
            "Hyperparameters": ", ".join(f"{k}={v}" for k, v in display_params.items()),
        })
    st.dataframe(pd.DataFrame(hyperparam_rows), use_container_width=True, hide_index=True)
    st.caption(
        "Linear models and the neural network used StandardScaler preprocessing. "
        "Tree-based models were trained on unscaled features. All models used "
        "the same 5-fold cross-validation splits (random_state=42) for fair comparison."
    )

    # ------------------------------------------------------------------
    # Neural Network Training History (loss curve)
    # ------------------------------------------------------------------
    nn_hist = results.get("Neural Network", {}).get("nn_history")
    if nn_hist is not None:
        st.markdown("### Neural Network Training History")
        st.markdown(
            "The plots below show the Keras MLP's training and validation loss "
            "(MSE) and MAE across epochs. Convergence of the training and "
            "validation curves indicates the model learned from the data without "
            "severe overfitting."
        )
        hist_left, hist_right = st.columns(2)
        with hist_left:
            fig_loss = go.Figure()
            fig_loss.add_trace(go.Scatter(
                y=nn_hist["loss"], mode="lines", name="Training Loss",
                line=dict(color="#7c4dff"),
            ))
            if "val_loss" in nn_hist:
                fig_loss.add_trace(go.Scatter(
                    y=nn_hist["val_loss"], mode="lines", name="Validation Loss",
                    line=dict(color="#00e5ff", dash="dash"),
                ))
            fig_loss.update_layout(
                template="plotly_dark", height=380,
                title="Loss (MSE) per Epoch",
                xaxis_title="Epoch", yaxis_title="MSE",
                margin=dict(t=50, b=30),
            )
            st.plotly_chart(fig_loss, use_container_width=True)
            st.caption(
                "The loss curve tracks the mean squared error (MSE) during training. "
                "A decreasing curve that flattens indicates the model has learned "
                "as much as it can from the data."
            )
        with hist_right:
            if "mae" in nn_hist:
                fig_mae = go.Figure()
                fig_mae.add_trace(go.Scatter(
                    y=nn_hist["mae"], mode="lines", name="Training MAE",
                    line=dict(color="#7c4dff"),
                ))
                if "val_mae" in nn_hist:
                    fig_mae.add_trace(go.Scatter(
                        y=nn_hist["val_mae"], mode="lines", name="Validation MAE",
                        line=dict(color="#00e5ff", dash="dash"),
                    ))
                fig_mae.update_layout(
                    template="plotly_dark", height=380,
                    title="MAE per Epoch",
                    xaxis_title="Epoch", yaxis_title="MAE",
                    margin=dict(t=50, b=30),
                )
                st.plotly_chart(fig_mae, use_container_width=True)
                st.caption(
                    "Mean absolute error during training. When the training and "
                    "validation MAE curves converge, the model generalises well to "
                    "unseen data."
                )

    # ------------------------------------------------------------------
    # Per-fold tables
    # ------------------------------------------------------------------
    st.markdown("### Per-Fold Cross-Validation Results")
    selected_model = st.selectbox("Select model:", model_names, key="fold_select")
    fold_df = results[selected_model]["folds"]
    st.dataframe(fold_df.style.format({"MAE": "{:.4f}", "RMSE": "{:.4f}", "R2": "{:.4f}"}),
                 use_container_width=True, hide_index=True)
    st.caption(
        "Individual fold-level metrics for the selected model. Reviewing per-fold "
        "results helps identify whether performance is consistent across data "
        "splits or if certain folds are significantly harder to predict."
    )

    # ------------------------------------------------------------------
    # Predicted vs Actual — all six models in a 3×2 grid
    # ------------------------------------------------------------------
    st.markdown("### Predicted vs Actual (Aggregated Test Folds)")
    st.markdown(
        "The scatter plots below show each model's predicted tornado magnitude "
        "versus the actual magnitude for all test-fold observations. Points closer "
        "to the dashed diagonal line indicate more accurate predictions."
    )

    grid_cols = st.columns(2)
    for idx, mname in enumerate(model_names):
        with grid_cols[idx % 2]:
            y_true = results[mname]["y_test"]
            y_pred = results[mname]["y_pred"]
            sample_idx = np.random.RandomState(42).choice(
                len(y_true), size=min(2000, len(y_true)), replace=False
            )
            fig = px.scatter(
                x=y_true[sample_idx], y=y_pred[sample_idx],
                labels={"x": "Actual Magnitude", "y": "Predicted Magnitude"},
                template="plotly_dark", opacity=0.4,
                color_discrete_sequence=["#ff6d00"],
            )
            fig.add_trace(go.Scatter(
                x=[0, 5], y=[0, 5], mode="lines",
                line=dict(dash="dash", color="white"), name="Perfect",
            ))
            fig.update_layout(
                height=400, margin=dict(t=40, b=30),
                title=f"{mname}",
                showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "Each scatter plot overlays a 2,000-point random sample of test-fold "
        "predictions against actual values. The white dashed line represents "
        "perfect prediction. Models that cluster tightly around this line (e.g., "
        "Random Forest and LightGBM) are producing more accurate magnitude "
        "estimates across the full EF-scale range."
    )

# ===== TAB 4 — EXPLAINABILITY & INTERACTIVE PREDICTION =====================
with tab4:
    st.markdown("## Explainability & Interactive Prediction")
    st.markdown(
        "This tab provides **model-level explainability** through SHAP (SHapley "
        "Additive exPlanations) plots, plus an **interactive predictor** that lets "
        "you set tornado feature values and see a real-time magnitude prediction "
        "along with a per-prediction SHAP waterfall explanation."
    )

    # ------------------------------------------------------------------
    # SHAP Summary Plots (full-width)
    # ------------------------------------------------------------------
    st.markdown("### SHAP Summary Plots")
    shap_model = st.selectbox(
        "Select model for SHAP analysis:", list(shap_results.keys()), key="shap_model"
    )
    sr = shap_results[shap_model]
    sv = sr["shap_values"]
    sample_data = sr["sample"]

    shap_left, shap_right = st.columns(2)

    with shap_left:
        st.markdown("#### Beeswarm Plot")
        fig_bee, ax_bee = plt.subplots(figsize=(10, 6))
        shap.summary_plot(sv, sample_data, feature_names=sr["feature_names"],
                          show=False, plot_size=None, max_display=15)
        plt.tight_layout()
        st.pyplot(fig_bee)
        plt.close()
        st.caption(
            "The beeswarm plot shows every sample's SHAP value for each feature. "
            "Each dot is a single observation; the color indicates the feature's "
            "actual value (red = high, blue = low). Features are sorted by overall "
            "importance. Wider horizontal spread means the feature has a larger "
            "impact on model predictions."
        )

    with shap_right:
        st.markdown("#### Feature Importance (Mean |SHAP|)")
        fig_bar, ax_bar = plt.subplots(figsize=(10, 6))
        shap.summary_plot(sv, sample_data, feature_names=sr["feature_names"],
                          plot_type="bar", show=False, plot_size=None, max_display=15)
        plt.tight_layout()
        st.pyplot(fig_bar)
        plt.close()
        st.caption(
            "This bar chart ranks features by their mean absolute SHAP value — a "
            "global measure of each feature's importance. Features at the top "
            "contribute the most to the model's predictions on average. Path width "
            "and path length typically dominate, consistent with domain knowledge "
            "that wider, longer tornado tracks correspond to higher magnitudes."
        )

    # ------------------------------------------------------------------
    # Interactive Prediction
    # ------------------------------------------------------------------
    st.markdown("---")
    st.markdown("### 🌪️ Interactive Tornado Predictor")
    st.markdown(
        "Use the controls below to set feature values for a hypothetical tornado "
        "scenario. The dashboard will show the model's **predicted EF-scale "
        "magnitude** in real time, followed by a **SHAP waterfall plot** that "
        "explains exactly how each feature pushed the prediction above or below "
        "the model's baseline."
    )

    ctrl_col, result_col = st.columns([2, 3])

    with ctrl_col:
        pred_model_name = st.selectbox(
            "Model for prediction:", list(trained_models.keys()), key="pred_model_name"
        )

        mo_val   = st.slider("Month", 1, 12, 5)
        slat_val = st.slider("Start Latitude", 24.0, 50.0, 35.0, 0.1)
        slon_val = st.slider("Start Longitude", -125.0, -65.0, -95.0, 0.1)
        len_val  = st.slider("Path Length (miles)", 0.0, 250.0, 5.0, 0.5)
        wid_val  = st.slider("Path Width (yards)", 0, 3000, 100, 10)
        pdist_val = st.slider("Path Distance (haversine mi)", 0.0, 250.0, 5.0, 0.5)
        decade_val = st.selectbox("Decade", sorted(X["decade"].unique()), index=6)
        region_select = st.selectbox(
            "Region", ["Tornado Alley", "Southeast", "Midwest", "Northeast", "West", "Other"]
        )

    # Build input row
    input_dict = {
        "mo": mo_val,
        "slat": slat_val,
        "slon": slon_val,
        "len": len_val,
        "wid": wid_val,
        "path_distance": pdist_val,
        "month_sin": np.sin(2 * np.pi * mo_val / 12),
        "month_cos": np.cos(2 * np.pi * mo_val / 12),
        "decade": decade_val,
    }
    # Region dummies
    for col in feature_names:
        if col.startswith("reg_") and col not in input_dict:
            input_dict[col] = 0
    for col in feature_names:
        if col.startswith("reg_"):
            region_label = col.replace("reg_", "")
            input_dict[col] = 1 if region_label == region_select else 0

    input_df = pd.DataFrame([input_dict])[feature_names]

    if pred_model_name in scalers:
        input_df = pd.DataFrame(
            scalers[pred_model_name].transform(input_df),
            columns=feature_names,
        )

    pred_raw = trained_models[pred_model_name]
    if pred_model_name == "Neural Network":
        nn_w = pred_raw["nn_weights"]
        prediction = float(_nn_forward(input_df.values, nn_w)[0])
    else:
        prediction = float(np.ravel(pred_raw.predict(input_df))[0])
    prediction = np.clip(prediction, 0, 5)

    with result_col:
        # Predicted value card
        mag_color = "#4caf50" if prediction < 1 else "#ff9800" if prediction < 3 else "#f44336"
        st.markdown(f"""
<div style="text-align:center; padding:1.5rem; background:linear-gradient(135deg,#1e1e2f,#2a2a40);
    border-radius:16px; border:1px solid rgba(255,255,255,0.08);
    box-shadow:0 4px 20px rgba(0,0,0,0.3);">
    <div style="font-size:0.9rem; color:#999;">Predicted Tornado Magnitude</div>
    <div style="font-size:3rem; font-weight:700; color:{mag_color};">{prediction:.2f}</div>
    <div style="font-size:0.85rem; color:#bbb;">EF Scale (0–5) &nbsp;|&nbsp; Model: {pred_model_name}</div>
</div>
""", unsafe_allow_html=True)
        st.caption(
            "The predicted magnitude is clipped to the valid EF-scale range of 0–5. "
            "Green indicates a weak tornado (EF-0), orange a moderate event (EF-1 to "
            "EF-2), and red a severe to violent tornado (EF-3+)."
        )

        # SHAP waterfall for this prediction
        st.markdown("#### SHAP Waterfall for This Prediction")
        if pred_model_name in shap_results:
            sr_pred = shap_results[pred_model_name]
            if pred_model_name in ("CART", "Random Forest", "LightGBM"):
                explainer = shap.TreeExplainer(trained_models[pred_model_name])
                if pred_model_name in scalers:
                    shap_input = pd.DataFrame(
                        scalers[pred_model_name].transform(pd.DataFrame([input_dict])[feature_names]),
                        columns=feature_names)
                else:
                    shap_input = pd.DataFrame([input_dict])[feature_names]
                sv_single = explainer.shap_values(shap_input)
                exp = shap.Explanation(
                    values=sv_single[0],
                    base_values=explainer.expected_value,
                    data=shap_input.values[0],
                    feature_names=feature_names,
                )
            elif pred_model_name in ("Linear Regression", "LASSO", "Ridge"):
                model_obj = trained_models[pred_model_name]
                scaler_obj = scalers[pred_model_name]
                raw_input_df = pd.DataFrame([input_dict])[feature_names]
                scaled_input = pd.DataFrame(
                    scaler_obj.transform(raw_input_df), columns=feature_names)
                explainer = shap.LinearExplainer(model_obj, scaled_input)
                sv_single = explainer.shap_values(scaled_input)
                exp = shap.Explanation(
                    values=sv_single[0],
                    base_values=explainer.expected_value,
                    data=scaled_input.values[0],
                    feature_names=feature_names,
                )
            elif pred_model_name == "Neural Network":
                nn_w = trained_models[pred_model_name]["nn_weights"]
                scaler_obj = scalers[pred_model_name]
                raw_input_df = pd.DataFrame([input_dict])[feature_names]
                scaled_input = pd.DataFrame(
                    scaler_obj.transform(raw_input_df), columns=feature_names)
                nn_bg = X.sample(n=min(100, len(X)), random_state=42)
                nn_bg_scaled = pd.DataFrame(
                    scaler_obj.transform(nn_bg), columns=feature_names)
                nn_predict_fn = lambda x: _nn_forward(x, nn_w)
                explainer = shap.KernelExplainer(nn_predict_fn, nn_bg_scaled)
                sv_single = explainer.shap_values(scaled_input, nsamples=100)
                exp = shap.Explanation(
                    values=sv_single[0],
                    base_values=float(explainer.expected_value),
                    data=scaled_input.values[0],
                    feature_names=feature_names,
                )
            else:
                exp = None

            if exp is not None:
                fig_wf, ax_wf = plt.subplots(figsize=(8, 5))
                shap.plots.waterfall(exp, max_display=12, show=False)
                plt.tight_layout()
                st.pyplot(fig_wf)
                plt.close()
                st.caption(
                    "The waterfall plot shows how each feature's value pushes the "
                    "prediction away from the model's base value (the average "
                    "predicted magnitude). Red bars push the prediction higher; blue "
                    "bars push it lower. The final predicted value appears at the top."
                )

# ---------------------------------------------------------------------------
# FOOTER
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align:center; color:#666; font-size:0.8rem;'>"
    "Tornado Forecasting Dashboard &nbsp;|&nbsp; MSIS 522A &nbsp;|&nbsp; Built with Streamlit, scikit-learn, LightGBM & SHAP"
    "</div>",
    unsafe_allow_html=True,
)
