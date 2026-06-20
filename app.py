"""
Crop Recommendation System — Streamlit Dashboard
FYP2  |  Multi-model ML + SHAP + LIME
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import plotly.figure_factory as ff
from plotly.subplots import make_subplots
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import shap
import lime
import lime.lime_tabular

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix, accuracy_score, f1_score
from sklearn.decomposition import PCA
import joblib
import copy
import io

# ─────────────────────────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="🌾 Crop Recommendation System",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
/* ── Google Font ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

/* ── Background ── */
.stApp { background: #0d1117; color: #e6edf3; }

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #161b22 0%, #0d1117 100%);
    border-right: 1px solid #30363d;
}
[data-testid="stSidebar"] * { color: #e6edf3 !important; }

/* ── Metric cards ── */
[data-testid="stMetric"] {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 12px;
    padding: 16px 20px;
}
[data-testid="stMetricValue"] { color: #58a6ff !important; font-weight: 700; font-size: 1.9rem !important; }
[data-testid="stMetricLabel"] { color: #8b949e !important; font-size: 0.8rem !important; text-transform: uppercase; letter-spacing: 0.05em; }
[data-testid="stMetricDelta"] { font-size: 0.8rem !important; }

/* ── Tab bar ── */
[data-testid="stTabs"] button {
    color: #8b949e;
    font-weight: 500;
    font-size: 0.9rem;
    border-radius: 8px 8px 0 0;
    transition: all .2s;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #58a6ff !important;
    border-bottom: 2px solid #58a6ff !important;
    background: #161b22;
}

/* ── Cards / containers ── */
.card {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 14px;
    padding: 1rem;
    margin-bottom: 0.75rem;
}
.section-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #58a6ff;
    margin-bottom: 4px;
}
.section-sub {
    font-size: 0.85rem;
    color: #8b949e;
    margin-bottom: 20px;
}

/* ── Hero banner ── */
.hero {
    background: linear-gradient(135deg, #1a2942 0%, #0d2137 50%, #0d1117 100%);
    border: 1px solid #1f6feb;
    border-radius: 18px;
    padding: 40px 48px;
    margin-bottom: 28px;
}
.hero-title {
    font-size: 2.6rem;
    font-weight: 800;
    background: linear-gradient(90deg, #58a6ff, #3fb950, #f0883e);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin: 0;
    line-height: 1.15;
}
.hero-sub {
    font-size: 1.05rem;
    color: #8b949e;
    margin-top: 10px;
    max-width: 680px;
}

/* ── Badge pills ── */
.badge {
    display: inline-block;
    padding: 3px 12px;
    border-radius: 999px;
    font-size: 0.75rem;
    font-weight: 600;
    margin-right: 6px;
}
.badge-blue  { background: #1f6feb33; color: #58a6ff; border: 1px solid #1f6feb; }
.badge-green { background: #2ea04333; color: #3fb950; border: 1px solid #2ea043; }
.badge-orange{ background: #f0883e33; color: #f0883e; border: 1px solid #f0883e; }
.badge-purple{ background: #8957e533; color: #d2a8ff; border: 1px solid #8957e5; }

/* ── Prediction result box ── */
.prediction-box {
    background: linear-gradient(135deg, #1a2942, #0d2137);
    border: 2px solid #58a6ff;
    border-radius: 16px;
    padding: 32px;
    text-align: center;
}
.prediction-crop {
    font-size: 2.4rem;
    font-weight: 800;
    color: #58a6ff;
    text-transform: capitalize;
}
.prediction-conf {
    font-size: 1rem;
    color: #8b949e;
    margin-top: 4px;
}

/* ── Slider labels ── */
.stSlider label { color: #8b949e !important; }

/* ── Divider ── */
hr { border-color: #30363d !important; margin: 20px 0; }

/* ── Info / warning boxes  ── */
[data-testid="stInfo"], [data-testid="stSuccess"],
[data-testid="stWarning"], [data-testid="stError"] {
    border-radius: 10px;
}

/* ── Select boxes ── */
[data-testid="stSelectbox"] > div > div {
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 8px;
    color: #e6edf3;
}

/* ── Number/text inputs ── */
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input {
    background: #161b22 !important;
    border: 1px solid #30363d !important;
    color: #e6edf3 !important;
    border-radius: 8px !important;
}

/* ── Progress bars ── */
[data-testid="stProgress"] > div > div {
    background: linear-gradient(90deg, #58a6ff, #3fb950) !important;
    border-radius: 999px;
}

/* scrollbar */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #0d1117; }
::-webkit-scrollbar-thumb { background: #30363d; border-radius: 3px; }

/* ── Compact layout: kill default Streamlit gaps ── */
.block-container { padding-top: 1.5rem !important; padding-bottom: 1rem !important; }
[data-testid="stVerticalBlock"] { gap: 0.5rem !important; }
[data-testid="stHorizontalBlock"] { gap: 1rem !important; align-items: flex-start !important; }
.stMarkdown p { margin-bottom: 0.25rem !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# CONSTANTS
# ─────────────────────────────────────────────────────────────────────────────
SEED = 42
FEATURES = ['N', 'P', 'K', 'temperature', 'humidity', 'ph', 'rainfall']
FEATURE_UNITS = {
    'N': 'mg/kg', 'P': 'mg/kg', 'K': 'mg/kg',
    'temperature': '°C', 'humidity': '%', 'ph': '', 'rainfall': 'mm'
}
FEATURE_ICONS = {
    'N': '🧪', 'P': '🧪', 'K': '🧪',
    'temperature': '🌡️', 'humidity': '💧', 'ph': '⚗️', 'rainfall': '🌧️'
}

PLOTLY_TEMPLATE = dict(
    paper_bgcolor="#0d1117",
    plot_bgcolor="#161b22",
    font=dict(color="#e6edf3", family="Inter"),
    xaxis=dict(gridcolor="#21262d", linecolor="#30363d", zerolinecolor="#30363d"),
    yaxis=dict(gridcolor="#21262d", linecolor="#30363d", zerolinecolor="#30363d"),
    colorway=["#58a6ff", "#3fb950", "#f0883e", "#d2a8ff",
               "#ff7b72", "#79c0ff", "#56d364", "#ffa657"],
)

CROP_EMOJI = {
    "rice": "🌾", "maize": "🌽", "chickpea": "🫘", "kidneybeans": "🫘",
    "pigeonpeas": "🫘", "mothbeans": "🫘", "mungbean": "🫘",
    "blackgram": "🫘", "lentil": "🌿", "pomegranate": "🍎",
    "banana": "🍌", "mango": "🥭", "grapes": "🍇", "watermelon": "🍉",
    "muskmelon": "🍈", "apple": "🍎", "orange": "🍊", "papaya": "🍈",
    "coconut": "🥥", "cotton": "🌸", "jute": "🌿", "coffee": "☕",
}

# ─────────────────────────────────────────────────────────────────────────────
# DATA & MODEL LOADING (cached)
# ─────────────────────────────────────────────────────────────────────────────
@st.cache_data(show_spinner=False)
def load_data():
    df = pd.read_csv("Crop_recommendation.csv")
    return df

# Human-readable display names for each pkl filename
_MODEL_DIR = "output/models"
_RESULTS_DIR = "output/results"

# Human-readable display names — keyed on bare filename (no directory prefix)
_PKL_DISPLAY = {
    "best_model.pkl":                 "⭐ Best Model (Random Forest)",
    "random_forest_model.pkl":        "Random Forest",
    "xgboost_model.pkl":              "XGBoost",
    "logistic_regression_model.pkl":  "Logistic Regression",
    "svm_rbf_ovo_model.pkl":          "SVM (RBF, OvO)",
}
# Models that need StandardScaler input
_SCALED_MODELS = {"Logistic Regression", "SVM (RBF, OvO)"}

@st.cache_resource(show_spinner=False)
def load_artifacts(df):
    """Discover & load all *_model.pkl files; fit LabelEncoder + scaler."""
    import glob, os
    le = LabelEncoder()
    y  = le.fit_transform(df["label"].values)
    X  = df[FEATURES].values

    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Collect pkl files from output/models/ — best_model.pkl first
    _best = os.path.join(_MODEL_DIR, "best_model.pkl")
    _rest = sorted(
        f for f in glob.glob(os.path.join(_MODEL_DIR, "*_model.pkl"))
        if os.path.basename(f) != "best_model.pkl"
    )
    pkl_files = [_best] + _rest

    fitted = {}
    for fpath in pkl_files:
        if os.path.exists(fpath):
            bare = os.path.basename(fpath)
            display = _PKL_DISPLAY.get(bare, bare.replace("_model.pkl", "").replace("_", " ").title())
            fitted[display] = joblib.load(fpath)

    return {
        "le": le, "X": X, "y": y,
        "scaler": scaler, "X_scaled": X_scaled,
        "fitted": fitted,
    }

@st.cache_data(show_spinner=False)
def compute_model_scores(_fitted, _X, _X_scaled, _y, _scaled_models):
    """Load CV results from cv_results.json if available, else fall back to training-set predictions."""
    import os

    # ── Prefer offline CV results (real holdout scores)
    _cv_path = os.path.join(_RESULTS_DIR, "cv_results.json")
    if os.path.exists(_cv_path):
        import json
        with open(_cv_path) as f:
            cv = json.load(f)  # list of {model, mean_f1, std_f1, mean_acc, std_acc}

        # Map cv model names to display names used in fitted
        _name_map = {
            "Logistic Regression": "Logistic Regression",
            "SVM (RBF, OvO)": "SVM (RBF, OvO)",
            "Random Forest": "Random Forest",
            "XGBoost": "XGBoost",
        }
        rows = []
        for r in cv:
            # Find matching display name in fitted keys
            display = next(
                (k for k in _fitted.keys() if _name_map.get(r["model"], r["model"]) in k),
                r["model"]
            )
            rows.append({
                "Model": display,
                "Accuracy": round(r["mean_acc"], 4),
                "Std Acc":  round(r["std_acc"], 4),
                "Macro-F1": round(r["mean_f1"], 4),
                "Std F1":   round(r["std_f1"], 4),
                "Source": "10-Fold CV",
            })
        return sorted(rows, key=lambda r: r["Macro-F1"], reverse=True), True

    # ── Fall back: training-set predictions (will be ~1.0 for tree models)
    rows = []
    for name, model in _fitted.items():
        Xi = _X_scaled if any(s in name for s in _scaled_models) else _X
        preds = model.predict(Xi)
        rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(_y, preds), 4),
            "Std Acc":  0.0,
            "Macro-F1": round(f1_score(_y, preds, average="macro", zero_division=0), 4),
            "Std F1":   0.0,
            "Source": "Training Set",
        })
    return sorted(rows, key=lambda r: r["Macro-F1"], reverse=True), False

@st.cache_resource(show_spinner=False)
def compute_shap(_models, _X, _X_scaled):
    """Compute SHAP independently for RF and XGBoost models."""
    from sklearn.ensemble import RandomForestClassifier
    try:
        from xgboost import XGBClassifier as _XGB
    except ImportError:
        _XGB = None

    rf_model  = next((m for m in _models["fitted"].values() if isinstance(m, RandomForestClassifier)), None)
    xgb_model = next((m for m in _models["fitted"].values() if _XGB and isinstance(m, _XGB)), None)

    if rf_model is None and xgb_model is None:
        return None

    def _shap_3d(model):
        exp = shap.TreeExplainer(model)
        sv  = exp.shap_values(_X)
        if isinstance(sv, list):
            arr = np.stack([np.abs(s) for s in sv], axis=2)
        else:
            arr = np.abs(sv)
            if arr.ndim == 2:
                arr = arr[..., np.newaxis]
        return arr, exp, sv

    # Fall back to the other model if one is missing
    fallback = rf_model or xgb_model
    rf_use   = rf_model  or fallback
    xgb_use  = xgb_model or fallback

    shap_3d_rf,  exp_rf,  sv_rf  = _shap_3d(rf_use)
    shap_3d_xgb, exp_xgb, sv_xgb = _shap_3d(xgb_use)

    return {
        "rf":           shap_3d_rf,
        "xgb":          shap_3d_xgb,
        "explainer_rf": exp_rf,
        "sv_rf_raw":    sv_rf,
    }

@st.cache_resource(show_spinner=False)
def get_lime_explainer(_X, _feature_names, _class_names):
    """Cache the LimeTabularExplainer so it is built only once per session."""
    return lime.lime_tabular.LimeTabularExplainer(
        training_data=_X,
        feature_names=_feature_names,
        class_names=_class_names,
        mode="classification",
        random_state=42,
    )

@st.cache_data(show_spinner=False)
def get_lime_cv_preds(_X, _y):
    """Cache 10-fold CV predictions used for correct/misclassified sample selection."""
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    _mdl = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=-1)
    _skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
    return cross_val_predict(_mdl, _X, _y, cv=_skf)

# ─────────────────────────────────────────────────────────────────────────────
# HELPER: plotly layout
# ─────────────────────────────────────────────────────────────────────────────
def apply_layout(fig, title="", height=None):
    upd = copy.deepcopy(PLOTLY_TEMPLATE)
    if title:
        upd["title"] = dict(text=title, font=dict(size=15, color="#e6edf3"))
    if height:
        upd["height"] = height
    fig.update_layout(**upd)
    return fig

# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding: 8px 0 20px;'>
      <div style='font-size:2.6rem;'>🌾</div>
      <div style='font-size:1.1rem; font-weight:700; color:#58a6ff;'>Crop Recommendation System</div>
      <div style='font-size:0.75rem; color:#8b949e; margin-top:3px;'>FYP2 Research Dashboard</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "**Navigation**",
        ["🏠 Overview",
         "📊 EDA Explorer",
         "⚙️ Model Training",
         "🔮 Crop Predictor",
         "🔍 XAI Explainer"],
        label_visibility="visible",
    )

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.75rem; color:#8b949e; line-height:1.8;'>
    <b style='color:#58a6ff;'>Dataset</b><br>
    2,200 samples · 22 crops<br>
    7 soil/climate features<br><br>
    <b style='color:#58a6ff;'>Models</b><br>
    Logistic Regression<br>
    SVM (RBF · OvO)<br>
    Random Forest<br>
    XGBoost<br><br>
    <b style='color:#58a6ff;'>Evaluation</b><br>
    10-Fold Stratified CV<br>
    Macro-F1 (primary)<br><br>
    <b style='color:#58a6ff;'>Explainability</b><br>
    SHAP · LIME
    </div>
    """, unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# LOAD DATA & ARTIFACTS
# ─────────────────────────────────────────────────────────────────────────────
df = load_data()

with st.spinner("📦 Loading pre-trained model …"):
    mdl = load_artifacts(df)

le       = mdl["le"]
X        = mdl["X"]
y        = mdl["y"]
scaler   = mdl["scaler"]
X_scaled = mdl["X_scaled"]
fitted   = mdl["fitted"]

# ─────────────────────────────────────────────────────────────────────────────
# ═══  PAGE: OVERVIEW
# ═══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.markdown("""
    <div class="hero">
      <p class="hero-title">🌾 CROP SUITABILITY PREDICTION USING SOIL AND ENVIRONMENTAL FACTORS</p>
      <p class="hero-sub">
        A transparent, high-reliability crop recommendation system built on
        multi-model machine learning with 10-fold stratified cross-validation
        and XAI explainability (SHAP + LIME).
      </p>
      <div style="margin-top:18px;">
        <span class="badge badge-blue">10-Fold CV</span>
        <span class="badge badge-green">SHAP Global XAI</span>
        <span class="badge badge-orange">LIME Local XAI</span>
        <span class="badge badge-purple">4 Models</span>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # ── Key Stats
    c1, c2, c3 = st.columns(3)
    with c1:
        st.metric("Dataset Size", "2,200", "samples")
    with c2:
        st.metric("Crop Classes", "22", "balanced")
    with c3:
        st.metric("Features", "7", "soil + climate")


    # ── Quick model leaderboard
    col_a, col_b = st.columns([3, 2])
    with col_a:
        st.markdown('<p class="section-title">📈 Model Leaderboard</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-sub">Ranked by Macro-F1 across 10-fold CV</p>', unsafe_allow_html=True)

        scores, is_cv = compute_model_scores(fitted, X, X_scaled, y, _SCALED_MODELS)
        medals = ["🥇", "🥈", "🥉"] + ["🔷"] * 10
        rank_df = pd.DataFrame([{
            "Rank": medals[i],
            "Model": r["Model"],
            "Macro-F1": f"{r['Macro-F1']:.4f}" + (f" ±{r['Std F1']:.4f}" if is_cv else ""),
            "Accuracy":  f"{r['Accuracy']:.4f}" + (f" ±{r['Std Acc']:.4f}" if is_cv else ""),
        } for i, r in enumerate(scores)])

        st.dataframe(
            rank_df,
            use_container_width=True,
            hide_index=True,
            column_config={
                "Rank": st.column_config.TextColumn(width="small"),
                "Model": st.column_config.TextColumn(width="medium"),
            }
        )

    with col_b:
        st.markdown('<p class="section-title">🌡️ Dataset Health</p>', unsafe_allow_html=True)
        st.markdown('<p class="section-sub">Integrity audit summary</p>', unsafe_allow_html=True)

        checks = [
            ("Missing values", df.isnull().sum().sum(), 0, "✅"),
            ("Duplicate rows", df.duplicated().sum(), 0, "✅"),
            ("Target classes", df["label"].nunique(), 22, "✅"),
            ("Samples", len(df), 2200, "✅"),
            ("Min class size", df["label"].value_counts().min(), 100, "✅"),
        ]
        for label, val, expected, icon in checks:
            match = "🟢" if val == expected else "🔴"
            st.markdown(
                f"<div style='display:flex;justify-content:space-between;"
                f"padding:6px 0;border-bottom:1px solid #21262d;'>"
                f"<span style='color:#8b949e;font-size:1.1rem;'>{label}</span>"
                f"<span style='color:#e6edf3;font-size:1.1rem;font-weight:600;'>{match} {val}</span>"
                f"</div>",
                unsafe_allow_html=True
            )

    # ── Feature overview
    st.markdown('<p class="section-title">📐 Feature Statistics</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Descriptive statistics for all 7 input features</p>', unsafe_allow_html=True)
    desc = df[FEATURES].describe().round(3)
    st.dataframe(desc, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# ═══  PAGE: EDA EXPLORER
# ═════════════════════════════════════════════════════════════════════════════
elif page == "📊 EDA Explorer":
    st.markdown('<p class="section-title">📊 Exploratory Data Analysis</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Interactive visualizations of the dataset\'s statistical structure</p>', unsafe_allow_html=True)

    eda_tabs = st.tabs(["📈 Distributions", "📦 Boxplots", "🔥 Correlation", "🔵 PCA", "🌿 Class View"])

    # ── Tab 1: Histograms
    with eda_tabs[0]:
        feat_sel = st.selectbox("Select feature", FEATURES, key="hist_feat")
        bins = st.slider("Bins", 10, 80, 30, key="hist_bins")

        fig = px.histogram(
            df, x=feat_sel,
            nbins=bins, opacity=0.85,
            color_discrete_sequence=["#58a6ff"],
            title=f"Distribution of {feat_sel}"
                  f" ({FEATURE_ICONS.get(feat_sel,'')} {FEATURE_UNITS.get(feat_sel,'')})"
        )
        apply_layout(fig, height=440)
        fig.update_traces(marker_line_width=0)
        st.plotly_chart(fig, use_container_width=True)

        col1, col2, col3 = st.columns(3)
        skew = df[feat_sel].skew()
        col1.metric("Skewness", f"{skew:.3f}")
        col2.metric("Mean", f"{df[feat_sel].mean():.3f}")
        col3.metric("Std Dev", f"{df[feat_sel].std():.3f}")

        # All features in one grid
        st.markdown("---")
        with st.expander("🔍 View All Feature Histograms Simultaneously", expanded=False):
            cols = st.columns(4)
            for i, feat in enumerate(FEATURES[:4]):
                with cols[i]:
                    mini_fig = px.histogram(df, x=feat, nbins=25, height=220,
                                            color_discrete_sequence=["#58a6ff"])
                    mini_fig.update_layout(**PLOTLY_TEMPLATE, margin=dict(l=10,r=10,t=30,b=10),
                                           title=dict(text=feat, font=dict(size=12)))
                    mini_fig.update_xaxes(title="")
                    mini_fig.update_yaxes(title="")
                    st.plotly_chart(mini_fig, use_container_width=True)
            cols2 = st.columns(4)
            for i, feat in enumerate(FEATURES[4:]):
                with cols2[i]:
                    mini_fig = px.histogram(df, x=feat, nbins=25, height=220,
                                            color_discrete_sequence=["#3fb950"])
                    mini_fig.update_layout(**PLOTLY_TEMPLATE, margin=dict(l=10,r=10,t=30,b=10),
                                           title=dict(text=feat, font=dict(size=12)))
                    mini_fig.update_xaxes(title="")
                    mini_fig.update_yaxes(title="")
                    st.plotly_chart(mini_fig, use_container_width=True)

    # ── Tab 2: Boxplots
    with eda_tabs[1]:
        feat_box = st.selectbox("Select feature", FEATURES, key="box_feat")
        sort_by  = st.selectbox("Sort crops by", ["Median (asc)", "Median (desc)", "Alphabetical"])

        order = df.groupby("label")[feat_box].median().sort_values()
        if sort_by == "Median (desc)": order = order[::-1]
        elif sort_by == "Alphabetical": order = pd.Series(sorted(order.index), index=sorted(order.index))

        fig = px.box(
            df, x="label", y=feat_box,
            color="label",
            category_orders={"label": list(order.index)},
            title=f"{feat_box} by Crop Label",
            points="outliers",
        )
        apply_layout(fig, height=500)
        fig.update_layout(showlegend=False)
        fig.update_xaxes(tickangle=35, title="")
        st.plotly_chart(fig, use_container_width=True)

        # Violin overlay toggle
        show_violin = st.toggle("Show as Violin", value=False)
        if show_violin:
            fig2 = px.violin(
                df, x="label", y=feat_box,
                color="label", box=True, points="outliers",
                category_orders={"label": list(order.index)},
                title=f"Violin — {feat_box}",
            )
            apply_layout(fig2, height=480)
            fig2.update_layout(showlegend=False)
            fig2.update_xaxes(tickangle=35, title="")
            st.plotly_chart(fig2, use_container_width=True)

    # ── Tab 3: Correlation
    with eda_tabs[2]:
        corr = df[FEATURES].corr().round(3)

        fig = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="RdBu_r",
            zmin=-1, zmax=1,
            title="Pearson Correlation Heatmap",
            aspect="auto",
        )
        apply_layout(fig, height=500)
        fig.update_layout(coloraxis_showscale=True)
        st.plotly_chart(fig, use_container_width=True)

        pk = corr.loc["P", "K"]
        # Find the strongest off-diagonal pair correctly
        corr_unstacked = corr.where(
            np.triu(np.ones(corr.shape), k=1).astype(bool)
        ).unstack().dropna().abs().sort_values(ascending=False)
        strongest_idx = corr_unstacked.index[0]
        strongest_val = corr.loc[strongest_idx[0], strongest_idx[1]]
        col1, col2 = st.columns(2)
        col1.metric("P–K Correlation", f"{pk:.4f}",
                    "Moderate positive" if pk > 0.3 else "Weak")
        col2.metric("Strongest Pair",
                    f"{strongest_idx[0]}–{strongest_idx[1]}",
                    f"r = {strongest_val:.4f}")

        st.markdown("---")
        st.markdown("##### Scatter Matrix")
        sel_feats = st.multiselect(
            "Select features (max 4)", FEATURES, default=FEATURES[:4],
            max_selections=4,
        )
        if len(sel_feats) >= 2:
            fig_scat = px.scatter_matrix(
                df, dimensions=sel_feats, color="label",
                opacity=0.45, height=520,
            )
            apply_layout(fig_scat)
            fig_scat.update_traces(diagonal_visible=False, showupperhalf=False)
            st.plotly_chart(fig_scat, use_container_width=True)
        else:
            st.info("Select at least 2 features to render the scatter matrix.", icon="ℹ️")

    # ── Tab 4: PCA (fixed 2D)
    with eda_tabs[3]:
        pca_obj = PCA(n_components=2, random_state=SEED)
        X_pca   = pca_obj.fit_transform(StandardScaler().fit_transform(X))
        var     = pca_obj.explained_variance_ratio_ * 100

        pca_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"])
        pca_df["label"] = le.inverse_transform(y)

        fig = px.scatter(
            pca_df, x="PC1", y="PC2", color="label",
            opacity=0.7,
            labels={"PC1": f"PC1 ({var[0]:.1f}%)",
                    "PC2": f"PC2 ({var[1]:.1f}%)"},
            title=f"2D PCA — {var[0]+var[1]:.1f}% variance explained (n=2 components)",
        )
        apply_layout(fig, height=520)
        st.plotly_chart(fig, use_container_width=True)

        # Scree plot (2 bars only)
        scree_fig = go.Figure(go.Bar(
            x=["PC1", "PC2"],
            y=var, marker_color="#58a6ff",
            text=[f"{v:.1f}%" for v in var], textposition="outside"
        ))
        apply_layout(scree_fig, "Scree Plot — Explained Variance per PC", height=280)
        st.plotly_chart(scree_fig, use_container_width=True)

    # ── Tab 5: Class View
    with eda_tabs[4]:
        crop_sel = st.selectbox("Select crop", sorted(df["label"].unique()))
        sub = df[df["label"] == crop_sel]

        emoji = CROP_EMOJI.get(crop_sel, "🌿")
        st.markdown(
            f"<div class='card'><span style='font-size:2rem;'>{emoji}</span>"
            f"<span style='font-size:1.3rem;font-weight:700;color:#58a6ff;margin-left:10px;'>"
            f"{crop_sel.title()}</span> "
            f"<span class='badge badge-blue'>{len(sub)} samples</span></div>",
            unsafe_allow_html=True
        )

        # Min-Max normalise feature means so all axes are [0, 1]
        feat_means_raw = np.array([sub[f].mean() for f in FEATURES])
        feat_mins = df[FEATURES].min().values
        feat_maxs = df[FEATURES].max().values
        feat_means_norm = (feat_means_raw - feat_mins) / (feat_maxs - feat_mins + 1e-9)
        r_vals = list(feat_means_norm) + [feat_means_norm[0]]  # close the polygon

        radar_fig = go.Figure(go.Scatterpolar(
            r=r_vals,
            theta=FEATURES + [FEATURES[0]],
            fill="toself",
            fillcolor="rgba(88,166,255,0.18)",
            line=dict(color="#58a6ff", width=2),
            name=crop_sel,
        ))
        apply_layout(radar_fig, f"Normalised Feature Profile — {crop_sel.title()} (Min-Max scaled)", height=420)
        radar_fig.update_layout(polar=dict(
            bgcolor="#161b22",
            radialaxis=dict(gridcolor="#30363d", color="#8b949e", range=[0, 1]),
            angularaxis=dict(gridcolor="#30363d", color="#e6edf3"),
        ))
        st.plotly_chart(radar_fig, use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Feature Mean ± Std**")
            stats = sub[FEATURES].agg(["mean", "std"]).round(3).T
            stats.columns = ["Mean", "Std"]
            st.dataframe(stats, use_container_width=True)
        with c2:
            comp_feat = st.selectbox("Compare against all crops", FEATURES, key="comp_feat")
            comp_fig = px.box(df, x="label", y=comp_feat, color="label",
                              points=False, height=300,
                              title=f"{comp_feat} — {crop_sel.title()} highlighted")
            apply_layout(comp_fig)
            comp_fig.update_layout(showlegend=False)
            comp_fig.update_xaxes(tickangle=45, title="")
            st.plotly_chart(comp_fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# ═══  PAGE: MODEL TRAINING
# ═════════════════════════════════════════════════════════════════════════════
elif page == "⚙️ Model Training":
    st.markdown('<p class="section-title">⚙️ Model Comparison</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">All loaded models evaluated on the full dataset — pre-trained, no live CV</p>', unsafe_allow_html=True)

    st.info("Models are pre-trained from `output/models/`. CV benchmarking was done in the Jupyter notebook (cell 4.7b saves `output/results/cv_results.json`).", icon="📦")

    scores, is_cv = compute_model_scores(fitted, X, X_scaled, y, _SCALED_MODELS)

    if is_cv:
        st.success("Showing **10-Fold CV results** loaded from `output/results/cv_results.json`.", icon="✅")
    else:
        st.warning("⚠️ `output/results/cv_results.json` not found — showing **training-set accuracy** (inflated for tree models). Run the notebook cell 4.7b to generate real CV scores.", icon="⚠️")
    cols = st.columns(min(len(scores), 4))
    medals = ["🥇","🥈","🥉","4️⃣","5️⃣"]
    for i, (r, col) in enumerate(zip(scores, cols)):
        col.metric(f"{medals[i]} {r['Model']}", f"{r['Macro-F1']:.4f}", f"Acc {r['Accuracy']:.4f}")

    comp_tab, cm_tab = st.tabs(["📊 Comparison", "🔲 Confusion Matrix"])

    with comp_tab:
        metric_choice = st.radio("Primary metric", ["Macro-F1", "Accuracy"], horizontal=True)
        m_key = "Macro-F1" if metric_choice == "Macro-F1" else "Accuracy"

        plot_df = pd.DataFrame(sorted(scores, key=lambda r: r[m_key], reverse=True))
        colors_bar = ["#58a6ff","#3fb950","#f0883e","#d2a8ff","#79c0ff"]

        bar_fig = go.Figure()
        for i, row in plot_df.iterrows():
            bar_fig.add_trace(go.Bar(
                name=row["Model"],
                x=[row["Model"]],
                y=[row[m_key]],
                marker_color=colors_bar[i % len(colors_bar)],
                text=f"{row[m_key]:.4f}",
                textposition="outside",
                textfont=dict(size=12, color="#e6edf3"),
            ))
        apply_layout(bar_fig, f"{metric_choice} — All Models (Full-Dataset Predictions)", height=420)
        bar_fig.update_layout(showlegend=False, barmode="group",
                              yaxis=dict(range=[0.85, 1.01]))
        st.plotly_chart(bar_fig, use_container_width=True)

        tbl_label = "Macro-F1 (10-Fold CV)" if is_cv else "Macro-F1 (Training Set)"
        tbl = pd.DataFrame([{
            "Rank": i+1,
            "Model": r["Model"],
            tbl_label: f"{r['Macro-F1']:.4f}" + (f" ±{r['Std F1']:.4f}" if is_cv else ""),
            "Accuracy": f"{r['Accuracy']:.4f}" + (f" ±{r['Std Acc']:.4f}" if is_cv else ""),
        } for i, r in enumerate(scores)])
        st.dataframe(tbl, use_container_width=True, hide_index=True)

    with cm_tab:
        from sklearn.model_selection import StratifiedKFold, cross_val_predict

        cm_model_name = st.selectbox("Select model", list(fitted.keys()), key="cm_sel")
        class_names = list(le.classes_)

        @st.cache_data(show_spinner=False)
        def _oof_preds(model_name):
            mdl_ = fitted[model_name]
            Xi_  = X_scaled if any(s in model_name for s in _SCALED_MODELS) else X
            cv_  = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)
            return cross_val_predict(mdl_, Xi_, y, cv=cv_, method="predict")

        with st.spinner(f"Running 10-fold CV on {cm_model_name} … (cached after first run)"):
            preds_cm = _oof_preds(cm_model_name)

        cm_full = confusion_matrix(y, preds_cm)

        normalize = st.toggle("Normalize (row ÷ support)", value=True)
        cm_plot  = cm_full.astype(float) / cm_full.sum(axis=1, keepdims=True) if normalize else cm_full
        fmt_vals = [[f"{v:.2f}" if normalize else str(int(v)) for v in row] for row in cm_plot]

        cm_fig = ff.create_annotated_heatmap(
            z=cm_plot,
            x=class_names, y=class_names,
            annotation_text=fmt_vals,
            colorscale="Blues",
            showscale=True,
        )
        apply_layout(cm_fig, f"Confusion Matrix — {cm_model_name} (10-Fold OOF)", height=680)
        cm_fig.update_xaxes(side="bottom", tickangle=40, title="Predicted")
        cm_fig.update_yaxes(autorange="reversed", title="True")
        cm_fig.update_layout(margin=dict(l=120, b=120))
        st.plotly_chart(cm_fig, use_container_width=True)

# ─────────────────────────────────────────────────────────────────────────────
# ═══  PAGE: CROP PREDICTOR
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔮 Crop Predictor":
    st.markdown('<p class="section-title">🔮 Crop Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Enter soil and climate conditions to get an AI-powered crop recommendation</p>', unsafe_allow_html=True)

    colL, colR = st.columns([5, 4], gap="large")

    with colL:
        st.markdown("##### 🧪 Soil Nutrients")

        c1, c2, c3 = st.columns(3)
        N_val = c1.number_input("Nitrogen (N)", 0, 150, 60,
                                help="Nitrogen content in soil (mg/kg)")
        P_val = c2.number_input("Phosphorus (P)", 5, 150, 60,
                                help="Phosphorus content (mg/kg)")
        K_val = c3.number_input("Potassium (K)", 5, 210, 40,
                                help="Potassium content (mg/kg)")

        st.markdown("##### 🌍 Climate Conditions")
        c4, c5 = st.columns(2)
        temp_val  = c4.slider("Temperature (°C)", 0.0, 50.0, 25.0, 0.1)
        humid_val = c5.slider("Humidity (%)", 10.0, 100.0, 70.0, 0.1)

        c6, c7 = st.columns(2)
        ph_val   = c6.slider("pH", 3.0, 10.0, 6.5, 0.01)
        rain_val = c7.slider("Rainfall (mm)", 20.0, 300.0, 100.0, 0.5)

        st.markdown("##### ⚙️ Model")
        model_names = list(fitted.keys())
        model_pick = st.selectbox("Choose model", model_names, index=0,
                                  help="⭐ Best Model is selected by default")

        st.info("Prediction updates automatically as you change inputs.", icon="ℹ️")

    with colR:
        user_X = np.array([[N_val, P_val, K_val, temp_val, humid_val, ph_val, rain_val]])
        m = fitted[model_pick]
        # Apply scaling for linear models
        needs_scale = any(s in model_pick for s in _SCALED_MODELS)
        user_X_input = scaler.transform(user_X) if needs_scale else user_X

        if hasattr(m, "predict_proba"):
            proba = m.predict_proba(user_X_input)[0]
        else:
            # OvO SVM without probability=True:
            # decision_function returns C(n_classes,2) pairwise scores → vote-count to n_classes
            n_cls = len(le.classes_)
            scores_ovo = m.decision_function(user_X_input)[0]  # shape (n_cls*(n_cls-1)/2,)
            votes = np.zeros(n_cls)
            k = 0
            for ci in range(n_cls):
                for cj in range(ci + 1, n_cls):
                    if scores_ovo[k] > 0:
                        votes[ci] += 1
                    else:
                        votes[cj] += 1
                    k += 1
            votes -= votes.max()
            exp_v = np.exp(votes)
            proba = exp_v / exp_v.sum()
        top_idx  = np.argsort(proba)[::-1]
        top_crop = le.classes_[top_idx[0]]
        top_conf = proba[top_idx[0]]

        emoji = CROP_EMOJI.get(top_crop, "🌿")

        st.markdown(f"""
        <div class="prediction-box">
          <div style='font-size:3.5rem;'>{emoji}</div>
          <div class="prediction-crop">{top_crop.title()}</div>
          <div class="prediction-conf">Confidence: <b style='color:#3fb950;'>{top_conf*100:.1f}%</b></div>
          <div style='margin-top:8px;'>
            <span class='badge badge-blue'>{model_pick}</span>
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Top-5 bar
        st.markdown("**Top 5 Recommendations**")
        top5_crops = [le.classes_[i] for i in top_idx[:5]]
        top5_probs = [proba[i]*100 for i in top_idx[:5]]

        bar_top5 = go.Figure(go.Bar(
            y=top5_crops[::-1], x=top5_probs[::-1],
            orientation="h",
            marker=dict(
                color=["#58a6ff","#3fb950","#f0883e","#d2a8ff","#79c0ff"][::-1],
            ),
            text=[f"{p:.1f}%" for p in top5_probs[::-1]],
            textposition="outside",
            textfont=dict(color="#e6edf3"),
        ))
        apply_layout(bar_top5, height=260)
        bar_top5.update_layout(margin=dict(l=100, r=60, t=10, b=10),
                               xaxis=dict(range=[0, 110], title="Confidence (%)"))
        bar_top5.update_yaxes(title="")
        st.plotly_chart(bar_top5, use_container_width=True)

        # Input value gauge
        st.markdown("**Input Feature Values**")
        feat_vals  = [N_val, P_val, K_val, temp_val, humid_val, ph_val, rain_val]
        feat_mins  = df[FEATURES].min().values
        feat_maxs  = df[FEATURES].max().values
        feat_norms = (np.array(feat_vals) - feat_mins) / (feat_maxs - feat_mins)

        for feat, norm, val, unit in zip(FEATURES, feat_norms, feat_vals, FEATURE_UNITS.values()):
            st.markdown(
                f"<div style='display:flex;align-items:center;gap:10px;margin-bottom:4px'>"
                f"<span style='width:90px;font-size:0.8rem;color:#8b949e;'>{feat}</span>"
                f"<div style='flex:1;background:#21262d;border-radius:999px;height:8px;overflow:hidden;'>"
                f"<div style='width:{norm*100:.1f}%;background:linear-gradient(90deg,#58a6ff,#3fb950);"
                f"height:100%;border-radius:999px;'></div></div>"
                f"<span style='width:70px;font-size:0.8rem;color:#e6edf3;text-align:right;'>"
                f"{val} {unit}</span></div>",
                unsafe_allow_html=True
            )

    # ── XAI Explanation (full-width, below both columns)
    st.markdown('<p class="section-title">🔍 Why this prediction?</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Local explanations for your specific input values</p>', unsafe_allow_html=True)

    from sklearn.ensemble import RandomForestClassifier
    try:
        from xgboost import XGBClassifier as _XGB
        _tree_cls = (RandomForestClassifier, _XGB)
    except ImportError:
        _tree_cls = (RandomForestClassifier,)

    is_tree_model = isinstance(fitted[model_pick], _tree_cls)
    user_row = np.array([N_val, P_val, K_val, temp_val, humid_val, ph_val, rain_val])

    shap_tab, lime_tab = st.tabs(["🌐 SHAP Explanation", "📍 LIME Explanation"])

    with shap_tab:
        if not is_tree_model:
            st.info("SHAP TreeExplainer only supports tree-based models (Random Forest, XGBoost). Switch to a tree model to see SHAP.", icon="ℹ️")
        else:
            with st.spinner("Computing SHAP …"):
                _shap_exp = shap.TreeExplainer(fitted[model_pick])
                _sv = _shap_exp.shap_values(user_row.reshape(1, -1))

            # _sv: list of arrays (one per class) or 3D array
            # Get SHAP values for the predicted class
            pred_cls_idx = int(np.argmax(proba))
            if isinstance(_sv, list):
                sv_pred = _sv[pred_cls_idx][0]  # (n_features,)
            else:
                sv_pred = _sv[0, :, pred_cls_idx] if _sv.ndim == 3 else _sv[0]

            shap_df = pd.DataFrame({
                "Feature": FEATURES,
                "Value": user_row.round(3),
                "SHAP": sv_pred.round(4),
            }).sort_values("SHAP", key=abs, ascending=False)

            shap_fig = go.Figure(go.Bar(
                x=shap_df["SHAP"],
                y=[f"{f} = {v}" for f, v in zip(shap_df["Feature"], shap_df["Value"])],
                orientation="h",
                marker_color=["#3fb950" if v > 0 else "#ff7b72" for v in shap_df["SHAP"]],
                text=[f"{v:+.4f}" for v in shap_df["SHAP"]],
                textposition="outside",
                textfont=dict(color="#e6edf3", size=11),
            ))
            apply_layout(shap_fig,
                f"SHAP — Feature contributions for predicting '{top_crop.title()}'",
                height=360)
            shap_fig.update_xaxes(title="SHAP value (green = supports, red = opposes)")
            shap_fig.update_yaxes(title="", autorange="reversed")
            shap_fig.update_layout(margin=dict(l=160, r=80))
            st.plotly_chart(shap_fig, use_container_width=True)

            top_shap = shap_df.iloc[0]
            direction = "supports" if top_shap["SHAP"] > 0 else "opposes"
            st.success(
                f"**Most influential feature:** `{top_shap['Feature']}` = {top_shap['Value']} "
                f"— SHAP {top_shap['SHAP']:+.4f} ({direction} **{top_crop.title()}**)",
                icon="💡"
            )

    with lime_tab:
        with st.spinner("Computing LIME …"):
            # Build a predict_fn that handles scaling + non-proba models
            def _pred_fn(arr):
                arr = np.array(arr)
                Xi = scaler.transform(arr) if needs_scale else arr
                if hasattr(fitted[model_pick], "predict_proba"):
                    return fitted[model_pick].predict_proba(Xi)
                else:
                    n_c = len(le.classes_)
                    out = np.zeros((len(arr), n_c))
                    for row_i, row in enumerate(Xi):
                        sc = fitted[model_pick].decision_function(row.reshape(1, -1))[0]
                        votes = np.zeros(n_c)
                        k = 0
                        for ci in range(n_c):
                            for cj in range(ci + 1, n_c):
                                if sc[k] > 0: votes[ci] += 1
                                else: votes[cj] += 1
                                k += 1
                        votes -= votes.max()
                        e = np.exp(votes); out[row_i] = e / e.sum()
                    return out

            _lime_exp = get_lime_explainer(X, FEATURES, list(le.classes_))
            _exp = _lime_exp.explain_instance(
                data_row=user_row,
                predict_fn=_pred_fn,
                num_features=7,
                top_labels=1,
                num_samples=500,
            )

        _top_lbl = _exp.top_labels[0]
        _weights = _exp.as_list(label=_top_lbl)
        lime_df = pd.DataFrame(_weights, columns=["Feature Condition", "Weight"])
        lime_df = lime_df.sort_values("Weight", key=abs, ascending=False)

        lime_fig = go.Figure(go.Bar(
            x=lime_df["Weight"],
            y=lime_df["Feature Condition"],
            orientation="h",
            marker_color=["#3fb950" if w > 0 else "#ff7b72" for w in lime_df["Weight"]],
            text=[f"{w:+.4f}" for w in lime_df["Weight"]],
            textposition="outside",
            textfont=dict(color="#e6edf3", size=11),
        ))
        apply_layout(lime_fig,
            f"LIME — Local explanation for predicting '{top_crop.title()}'",
            height=360)
        lime_fig.update_xaxes(title="LIME weight (green = supports, red = opposes)")
        lime_fig.update_yaxes(title="", autorange="reversed")
        lime_fig.update_layout(margin=dict(l=200, r=80))
        st.plotly_chart(lime_fig, use_container_width=True)

        top_lime = lime_df.iloc[0]
        direction_l = "supports" if top_lime["Weight"] > 0 else "opposes"
        st.success(
            f"**Strongest local factor:** `{top_lime['Feature Condition']}` "
            f"— weight {top_lime['Weight']:+.4f} ({direction_l} **{top_crop.title()}**)",
            icon="💡"
        )

# ─────────────────────────────────────────────────────────────────────────────
# ═══  PAGE: XAI EXPLAINER
# ═════════════════════════════════════════════════════════════════════════════
elif page == "🔍 XAI Explainer":
    st.markdown('<p class="section-title">🔍 Explainable AI (XAI)</p>', unsafe_allow_html=True)
    st.markdown('<p class="section-sub">Global SHAP importance + Local LIME explanations for individual predictions</p>', unsafe_allow_html=True)

    xai_tabs = st.tabs(["🌐 SHAP Global", "📍 LIME Local", "📊 SHAP vs Built-in"])

    # Pre-compute SHAP (cached)
    with st.spinner("Computing SHAP values … (cached after first load)"):
        shap_data = compute_shap(mdl, X, X_scaled)

    if shap_data is None:
        st.warning("No tree-based model found in loaded pkl files. SHAP requires Random Forest or XGBoost.", icon="⚠️")
        st.stop()

    with xai_tabs[0]:
        shap_model = st.radio("Model", ["Random Forest", "XGBoost"], horizontal=True)
        shap_3d = shap_data["rf"] if shap_model == "Random Forest" else shap_data["xgb"]

        # Mean |SHAP| per feature across all samples & classes
        imp = shap_3d.mean(axis=(0, 2))  # (n_features,)
        sorted_idx = np.argsort(imp)[::-1]

        shap_bar = go.Figure(go.Bar(
            x=imp[sorted_idx],
            y=[FEATURES[i] for i in sorted_idx],
            orientation="h",
            marker=dict(
                color=imp[sorted_idx],
                colorscale="Blues",
                showscale=False,
            ),
            text=[f"{v:.4f}" for v in imp[sorted_idx]],
            textposition="outside",
            textfont=dict(color="#e6edf3", size=12),
        ))
        apply_layout(shap_bar, f"SHAP — Mean |SHAP Value| per Feature ({shap_model})", height=400)
        shap_bar.update_layout(margin=dict(l=80, r=60))
        shap_bar.update_yaxes(autorange="reversed", title="")
        shap_bar.update_xaxes(title="Mean |SHAP Value|  (global importance)")
        st.plotly_chart(shap_bar, use_container_width=True)

        st.markdown("---")
        st.markdown("##### Feature Importance per Feature (across all samples)")

        # Distribution of per-sample SHAP (boxplot per feature)
        shap_mean_per_sample = shap_3d.mean(axis=2)  # (n_samples, n_features)
        shap_df = pd.DataFrame(shap_mean_per_sample, columns=FEATURES)

        box_shap = go.Figure()
        for feat in [FEATURES[i] for i in sorted_idx]:
            box_shap.add_trace(go.Box(
                x=shap_df[feat], name=feat,
                marker_color="#58a6ff",
                line_color="#79c0ff",
                orientation="h",
                boxmean=True,
            ))
        apply_layout(box_shap, "Distribution of |SHAP| Values per Feature", height=380)
        box_shap.update_xaxes(title="|SHAP Value|")
        box_shap.update_yaxes(title="")
        st.plotly_chart(box_shap, use_container_width=True)

        # Insights
        top_feat = FEATURES[sorted_idx[0]]
        st.success(
            f"**🔑 Most important feature:** `{top_feat}` "
            f"with mean |SHAP| = {imp[sorted_idx[0]]:.4f}  "
            f"— This feature contributes most to model decisions across all {len(X)} samples.",
            icon="💡"
        )

    with xai_tabs[1]:
        st.markdown("##### 📍 Local Explanation for a Single Sample")

        # Sample selector
        sel_mode = st.radio(
            "Sample selection",
            ["Custom Index", "Random Correct", "Random Misclassified"],
            horizontal=True
        )

        # Use best/first available tree model for LIME sample selection
        from sklearn.ensemble import RandomForestClassifier
        lime_model = next(
            (m for m in fitted.values() if isinstance(m, RandomForestClassifier)),
            list(fitted.values())[0]
        )
        oof_preds_lime  = get_lime_cv_preds(X, y)
        correct_idx_arr = np.where(oof_preds_lime == y)[0]
        wrong_idx_arr   = np.where(oof_preds_lime != y)[0]

        if sel_mode == "Custom Index":
            idx = st.number_input("Sample index (0–2199)", 0, len(X)-1, 0, step=1)
        elif sel_mode == "Random Correct":
            if st.button("🎲 Pick random correct sample"):
                st.session_state["lime_idx"] = int(np.random.choice(correct_idx_arr))
            idx = st.session_state.get("lime_idx", int(correct_idx_arr[0]))
        else:
            if len(wrong_idx_arr) > 0:
                if st.button("🎲 Pick random misclassified sample"):
                    st.session_state["lime_idx_bad"] = int(np.random.choice(wrong_idx_arr))
                idx = st.session_state.get("lime_idx_bad", int(wrong_idx_arr[0]))
            else:
                st.success("✅ No misclassified samples — model is perfect on training data!")
                idx = 0

        true_label = le.classes_[y[idx]]
        pred_label = le.classes_[oof_preds_lime[idx]]
        is_correct = (true_label == pred_label)

        col_info1, col_info2, col_info3 = st.columns(3)
        col_info1.metric("Sample Index", idx)
        col_info2.metric("True Label", f"{CROP_EMOJI.get(true_label,'🌿')} {true_label.title()}")
        col_info3.metric(
            "OOF Prediction",
            f"{CROP_EMOJI.get(pred_label,'🌿')} {pred_label.title()}",
            "✅ Correct" if is_correct else "❌ Wrong",
            delta_color="normal" if is_correct else "inverse",
        )

        # Sample feature values
        sample_vals = X[idx]
        feat_df = pd.DataFrame({
            "Feature": FEATURES,
            "Value": sample_vals.round(3),
            "Unit": list(FEATURE_UNITS.values()),
        })
        st.dataframe(feat_df, use_container_width=True, hide_index=True)

        # LIME explanation
        with st.spinner("Computing LIME explanation …"):
            lime_exp_obj = get_lime_explainer(X, FEATURES, list(le.classes_))
            exp = lime_exp_obj.explain_instance(
                data_row=X[idx],
                predict_fn=lime_model.predict_proba,
                num_features=7, top_labels=1,
                num_samples=500,
            )

        top_label_idx = exp.top_labels[0]
        label_name    = le.classes_[top_label_idx]
        weights       = exp.as_list(label=top_label_idx)

        lime_df = pd.DataFrame(weights, columns=["Feature Condition", "Weight"])
        lime_df = lime_df.sort_values("Weight", key=abs, ascending=False)

        lime_fig = go.Figure(go.Bar(
            x=lime_df["Weight"],
            y=lime_df["Feature Condition"],
            orientation="h",
            marker_color=["#3fb950" if w > 0 else "#ff7b72" for w in lime_df["Weight"]],
            text=[f"{w:+.4f}" for w in lime_df["Weight"]],
            textposition="outside",
            textfont=dict(color="#e6edf3", size=11),
        ))
        apply_layout(
            lime_fig,
            f"LIME — Local Explanation for Sample #{idx}  "
            f"({'✅ Correct' if is_correct else '❌ Misclassified'})",
            height=380
        )
        lime_fig.update_xaxes(title="LIME Weight (green = supports, red = opposes)")
        lime_fig.update_yaxes(title="")
        lime_fig.update_layout(margin=dict(l=200, r=80))
        st.plotly_chart(lime_fig, use_container_width=True)

        if not is_correct:
            st.warning(
                f"This sample was **misclassified** as `{pred_label}` instead of `{true_label}`. "
                "The LIME explanation shows which features pushed the model toward the wrong class.",
                icon="⚠️"
            )
        else:
            st.success(
                f"Sample correctly classified as **{true_label}**. "
                "Green bars show features supporting this prediction.",
                icon="✅"
            )

    with xai_tabs[2]:
        st.markdown("##### SHAP vs Built-in Feature Importance Comparison")

        from sklearn.ensemble import RandomForestClassifier
        try:
            from xgboost import XGBClassifier as _XGB2
        except ImportError:
            _XGB2 = None

        # Fetch importances from their true respective models
        rf_model  = next((m for m in fitted.values() if isinstance(m, RandomForestClassifier)), None)
        xgb_model = next((m for m in fitted.values() if _XGB2 and isinstance(m, _XGB2)), rf_model)

        rf_builtin  = rf_model.feature_importances_  if rf_model  else np.ones(len(FEATURES))
        xgb_builtin = xgb_model.feature_importances_ if xgb_model else np.ones(len(FEATURES))
        shap_rf_imp  = shap_data["rf"].mean(axis=(0,2))
        shap_xgb_imp = shap_data["xgb"].mean(axis=(0,2))

        # Relative-share normalisation: value = its % of total
        # Prevents lowest-importance feature from vanishing to 0
        def rel_share(arr): return arr / (arr.sum() + 1e-9)

        comp_df = pd.DataFrame({
            "Feature": FEATURES,
            "RF Built-in":    rel_share(rf_builtin),
            "SHAP (RF)":      rel_share(shap_rf_imp),
            "XGB Built-in":   rel_share(xgb_builtin),
            "SHAP (XGBoost)": rel_share(shap_xgb_imp),
        })

        comp_long = comp_df.melt("Feature", var_name="Method", value_name="Relative Importance (% share)")
        comp_fig = px.bar(
            comp_long, x="Feature", y="Relative Importance (% share)",
            color="Method", barmode="group",
            color_discrete_sequence=["#58a6ff","#3fb950","#f0883e","#d2a8ff"],
            title="Relative Feature Importance: SHAP vs Built-in (RF & XGBoost)",
            height=440,
        )
        apply_layout(comp_fig)
        comp_fig.update_xaxes(title="")
        comp_fig.update_yaxes(tickformat=".1%")
        st.plotly_chart(comp_fig, use_container_width=True)

        st.markdown("**Raw Importance Table**")
        raw_df = pd.DataFrame({
            "Feature": FEATURES,
            "RF Built-in":    rf_builtin.round(4),
            "SHAP RF":        shap_rf_imp.round(4),
            "XGB Built-in":   xgb_builtin.round(4),
            "SHAP XGBoost":   shap_xgb_imp.round(4),
        }).sort_values("SHAP RF", ascending=False)
        st.dataframe(raw_df, use_container_width=True, hide_index=True)
