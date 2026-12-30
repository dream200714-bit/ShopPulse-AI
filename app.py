
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import json
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

# Scikit-learn components used to rebuild the model if an older pickle
# cannot be loaded by the installed scikit-learn version.
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="ShopPulse AI | Purchase Intelligence",
    page_icon="🛍️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS = BASE_DIR / "artifacts"

# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&family=Playfair+Display:wght@700;800&display=swap');
:root { color-scheme: dark; }
html, body, [class*="css"] { font-family: Inter, sans-serif; }
/* Decorative frame: layered, glowing corner rails instead of a plain page edge */
[data-testid="stAppViewContainer"] { position:relative; }
[data-testid="stAppViewContainer"]:before { content:""; position:fixed; inset:12px; border:1px solid rgba(65,190,225,.30); border-radius:28px; pointer-events:none; z-index:20; box-shadow:inset 0 0 35px rgba(25,145,190,.045), 0 0 22px rgba(20,150,210,.08); }
[data-testid="stAppViewContainer"]:after { content:"✦"; position:fixed; top:20px; right:28px; color:#39c8e8; font-size:17px; text-shadow:0 0 15px #25b8ed; pointer-events:none; z-index:21; animation:twinkle 2.4s ease-in-out infinite; }
@keyframes twinkle { 0%,100%{opacity:.35;transform:scale(.8) rotate(0)}50%{opacity:1;transform:scale(1.25) rotate(35deg)} }
.stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: radial-gradient(ellipse at 82% 0%, #172b4d 0%, #0a1222 45%, #070b14 100%);
  color: #f3f6ff;
}
[data-testid="stHeader"] { background: rgba(8,14,27,.92); }
[data-testid="stSidebar"] {
  background: linear-gradient(180deg,#101d34 0%,#0a1222 100%);
  border-right: 1px solid #243957;
}
[data-testid="stSidebar"] * { color: #f1f5ff !important; }
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #aebed8 !important; }
[data-testid="stSidebar"] [role="radiogroup"] label {
  padding: 10px 12px; border-radius: 12px; margin: 4px 0;
  border: 1px solid transparent; transition: all .22s ease;
}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {
  background: #1b3152; border-color: #2c527d; transform: translateX(3px);
}
.main-title { font-family:'Space Grotesk',Inter,sans-serif; font-size: 34px; font-weight: 700; letter-spacing: -.9px; color: #f7f9ff; margin: 5px 0 3px; text-shadow:0 4px 22px rgba(34,190,225,.16); }
.section-heading { font-family:'Playfair Display',Georgia,serif; letter-spacing:.1px; }
.subtitle { color: #a9bad5; font-size: 14px; margin-bottom: 20px; }
.section-heading { color: #f1f6ff; font-size: 20px; font-weight: 750; margin: 22px 0 13px; }
.metric-card {
  background: linear-gradient(145deg,rgba(25,43,70,.98),rgba(15,27,47,.98));
  padding: 19px; border-radius: 19px; border: 1px solid #2b4668;
  min-height: 112px; box-shadow: 0 12px 30px rgba(0,0,0,.23);
  position: relative; overflow: hidden; transition: transform .22s ease,border-color .22s ease;
}
.metric-card:hover { transform: translateY(-4px); border-color:#36c7e8; }
.metric-card:after { content:""; position:absolute; width:95px;height:95px;border-radius:50%;
  right:-35px;top:-42px;background:rgba(39,190,220,.12); }
.metric-label { color: #a9bdd8; font-size: 12px; font-weight: 650; position:relative;z-index:1; }
.metric-value { color: #f6f9ff; font-size: 25px; font-weight: 800; margin-top: 10px; position:relative;z-index:1; }
div[data-testid="stMetric"] {
  background: linear-gradient(145deg,#192c49,#101d33); border: 1px solid #2b4668;
  padding: 16px 18px; border-radius: 17px; box-shadow:0 10px 25px rgba(0,0,0,.18);
}
div[data-testid="stMetric"] label { color: #b4c5de !important; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #f6f9ff !important; }
div[data-testid="stVerticalBlockBorderWrapper"] { background:rgba(18,32,54,.88);border-color:#2b4668;border-radius:18px; }
.stTabs [data-baseweb="tab-list"] { gap: 8px; }
.stTabs [data-baseweb="tab"] { color: #c7d5eb; }
.stTextInput input, .stNumberInput input, .stSelectbox div[data-baseweb="select"] { color: #f5f8ff; }
div.stButton > button, div.stFormSubmitButton > button {
  background:linear-gradient(100deg,#168fce,#22c4d6); color:white;border:0;border-radius:12px;
  padding:11px 20px;font-weight:750;box-shadow:0 8px 20px rgba(16,163,202,.22);
  transition:transform .2s ease,filter .2s ease;
}
div.stButton > button:hover, div.stFormSubmitButton > button:hover { filter:brightness(1.12);transform:translateY(-2px);color:white;border:0; }
[data-testid="stAlert"] { border-radius: 14px; }
[data-testid="stDataFrame"], [data-testid="stTable"] { background:#101d33;border:1px solid #2b4668;border-radius:14px; }
[data-testid="stCaptionContainer"] { color:#9fb2cf; }
hr { border-color:#2b4668; }
.hero-panel {
  position:relative; overflow:hidden; border:1px solid #2b5277; border-radius:22px;
  padding:23px 25px; margin:8px 0 22px;
  background:linear-gradient(112deg,rgba(20,51,83,.98),rgba(16,31,55,.94) 62%,rgba(23,75,91,.78));
  box-shadow:0 18px 42px rgba(0,0,0,.25);
}
.hero-title { font-family:'Playfair Display',Georgia,serif; font-size:26px;font-weight:800;color:#f7fbff;margin-bottom:5px; }
.hero-copy { color:#c1d3e9;font-size:13px;max-width:690px; }
.float-art { position:absolute;right:7%;top:12px;font-size:42px;filter:drop-shadow(0 8px 9px rgba(0,0,0,.25));animation: bob 3.2s ease-in-out infinite; }
.float-art.two { right:19%;top:48px;font-size:28px;animation-delay:.7s; }
.float-art.three { right:3%;top:76px;font-size:25px;animation-delay:1.2s; }
@keyframes bob { 0%,100%{transform:translateY(0) rotate(-5deg)}50%{transform:translateY(-13px) rotate(5deg)} }
.page-stickers { position:relative; height:62px; margin:-4px 0 12px; overflow:visible; }
.sticker-hint {color:#9fb5d3;font-size:12px;margin:0 0 6px 2px;}
div[data-testid="stHorizontalBlock"] button[kind="secondary"] {min-height:58px;border-radius:16px;border:1px solid #315579;background:linear-gradient(145deg,#172c49,#101c31);color:#f2f7ff;box-shadow:0 7px 18px rgba(0,0,0,.18);transition:all .2s ease;}
div[data-testid="stHorizontalBlock"] button[kind="secondary"]:hover {border-color:#39c8e8;transform:translateY(-3px);color:#fff;box-shadow:0 10px 24px rgba(30,170,220,.18);}
.page-sticker { position:absolute; display:inline-flex; align-items:center; justify-content:center; width:48px;height:48px; border-radius:16px; background:linear-gradient(145deg,rgba(34,65,102,.95),rgba(18,35,60,.95)); border:1px solid rgba(65,194,226,.48); box-shadow:0 9px 22px rgba(0,0,0,.25),inset 0 0 16px rgba(42,177,218,.10); font-size:27px; animation:stickerFloat 3.5s ease-in-out infinite; }
.page-sticker:nth-child(1){right:180px;top:2px}.page-sticker:nth-child(2){right:112px;top:10px;animation-delay:.65s}.page-sticker:nth-child(3){right:45px;top:0;animation-delay:1.15s}
@keyframes stickerFloat {0%,100%{transform:translateY(0) rotate(-7deg)}50%{transform:translateY(-10px) rotate(7deg)}}
[data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) { background:linear-gradient(100deg,rgba(25,139,193,.28),rgba(124,92,220,.20)); border-color:#35bfe1; box-shadow:inset 3px 0 #35c6e7,0 5px 18px rgba(0,0,0,.16); }
@media(max-width:700px){.main-title{font-size:27px}.metric-card{padding:14px;min-height:94px}.metric-value{font-size:22px}.float-art{opacity:.25;right:5%;}.float-art.two,.float-art.three{display:none}.hero-panel{padding:18px}}
</style>
""", unsafe_allow_html=True)


# Consistent dark chart styling for every Plotly visual.
def show_chart(fig):
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(12,22,39,0)",
        plot_bgcolor="rgba(12,22,39,0)",
        font=dict(color="#E2E4ee", family="Inter"),
        title_font=dict(color="#F5F6FB", size=17),
        legend=dict(font=dict(color="#CBD5E1")),
        margin=dict(l=14, r=14, t=42, b=14),
        height=285,
        autosize=True,
    )
    fig.update_xaxes(gridcolor="rgba(148,163,184,.14)", zerolinecolor="rgba(148,163,184,.2)")
    fig.update_yaxes(gridcolor="rgba(148,163,184,.14)", zerolinecolor="rgba(148,163,184,.2)")
    st.plotly_chart(fig, use_container_width=True, config={"responsive": True, "displayModeBar": False})


# --------------------------------------------------
# LOAD PROJECT FILES
# --------------------------------------------------

@st.cache_resource
def load_model():
    model_path = ARTIFACTS / "purchase_prediction_model.pkl"

    # First try the model saved during Colab development.
    try:
        return joblib.load(model_path)
    except Exception as pickle_error:
        # Pickled scikit-learn pipelines can break across library versions.
        # Rebuild the same Logistic Regression pipeline from the included CSV
        # so the app works with the scikit-learn version installed on this PC.
        st.warning(
            "The saved model was created with a different scikit-learn version. "
            "ShopPulse is rebuilding the Logistic Regression model from the "
            "included training dataset. This happens only once."
        )

        training_data = pd.read_csv(ARTIFACTS / "ecommerce_sessions.csv")
        target = "purchase"
        drop_columns = [target]
        if "session_id" in training_data.columns:
            drop_columns.append("session_id")

        X = training_data.drop(columns=drop_columns)
        y = training_data[target]
        numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
        categorical_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

        X_train, _, y_train, _ = train_test_split(
            X, y, test_size=0.20, random_state=42, stratify=y
        )

        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        categorical_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ])
        preprocessing = ColumnTransformer([
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, categorical_cols)
        ])

        rebuilt_model = Pipeline([
            ("preprocessor", preprocessing),
            ("classifier", LogisticRegression(max_iter=2000, random_state=42))
        ])
        rebuilt_model.fit(X_train, y_train)
        joblib.dump(rebuilt_model, model_path)
        return rebuilt_model


@st.cache_data
def load_data():
    return pd.read_csv(ARTIFACTS / "ecommerce_sessions.csv")


@st.cache_data
def load_comparison():
    return pd.read_csv(ARTIFACTS / "model_comparison.csv")


@st.cache_data
def load_thresholds():
    return pd.read_csv(ARTIFACTS / "threshold_analysis.csv")


@st.cache_data
def load_metrics():
    return pd.read_csv(ARTIFACTS / "final_test_metrics.csv")


@st.cache_data
def load_sessions():
    return pd.read_csv(ARTIFACTS / "dashboard_sessions.csv")


@st.cache_data
def load_model_info():
    with open(ARTIFACTS / "model_info.json", "r") as file:
        return json.load(file)


try:
    model = load_model()
    df = load_data()
    comparison = load_comparison()
    threshold_data = load_thresholds()
    final_metrics = load_metrics().iloc[0]
    sessions = load_sessions()
    info = load_model_info()

except Exception as error:
    st.error(f"Unable to load project files: {error}")
    st.info("Please check that the artifacts folder contains all saved project files.")
    st.stop()


# --------------------------------------------------
# COMMON VALUES
# --------------------------------------------------

total_sessions = len(df)
total_purchases = int(df["purchase"].sum())
total_non_purchases = total_sessions - total_purchases
conversion_rate = (total_purchases / total_sessions * 100) if total_sessions else 0

selected_model = info["best_model"]
default_threshold = float(info["decision_threshold"])

# --------------------------------------------------
# NAVIGATION CALLBACK
# --------------------------------------------------

def open_dashboard():
    # Streamlit permits widget-state changes inside callbacks.
    st.session_state["page_nav"] = "Home – Business Summary"


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

with st.sidebar:

    st.markdown("""
    <div style="padding: 12px 4px 25px 4px;">
        <div style="font-size:29px;font-weight:800;">
            🛍️ ShopPulse AI
        </div>
        <div style="color:#B9B8D8;font-size:12px;">
            PURCHASE INSIGHTS DASHBOARD
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")

    page = st.radio(
        "NAVIGATION",
        [
            "Welcome",
            "Home – Business Summary",
            "Predict a Purchase",
            "What Drives Purchases?",
            "How Good Is the Model?",
            "Try Different Decision Levels",
            "Review Example Sessions"
        ],
        key="page_nav"
    )

    st.markdown("---")

    st.caption("MACHINE LEARNING PROJECT")
    st.markdown("**E-Commerce Customer Purchase Prediction**")
    st.caption("Simple guide: understand sessions, estimate purchase likelihood, and review results")


# --------------------------------------------------
# WELCOME / LANDING SCREEN
# --------------------------------------------------

if page == "Welcome":
    st.markdown("""
    <style>
    .welcome-wrap {max-width:1120px;margin:3.5vh auto 0;text-align:center;padding:34px 28px 30px;
      border:1px solid rgba(66,190,230,.42);border-radius:34px;
      background:radial-gradient(circle at 50% 0%,rgba(39,117,174,.28),transparent 48%),
                 linear-gradient(135deg,rgba(17,35,62,.98),rgba(7,13,26,.98));
      box-shadow:0 24px 70px rgba(0,0,0,.38),inset 0 0 45px rgba(34,177,218,.07);}
    .welcome-kicker {font-size:12px;letter-spacing:4px;text-transform:uppercase;color:#62d8ef;font-weight:800}
    .welcome-title {font-family:'Playfair Display',Georgia,serif;font-size:clamp(38px,5vw,64px);
      line-height:1.08;color:#f7fbff;margin:15px 0 12px;text-shadow:0 5px 30px rgba(37,190,224,.25)}
    .welcome-sub {max-width:720px;margin:0 auto;color:#c1d3e9;font-size:16px;line-height:1.7}
    .welcome-art {display:flex;justify-content:center;align-items:center;gap:28px;margin:32px auto 26px;flex-wrap:wrap}
    .welcome-sticker {width:112px;height:112px;border-radius:28px;display:flex;align-items:center;justify-content:center;
      font-size:52px;background:linear-gradient(145deg,#1c3b61,#14243e);border:1px solid #3b7299;
      box-shadow:0 14px 28px rgba(0,0,0,.3);animation:welcomeBob 3.2s ease-in-out infinite}
    .welcome-sticker:nth-child(2){animation-delay:.45s;background:linear-gradient(145deg,#26366a,#192448);border-color:#7569d9}
    .welcome-sticker:nth-child(3){animation-delay:.9s;background:linear-gradient(145deg,#14514f,#102e39);border-color:#38c9ad}
    .welcome-sticker:nth-child(4){animation-delay:1.3s;background:linear-gradient(145deg,#65411e,#33233a);border-color:#e9a34c}
    @keyframes welcomeBob{0%,100%{transform:translateY(0) rotate(-4deg)}50%{transform:translateY(-12px) rotate(4deg)}}
    .welcome-pills {display:flex;justify-content:center;gap:10px;flex-wrap:wrap;margin:24px 0 4px}
    .welcome-pill {border:1px solid #355779;background:rgba(25,48,78,.78);color:#dcecff;border-radius:999px;padding:9px 15px;font-size:13px}
    </style>
    <div class="welcome-wrap">
      <div class="welcome-kicker">E-commerce intelligence • made simple</div>
      <div class="welcome-title">ShopPulse AI<br/>Purchase Insights Dashboard</div>
      <div class="welcome-sub">Understand shopping sessions, explore what influences purchases,
      and estimate purchase likelihood with clear, easy-to-read insights.</div>
      <div class="welcome-art">
        <div class="welcome-sticker">🛍️</div><div class="welcome-sticker">📦</div>
        <div class="welcome-sticker">🛒</div><div class="welcome-sticker">📈</div>
      </div>
      <div class="welcome-pills">
        <span class="welcome-pill">✦ Simple business insights</span>
        <span class="welcome-pill">✦ AI purchase predictions</span>
        <span class="welcome-pill">✦ Clear visual analytics</span>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    _, start_col, _ = st.columns([1.2,1,1.2])
    with start_col:
        st.button(
            "🚀  Explore Dashboard",
            key="welcome_start",
            use_container_width=True,
            on_click=open_dashboard
        )
    st.stop()


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.markdown(
    f'<div class="main-title">{page}</div>', 
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Understand shopping sessions, explore purchase trends, and estimate purchase likelihood.</div>',
    unsafe_allow_html=True
)

# Each navigation page gets its own small animated sticker trio.
page_sticker_art = {
    "Home – Business Summary": ["🏬", "🛒", "📈"],
    "Predict a Purchase": ["🛍️", "✨", "🎯"],
    "What Drives Purchases?": ["🔎", "📦", "💡"],
    "How Good Is the Model?": ["🧠", "🏆", "📊"],
    "Try Different Decision Levels": ["🎚️", "⚖️", "🚦"],
    "Review Example Sessions": ["🧾", "👀", "🛒"]
}
st.markdown('<div class="sticker-hint">Quick links — tap a moving sticker to open that section</div>', unsafe_allow_html=True)
def open_dashboard_section(destination):
    st.session_state["page_nav"] = destination

quick_links = [
    ("🛍️  Predict", "Predict a Purchase"),
    ("📊  Insights", "What Drives Purchases?"),
    ("🧠  Model check", "How Good Is the Model?"),
    ("🧾  Sessions", "Review Example Sessions"),
]
link_cols = st.columns(4)
for col, (label, destination) in zip(link_cols, quick_links):
    with col:
        st.button(label, key="sticker_" + destination, use_container_width=True,
                  on_click=open_dashboard_section, args=(destination,))

st.markdown("""
<div class="hero-panel">
  <div class="hero-title">Smarter shopping insights, made simple.</div>
  <div class="hero-copy">Explore session activity, understand what is linked with purchases, and test an AI estimate — all in one place.</div>
  <div class="float-art">🛍️</div><div class="float-art two">📦</div><div class="float-art three">✨</div>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# PAGE 1: EXECUTIVE OVERVIEW
# --------------------------------------------------

if page == "Home – Business Summary":

    st.markdown("### Welcome to ShopPulse AI")
    st.write("ShopPulse helps an analyst understand browsing sessions and estimate whether a session may end in a purchase. You do not need machine-learning knowledge to use this dashboard.")
    st.info("Start here: review the summary below, choose **Predict a Purchase** to try a sample session, or open **What Drives Purchases?** to explore the charts.")
    st.markdown("### Store activity at a glance")

    c1, c2, c3, c4 = st.columns(4)

    metrics = [
        ("Browsing sessions analysed", f"{total_sessions:,}"),
        ("Sessions with a purchase", f"{total_purchases:,}"),
        ("Sessions without a purchase", f"{total_non_purchases:,}"),
        ("Purchase rate", f"{conversion_rate:.2f}%")
    ]

    for col, (label, value) in zip([c1, c2, c3, c4], metrics):
        with col:
            st.markdown(f"""
            <div class="metric-card">
                <div class="metric-label">{label}</div>
                <div class="metric-value">{value}</div>
            </div>
            """, unsafe_allow_html=True)

    st.caption("Purchase rate means the percentage of recorded sessions where a purchase happened.")

    st.markdown('<div class="section-heading">What happened in these sessions?</div>',
                unsafe_allow_html=True)

    left, right = st.columns(2)

    with left:
        purchase_counts = (
            df["purchase"]
            .value_counts()
            .reindex([0, 1], fill_value=0)
            .rename(index={0: "No Purchase", 1: "Purchase"})
            .reset_index()
        )
        purchase_counts.columns = ["Outcome", "Sessions"]

        fig = px.pie(
            purchase_counts,
            names="Outcome",
            values="Sessions",
            hole=0.62,
            color="Outcome",
            color_discrete_map={
                "Purchase": "#10B981",
                "No Purchase": "#F97373"
            }
        )

        fig.update_layout(
            title="Session Outcome Breakdown",
            template="plotly_dark"
        )
        show_chart(fig)

    with right:
        if "product_category" in df.columns:
            category_data = (
                df.groupby("product_category")["purchase"]
                .mean()
                .mul(100)
                .reset_index(name="Conversion Rate")
            )

            fig = px.bar(
                category_data,
                x="product_category",
                y="Conversion Rate",
                color="product_category",
                color_discrete_map={
                    "Toys": "#27C2E8", "Art & Crafts": "#A78BFA",
                    "Electronics": "#F59E0B", "Games": "#F472B6",
                    "Sports & Outdoors": "#34D399",
                    "Clothing": "#FB7185", "Home": "#60A5FA",
                    "Beauty": "#C084FC"
                },
                color_discrete_sequence=["#27C2E8","#A78BFA","#F59E0B","#F472B6","#34D399","#FB7185","#60A5FA"],
                title="Conversion Rate by Product Category"
            )

            fig.update_layout(
                template="plotly_dark",
                showlegend=False,
                xaxis_title="Product Category",
                yaxis_title="Conversion Rate (%)"
            )

            show_chart(fig)

    st.markdown('<div class="section-heading">A quick check of the prediction model</div>',
                unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)

    m1.metric("Model used", selected_model)
    m2.metric("Ability to rank sessions (ROC-AUC)", f"{final_metrics['ROC-AUC']:.3f}")
    m3.metric("Balance of precision and recall (F1)", f"{final_metrics['F1 Score']:.3f}")
    st.caption("These scores summarize performance on held-out test sessions. Higher is generally better, but no score guarantees a correct prediction.")


# --------------------------------------------------
# PAGE 2: AI PURCHASE PREDICTOR
# --------------------------------------------------

elif page == "Predict a Purchase":

    st.markdown("### Try a browsing session")
    st.write("Enter the session details below, then select **Estimate purchase likelihood**. Use values that would be known while the session is happening.")

    st.info(
        "Enter session characteristics available during browsing. "
        "The model estimates purchase probability; it does not guarantee a purchase."
    )

    numeric_features = info["numeric_features"]
    categorical_features = info["categorical_features"]

    with st.form("prediction_form"):

        st.markdown("#### 1. Tell us about the browsing session")

        input_values = {}

        numeric_columns = st.columns(2)

        for i, feature in enumerate(numeric_features):

            with numeric_columns[i % 2]:

                median_value = float(df[feature].median())

                min_value = float(df[feature].min())
                max_value = float(df[feature].max())

                if min_value == max_value:
                    input_values[feature] = st.number_input(
                        {"browse_duration_sec": "Time spent browsing (seconds)", "pages_viewed": "Number of pages viewed", "cart_additions": "Items added to cart", "previous_purchases": "Past purchases"}.get(feature, feature.replace("_", " ").title()),
                        value=median_value
                    )
                else:
                    input_values[feature] = st.number_input(
                        {"browse_duration_sec": "Time spent browsing (seconds)", "pages_viewed": "Number of pages viewed", "cart_additions": "Items added to cart", "previous_purchases": "Past purchases"}.get(feature, feature.replace("_", " ").title()),
                        min_value=min_value,
                        max_value=max_value,
                        value=float(np.clip(median_value, min_value, max_value))
                    )

        categorical_columns = st.columns(2)

        for i, feature in enumerate(categorical_features):

            with categorical_columns[i % 2]:

                choices = sorted(
                    df[feature].dropna().astype(str).unique().tolist()
                )

                if choices:
                    input_values[feature] = st.selectbox(
                        {"browse_duration_sec": "Time spent browsing (seconds)", "pages_viewed": "Number of pages viewed", "cart_additions": "Items added to cart", "previous_purchases": "Past purchases"}.get(feature, feature.replace("_", " ").title()),
                        choices
                    )

        analyst_threshold = st.slider(
            "How easily should the model say ‘likely to purchase’?",
            min_value=0.05,
            max_value=0.95,
            value=float(np.clip(default_threshold, 0.05, 0.95)),
            step=0.01,
            help="A lower threshold usually captures more possible purchases but can create more false alarms. A higher threshold is more conservative."
        )

        predict_button = st.form_submit_button(
            "✨ Estimate purchase likelihood",
            use_container_width=True
        )

    if predict_button:

        input_df = pd.DataFrame([input_values])

        try:
            probability = float(model.predict_proba(input_df)[0][1])

            predicted_class = int(
                probability >= analyst_threshold
            )

            st.markdown("---")
            st.markdown("### 2. Your estimate")

            col1, col2 = st.columns(2)

            with col1:
                st.metric(
                    "Estimated chance of a purchase",
                    f"{probability * 100:.2f}%"
                )
                st.progress(probability)

            with col2:
                if predicted_class == 1:
                    st.success("Higher likelihood: the estimated chance is at or above your selected decision level.")
                else:
                    st.warning("Lower likelihood: the estimated chance is below your selected decision level.")

            st.write(f"**Your decision level:** {analyst_threshold:.0%}. The model labels the session as higher likelihood when its estimated chance meets or exceeds this level.")
            st.caption("A lower decision level flags more sessions but may create more false alarms. A higher level flags fewer sessions and may miss some purchases.")
            st.caption("Decision support only. Do not automatically target or exclude customers based on this prediction.")
            st.caption("Important: this is an estimate based on synthetic example data, not a guarantee or a judgement about a person. Always use human review; never automatically target or exclude customers from this result.")

        except Exception as error:
            st.error(f"Prediction error: {error}")


# --------------------------------------------------
# PAGE 3: CONVERSION INSIGHTS
# --------------------------------------------------

elif page == "What Drives Purchases?":

    st.markdown("### Explore patterns in the sample data")
    st.write("These charts show how purchase rates differ across the recorded categories and traffic sources. They describe this dataset; they do not prove that a category or source causes a purchase.")

    if "product_category" in df.columns:

        category_conversion = (
            df.groupby("product_category")["purchase"]
            .agg(["mean", "count"])
            .reset_index()
        )

        category_conversion["mean"] *= 100

        fig = px.bar(
            category_conversion,
            x="product_category",
            y="mean",
            color="mean",
            color_continuous_scale=["#172B4D","#168FCE","#28C4DF"],
            hover_data=["count"],
            title="Purchase Conversion by Product Category"
        )

        fig.update_layout(
            template="plotly_dark",
            xaxis_title="Product Category",
            yaxis_title="Conversion Rate (%)"
        )

        show_chart(fig)

    if "traffic_source" in df.columns:

        traffic_conversion = (
            df.groupby("traffic_source")["purchase"]
            .agg(["mean", "count"])
            .reset_index()
        )

        traffic_conversion["mean"] *= 100

        fig = px.bar(
            traffic_conversion,
            x="traffic_source",
            y="mean",
            color="traffic_source",
            color_discrete_map={
                    "Toys": "#27C2E8", "Art & Crafts": "#A78BFA",
                    "Electronics": "#F59E0B", "Games": "#F472B6",
                    "Sports & Outdoors": "#34D399",
                    "Clothing": "#FB7185", "Home": "#60A5FA",
                    "Beauty": "#C084FC"
                },
                color_discrete_sequence=["#27C2E8","#A78BFA","#F59E0B","#F472B6","#34D399","#FB7185","#60A5FA"],
            hover_data=["count"],
            title="Purchase Conversion by Traffic Source"
        )

        fig.update_layout(
            template="plotly_dark",
            showlegend=False,
            xaxis_title="Traffic Source",
            yaxis_title="Conversion Rate (%)"
        )

        show_chart(fig)

    numeric_cols = [
        col for col in info["numeric_features"]
        if col in df.columns
    ]

    if numeric_cols:

        st.markdown("#### Session Behaviour Analysis")

        selected_feature = st.selectbox(
            "Choose a session feature",
            numeric_cols
        )

        fig = px.box(
            df,
            x="purchase",
            y=selected_feature,
            color="purchase",
            color_discrete_map={
                0: "#F97373",
                1: "#10B981"
            },
            title=f"{selected_feature.replace('_', ' ').title()} by Purchase Outcome",
            labels={
                "purchase": "Purchase Outcome",
                selected_feature: selected_feature.replace("_", " ").title()
            }
        )

        fig.update_layout(template="plotly_dark", paper_bgcolor="rgba(12,22,39,0)", plot_bgcolor="rgba(12,22,39,0)", font_color="#E2E8F0")
        show_chart(fig)


# --------------------------------------------------
# PAGE 4: MODEL PERFORMANCE
# --------------------------------------------------

elif page == "How Good Is the Model?":

    st.markdown("### How well does the model perform?")
    st.write("We trained and compared five approaches. The chart helps compare their results; the final scores below come from separate sessions that were held back from training.")

    st.caption("Validation results were used to compare models. The final test results are reported separately to give a fairer estimate of performance on new sessions.")

    metric_options = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC",
        "PR-AUC"
    ]

    selected_metric = st.selectbox(
        "Select evaluation metric",
        metric_options,
        index=5
    )

    fig = px.bar(
        comparison,
        x="Model",
        y=selected_metric,
        color="Model",
        color_discrete_map={
                    "Toys": "#27C2E8", "Art & Crafts": "#A78BFA",
                    "Electronics": "#F59E0B", "Games": "#F472B6",
                    "Sports & Outdoors": "#34D399",
                    "Clothing": "#FB7185", "Home": "#60A5FA",
                    "Beauty": "#C084FC"
                },
                color_discrete_sequence=["#27C2E8","#A78BFA","#F59E0B","#F472B6","#34D399","#FB7185","#60A5FA"],
        text_auto=".3f",
        title=f"Model Comparison - {selected_metric}"
    )

    fig.update_layout(
        template="plotly_dark",
        showlegend=False,
        yaxis_range=[0, 1.05],
        xaxis_title="Machine Learning Algorithm",
        yaxis_title=selected_metric
    )

    show_chart(fig)

    st.markdown("#### Validation Comparison Table")

    st.dataframe(
        comparison.style.format({
            metric: "{:.4f}" for metric in metric_options
        }),
        use_container_width=True,
        hide_index=True
    )

    st.markdown("#### Final Test Results")

    test_metrics_df = pd.DataFrame({
        "Metric": list(final_metrics.index),
        "Test Score": list(final_metrics.values)
    })

    st.dataframe(
        test_metrics_df.style.format({"Test Score": "{:.4f}"}),
        use_container_width=True,
        hide_index=True
    )

    st.info(
        f"Selected algorithm: {selected_model}. "
        "The final model was refitted on the training data and evaluated on held-out test sessions."
    )


# --------------------------------------------------
# PAGE 5: THRESHOLD SIMULATOR
# --------------------------------------------------

elif page == "Try Different Decision Levels":

    st.markdown("### See how changing the decision level changes results")

    st.write(
        "Adjust the decision threshold to see how the model's "
        "purchase classifications change on the held-out test sessions."
    )

    threshold = st.slider(
        "Purchase Decision Threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(np.clip(default_threshold, 0.05, 0.95)),
        step=0.05
    )

    from sklearn.metrics import (
        precision_score,
        recall_score,
        f1_score,
        confusion_matrix
    )

    if "actual_purchase" in sessions.columns:

        actual = sessions["actual_purchase"].astype(int).values
        probabilities = sessions["purchase_probability"].values

        predictions = (probabilities >= threshold).astype(int)

        precision = precision_score(
            actual, predictions, zero_division=0
        )
        recall = recall_score(
            actual, predictions, zero_division=0
        )
        f1 = f1_score(
            actual, predictions, zero_division=0
        )

        a, b, c = st.columns(3)

        a.metric("Precision", f"{precision:.3f}")
        b.metric("Recall", f"{recall:.3f}")
        c.metric("F1 Score", f"{f1:.3f}")

        matrix = confusion_matrix(actual, predictions, labels=[0, 1])

        fig = px.imshow(
            matrix,
            text_auto=True,
            color_continuous_scale=["#14243D","#27658A","#28C4DF"],
            x=["Predicted No Purchase", "Predicted Purchase"],
            y=["Actual No Purchase", "Actual Purchase"],
            title="Confusion Matrix at Selected Threshold"
        )

        show_chart(fig)

        st.caption(
            "The slider changes predictions on the held-out test set for demonstration. "
            "Do not use these test results to retune the model or report a new final test score."
        )

    else:
        st.warning("Actual test labels are unavailable.")


# --------------------------------------------------
# PAGE 6: SESSION EXPLORER
# --------------------------------------------------

elif page == "Review Example Sessions":

    st.markdown("### Review example sessions")
    st.write("Compare what actually happened with what the model estimated for each held-back example session.")

    explorer = sessions.copy()

    threshold = st.slider(
        "Session classification threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(np.clip(default_threshold, 0.05, 0.95)),
        step=0.05,
        key="explorer_threshold"
    )

    explorer["adjusted_prediction"] = (
        explorer["purchase_probability"] >= threshold
    ).astype(int)

    explorer["prediction_status"] = np.where(
        explorer["actual_purchase"] ==
        explorer["adjusted_prediction"],
        "Correct",
        "Incorrect"
    )

    status_filter = st.multiselect(
        "Filter prediction status",
        ["Correct", "Incorrect"],
        default=["Correct", "Incorrect"]
    )

    filtered = explorer[
        explorer["prediction_status"].isin(status_filter)
    ]

    display_columns = [
        col for col in [
            "session_id",
            "browse_duration_sec",
            "pages_viewed",
            "cart_additions",
            "previous_purchases",
            "product_category",
            "traffic_source",
            "actual_purchase",
            "adjusted_prediction",
            "purchase_probability",
            "prediction_status"
        ]
        if col in filtered.columns
    ]

    st.dataframe(
        filtered[display_columns],
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "⬇️ Download Filtered Sessions",
        data=filtered[display_columns].to_csv(index=False),
        file_name="shoppulse_session_analysis.csv",
        mime="text/csv"
    )

    st.caption(
        "Session predictions are for analyst review. "
        "They should not be used alone to target or exclude customers."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.markdown("---")

st.markdown("""
<div style="text-align:center;color:#85879B;font-size:12px;padding:10px;">
    <b>ShopPulse AI</b> · E-Commerce Customer Purchase Prediction<br>
    Decision-support analytics · Synthetic starter dataset<br>
    Predictions are estimates, not guarantees. Use human review for business decisions.
</div>
""", unsafe_allow_html=True)
