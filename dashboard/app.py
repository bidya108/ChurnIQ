import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import joblib
import json
from src.features.engineer import add_engineered_features

st.set_page_config(
    page_title="ChurnIQ",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Inject CSS + JS to force sidebar open and fix all styling
import streamlit.components.v1 as components
components.html("""
<script>
function killButton() {
    var all = window.parent.document.getElementsByTagName('button');
    for (var i = 0; i < all.length; i++) {
        var txt = all[i].innerText || all[i].textContent;
        if (txt && txt.includes('keyboard')) {
            all[i].style.cssText = 'display:none!important';
        }
    }
    var spans = window.parent.document.getElementsByTagName('span');
    for (var i = 0; i < spans.length; i++) {
        if (spans[i].innerText && spans[i].innerText.includes('keyboard_double')) {
            spans[i].parentElement.style.cssText = 'display:none!important';
        }
    }
}
killButton();
setInterval(killButton, 500);
</script>
""", height=0, scrolling=False)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Sora:wght@700;800&display=swap');

html, body, [class*="css"], [class*="st-"] {
    font-family: 'Inter', sans-serif !important;
    color: #1e293b !important;
}
/* Fix input fields - light background, dark text */
[data-testid="stSelectbox"] > div > div,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div,
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > input,
[data-testid="stNumberInput"] input,
[data-testid="stTextInput"] input,
.stSelectbox select,
div[role="listbox"],
div[role="option"] {
    background-color: white !important;
    background: white !important;
    color: #1e293b !important;
}
/* Dropdown menu options */
ul[role="listbox"] li,
div[data-baseweb="popover"] div,
div[data-baseweb="menu"] div {
    background-color: white !important;
    color: #1e293b !important;
}
div[data-baseweb="menu"] ul li:hover {
    background-color: #f1f5f9 !important;
}
/* Fix dataframe toolbar buttons */
[data-testid="stDataFrame"] button,
[data-testid="stDataFrameResizable"] button,
.stDataFrame button,
[data-testid="stElementToolbar"] button,
[data-testid="stElementToolbarButton"] {
    background-color: white !important;
    color: #1e293b !important;
    border: 1px solid #e0e7ff !important;
}
[data-testid="stElementToolbar"] {
    background-color: white !important;
    border: 1px solid #e0e7ff !important;
    border-radius: 8px !important;
}
/* Fix number input stepper buttons */
[data-testid="stNumberInput"] button {
    background-color: #f1f5f9 !important;
    color: #1e293b !important;
}
/* Fix Analyse Churn Risk button */
[data-testid="stButton"] > button {
    color: white !important;
}
[data-testid="stButton"] > button p {
    color: white !important;
}
.block-container { padding-top: 0.2rem !important; }
[data-testid="stAppViewContainer"] > section > div { padding-top: 0 !important; }
.appview-container .main .block-container { padding-top: 0.2rem !important; }
[data-testid="stMainBlockContainer"] { padding-top: 0.5rem !important; }

#MainMenu, footer, header { visibility: hidden; }
.stApp { background: #f0f4ff !important; }

/* ── FORCE SIDEBAR VISIBLE ── */
section[data-testid="stSidebar"] {
    display: block !important;
    visibility: visible !important;
    opacity: 1 !important;
    transform: none !important;
    width: 270px !important;
    min-width: 270px !important;
    max-width: 270px !important;
    background: #ffffff !important;
    border-right: 2px solid #e0e7ff !important;
    box-shadow: 4px 0 24px rgba(99,102,241,0.10) !important;
    padding-top: 0 !important;
}
section[data-testid="stSidebar"] > div:first-child {
    padding-top: 0 !important;
    margin-top: -3rem !important;
}
section[data-testid="stSidebar"] > div > div:first-child {
    padding-top: 0 !important;
}

/* hide collapse arrow */
button[data-testid="collapsedControl"],
[data-testid="collapsedControl"],
.css-1rs6os { display: none !important; }

/* ── SIDEBAR TEXT ── */
section[data-testid="stSidebar"] * {
    color: #1e293b !important;
    font-family: 'Inter', sans-serif !important;
}

/* ── NAV RADIO ── */
section[data-testid="stSidebar"] .stRadio > div {
    display: flex !important;
    flex-direction: column !important;
    gap: 4px !important;
}
section[data-testid="stSidebar"] .stRadio > div > label {
    display: flex !important;
    align-items: center !important;
    padding: 12px 18px !important;
    border-radius: 12px !important;
    font-size: 0.91rem !important;
    font-weight: 500 !important;
    color: #475569 !important;
    cursor: pointer !important;
    border: 1.5px solid transparent !important;
    transition: all 0.2s ease !important;
    background: transparent !important;
}
section[data-testid="stSidebar"] .stRadio > div > label:hover {
    background: #eef2ff !important;
    color: #4338ca !important;
    border-color: #c7d2fe !important;
    padding-left: 22px !important;
}
section[data-testid="stSidebar"] .stRadio > div > label:has(input:checked) {
    background: #eef2ff !important;
    color: #4338ca !important;
    font-weight: 700 !important;
    border-color: #818cf8 !important;
    box-shadow: 0 2px 8px rgba(99,102,241,0.15) !important;
}
section[data-testid="stSidebar"] .stRadio input { display: none !important; }
section[data-testid="stSidebar"] .stRadio > div > label > div:first-child { display: none !important; }

/* ── PAGE TEXT ── */
.stMarkdown p, .stMarkdown span, .stMarkdown div { color: #334155 !important; }
h1, h2, h3 { color: #0f172a !important; font-family: 'Sora', sans-serif !important; }
label { color: #475569 !important; }
.stSelectbox label, .stSlider label, .stNumberInput label { color: #475569 !important; font-size: 0.88rem !important; }

/* ── KPI CARDS ── */
.kpi-card {
    background: white !important;
    border: 1.5px solid #e0e7ff;
    border-radius: 18px;
    padding: 24px 18px;
    text-align: center;
    position: relative;
    overflow: hidden;
    box-shadow: 0 4px 20px rgba(99,102,241,0.09);
    transition: transform 0.22s, box-shadow 0.22s;
    animation: slideUp 0.5s ease both;
}
.kpi-card:hover { transform: translateY(-5px); box-shadow: 0 12px 36px rgba(99,102,241,0.17); }
.kpi-card::before {
    content: ''; position: absolute; top: 0; left: 0; right: 0; height: 4px;
    background: linear-gradient(90deg,#6366f1,#8b5cf6,#06b6d4,#6366f1);
    background-size: 300% auto; animation: shimmer 3s linear infinite;
}
.kpi-value { font-family: 'Sora', sans-serif !important; font-size: 2.1rem; font-weight: 800; color: #4338ca !important; line-height: 1.1; }
.kpi-label { font-size: 0.67rem; font-weight: 700; color: #64748b !important; text-transform: uppercase; letter-spacing: 1.8px; margin-top: 8px; }
.kpi-delta { font-size: 0.73rem; color: #10b981 !important; margin-top: 5px; font-weight: 600; }

/* ── WHITE CARDS ── */
.wcard {
    background: white !important;
    border: 1.5px solid #e0e7ff;
    border-radius: 16px;
    padding: 22px;
    box-shadow: 0 3px 16px rgba(99,102,241,0.07);
    animation: slideUp 0.4s ease both;
    transition: box-shadow 0.2s;
    margin-bottom: 14px;
}
.wcard:hover { box-shadow: 0 8px 28px rgba(99,102,241,0.13); }

/* ── STAGE CARDS ── */
.stagecard {
    background: white !important;
    border: 1.5px solid #e0e7ff;
    border-radius: 14px;
    padding: 18px 10px;
    text-align: center;
    box-shadow: 0 2px 10px rgba(99,102,241,0.06);
    transition: all 0.22s ease;
}
.stagecard:hover { border-color: #818cf8; transform: translateY(-5px); box-shadow: 0 10px 26px rgba(99,102,241,0.15); }
.stagecard .icon { font-size: 1.8rem; }
.stagecard .title { font-size: 0.83rem; font-weight: 700; color: #0f172a !important; margin: 7px 0 4px; }
.stagecard .desc { font-size: 0.69rem; color: #64748b !important; line-height: 1.6; white-space: pre-line; }

/* ── SECTION HEADERS ── */
.stitle { font-family: 'Sora', sans-serif !important; font-size: 1.35rem; font-weight: 800; color: #0f172a !important; margin-bottom: 3px; }
.ssub   { font-size: 0.83rem; color: #64748b !important; margin-bottom: 16px; }

/* ── PROGRESS BARS ── */
.progwrap { margin: 8px 0 14px; }
.progrow  { display: flex; justify-content: space-between; margin-bottom: 6px; }
.proglabel { font-size: 0.78rem; color: #475569 !important; }
.progval   { font-size: 0.78rem; font-weight: 700; }
.progbg    { background: #e0e7ff; border-radius: 99px; height: 7px; overflow: hidden; }
.progfill  { height: 7px; border-radius: 99px; animation: growBar 1.4s cubic-bezier(.4,0,.2,1) both; }
@keyframes growBar { from { width: 0 !important; } }

/* ── ACTION CARDS ── */
.actcard {
    background: #fafbff !important;
    border: 1.5px solid #e0e7ff;
    border-radius: 13px;
    padding: 14px 16px;
    margin: 9px 0;
    display: flex; gap: 12px; align-items: flex-start;
    transition: all 0.2s ease;
    animation: slideUp 0.4s ease both;
}
.actcard:hover { border-color: #818cf8; background: #eef2ff !important; transform: translateX(5px); }
.actcard .atitle { font-size: 0.83rem; font-weight: 700; color: #0f172a !important; margin-bottom: 3px; }
.actcard .adesc  { font-size: 0.75rem; color: #64748b !important; line-height: 1.4; }

/* ── RESULT CARDS ── */
.rescard {
    background: white !important;
    border: 1.5px solid #e0e7ff;
    border-radius: 16px; padding: 22px; text-align: center;
    box-shadow: 0 4px 16px rgba(0,0,0,0.06);
    animation: slideUp 0.5s ease both; transition: all 0.2s;
}
.rescard:hover { transform: translateY(-3px); box-shadow: 0 10px 26px rgba(0,0,0,0.10); }

/* ── BUTTON ── */
.stButton > button, .stFormSubmitButton > button {
    background: linear-gradient(135deg,#6366f1,#4338ca) !important;
    color: white !important; border: none !important;
    border-radius: 14px !important; padding: 14px 34px !important;
    font-weight: 700 !important; font-size: 0.96rem !important;
    box-shadow: 0 4px 22px rgba(99,102,241,0.42) !important;
    transition: all 0.22s !important;
}
.stButton > button p, .stFormSubmitButton > button p {
    color: white !important;
}
.stButton > button:hover { box-shadow: 0 8px 32px rgba(99,102,241,0.55) !important; transform: translateY(-2px) !important; }

/* ── FORM ── */
div[data-testid="stForm"] {
    background: white !important; border: 1.5px solid #e0e7ff !important;
    border-radius: 20px !important; padding: 28px !important;
    box-shadow: 0 4px 24px rgba(99,102,241,0.08) !important;
}

/* ── TABS ── */
div[data-testid="stTabs"] button { color: #94a3b8 !important; font-weight: 500 !important; }
div[data-testid="stTabs"] button[aria-selected="true"] { color: #4338ca !important; border-bottom-color: #4338ca !important; font-weight: 700 !important; }

/* ── INFO BOX ── */
.infobox { background: linear-gradient(135deg,#eef2ff,#e0e7ff); border: 1.5px solid #c7d2fe; border-radius: 13px; padding: 15px 18px; margin-top: 16px; }
.infobox span { color: #334155 !important; }

/* ── LIVE DOT / BADGE ── */
.ldot { display:inline-block; width:9px; height:9px; border-radius:50%; background:#10b981; margin-right:7px; animation:livePulse 2s ease-in-out infinite; vertical-align:middle; }
.lbadge { display:inline-flex; align-items:center; font-size:0.73rem; color:#059669 !important; background:#f0fdf4; border:1.5px solid #6ee7b7; padding:4px 13px; border-radius:20px; font-weight:700; vertical-align:middle; margin-left:12px; }

/* ── ANIMATIONS ── */
@keyframes slideUp   { from{opacity:0;transform:translateY(20px);}to{opacity:1;transform:translateY(0);} }
@keyframes shimmer   { 0%{background-position:-300% center;}100%{background-position:300% center;} }
@keyframes livePulse { 0%,100%{opacity:1;transform:scale(1);}50%{opacity:0.35;transform:scale(1.5);} }


/* Hide keyboard shortcut tooltip */
[data-testid="collapsedControl"] { display: none !important; }
[data-testid="stSidebarCollapsedControl"] { display: none !important; }
#MainMenu { visibility: hidden !important; }
header[data-testid="stHeader"] { display: none !important; }
div[data-testid="collapsedControl"] { display: none !important; }
.st-emotion-cache-1rtdyuf { display: none !important; }
.st-emotion-cache-wnm74r { display: none !important; }
.st-emotion-cache-h5rgaw { display: none !important; }
button[kind="header"] { display: none !important; }
.st-emotion-cache-czk5ss { display: none !important; }
[aria-label="keyboard_double_arrow_right"] { display: none !important; }
[data-testid="collapsedControl"] { display: none !important; }
[data-testid="stSidebarCollapsedControl"] { display: none !important; }
#MainMenu { visibility: hidden !important; }
header[data-testid="stHeader"] { display: none !important; }
div[data-testid="collapsedControl"] { display: none !important; }
.st-emotion-cache-1rtdyuf { display: none !important; }
.st-emotion-cache-wnm74r { display: none !important; }
.st-emotion-cache-h5rgaw { display: none !important; }
section[data-testid="stSidebarCollapsedControl"] { display: none !important; }
.st-emotion-cache-1dp5vir { display: none !important; }
/* Hide undefined chart titles */
.gtitle { display: none !important; }
/* Fix chart top clipping */
[data-testid="stPlotlyChart"] { overflow: visible !important; }
.js-plotly-plot { overflow: visible !important; }

</style>
""", unsafe_allow_html=True)


# ── Plotly base layout ────────────────────────────────────────────────────────
PL = dict(
    paper_bgcolor="white",
    plot_bgcolor="#f8faff",
    font=dict(family="Inter", color="#334155", size=12),
    margin=dict(l=20, r=20, t=50, b=20),
    xaxis=dict(gridcolor="#e8ecf8", linecolor="#e0e7ff", zerolinecolor="#e0e7ff", tickfont=dict(color="#475569", size=11)),
    yaxis=dict(gridcolor="#e8ecf8", linecolor="#e0e7ff", zerolinecolor="#e0e7ff", tickfont=dict(color="#475569", size=11)),
    hoverlabel=dict(bgcolor="white", bordercolor="#c7d2fe", font_size=12, font_family="Inter"),
    title_font=dict(size=14, color="#0f172a", family="Sora"),
)


@st.cache_resource
def load_model():
    p = Path("models/saved/best_model.pkl")
    return joblib.load(p) if p.exists() else None

@st.cache_data
def load_metadata():
    p = Path("models/saved/metadata.json")
    return json.loads(p.read_text()) if p.exists() else {}

@st.cache_data
def load_data():
    p = Path("data/raw/telco_churn.csv")
    if not p.exists(): return None
    df = pd.read_csv(p)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    if df["Churn"].dtype == object:
        df["Churn"] = (df["Churn"] == "Yes").astype(int)
    return df

pipeline = load_model()
metadata = load_metadata()
df_raw   = load_data()


# ════════════════════════════════════════════════════════════
# SIDEBAR
# ════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("""
    <div style='padding:4px 6px 28px 6px;'>
        <div style='font-family:Sora,sans-serif;font-size:1.65rem;font-weight:800;color:#4338ca;'>⚡ ChurnIQ</div>
        <div style='font-size:0.67rem;color:#94a3b8;letter-spacing:2.5px;text-transform:uppercase;margin-top:5px;font-weight:600;'>Customer Intelligence</div>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio("nav", [
        "⚡  Command Center",
        "🔮  Risk Predictor",
        "📊  Model Analytics",
        "🔬  Data Intelligence",
        "💰  Revenue Impact",
    ], label_visibility="collapsed")

    st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

    if metadata:
        m = metadata.get("test_metrics", {})
        st.markdown(f"""
        <div style='background:linear-gradient(135deg,#eef2ff,#e0e7ff);border:1.5px solid #c7d2fe;
                    border-radius:16px;padding:18px;box-shadow:0 2px 12px rgba(99,102,241,0.12);'>
            <div style='font-size:0.65rem;color:#4338ca;text-transform:uppercase;letter-spacing:2px;
                        margin-bottom:14px;font-weight:700;'>
                <span class='ldot'></span>Active Model
            </div>
            <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:11px;'>
                <span style='font-size:0.80rem;color:#475569;font-weight:500;'>ROC-AUC</span>
                <span style='font-size:0.83rem;color:#4338ca;font-weight:700;background:#eef2ff;padding:3px 9px;border-radius:7px;'>{m.get("roc_auc","—")}</span>
            </div>
            <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:11px;'>
                <span style='font-size:0.80rem;color:#475569;font-weight:500;'>Recall</span>
                <span style='font-size:0.83rem;color:#059669;font-weight:700;background:#f0fdf4;padding:3px 9px;border-radius:7px;'>{m.get("recall","—")}</span>
            </div>
            <div style='display:flex;justify-content:space-between;align-items:center;'>
                <span style='font-size:0.80rem;color:#475569;font-weight:500;'>Threshold</span>
                <span style='font-size:0.83rem;color:#d97706;font-weight:700;background:#fffbeb;padding:3px 9px;border-radius:7px;'>{round(metadata.get("optimal_threshold",0.5),3)}</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("""
    <div style='margin-top:18px;padding:14px 15px;background:#f8faff;border-radius:14px;border:1.5px solid #e0e7ff;'>
        <div style='font-size:0.65rem;color:#64748b;font-weight:700;text-transform:uppercase;letter-spacing:1.5px;margin-bottom:10px;'>Tech Stack</div>
        <div style='display:flex;flex-wrap:wrap;gap:6px;'>
            <span style='background:#eef2ff;color:#4338ca;font-size:0.67rem;font-weight:700;padding:4px 9px;border-radius:7px;'>XGBoost</span>
            <span style='background:#eef2ff;color:#4338ca;font-size:0.67rem;font-weight:700;padding:4px 9px;border-radius:7px;'>LightGBM</span>
            <span style='background:#eef2ff;color:#4338ca;font-size:0.67rem;font-weight:700;padding:4px 9px;border-radius:7px;'>SHAP</span>
            <span style='background:#eef2ff;color:#4338ca;font-size:0.67rem;font-weight:700;padding:4px 9px;border-radius:7px;'>Optuna</span>
            <span style='background:#eef2ff;color:#4338ca;font-size:0.67rem;font-weight:700;padding:4px 9px;border-radius:7px;'>MLflow</span>
            <span style='background:#eef2ff;color:#4338ca;font-size:0.67rem;font-weight:700;padding:4px 9px;border-radius:7px;'>FastAPI</span>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# COMMAND CENTER
# ════════════════════════════════════════════════════════════
if "Command Center" in page:

    st.markdown("""
    <div style='margin-bottom:10px;display:flex;align-items:center;flex-wrap:wrap;gap:10px;'>
        <span style='font-family:Sora,sans-serif;font-size:2.3rem;font-weight:800;color:#0f172a;'>Command Center</span>
        <span class='lbadge'><span class='ldot'></span>LIVE</span>
    </div>
    <p style='color:#64748b;font-size:0.9rem;margin-bottom:32px;'>
        Real-time customer churn intelligence &nbsp;·&nbsp; IBM Telco Dataset &nbsp;·&nbsp; 7,043 customers analysed
    </p>
    """, unsafe_allow_html=True)

    if metadata and "test_metrics" in metadata:
        m = metadata["test_metrics"]
        c1,c2,c3,c4,c5 = st.columns(5)
        for i,(col,val,label,delta) in enumerate(zip(
            [c1,c2,c3,c4,c5],
            [m.get("roc_auc","—"), m.get("recall","—"), m.get("f1","—"), m.get("precision","—"), f"${m.get('business_cost_usd',0):,}"],
            ["ROC–AUC Score","Recall Rate","F1 Score","Precision","Business Cost"],
            ["↑ Top 15% Industry","Catches 95% churners","Balanced metric","Signal accuracy","Cost-optimised"],
        )):
            with col:
                st.markdown(f"""
                <div class="kpi-card" style="animation-delay:{i*0.1}s">
                    <div class="kpi-value">{val}</div>
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-delta">{delta}</div>
                </div>""", unsafe_allow_html=True)
    else:
        st.warning("Run `python run.py` first to see metrics.")

    st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)

    # ── Charts row ──────────────────────────────────────────
    L, R = st.columns([1.55, 1])

    with L:
        st.markdown('<p class="stitle">Churn Risk Breakdown</p>', unsafe_allow_html=True)
        st.markdown('<p class="ssub">Interactive charts — hover for exact values</p>', unsafe_allow_html=True)

        if df_raw is not None:
            ct = df_raw.groupby("Contract")["Churn"].mean().sort_values()
            df_raw["tg"] = pd.cut(df_raw["tenure"], bins=[0,6,12,24,48,72],
                                   labels=["0-6m","6-12m","1-2y","2-4y","4y+"])
            tg = df_raw.groupby("tg", observed=True)["Churn"].mean()

            # Two side-by-side Plotly charts
            col_a, col_b = st.columns(2)
            with col_a:
                st.markdown('<p style="text-align:center;font-weight:700;color:#0f172a;font-size:0.88rem;margin-bottom:4px;">By Contract Type</p>', unsafe_allow_html=True)
                fig1 = go.Figure(go.Bar(
                    y=ct.index.tolist(),
                    x=(ct.values*100).round(1).tolist(),
                    orientation="h",
                    marker=dict(color=["#10b981","#f59e0b","#ef4444"], line=dict(width=0)),
                    text=[f"{v:.0%}" for v in ct.values],
                    textposition="outside",
                    textfont=dict(color="#334155", size=12, family="Inter"),
                    hovertemplate="<b>%{y}</b><br>Churn: %{x:.1f}%<extra></extra>",
                    width=[0.5,0.5,0.5],
                ))
                fig1.update_layout(**{**PL, "margin": dict(l=10,r=30,t=10,b=10)}, height=260, xaxis_range=[0,56])
                st.plotly_chart(fig1, use_container_width=True, config={"displayModeBar":False})

            with col_b:
                st.markdown('<p style="text-align:center;font-weight:700;color:#0f172a;font-size:0.88rem;margin-bottom:4px;">By Tenure Cohort</p>', unsafe_allow_html=True)
                fig2 = go.Figure(go.Bar(
                    x=tg.index.astype(str).tolist(),
                    y=(tg.values*100).round(1).tolist(),
                    marker=dict(color=["#ef4444","#f97316","#f59e0b","#84cc16","#10b981"], line=dict(width=0)),
                    text=[f"{v:.0%}" for v in tg.values],
                    textposition="outside",
                    textfont=dict(color="#334155", size=12, family="Inter"),
                    hovertemplate="<b>%{x}</b><br>Churn: %{y:.1f}%<extra></extra>",
                    width=[0.55]*5,
                ))
                fig2.update_layout(**{**PL, "margin": dict(l=10,r=10,t=10,b=10)}, height=260, yaxis_range=[0,65])
                st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar":False})

    with R:
        st.markdown('<p class="stitle">Portfolio Overview</p>', unsafe_allow_html=True)
        st.markdown('<p class="ssub">Live customer base composition</p>', unsafe_allow_html=True)

        if df_raw is not None:
            total   = len(df_raw)
            churned = int(df_raw["Churn"].sum())
            retained= total - churned

            fig3 = go.Figure(go.Pie(
                values=[retained, churned],
                labels=["Retained","Churned"],
                hole=0.65,
                marker=dict(colors=["#6366f1","#ef4444"], line=dict(color="white",width=4)),
                textinfo="none",
                pull=[0, 0.05],
                hovertemplate="<b>%{label}</b><br>%{value:,} (%{percent})<extra></extra>",
                sort=False,
            ))
            fig3.add_annotation(text=f"<b>{churned/total:.1%}</b>", x=0.5, y=0.58,
                font=dict(size=27,color="#0f172a",family="Sora"), showarrow=False)
            fig3.add_annotation(text="churn rate", x=0.5, y=0.38,
                font=dict(size=11,color="#64748b",family="Inter"), showarrow=False)
            fig3.update_layout(**{**PL, "margin": dict(l=10,r=10,t=10,b=10)}, showlegend=True, height=280,
                legend=dict(orientation="h",x=0.5,xanchor="center",y=-0.1,
                            font=dict(size=12,color="#334155")))
            st.plotly_chart(fig3, use_container_width=True, config={"displayModeBar":False})

            for label, val, color in [
                ("Fiber optic customers",   df_raw[df_raw["InternetService"]=="Fiber optic"]["Churn"].mean(), "#ef4444"),
                ("Month-to-month contracts",df_raw[df_raw["Contract"]=="Month-to-month"]["Churn"].mean(),     "#f97316"),
                ("New customers (< 6 mo)",  df_raw[df_raw["tenure"]<6]["Churn"].mean(),                       "#f59e0b"),
            ]:
                st.markdown(f"""
                <div class="progwrap">
                    <div class="progrow">
                        <span class="proglabel">{label}</span>
                        <span class="progval" style="color:{color}">{val:.0%}</span>
                    </div>
                    <div class="progbg">
                        <div class="progfill" style="width:{val*100:.0f}%;background:{color};"></div>
                    </div>
                </div>""", unsafe_allow_html=True)

    # ── Pipeline stages ─────────────────────────────────────
    st.markdown("<div style='height:22px'></div>", unsafe_allow_html=True)
    st.markdown('<p class="stitle">ML Pipeline Architecture</p>', unsafe_allow_html=True)
    st.markdown('<p class="ssub">End-to-end system — hover each stage</p>', unsafe_allow_html=True)
    stages = [
        ("📥","Raw Data","7,043 rows\n21 features"),
        ("⚙️","Feature Eng","30+ derived\nSMOTE balance"),
        ("🤖","4 Models","XGB · LGB\nRF · LR"),
        ("🔬","Optuna","100 trials\nper model"),
        ("🏆","Stacking","Meta-learner\nensemble"),
        ("📡","FastAPI","REST API\nlive scoring"),
    ]
    for col,(icon,title,desc) in zip(st.columns(6),stages):
        with col:
            st.markdown(f"""
            <div class="stagecard">
                <div class="icon">{icon}</div>
                <div class="title">{title}</div>
                <div class="desc">{desc}</div>
            </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# RISK PREDICTOR
# ════════════════════════════════════════════════════════════
elif "Risk Predictor" in page:
    st.markdown('<p style="font-family:Sora,sans-serif;font-size:2.2rem;font-weight:800;color:#0f172a;margin-bottom:6px;">Risk Predictor</p>', unsafe_allow_html=True)
    st.markdown('<p style="color:#64748b;font-size:0.9rem;margin-bottom:28px;">Enter a customer profile for real-time churn probability and AI-powered retention recommendations</p>', unsafe_allow_html=True)

    if pipeline is None:
        st.error("No model found. Run `python run.py` first.")
        st.stop()

    with st.form("predict_form"):
        c1,c2,c3 = st.columns(3)
        with c1:
            st.markdown("**👤 Demographics**")
            gender   = st.selectbox("Gender",["Male","Female"])
            senior   = st.selectbox("Senior Citizen",[0,1],format_func=lambda x:"Yes" if x else "No")
            partner  = st.selectbox("Partner",["Yes","No"])
            deps     = st.selectbox("Dependents",["Yes","No"])
            tenure   = st.slider("Tenure (months)",0,72,12)
        with c2:
            st.markdown("**📱 Services**")
            phone    = st.selectbox("Phone Service",["Yes","No"])
            mlines   = st.selectbox("Multiple Lines",["Yes","No","No phone service"])
            internet = st.selectbox("Internet Service",["Fiber optic","DSL","No"])
            security = st.selectbox("Online Security",["Yes","No","No internet service"])
            backup   = st.selectbox("Online Backup",["Yes","No","No internet service"])
            protect  = st.selectbox("Device Protection",["Yes","No","No internet service"])
            tech     = st.selectbox("Tech Support",["Yes","No","No internet service"])
            tv       = st.selectbox("Streaming TV",["Yes","No","No internet service"])
            movies   = st.selectbox("Streaming Movies",["Yes","No","No internet service"])
        with c3:
            st.markdown("**💳 Billing**")
            contract  = st.selectbox("Contract",["Month-to-month","One year","Two year"])
            paperless = st.selectbox("Paperless Billing",["Yes","No"])
            payment   = st.selectbox("Payment Method",["Electronic check","Mailed check","Bank transfer (automatic)","Credit card (automatic)"])
            monthly   = st.slider("Monthly Charges ($)",18.0,120.0,65.0,0.5)
            total     = st.number_input("Total Charges ($)",0.0,9000.0,float(tenure*monthly))
        submitted = st.form_submit_button("⚡ Analyse Churn Risk",use_container_width=True)

    if submitted:
        customer = {"gender":gender,"SeniorCitizen":senior,"Partner":partner,"Dependents":deps,"tenure":tenure,"PhoneService":phone,"MultipleLines":mlines,"InternetService":internet,"OnlineSecurity":security,"OnlineBackup":backup,"DeviceProtection":protect,"TechSupport":tech,"StreamingTV":tv,"StreamingMovies":movies,"Contract":contract,"PaperlessBilling":paperless,"PaymentMethod":payment,"MonthlyCharges":monthly,"TotalCharges":total}
        with st.spinner("Analysing..."):
            df_in = add_engineered_features(pd.DataFrame([customer]))
            prob  = float(pipeline.predict_proba(df_in)[0,1])

        if prob>=0.6:   risk,rc,bg,bd="HIGH RISK","#dc2626","#fef2f2","#fecaca"
        elif prob>=0.3: risk,rc,bg,bd="MEDIUM RISK","#d97706","#fffbeb","#fde68a"
        else:           risk,rc,bg,bd="LOW RISK","#059669","#f0fdf4","#a7f3d0"

        st.markdown("<div style='height:20px'></div>",unsafe_allow_html=True)
        for col,(val,lab,c) in zip(st.columns(4),[
            (f"{prob:.1%}","Churn Probability",rc),
            (risk,"Risk Level",rc),
            (f"${monthly*12:,.0f}","Annual Revenue at Risk","#4338ca"),
            (f"${monthly*max(tenure,1):,.0f}","Lifetime Value","#0891b2"),
        ]):
            with col:
                st.markdown(f"""
                <div class="rescard" style="border-top:4px solid {c};">
                    <div style='font-family:Sora,sans-serif;font-size:1.75rem;font-weight:800;color:{c};'>{val}</div>
                    <div style='font-size:0.68rem;color:#64748b;text-transform:uppercase;letter-spacing:1.3px;margin-top:7px;font-weight:700;'>{lab}</div>
                </div>""", unsafe_allow_html=True)

        st.markdown("<div style='height:26px'></div>",unsafe_allow_html=True)
        g1,g2 = st.columns([1,1.35])

        with g1:
            fig_g = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(prob*100,1),
                number={"suffix":"%","font":{"size":36,"color":rc,"family":"Sora"}},
                gauge={
                    "axis":{"range":[0,100],"tickcolor":"#94a3b8","tickwidth":1,"ticklen":6,"tickfont":{"size":10,"color":"#64748b"}},
                    "bar":{"color":rc,"thickness":0.22},
                    "bgcolor":"white","borderwidth":0,
                    "steps":[{"range":[0,30],"color":"#dcfce7"},{"range":[30,60],"color":"#fef9c3"},{"range":[60,100],"color":"#fee2e2"}],
                    "threshold":{"line":{"color":rc,"width":4},"thickness":0.78,"value":prob*100},
                },
                title={"text":f"<b>{risk}</b>","font":{"size":14,"color":rc,"family":"Sora"}},
            ))
            fig_g.update_layout(paper_bgcolor="white",height=290,margin=dict(l=28,r=28,t=64,b=14))
            st.plotly_chart(fig_g,use_container_width=True,config={"displayModeBar":False})

        with g2:
            st.markdown(f"""
            <div style='background:{bg};border:1.5px solid {bd};border-radius:14px;padding:16px 18px;margin-bottom:16px;'>
                <div style='font-size:0.82rem;font-weight:700;color:{rc};text-transform:uppercase;letter-spacing:1px;'>
                    {"⚠️ Immediate Action Required" if prob>=0.6 else "⚡ Proactive Retention Needed" if prob>=0.3 else "✅ Customer Is Stable"}
                </div>
                <div style='font-size:0.80rem;color:#475569;margin-top:6px;line-height:1.6;'>
                    {"High churn risk within 30 days. Immediate retention outreach is critical." if prob>=0.6 else "Moderate risk — act within 2 weeks for best results." if prob>=0.3 else "Low churn probability. Consider upsell or referral opportunities."}
                </div>
            </div>""", unsafe_allow_html=True)

            st.markdown("**💡 AI-Powered Recommendations**")
            acts = []
            if prob>=0.6:
                if contract=="Month-to-month": acts.append(("🎯","Contract Upgrade","20% off annual plan — cuts churn risk ~40%"))
                if tech=="No":                 acts.append(("🛡️","Support Bundle","Free 30-day TechSupport trial"))
                if security=="No":             acts.append(("🔒","Security Add-on","Complimentary OnlineSecurity"))
                if payment in ["Electronic check","Mailed check"]: acts.append(("💳","Auto-Pay Switch","5% discount — reduces billing friction"))
                acts.append(("📞","Priority Outreach",f"Assign account manager — ${monthly*12:,.0f}/yr at stake"))
            elif prob>=0.3:
                acts=[("📧","Loyalty Campaign","Win-back email within 48h"),("🎁","Loyalty Reward","10% discount voucher"),("📊","Business Review","Quarterly check-in call")]
            else:
                acts=[("💰","Upsell Opportunity","Ideal for plan upgrade"),("⭐","Referral Program","Invite to referral programme"),("🔄","Re-score in 90 Days","Schedule next assessment")]
            for i,(icon,t,d) in enumerate(acts):
                st.markdown(f"""
                <div class="actcard" style="animation-delay:{i*0.1}s;">
                    <span style='font-size:1.25rem;flex-shrink:0;'>{icon}</span>
                    <div><div class="atitle">{t}</div><div class="adesc">{d}</div></div>
                </div>""", unsafe_allow_html=True)


# ════════════════════════════════════════════════════════════
# MODEL ANALYTICS
# ════════════════════════════════════════════════════════════
elif "Model Analytics" in page:
    st.markdown('<p style="font-family:Sora,sans-serif;font-size:2.2rem;font-weight:800;color:#0f172a;margin-bottom:26px;">Model Analytics</p>', unsafe_allow_html=True)
    fdir = Path("reports/figures")
    t1,t2,t3,t4 = st.tabs(["📈 ROC Curves","🎯 Confusion Matrix","⚖️ Threshold Analysis","🔧 Calibration"])
    with t1:
        p=fdir/"roc_curves.png"
        if p.exists(): st.image(str(p),use_container_width=True)
        else: st.info("Run `python run.py` to generate.")
        st.markdown("""<div class="infobox"><strong style='color:#4338ca;'>Reading this:</strong>
            <span> AUC = 0.85 means the model correctly ranks a churner above a non-churner 85% of the time. Industry benchmark 0.75–0.86 — top 15%.</span></div>""", unsafe_allow_html=True)
    with t2:
        p=fdir/"confusion_matrix.png"
        if p.exists(): st.image(str(p),use_container_width=True)
        else: st.info("Run pipeline first.")
        if metadata and "test_metrics" in metadata:
            m=metadata["test_metrics"]
            for col,(lab,val,c) in zip(st.columns(4),[("True Positives",m.get("tp","—"),"#059669"),("True Negatives",m.get("tn","—"),"#4338ca"),("False Positives",m.get("fp","—"),"#d97706"),("False Negatives",m.get("fn","—"),"#dc2626")]):
                with col:
                    st.markdown(f"""<div class="wcard" style="border-top:3px solid {c};text-align:center;padding:18px;margin-top:14px;">
                        <div style='font-family:Sora,sans-serif;font-size:1.8rem;font-weight:800;color:{c};'>{val}</div>
                        <div style='font-size:0.68rem;color:#64748b;margin-top:5px;text-transform:uppercase;letter-spacing:1.2px;font-weight:700;'>{lab}</div>
                    </div>""", unsafe_allow_html=True)
    with t3:
        p=fdir/"threshold_analysis.png"
        if p.exists(): st.image(str(p),use_container_width=True)
        else: st.info("Run pipeline first.")
        st.markdown("""<div style='background:#fffbeb;border:1.5px solid #fde68a;border-radius:13px;padding:15px;margin-top:14px;'>
            <strong style='color:#d97706;'>Business insight:</strong>
            <span style='color:#334155;'> Threshold ~0.26 minimises revenue loss by catching more churners.</span></div>""", unsafe_allow_html=True)
    with t4:
        p=fdir/"calibration_curve.png"
        if p.exists(): st.image(str(p),use_container_width=True)
        else: st.info("Run pipeline first.")


# ════════════════════════════════════════════════════════════
# DATA INTELLIGENCE
# ════════════════════════════════════════════════════════════
elif "Data Intelligence" in page:
    st.markdown('<p style="font-family:Sora,sans-serif;font-size:2.2rem;font-weight:800;color:#0f172a;margin-bottom:26px;">Data Intelligence</p>', unsafe_allow_html=True)
    if df_raw is None: st.error("Dataset not found."); st.stop()

    for col,(val,lab) in zip(st.columns(4),[(f"{len(df_raw):,}","Total Customers"),(f"{df_raw['Churn'].mean():.1%}","Churn Rate"),(f"${df_raw['MonthlyCharges'].mean():.0f}","Avg Monthly Revenue"),(f"{df_raw['tenure'].mean():.0f} mo","Avg Tenure")]):
        with col:
            st.markdown(f'<div class="kpi-card"><div class="kpi-value">{val}</div><div class="kpi-label">{lab}</div></div>',unsafe_allow_html=True)

    st.markdown("<div style='height:22px'></div>",unsafe_allow_html=True)
    st.dataframe(df_raw.head(50),use_container_width=True,height=260)
    st.markdown("<div style='height:20px'></div>",unsafe_allow_html=True)

    ca,cb = st.columns(2)
    with ca:
        fig=go.Figure()
        fig.add_trace(go.Histogram(x=df_raw[df_raw["Churn"]==0]["MonthlyCharges"],nbinsx=35,name="Retained",marker_color="#6366f1",opacity=0.78,hovertemplate="$%{x:.0f}: %{y}<extra>Retained</extra>"))
        fig.add_trace(go.Histogram(x=df_raw[df_raw["Churn"]==1]["MonthlyCharges"],nbinsx=35,name="Churned",marker_color="#ef4444",opacity=0.78,hovertemplate="$%{x:.0f}: %{y}<extra>Churned</extra>"))
        fig.update_layout(**{**PL},barmode="overlay",height=320,title="Monthly Charges Distribution",
            legend=dict(font=dict(size=12,color="#334155"),orientation="h",x=0.5,xanchor="center",y=1.08))
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})
    with cb:
        ist=df_raw.groupby("InternetService")["Churn"].mean().sort_values()
        fig=go.Figure(go.Bar(
            y=ist.index.tolist(),x=(ist.values*100).round(1).tolist(),orientation="h",
            marker=dict(color=["#10b981","#6366f1","#ef4444"],line=dict(width=0)),
            text=[f"  {v:.0%}" for v in ist.values],textposition="outside",
            textfont=dict(color="#334155",size=12),
            hovertemplate="<b>%{y}</b><br>Churn: %{x:.1f}%<extra></extra>",
        ))
        fig.update_layout(**{**PL},height=320,title="Churn by Internet Service",xaxis_range=[0,58])
        st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})


# ════════════════════════════════════════════════════════════
# REVENUE IMPACT
# ════════════════════════════════════════════════════════════
elif "Revenue Impact" in page:
    st.markdown('<p style="font-family:Sora,sans-serif;font-size:2.2rem;font-weight:800;color:#0f172a;margin-bottom:6px;">Revenue Impact Calculator</p>',unsafe_allow_html=True)
    st.markdown('<p style="color:#64748b;font-size:0.9rem;margin-bottom:28px;">Model the financial ROI of your churn prevention programme</p>',unsafe_allow_html=True)

    p1,p2 = st.columns([1,1.25])
    with p1:
        st.markdown('<div class="wcard">',unsafe_allow_html=True)
        st.markdown("**📥 Programme Parameters**")
        n_cust= st.number_input("Customer base size",1000,5000000,10000,1000)
        amr   = st.slider("Avg monthly revenue / customer ($)",20,300,65)
        rcost = st.slider("Cost per retention offer ($)",5,500,50)
        rrate = st.slider("Retention success rate (%)",5,80,35)/100
        st.markdown('</div>',unsafe_allow_html=True)

    with p2:
        exp   = int(n_cust*0.265); caught=int(exp*0.95)
        fp    = int(caught*0.58/0.42); saved=int(caught*rrate)
        rev   = saved*amr*12; cost=(caught+fp)*rcost; net=rev-cost
        roi   = (net/max(cost,1))*100
        st.markdown("**📤 Projected Outcomes**")
        cc = st.columns(2)
        for col,(lab,val,c) in zip(cc*3,[("Expected Churners",f"{exp:,}","#dc2626"),("Caught by Model",f"{caught:,}","#d97706"),("Customers Saved",f"{saved:,}","#059669"),("Revenue Saved",f"${rev:,.0f}","#4338ca"),("Programme Cost",f"${cost:,.0f}","#f97316"),("Net ROI",f"${net:,.0f}","#0891b2")]):
            with col:
                st.markdown(f"""<div class="wcard" style="border-left:4px solid {c};padding:14px 16px;margin-bottom:10px;">
                    <div style='font-family:Sora,sans-serif;font-size:1.35rem;font-weight:800;color:{c};'>{val}</div>
                    <div style='font-size:0.68rem;color:#64748b;margin-top:3px;text-transform:uppercase;letter-spacing:1.2px;font-weight:700;'>{lab}</div>
                </div>""",unsafe_allow_html=True)
        rc2="#059669" if net>0 else "#dc2626"
        rb ="linear-gradient(135deg,#f0fdf4,#dcfce7)" if net>0 else "linear-gradient(135deg,#fef2f2,#fee2e2)"
        rbd="#6ee7b7" if net>0 else "#fca5a5"
        st.markdown(f"""<div style='background:{rb};border:1.5px solid {rbd};border-radius:18px;padding:26px;text-align:center;margin-top:8px;box-shadow:0 4px 20px rgba(0,0,0,0.07);'>
            <div style='font-size:0.68rem;color:#64748b;text-transform:uppercase;letter-spacing:2px;margin-bottom:10px;font-weight:700;'>Programme ROI</div>
            <div style='font-family:Sora,sans-serif;font-size:3.4rem;font-weight:800;color:{rc2};line-height:1;'>{roi:.0f}%</div>
            <div style='font-size:0.84rem;color:#475569;margin-top:10px;font-weight:500;'>{"Profitable ✓" if net>0 else "Adjust parameters ↑"}</div>
        </div>""",unsafe_allow_html=True)

    st.markdown("<div style='height:28px'></div>",unsafe_allow_html=True)
    st.markdown('<p class="stitle">ROI Sensitivity Analysis</p>',unsafe_allow_html=True)
    st.markdown('<p class="ssub">Hover to explore exact ROI at each retention rate</p>',unsafe_allow_html=True)

    rates=np.linspace(0.05,0.80,200)
    rois2=[(int(caught*r)*amr*12-(caught+fp)*rcost)/1000 for r in rates]
    zc=next((i for i,r in enumerate(rois2) if r>=0),0)
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=(rates[:zc+1]*100).tolist(),y=rois2[:zc+1],fill="tozeroy",fillcolor="rgba(239,68,68,0.10)",line=dict(color="rgba(0,0,0,0)"),showlegend=False,hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=(rates[zc:]*100).tolist(),y=rois2[zc:],fill="tozeroy",fillcolor="rgba(16,185,129,0.10)",line=dict(color="rgba(0,0,0,0)"),showlegend=False,hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=(rates*100).tolist(),y=rois2,mode="lines",line=dict(color="#6366f1",width=3.5),name="Net ROI",hovertemplate="Rate: %{x:.0f}%<br>ROI: $%{y:.0f}K<extra></extra>"))
    fig.add_vline(x=rrate*100,line_dash="dash",line_color="#f59e0b",line_width=2.5,annotation_text=f"Your rate: {rrate:.0%} → ${net/1000:.0f}K",annotation_font=dict(color="#d97706",size=12),annotation_position="top right")
    fig.add_hline(y=0,line_dash="dot",line_color="#c7d2fe",line_width=1.5)
    fig.update_layout(**{**PL},height=400,xaxis_title="Retention Success Rate (%)",yaxis_title="Net ROI ($K)",title="Net ROI vs Retention Success Rate",showlegend=False)
    st.plotly_chart(fig,use_container_width=True,config={"displayModeBar":False})