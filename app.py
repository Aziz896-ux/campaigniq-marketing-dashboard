"""
CampaignIQ — Lead Engine Console
ITM614 Deep Learning · Final Dashboard Challenge · Project 03 (model context: LSTM)

A decision dashboard for CloudLedger's Marketing Director:
    * where the marketing funnel leaks,
    * which channels / campaign types turn spend into customers most efficiently,
    * how awareness "flights" and budget changes move lead volume,
    * how many qualified leads sales should expect over the next 14 days,
    * where the next dollar of budget should go.

Run it from the project folder (the CSV and JSON files must sit next to this file):
    streamlit run app.py
or press "Run Python File" in VS Code (python app.py) — the file then relaunches
itself with Streamlit and opens the dashboard in your browser.

Integrity note: the predictions in predictions.csv are SIMULATED MODEL OUTPUTS
labelled "LSTM" for the course context. No neural network was trained. The
dashboard labels them as such everywhere, and every rule-based what-if result is
labelled as a SCENARIO, never as a model forecast.

Map of the nine challenges (search for "CHALLENGE n" in this file):
    1 Identity ........... page config, CSS theme, colour palette, sidebar navigation, page heroes
    2 KPI cards .......... Executive Overview (st.metric, deltas vs previous period, react to filters)
    3 Filters ............ top filter bar: period preset + date range, channel, campaign type, segment,
                           campaign-flight status, data-quality toggle
    4 Historical charts .. funnel, trend line, bubble map, heatmap, grouped bars, scatter, box plot
    5 Forecasting ........ Lead Forecast page (backtest vs actual, future forecast, metrics, horizon)
    6 Segmentation ....... Segment Comparison page (normalised metrics, share of spend vs share of leads)
    7 Diagnostics ........ Model Diagnostics page (error trends, anomaly radar, limitation evidence)
    8 Decision support ... Budget Planner page (next-dollar ranking, reallocation optimiser,
                           sales-capacity check, CPQL alerts) — all labelled SCENARIO
    9 Delivery ........... Data & Export page, CSV downloads, empty-filter handling, explanations
"""

import json
from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st
from plotly.subplots import make_subplots

# -----------------------------------------------------------------------------
# Run-button support: `python app.py` (e.g. VS Code's Run Python File) would only
# print "missing ScriptRunContext" warnings, because a Streamlit app needs the
# Streamlit server. In that case the file relaunches itself with `streamlit run`
# on a free port and opens the dashboard in the default browser. Headless mode
# skips Streamlit's one-time "enter your email" prompt, which would otherwise
# make the terminal look frozen on the first run.
# Under `streamlit run app.py` this block does nothing.
# -----------------------------------------------------------------------------
if __name__ == "__main__":
    try:
        from streamlit import runtime as _st_runtime
        _INSIDE_STREAMLIT = _st_runtime.exists()
    except Exception:
        _INSIDE_STREAMLIT = True
    if not _INSIDE_STREAMLIT:
        import socket
        import sys
        import threading
        import webbrowser
        from streamlit.web import cli as _st_cli

        def _free_port(start=8501):
            for port in range(start, start + 50):
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
                    if probe.connect_ex(("127.0.0.1", port)) != 0:
                        return port
            return start

        _PORT = _free_port()
        print(f"Starting the CampaignIQ dashboard on http://localhost:{_PORT} (press Ctrl+C to stop)")
        threading.Timer(3.0, webbrowser.open, [f"http://localhost:{_PORT}"]).start()
        sys.argv = ["streamlit", "run", str(Path(__file__).resolve()),
                    f"--server.port={_PORT}", "--server.headless=true",
                    "--browser.gatherUsageStats=false"] + sys.argv[1:]
        sys.exit(_st_cli.main())

# =============================================================================
# 0. PAGE CONFIGURATION  (must be the first Streamlit command)  — CHALLENGE 1
# =============================================================================
try:
    st.set_page_config(page_title="CampaignIQ · Lead Engine Console", page_icon=":material/insights:",
                       layout="wide", initial_sidebar_state="expanded")
except Exception:  # older Streamlit versions do not know Material icons
    st.set_page_config(page_title="CampaignIQ · Lead Engine Console", layout="wide",
                       initial_sidebar_state="expanded")

DATA_FOLDER = Path(__file__).parent


# =============================================================================
# 1. DATA LOADING (cached)
# =============================================================================
@st.cache_data
def load_data(folder):
    """Load the three project files from `folder` and return them."""
    folder = Path(folder)
    historical = pd.read_csv(folder / "historical_data.csv")
    predictions = pd.read_csv(folder / "predictions.csv")
    with open(folder / "model_info.json", encoding="utf-8") as file:
        model_info = json.load(file)

    historical["date"] = pd.to_datetime(historical["date"])
    predictions["date"] = pd.to_datetime(predictions["date"])
    predictions["forecast_origin"] = pd.to_datetime(predictions["forecast_origin"])

    # A few helper columns used across the dashboard
    historical["is_weekend"] = historical["date"].dt.day_of_week >= 5
    historical["quality_ok"] = historical["data_quality_flag"].eq("ok")
    return historical, predictions, model_info


try:
    historical, predictions, model_info = load_data(str(DATA_FOLDER))
except FileNotFoundError as error:
    st.error(
        f"A data file is missing: {error}.\n\n"
        "Keep **app.py** in the same folder as `historical_data.csv`, `predictions.csv` "
        "and `model_info.json`, then start the app again with `streamlit run app.py`."
    )
    st.stop()
except (KeyError, ValueError, json.JSONDecodeError) as error:
    st.error(f"A data file has an unexpected format and could not be read: {error}")
    st.stop()
except Exception as error:  # any other loading problem
    st.error(f"The data could not be loaded: {error}")
    st.stop()

PROJECT_NAME = model_info.get("project_name", "CampaignIQ")
TARGET_UNIT = model_info.get("target_unit", "qualified leads (count)")
MODEL_NAME = model_info.get("model_name", "LSTM")
PROVENANCE = model_info.get("prediction_provenance", "SIMULATED MODEL OUTPUTS")
METRICS_INFO = model_info.get("metrics", {})
HORIZON_INFO = model_info.get("forecast_horizon", {})

test_predictions = predictions[predictions["split"] == "test"].copy()      # actuals known (backtest)
future_predictions = predictions[predictions["split"] == "future"].copy()  # actuals unknown (real forecast)

MIN_DATE = historical["date"].min().date()
MAX_DATE = historical["date"].max().date()
TEST_START = pd.Timestamp(model_info.get("test_start_date", test_predictions["date"].min()))
FUTURE_ORIGIN = pd.Timestamp(HORIZON_INFO.get("future_forecast_origin", MAX_DATE))
TEST_ORIGINS = sorted(test_predictions["forecast_origin"].unique())

SUM_COLS = ["ad_spend_usd", "impressions", "clicks", "leads", "value", "conversions", "attributed_revenue_usd"]


# =============================================================================
# 2. VISUAL IDENTITY — the "Lumen" interface  (CHALLENGE 1)
#    One complete design: Streamlit theme options (widgets, tables, fonts), CSS for
#    the custom pieces (header, KPI cards, numbered navigation) and a Plotly chart
#    template, kept in the THEMES table so the look is defined in one place. Rules:
#      * channels keep the same hue everywhere (colour follows the entity)
#      * the model forecast has its own colour, actuals are neutral ink
#      * a two-pole diverging scale for errors and "better / worse than average"
#      * status colours (good / warning / critical) only for alerts, always with a label
# =============================================================================
CHANNEL_ORDER = ["Paid Search", "Social Media", "Display", "Email"]
CATEGORY_ORDER = ["Brand Awareness", "Lead Generation", "Retargeting"]
CATEGORY_SHORT = {"Brand Awareness": "Awareness", "Lead Generation": "Lead Gen", "Retargeting": "Retargeting"}
CATEGORY_SYMBOL = {"Brand Awareness": "circle", "Lead Generation": "diamond", "Retargeting": "square"}

_GF = "https://fonts.googleapis.com/css2?family="

THEMES = {
    "lumen": {
        "name": "Lumen",
        "tagline": "Bright porcelain, indigo-cyan light, soft depth",
        "dark": False,
        "fonts": _GF + "Inter:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@500;600;700;800"
                       "&family=JetBrains+Mono:wght@500;600&display=swap",
        "font": "'Inter', system-ui, sans-serif",
        "head": "'Plus Jakarta Sans', 'Inter', sans-serif",
        "num": "'Plus Jakarta Sans', 'Inter', sans-serif",
        "mono": "'JetBrains Mono', ui-monospace, monospace",
        "channels": {"Paid Search": "#2A78D6", "Social Media": "#EB6834", "Display": "#1BAF7A", "Email": "#EDA100"},
        "categories": {"Brand Awareness": "#E87BA4", "Lead Generation": "#008300", "Retargeting": "#6250D6"},
        "model": "#7C3AED", "actual": "#0F172A", "neutral": "#94A3B8", "accent_series": "#4F46E5",
        "pos": "#2A78D6", "neg": "#E34948", "div_mid": "#F1F5F9", "heat_text": "#0F172A",
        "seq": ["#EEF2FF", "#818CF8"],
        "funnel": ["#C7D2FE", "#A5B4FC", "#818CF8", "#6366F1", "#4F46E5"],
        "funnel_text": ["#1E1B4B", "#1E1B4B", "#FFFFFF", "#FFFFFF", "#FFFFFF"],
        "flight_fill": "rgba(79,70,229,0.06)", "freeze_fill": "rgba(227,73,72,0.08)",
        "grid": "#EDF0F6", "axis": "#CBD5E1", "ring": "#FFFFFF",
        "text": "#0F172A", "muted": "#64748B", "hover_bg": "#FFFFFF", "border": "#E4E8F1",
        "css": {
            "app-bg": "radial-gradient(900px 420px at 0% 0%, rgba(99,102,241,0.10), transparent 60%),"
                      "radial-gradient(800px 380px at 100% 0%, rgba(6,182,212,0.08), transparent 60%), #F5F7FB",
            "sidebar-bg": "#FFFFFF",
            "surface": "#FFFFFF", "border": "#E4E8F1",
            "text": "#0F172A", "muted": "#64748B", "accent": "#4F46E5", "accent2": "#06B6D4",
            "accent-glow": "rgba(79,70,229,0.15)", "radius": "18px",
            "shadow": "0 1px 2px rgba(15,23,42,0.04), 0 12px 32px -14px rgba(15,23,42,0.14)",
            "card-top": "linear-gradient(90deg, #4F46E5, #06B6D4)",
            "hero-bg": "#FFFFFF", "hero-border": "#E4E8F1", "hero-muted": "#64748B", "hero-muted2": "#334155",
            "title-fill": "linear-gradient(90deg, #0F172A 0%, #312E81 100%)",
            "badge-bg": "#EEF2FF", "badge-border": "#E0E7FF", "badge-radius": "999px",
            "warn-bg": "#FFF7E6", "warn-border": "#FCD9A0", "warn-text": "#9A5B00",
            "nav-hover": "#F3F5FA", "nav-active-bg": "#EEF2FF", "nav-active-border": "#E0E7FF",
            "info-bg": "#F1F5FF", "info-bar": "#4F46E5", "scen-bg": "#FFF8EC", "scen-bar": "#F59E0B",
            "model": "#7C3AED",
        },
        "extra_css": """
            .ciq-hero::before {content:""; position:absolute; left:0; right:0; top:0; height:4px;
              background: linear-gradient(90deg, #4F46E5, #7C3AED 45%, #06B6D4);}
            .ciq-hero::after {content:""; position:absolute; width:420px; height:420px; right:-120px; top:-260px;
              background: radial-gradient(closest-side, rgba(99,102,241,0.14), rgba(6,182,212,0.06), transparent);
              pointer-events:none;}
        """,
        "streamlit": {
            "base": "light", "primaryColor": "#4F46E5", "backgroundColor": "#F5F7FB",
            "secondaryBackgroundColor": "#EEF1F8", "textColor": "#0F172A", "borderColor": "#E4E8F1",
            "sidebar.backgroundColor": "#FFFFFF", "sidebar.secondaryBackgroundColor": "#F3F5FA",
            "dataframeHeaderBackgroundColor": "#F3F5FA", "dataframeBorderColor": "#E4E8F1",
            "baseRadius": "0.75rem", "showSidebarBorder": False, "metricValueFontSize": "1.6rem",
            "font": "Inter:" + _GF + "Inter:wght@400;500;600;700&display=swap",
            "headingFont": "'Plus Jakarta Sans':" + _GF + "Plus+Jakarta+Sans:wght@500;600;700;800&display=swap",
            "codeFont": "'JetBrains Mono':" + _GF + "JetBrains+Mono:wght@500;600&display=swap",
        },
    },
}
DEFAULT_THEME = "lumen"


def _selected_theme():
    """Theme from ?theme=... (kept for the whole session), otherwise the default."""
    try:
        requested = st.query_params.get("theme")
    except Exception:
        requested = None
    if requested in THEMES:
        st.session_state["ciq_theme"] = requested
    return st.session_state.get("ciq_theme", DEFAULT_THEME)


def _apply_streamlit_theme(options):
    """Push the theme's widget/table/font options into Streamlit; True if anything changed."""
    try:
        from streamlit import config as _st_config
    except Exception:
        return False
    changed = False
    for key, value in options.items():
        name = "theme." + key
        try:
            if _st_config.get_option(name) != value:
                _st_config.set_option(name, value, "CampaignIQ app.py")
                changed = True
        except Exception:
            continue
    return changed


THEME_KEY = _selected_theme()
T = THEMES[THEME_KEY]
# Streamlit sends theme options to the browser when a run starts, so after switching
# themes we rerun once (guarded, so it can never loop).
if _apply_streamlit_theme(T["streamlit"]) and st.session_state.get("_ciq_theme_synced") != THEME_KEY:
    st.session_state["_ciq_theme_synced"] = THEME_KEY
    st.rerun()
st.session_state["_ciq_theme_synced"] = THEME_KEY

DARK = T["dark"]
CHANNEL_COLORS = T["channels"]
CATEGORY_COLORS = T["categories"]
MODEL_COLOR, ACCENT, ACTUAL_COLOR, NEUTRAL = T["model"], T["accent_series"], T["actual"], T["neutral"]
POS_COLOR, NEG_COLOR = T["pos"], T["neg"]
FUNNEL_RAMP, FUNNEL_TEXT = T["funnel"], T["funnel_text"]
SEQ_SCALE = [[0, T["seq"][0]], [1, T["seq"][1]]]
DIVERGING_SCALE = [[0.0, NEG_COLOR], [0.5, T["div_mid"]], [1.0, POS_COLOR]]  # neutral midpoint
HEAT_TEXT = T["heat_text"]
RING = T["ring"]
STATUS = {
    "critical": ("Critical", "#E5484D"),
    "warning": ("Warning", "#F2994A"),
    "good": ("On track", "#2BB673"),
}
FLIGHT_FILL, FREEZE_FILL = T["flight_fill"], T["freeze_fill"]
FONT = T["font"]


def rgba(hex_color, alpha):
    """'#RRGGBB' -> 'rgba(r,g,b,alpha)' for translucent fills."""
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


MODEL_FILL, MODEL_BAND = rgba(MODEL_COLOR, 0.08), rgba(MODEL_COLOR, 0.20)

# ---- Plotly template: every chart inherits the theme's fonts, ink and grid ----
_axis = dict(gridcolor=T["grid"], linecolor=T["axis"], zerolinecolor=T["axis"], tickcolor=T["axis"], automargin=True,
             title=dict(font=dict(color=T["muted"], size=12)), tickfont=dict(color=T["muted"], size=11))
pio.templates["campaigniq"] = go.layout.Template(layout=dict(
    font=dict(family=T["font"], color=T["text"], size=12),
    paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
    colorway=[CHANNEL_COLORS[c] for c in CHANNEL_ORDER],
    xaxis=_axis, yaxis=_axis,
    legend=dict(font=dict(color=T["text"], size=11), bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(bgcolor=T["hover_bg"], bordercolor=T["border"], font=dict(color=T["text"], family=T["font"])),
    coloraxis=dict(colorbar=dict(tickfont=dict(color=T["muted"]), outlinewidth=0)),
    annotationdefaults=dict(font=dict(color=T["muted"])),
))
pio.templates.default = "campaigniq"
px.defaults.template = "campaigniq"

# ---- CSS: shared layout + this theme's variables and signature details ----
_css_vars = "".join(f"--ciq-{k}: {v};" for k, v in T["css"].items())
_css_vars += f"--ciq-font: {T['font']}; --ciq-head: {T['head']}; --ciq-num: {T['num']}; --ciq-mono: {T['mono']};"
SHARED_CSS = """
.stApp {background: var(--ciq-app-bg); background-attachment: fixed; color: var(--ciq-text);}
[data-testid="stHeader"] {background: transparent;}
[data-testid="stSidebar"] {background: var(--ciq-sidebar-bg); border-right: 1px solid var(--ciq-border);}
.block-container {padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1440px;}
.stMarkdown h5 {font-family: var(--ciq-head) !important; font-size: 1.02rem !important; font-weight: 700 !important;
  letter-spacing: 0; color: var(--ciq-text) !important; padding: 1rem 0 .35rem 0;}
.stMarkdown h5::before {content: ""; display: inline-block; width: 18px; height: 2px; margin-right: 10px;
  vertical-align: middle; background: var(--ciq-accent); box-shadow: 0 0 10px var(--ciq-accent-glow);}
/* header */
.ciq-hero {position: relative; overflow: hidden; padding: 14px 22px 14px; margin-bottom: 12px;
  border-radius: var(--ciq-radius); background: var(--ciq-hero-bg); border: 1px solid var(--ciq-hero-border);
  box-shadow: var(--ciq-shadow);}
.ciq-hero-top {display: flex; align-items: center; gap: 12px; position: relative; z-index: 1;}
.ciq-hero-code {font-size: .78rem; color: var(--ciq-hero-muted); white-space: nowrap;}
.ciq-hero-top .ciq-hero-code {margin-left: auto;}
.ciq-dot {width: 8px; height: 8px; border-radius: 50%; background: var(--ciq-accent); flex: none;
  box-shadow: 0 0 0 4px var(--ciq-accent-glow), 0 0 14px var(--ciq-accent); animation: ciqpulse 2.4s ease-in-out infinite;}
@keyframes ciqpulse {0%, 100% {opacity: 1;} 50% {opacity: .35;}}
@media (prefers-reduced-motion: reduce) {.ciq-dot {animation: none;}}
.ciq-title {font-family: var(--ciq-head); font-size: 1.6rem; font-weight: 700; letter-spacing: -.02em;
  margin: 0; line-height: 1.2; background: var(--ciq-title-fill); -webkit-background-clip: text;
  background-clip: text; -webkit-text-fill-color: transparent; position: relative; z-index: 1;}
.ciq-sub {color: var(--ciq-hero-muted2); font-size: .95rem; margin: 4px 0 0; max-width: 980px; position: relative; z-index: 1;}
.ciq-badges {margin-top: 10px; display: flex; flex-wrap: wrap; gap: 8px; position: relative; z-index: 1;}
.ciq-badges span {font-size: .78rem; font-weight: 500;
  padding: 3px 10px; border-radius: var(--ciq-badge-radius); background: var(--ciq-badge-bg);
  border: 1px solid var(--ciq-badge-border); color: var(--ciq-hero-muted2);}
.ciq-badges span.warn {color: var(--ciq-warn-text); border-color: var(--ciq-warn-border); background: var(--ciq-warn-bg);}
/* KPI cards */
[data-testid="stMetric"] {position: relative; overflow: hidden; background: var(--ciq-surface);
  border: 1px solid var(--ciq-border); border-radius: var(--ciq-radius); padding: 14px 16px 12px;
  box-shadow: var(--ciq-shadow);}
[data-testid="stMetric"]::before {content: ""; position: absolute; left: 0; right: 0; top: 0; height: 2px;
  background: var(--ciq-card-top); opacity: .9;}
[data-testid="stMetricLabel"] p {font-size: .82rem !important; font-weight: 500;
  color: var(--ciq-muted) !important;}
[data-testid="stMetricLabel"] [data-testid="stIconMaterial"] {font-size: 1.05rem; color: var(--ciq-muted);
  margin-right: 4px; vertical-align: -3px;}
[data-testid="stMetricLabel"], [data-testid="stMetricLabel"] * {white-space: normal !important;
  overflow: visible !important; text-overflow: clip !important;}
[data-testid="stMetricValue"] {font-family: var(--ciq-num) !important; font-weight: 600;}
/* charts, tables, expanders, tabs, buttons */
[data-testid="stPlotlyChart"] {background: var(--ciq-surface); border: 1px solid var(--ciq-border);
  border-radius: var(--ciq-radius); padding: 0; overflow: hidden; box-shadow: var(--ciq-shadow);}
[data-testid="stDataFrame"] {border: 1px solid var(--ciq-border); border-radius: var(--ciq-radius); overflow: hidden;}
[data-testid="stExpander"] details {border: 1px solid var(--ciq-border); border-radius: var(--ciq-radius);
  background: var(--ciq-surface);}
[data-baseweb="tab-list"] {gap: 6px; border-bottom: 1px solid var(--ciq-border);}
button[data-baseweb="tab"] p {font-family: var(--ciq-head) !important; font-weight: 600; letter-spacing: .01em;}
.stDownloadButton button, .stButton button {border: 1px solid var(--ciq-border); background: var(--ciq-surface);
  font-family: var(--ciq-head); font-weight: 600; letter-spacing: .02em;}
.stDownloadButton button:hover, .stButton button:hover {border-color: var(--ciq-accent); color: var(--ciq-accent);}
/* callouts & tags */
.ciq-callout, .ciq-scenario {padding: 12px 16px; border-radius: calc(var(--ciq-radius) * .7); margin: 4px 0 14px 0;
  font-size: .95rem; line-height: 1.55; border: 1px solid var(--ciq-border);}
.ciq-callout {background: var(--ciq-info-bg); box-shadow: inset 3px 0 0 var(--ciq-info-bar);}
.ciq-scenario {background: var(--ciq-scen-bg); box-shadow: inset 3px 0 0 var(--ciq-scen-bar);}
.tag-scenario, .tag-model {display: inline-block; font-family: var(--ciq-mono); font-weight: 600; font-size: .66rem;
  padding: 2px 8px; border-radius: 4px; letter-spacing: .10em; vertical-align: middle; text-transform: uppercase;}
.tag-scenario {background: var(--ciq-scen-bar); color: #111;}
.tag-model {background: var(--ciq-model); color: #fff;}
/* sidebar: brand, navigation, labels */
.ciq-brand {display: flex; align-items: center; gap: 12px; margin: 2px 0 18px 2px;}
.ciq-brand-name {font-family: var(--ciq-head); font-size: 1.28rem; font-weight: 700; letter-spacing: -.01em;
  color: var(--ciq-text); line-height: 1.1;}
.ciq-brand-sub {font-size: .76rem; color: var(--ciq-muted); margin-top: 2px;}
.ciq-side-label {font-size: .78rem; font-weight: 600; color: var(--ciq-muted); margin: 6px 0 8px 2px;}
/* navigation: numbered list (newer Streamlit radio markup: div > label[data-testid=stRadioOption]) */
.st-key-ciq_nav [role="radiogroup"] {counter-reset: ciqnav; gap: 2px; width: 100%; display: flex; flex-direction: column;}
.st-key-ciq_nav [role="radiogroup"] > div, .st-key-ciq_nav [role="radiogroup"] > label {counter-increment: ciqnav; width: 100%;}
.st-key-ciq_nav [data-testid="stRadioOption"], .st-key-ciq_nav [role="radiogroup"] > label {width: 100%; margin: 0;
  padding: 7px 10px; border-radius: calc(var(--ciq-radius) * .55); border: 1px solid transparent;
  transition: background .15s ease; cursor: pointer;}
.st-key-ciq_nav [data-testid="stRadioOption"] > div > div:not([data-testid]),
.st-key-ciq_nav [role="radiogroup"] > label > div:first-child:not([data-testid]) {display: none;}
.st-key-ciq_nav [role="radiogroup"] p {font-size: .92rem; color: var(--ciq-muted);}
.st-key-ciq_nav [role="radiogroup"] p [data-testid="stIconMaterial"] {font-size: 1.15rem; margin-right: 8px;
  vertical-align: -3px; color: var(--ciq-muted);}
.st-key-ciq_nav [data-testid="stRadioOption"]:hover, .st-key-ciq_nav [role="radiogroup"] > label:hover {background: var(--ciq-nav-hover);}
.st-key-ciq_nav [data-testid="stRadioOption"][data-selected="true"],
.st-key-ciq_nav [role="radiogroup"] > label:has(input:checked) {background: var(--ciq-nav-active-bg);
  border-color: var(--ciq-nav-active-border); box-shadow: inset 3px 0 0 var(--ciq-accent);}
.st-key-ciq_nav [data-testid="stRadioOption"][data-selected="true"] p,
.st-key-ciq_nav [role="radiogroup"] > label:has(input:checked) p {color: var(--ciq-text); font-weight: 600;}
.st-key-ciq_nav [data-testid="stRadioOption"][data-selected="true"] p [data-testid="stIconMaterial"],
.st-key-ciq_nav [role="radiogroup"] > label:has(input:checked) p [data-testid="stIconMaterial"] {color: var(--ciq-accent);}
.ciq-foot {font-size: .74rem; color: var(--ciq-muted);
  line-height: 1.6; border-top: 1px solid var(--ciq-border); padding-top: 12px;}
.ciq-foot b {color: var(--ciq-text); font-weight: 600;}
/* top filter bar */
.st-key-ciq_filterbar {background: var(--ciq-surface); border: 1px solid var(--ciq-border);
  border-radius: var(--ciq-radius); padding: 10px 14px 12px; margin-bottom: 14px; box-shadow: var(--ciq-shadow);}
.st-key-ciq_filterbar [data-testid="stPopover"] button, .st-key-ciq_filterbar .stButton button {
  font-family: var(--ciq-font); font-weight: 500; font-size: .88rem; justify-content: space-between;}
.st-key-ciq_filterbar [data-testid="stPopover"] button:disabled {opacity: .45; border-style: dashed;}
.ciq-fb-note {font-size: .8rem; color: var(--ciq-muted); margin: 0 2px 4px; line-height: 1.5;}
.ciq-fb-note b {color: var(--ciq-text); font-weight: 600;}
/* key takeaways */
.ciq-takeaways {background: var(--ciq-surface); border: 1px solid var(--ciq-border); border-radius: var(--ciq-radius);
  box-shadow: var(--ciq-shadow), inset 3px 0 0 var(--ciq-accent); padding: 14px 20px 10px; margin: 0 0 6px 0;}
.ciq-takeaways-title {font-family: var(--ciq-head); font-weight: 700; font-size: 1.02rem; margin-bottom: 6px;}
.ciq-takeaways ol {margin: 0 0 4px 0; padding-left: 1.2rem;}
.ciq-takeaways li {margin: 3px 0; line-height: 1.5;}
"""
st.markdown(
    f"<style>@import url('{T['fonts']}'); :root {{{_css_vars}}} {SHARED_CSS} {T['extra_css']}</style>",
    unsafe_allow_html=True,
)


def brand_mark(size=36):
    """CampaignIQ logo: a rising signal line inside a rounded frame, in the theme's two accents."""
    a1, a2 = T["css"]["accent"], T["css"]["accent2"]
    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 36 36" xmlns="http://www.w3.org/2000/svg" aria-hidden="true">'
        f'<defs><linearGradient id="ciqg" x1="0" y1="1" x2="1" y2="0"><stop offset="0" stop-color="{a1}"/>'
        f'<stop offset="1" stop-color="{a2}"/></linearGradient></defs>'
        f'<rect x="1.5" y="1.5" width="33" height="33" rx="9" fill="none" stroke="url(#ciqg)" stroke-width="1.6"/>'
        f'<path d="M8 25 L14.5 16.5 L19.5 20.5 L27.5 10.5" fill="none" stroke="url(#ciqg)" stroke-width="2.4" '
        f'stroke-linecap="round" stroke-linejoin="round"/><circle cx="27.5" cy="10.5" r="2.6" fill="{a2}"/></svg>'
    )


# =============================================================================
# 3. SMALL HELPERS (formatting, safe maths, chart styling)
# =============================================================================
def safe_div(numerator, denominator):
    """Division that returns NaN instead of crashing when the denominator is 0."""
    try:
        return numerator / denominator if denominator else np.nan
    except ZeroDivisionError:
        return np.nan


def fmt_money(x, decimals=0):
    if x is None or pd.isna(x):
        return "–"
    if abs(x) >= 1e6:
        return f"${x / 1e6:,.2f}M"
    if abs(x) >= 1e4 and decimals == 0:
        return f"${x / 1e3:,.1f}K"
    return f"${x:,.{decimals}f}"


def fmt_int(x):
    return "–" if x is None or pd.isna(x) else f"{x:,.0f}"


def signed_money(x, decimals=0):
    """'+$1.2K' / '-$1.57' — the leading sign lets st.metric pick the right arrow and colour."""
    if x is None or pd.isna(x):
        return None
    return ("-" if x < 0 else "+") + fmt_money(abs(x), decimals)


def fmt_big(x):
    if x is None or pd.isna(x):
        return "–"
    if abs(x) >= 1e9:
        return f"{x / 1e9:,.2f}B"
    if abs(x) >= 1e6:
        return f"{x / 1e6:,.2f}M"
    if abs(x) >= 1e4:
        return f"{x / 1e3:,.1f}K"
    return f"{x:,.0f}"


def fmt_pct(x, decimals=1, signed=False):
    if x is None or pd.isna(x):
        return "–"
    return f"{x:+.{decimals}f}%" if signed else f"{x:.{decimals}f}%"


def pct_change(new, old):
    if old is None or new is None or pd.isna(old) or pd.isna(new) or old == 0:
        return np.nan
    return (new - old) / abs(old) * 100


def style_fig(fig, title, height=400, x_title=None, y_title=None, legend=True, subtitle=None, legend_right=False):
    """Apply the CampaignIQ chart look: left title, legend on top (or right), recessive grid."""
    title_text = f"<b>{title}</b>"
    if subtitle:
        title_text += f"<br><span style='font-size:12px;color:{T['muted']};font-family:{T['font']}'>{subtitle}</span>"
    fig.update_layout(
        title=dict(text=title_text, x=0.012, xanchor="left", y=1, yref="container", yanchor="top",
                   pad=dict(t=18, b=0, l=0, r=0),
                   font=dict(size=16, family=T["head"], color=T["text"])),
        height=height,
        margin=dict(l=22, r=24, t=100 if subtitle else 82, b=20),
        font=dict(family=FONT, color=T["text"]),
        showlegend=legend,
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0, title=None),
        hoverlabel=dict(font_size=12, font_family=FONT),
    )
    if legend_right:
        fig.update_layout(legend=dict(orientation="v", x=1.02, xanchor="left", y=1, yanchor="top",
                                      tracegroupgap=14, font=dict(size=11)))
    fig.update_xaxes(automargin=True)
    fig.update_yaxes(automargin=True)
    if x_title is not None:
        fig.update_xaxes(title_text=x_title)
    if y_title is not None:
        fig.update_yaxes(title_text=y_title)
    return fig


def show_chart(fig, key):
    """Render a Plotly chart full-width (works on old and new Streamlit versions)."""
    config = {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]}
    try:  # theme=None: the CampaignIQ Plotly template controls every colour
        st.plotly_chart(fig, width="stretch", key=key, config=config, theme=None)
    except Exception:
        st.plotly_chart(fig, use_container_width=True, key=key, config=config, theme=None)


def show_table(df, **kwargs):
    """Render a dataframe full-width without the index (old and new Streamlit versions)."""
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kwargs)
    except Exception:
        st.dataframe(df, use_container_width=True, hide_index=True, **kwargs)


def kpi_card(col, label, value, delta=None, series=None, **kwargs):
    """st.metric with a weekly sparkline when this Streamlit version supports it."""
    data = None
    if series is not None:
        data = [float(v) for v in pd.Series(series).replace([np.inf, -np.inf], np.nan).dropna().tolist()]
    if data and len(data) >= 3:
        try:
            col.metric(label, value, delta, chart_data=data, chart_type="area", **kwargs)
            return
        except TypeError:
            pass
    col.metric(label, value, delta, **kwargs)


def status_styler(df, column="Status"):
    """Colour the status words (Critical / Warning / On track) in a table."""
    colours = {label: colour for label, colour in STATUS.values()}
    try:
        return df.style.map(lambda v: f"color: {colours.get(v, '')}; font-weight: 600" if v in colours else "",
                            subset=[column])
    except Exception:
        return df


def to_csv_bytes(df):
    return df.to_csv(index=False).encode("utf-8")


CHANNEL_ABBR = {"Paid Search": "Search", "Social Media": "Social", "Display": "Display", "Email": "Email"}
CATEGORY_ABBR = {"Brand Awareness": "Aware", "Lead Generation": "LeadGen", "Retargeting": "Retarget"}


def channel_scatter(df, x, y, custom_cols, hovertemplate, size_col=None):
    """Scatter of segments: colour = channel, shape = campaign type, short direct labels.

    The legend lists the 4 channels and the 3 shapes once (instead of 12 colour × shape combinations).
    `df` needs the columns channel and campaign_category.
    """
    fig = go.Figure()
    smax = float(df[size_col].max()) if size_col and len(df) else None
    for ch in CHANNEL_ORDER:
        sub = df[df["channel"] == ch]
        if sub.empty:
            continue
        sizes = (13 + 30 * np.sqrt(sub[size_col] / smax)).tolist() if smax else 13
        fig.add_trace(go.Scatter(
            x=sub[x], y=sub[y], mode="markers+text", name=ch, legendgroup="channel",
            legendgrouptitle=dict(text="Channel") if ch == next(c for c in CHANNEL_ORDER if c in set(df["channel"])) else None,
            text=[CATEGORY_ABBR[c] for c in sub["campaign_category"]], textposition="middle right",
            textfont=dict(size=10, color=NEUTRAL),
            marker=dict(color=CHANNEL_COLORS[ch], size=sizes, opacity=0.9,
                        symbol=[CATEGORY_SYMBOL[c] for c in sub["campaign_category"]],
                        line=dict(width=1.5, color=RING)),
            customdata=sub[custom_cols].to_numpy(), hovertemplate=hovertemplate, cliponaxis=False,
        ))
    for cat in CATEGORY_ORDER:
        if cat in set(df["campaign_category"]):
            first_cat = next(c for c in CATEGORY_ORDER if c in set(df["campaign_category"]))
            fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=CATEGORY_SHORT[cat],
                                     legendgroup="shape", hoverinfo="skip",
                                     legendgrouptitle=dict(text="Campaign type") if cat == first_cat else None,
                                     marker=dict(symbol=CATEGORY_SYMBOL[cat], color=NEUTRAL, size=11)))
    return fig


def hero(title, purpose, badges=()):
    """Page header — same structure on every page (CHALLENGE 1). Badges starting with '!' are warnings."""
    badge_html = "".join(
        f"<span class='warn'>{b[1:]}</span>" if b.startswith("!") else f"<span>{b}</span>" for b in badges
    )
    try:
        module = f"Page {PAGES.index(page) + 1} of {len(PAGES)}"
    except Exception:
        module = ""
    HEADER_SLOT.markdown(
        f"""<div class="ciq-hero">
              <div class="ciq-hero-top"><span class="ciq-dot"></span>
                <div class="ciq-title">{title}</div>
                <span class="ciq-hero-code">{module}</span></div>
              <p class="ciq-sub">{purpose}</p>
              <div class="ciq-badges">{badge_html}</div>
            </div>""",
        unsafe_allow_html=True,
    )


def callout(text, kind="info"):
    css = "ciq-scenario" if kind == "scenario" else "ciq-callout"
    st.markdown(f"<div class='{css}'>{text}</div>", unsafe_allow_html=True)


def add_ratios(g):
    """Add every efficiency ratio to a table of summed metrics (ratio of sums, never mean of ratios)."""
    g = g.copy()
    ql = g["value"].replace(0, np.nan)
    spend = g["ad_spend_usd"].replace(0, np.nan)
    leads = g["leads"].replace(0, np.nan)
    g["cpql"] = g["ad_spend_usd"] / ql
    g["cpl"] = g["ad_spend_usd"] / leads
    g["roas"] = g["attributed_revenue_usd"] / spend
    g["ctr"] = g["clicks"] / g["impressions"].replace(0, np.nan) * 100
    g["click_to_lead"] = g["leads"] / g["clicks"].replace(0, np.nan) * 100
    g["qual_rate"] = g["value"] / leads * 100
    g["ql_to_customer"] = g["conversions"] / ql * 100
    g["lead_to_customer"] = g["conversions"] / leads * 100
    g["rev_per_customer"] = g["attributed_revenue_usd"] / g["conversions"].replace(0, np.nan)
    g["ql_per_k"] = g["value"] / spend * 1000
    g["cust_per_k"] = g["conversions"] / spend * 1000
    g["cpa"] = g["ad_spend_usd"] / g["conversions"].replace(0, np.nan)
    return g


def summarise(df):
    """Headline KPIs for any slice of the historical data."""
    s = df[SUM_COLS].sum()
    return {
        "spend": s["ad_spend_usd"],
        "impressions": s["impressions"],
        "clicks": s["clicks"],
        "leads": s["leads"],
        "ql": s["value"],
        "customers": s["conversions"],
        "revenue": s["attributed_revenue_usd"],
        "cpql": safe_div(s["ad_spend_usd"], s["value"]),
        "cpa": safe_div(s["ad_spend_usd"], s["conversions"]),
        "roas": safe_div(s["attributed_revenue_usd"], s["ad_spend_usd"]),
        "ctr": safe_div(s["clicks"], s["impressions"]) * 100,
        "click_to_lead": safe_div(s["leads"], s["clicks"]) * 100,
        "qual_rate": safe_div(s["value"], s["leads"]) * 100,
        "ql_to_customer": safe_div(s["conversions"], s["value"]) * 100,
        "lead_to_customer": safe_div(s["conversions"], s["leads"]) * 100,
        "days": df["date"].nunique(),
    }


def forecast_metrics(df):
    """MAE, RMSE, sMAPE (0-200 scale) and bias, exactly as defined in model_info.json."""
    if df.empty:
        return {"MAE": np.nan, "RMSE": np.nan, "sMAPE": np.nan, "bias": np.nan, "n": 0}
    err = df["predicted"] - df["actual"]
    denom = df["actual"].abs() + df["predicted"].abs()
    terms = np.where(denom > 0, 2 * err.abs() / denom.where(denom > 0, 1), 0.0)
    return {
        "MAE": err.abs().mean(),
        "RMSE": float(np.sqrt((err ** 2).mean())),
        "sMAPE": 100 * float(np.mean(terms)),
        "bias": err.mean(),
        "n": len(df),
    }


def resample_sum(df, freq, by=None, complete_only=True):
    """Sum the additive columns per day / week (Mon-Sun) / month, optionally per group.

    With complete_only=True, partial weeks / months at the edges of the selected period are dropped so they
    do not show up as false dips in trend charts.
    """
    rule = {"Daily": "D", "Weekly": "W-MON", "Monthly": "MS"}[freq]
    keys = [pd.Grouper(key="date", freq=rule, label="left", closed="left")]
    if by:
        keys.append(by)
    g = df.groupby(keys)[SUM_COLS].sum().reset_index()
    if complete_only and freq != "Daily" and not df.empty:
        first, last = df["date"].min(), df["date"].max()
        if freq == "Weekly":
            period_end = g["date"] + pd.Timedelta(days=6)
        else:
            period_end = g["date"] + pd.offsets.MonthEnd(0)
        complete = g[(g["date"] >= first) & (period_end <= last)]
        if not complete.empty:
            g = complete
    return g


# Segment reference table (channel, campaign type, friendly label)
SEG_META = (
    historical[["segment_id", "channel", "campaign_category"]]
    .drop_duplicates()
    .assign(
        _c=lambda d: d["channel"].map({c: i for i, c in enumerate(CHANNEL_ORDER)}),
        _k=lambda d: d["campaign_category"].map({c: i for i, c in enumerate(CATEGORY_ORDER)}),
    )
    .sort_values(["_c", "_k"])
    .drop(columns=["_c", "_k"])
    .reset_index(drop=True)
)
SEG_META["label"] = SEG_META["channel"] + " · " + SEG_META["campaign_category"].map(CATEGORY_SHORT)
SEGMENT_ORDER = SEG_META["segment_id"].tolist()
SEG_LABEL = dict(zip(SEG_META["segment_id"], SEG_META["label"]))
SEG_CHANNEL = dict(zip(SEG_META["segment_id"], SEG_META["channel"]))
SEG_CATEGORY = dict(zip(SEG_META["segment_id"], SEG_META["campaign_category"]))
LABEL_ORDER = [SEG_LABEL[s] for s in SEGMENT_ORDER]


def _runs(dates_bool):
    """Turn a daily True/False series into a list of (start, end) periods."""
    runs, start, prev = [], None, None
    for day, flag in dates_bool.items():
        if flag and start is None:
            start = day
        if not flag and start is not None:
            runs.append((start, prev))
            start = None
        prev = day
    if start is not None:
        runs.append((start, prev))
    return runs


FLIGHTS = _runs(historical.groupby("date")["campaign_flight"].max().astype(bool))
FREEZES = _runs(historical.groupby("date")["event_note"].apply(lambda s: (s == "Display budget freeze").any()))
OUTAGE_DAYS = sorted(historical.loc[~historical["quality_ok"], "date"].unique())
EVENT_ROWS = historical[historical["event_note"] != "normal"]


def add_context_bands(fig, start, end, flights=True, freezes=True, label=True):
    """Shade campaign flights (grey) and the Display budget freeze (light red) inside [start, end]."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    groups = []
    if flights:
        groups.append((FLIGHTS, FLIGHT_FILL, "Flight"))
    if freezes:
        groups.append((FREEZES, FREEZE_FILL, "Display freeze"))
    for periods, fill, text in groups:
        for p_start, p_end in periods:
            if p_end < start or p_start > end:
                continue
            x0 = max(p_start, start)
            x1 = min(p_end, end) + pd.Timedelta(days=1)
            fig.add_vrect(x0=x0.strftime("%Y-%m-%d"), x1=x1.strftime("%Y-%m-%d"),
                          fillcolor=fill, line_width=0, layer="below")
            if label:
                fig.add_annotation(x=x0.strftime("%Y-%m-%d"), y=1, yref="paper", text=text, showarrow=False,
                                   xanchor="left", yanchor="top", font=dict(size=10, color=NEUTRAL))
    return fig


# =============================================================================
# 4. SIDEBAR — navigation and filters  (CHALLENGES 1 and 3)
# =============================================================================
PAGES = [
    "Executive Overview",
    "Funnel & Efficiency",
    "Flights & Budget",
    "Segment Comparison",
    "Lead Forecast",
    "Model Diagnostics",
    "Budget Planner",
    "Data, Export & Method",
]

PAGE_ICONS = {  # thin, single-colour Material icons (inherit the text colour)
    "Executive Overview": ":material/space_dashboard:",
    "Funnel & Efficiency": ":material/filter_alt:",
    "Flights & Budget": ":material/flight_takeoff:",
    "Segment Comparison": ":material/compare_arrows:",
    "Lead Forecast": ":material/query_stats:",
    "Model Diagnostics": ":material/troubleshoot:",
    "Budget Planner": ":material/account_balance_wallet:",
    "Data, Export & Method": ":material/download:",
}

PERIOD_PRESETS = {
    "Year 2025": (date(2025, 1, 1), MAX_DATE),
    "Last 90 days": (MAX_DATE - timedelta(days=89), MAX_DATE),
    "Last 30 days": (MAX_DATE - timedelta(days=29), MAX_DATE),
    "Q4 2025 (backtest window)": (TEST_START.date(), MAX_DATE),
    "Year 2024": (date(2024, 1, 1), date(2024, 12, 31)),
    "Full history (2 years)": (MIN_DATE, MAX_DATE),
}
DEFAULT_PRESET = "Year 2025"


def _apply_preset():
    preset = st.session_state.get("period_preset")
    if preset in PERIOD_PRESETS:
        st.session_state["date_range"] = PERIOD_PRESETS[preset]


def _mark_custom_period():
    st.session_state["period_preset"] = "Custom"


def _reset_filters():
    st.session_state["period_preset"] = DEFAULT_PRESET
    st.session_state["date_range"] = PERIOD_PRESETS[DEFAULT_PRESET]
    st.session_state["f_channels"] = list(CHANNEL_ORDER)
    st.session_state["f_categories"] = list(CATEGORY_ORDER)
    st.session_state["f_segments"] = list(SEGMENT_ORDER)
    st.session_state["f_flight"] = "All days"
    st.session_state["f_exclude_outage"] = True


if "date_range" not in st.session_state:
    _reset_filters()

# Shareable deep links, e.g. ?page=forecast or ?page=planner&tab=simulator (read once per session)
PAGE_SLUGS = dict(zip(["overview", "funnel", "flights", "segments", "forecast", "diagnostics", "planner", "data"], PAGES))
PLANNER_TABS = {"ranking": "Next-dollar ranking", "simulator": "Reallocation simulator",
                "capacity": "Sales capacity check", "alerts": "CPQL alerts"}


def _query_param(name):
    try:
        return st.query_params.get(name)
    except Exception:
        return None


if "page" not in st.session_state:
    st.session_state["page"] = PAGE_SLUGS.get(_query_param("page"), PAGES[0])

def _keyed_container(key):
    """Container with a CSS hook (st-key-<key>) on newer Streamlit; plain container otherwise."""
    try:
        return st.container(key=key)
    except TypeError:
        return st.container()


with st.sidebar:
    st.markdown(
        f"<div class='ciq-brand'>{brand_mark()}<div><div class='ciq-brand-name'>CampaignIQ</div>"
        f"<div class='ciq-brand-sub'>Lead Engine Console</div></div></div>"
        f"<div class='ciq-side-label'>Navigation</div>",
        unsafe_allow_html=True,
    )
    with _keyed_container("ciq_nav"):
        page = st.radio("Navigate", PAGES, key="page", label_visibility="collapsed",
                        format_func=lambda p: f"{PAGE_ICONS.get(p, '')} {p}")

    st.markdown(
        f"<div class='ciq-foot'>DATA &nbsp;<b>{MIN_DATE:%d %b %Y} → {MAX_DATE:%d %b %Y}</b><br>"
        f"SCOPE &nbsp;<b>12 segments</b> · synthetic<br>"
        f"MODEL &nbsp;<b>{MODEL_NAME} · {PROVENANCE.lower()}</b><br>"
        f"CURRENCY &nbsp;<b>USD</b> · ITM614 Project 03</div>",
        unsafe_allow_html=True,
    )

# =============================================================================
# 4b. FILTER BAR — at the top of every page, above the content (CHALLENGE 3)
#     Main filters as compact buttons; segment / flight / outage filters under "More filters".
#     Filters a page does not use are greyed out with a short note.
# =============================================================================
FLIGHT_OPTIONS = ["All days", "Flight days only", "Non-flight days only"]
# Which filters each page actually uses (True = used). Channel, campaign type and segments apply everywhere.
FILTER_USE = {
    "Lead Forecast": {"period": False, "flight": False, "outage": False},
    "Model Diagnostics": {"period": True, "flight": False, "outage": False},
    "Budget Planner": {"period": True, "flight": False, "outage": False},
}
USES = {"period": True, "flight": True, "outage": True, **FILTER_USE.get(page, {})}

HEADER_SLOT = st.container()  # the page header (hero) is drawn here, above the filter bar


def _summary(selected, order, short=None):
    """'All' / 'Paid Search, Email' / '3 of 4' — short text for a filter button."""
    selected = [x for x in order if x in (selected or [])]
    if len(selected) == len(order):
        return "All"
    if not selected:
        return "None"
    names = [short.get(x, x) if short else x for x in selected]
    return ", ".join(names) if len(selected) <= 2 else f"{len(selected)} of {len(order)}"


def _popover(label, disabled=False, help=None):
    """Full-width popover button (old and new Streamlit versions)."""
    try:
        return st.popover(label, width="stretch", disabled=disabled, help=help)
    except TypeError:
        return st.popover(label, use_container_width=True, disabled=disabled, help=help)


def _multi_pills(label, options, key, format_func=None):
    """Multi-select as compact pills (newer Streamlit) or a multiselect (older versions)."""
    kwargs = {"format_func": format_func} if format_func else {}
    try:
        return st.pills(label, options, selection_mode="multi", key=key, **kwargs) or []
    except AttributeError:
        return st.multiselect(label, options, key=key, **kwargs)


ss = st.session_state
preset_now = ss.get("period_preset", DEFAULT_PRESET)
dr = ss.get("date_range")
if preset_now != "Custom":
    period_text = preset_now
elif isinstance(dr, (tuple, list)) and len(dr) == 2:
    period_text = f"{dr[0]:%d %b %Y} – {dr[1]:%d %b %Y}"
else:
    period_text = "Custom"
n_more = int(set(ss.get("f_segments", SEGMENT_ORDER)) != set(SEGMENT_ORDER)) \
    + int(ss.get("f_flight", "All days") != "All days") + int(not ss.get("f_exclude_outage", True))

with _keyed_container("ciq_filterbar"):
    b1, b2, b3, b4, b5 = st.columns([1.15, 1.25, 1.05, 1.4, 0.6], vertical_alignment="center")
    with b1:
        with _popover(f"Channel: {_summary(ss.get('f_channels'), CHANNEL_ORDER)}"):
            sel_channels = _multi_pills("Channel", CHANNEL_ORDER, "f_channels")
    with b2:
        with _popover(f"Campaign type: {_summary(ss.get('f_categories'), CATEGORY_ORDER, CATEGORY_SHORT)}"):
            sel_categories = _multi_pills("Campaign type", CATEGORY_ORDER, "f_categories")
    with b3:
        with _popover("More filters" + (f" ({n_more} changed)" if n_more else "")):
            sel_segments = _multi_pills("Channel × campaign segment", SEGMENT_ORDER, "f_segments",
                                        format_func=lambda s: SEG_LABEL.get(s, s))
            flight_mode = st.radio(
                "Campaign flight status",
                FLIGHT_OPTIONS,
                key="f_flight",
                disabled=not USES["flight"],
                help="Flights are company-wide Brand Awareness bursts (campaign_flight = 1).",
            )
            exclude_outage = st.toggle(
                "Exclude tracking-outage days",
                key="f_exclude_outage",
                disabled=not USES["outage"],
                help="On 6–7 May 2025 Social lead tracking failed and recorded zero leads. "
                     "These rows are data errors, not real demand.",
            )
            if not (USES["flight"] and USES["outage"]):
                st.caption("Flight status and outage days are not used on this page.")
    with b4:
        with _popover(f"Period: {period_text}" if USES["period"] else "Period: not used on this page",
                      disabled=not USES["period"],
                      help=None if USES["period"] else "This page always uses the full history and the forecast."):
            st.selectbox("Quick period", list(PERIOD_PRESETS) + ["Custom"], key="period_preset", on_change=_apply_preset)
            date_value = st.date_input(
                "Date range",
                key="date_range",
                min_value=MIN_DATE,
                max_value=MAX_DATE,
                on_change=_mark_custom_period,
                help=f"Historical data covers {MIN_DATE:%d %b %Y} to {MAX_DATE:%d %b %Y}.",
            )
    with b5:
        st.button("Reset", on_click=_reset_filters, help="Reset all filters", width="stretch")
    FILTER_NOTES = {
        "Lead Forecast": "On this page only the <b>channel, campaign type and segment</b> filters apply.",
        "Model Diagnostics": "On this page the <b>period</b> only limits the anomaly radar; flight status and "
                             "outage days are not used.",
        "Budget Planner": "On this page the <b>period</b> is only used for the CPQL alerts and the "
                          "“Selected period” baseline option; flight status and outage days are not used.",
    }
    if page in FILTER_NOTES:
        st.markdown(f"<div class='ciq-fb-note'>{FILTER_NOTES[page]}</div>", unsafe_allow_html=True)

# ---- validate filters (CHALLENGE 3 + CHALLENGE 9: helpful messages, safe empty handling) ----
if not isinstance(date_value, (tuple, list)) or len(date_value) != 2:
    st.info("Please pick an **end date** in the Period filter (top of the page) to finish your selection.")
    st.stop()

START_DATE, END_DATE = pd.Timestamp(date_value[0]), pd.Timestamp(date_value[1])
if START_DATE > END_DATE:
    st.warning("The start date is after the end date. Please correct the Period filter at the top of the page.")
    st.stop()

active_segments = [
    s for s in SEGMENT_ORDER
    if s in sel_segments and SEG_CHANNEL[s] in sel_channels and SEG_CATEGORY[s] in sel_categories
]
if not active_segments:
    st.warning(
        "**No segment matches your filters.** Select at least one channel and one campaign type in the "
        "filter bar (and make sure the matching segments are ticked under *More filters*), "
        "or press **Reset**."
    )
    st.stop()


def apply_filters(df, start, end, segments=None):
    """The single filter function used everywhere (date, segment, flight, quality)."""
    segments = active_segments if segments is None else segments
    mask = df["date"].between(start, end) & df["segment_id"].isin(segments)
    if flight_mode == "Flight days only":
        mask &= df["campaign_flight"] == 1
    elif flight_mode == "Non-flight days only":
        mask &= df["campaign_flight"] == 0
    if exclude_outage:
        mask &= df["quality_ok"]
    return df[mask]


filtered = apply_filters(historical, START_DATE, END_DATE)
if filtered.empty:
    st.warning(
        "**No data for this combination of filters.** For example, there may be no flight days inside the "
        "chosen period. Widen the Period, change *Campaign flight status* (under *More filters*) to *All days*, "
        "or press **Reset**."
    )
    st.stop()

# Previous period of the same length (for KPI deltas)
PERIOD_DAYS = (END_DATE - START_DATE).days + 1
PREV_END = START_DATE - pd.Timedelta(days=1)
PREV_START = PREV_END - pd.Timedelta(days=PERIOD_DAYS - 1)
HAS_PREV = PREV_START >= pd.Timestamp(MIN_DATE)
previous = apply_filters(historical, PREV_START, PREV_END) if HAS_PREV else historical.iloc[0:0]

scope_badges = [
    f"{START_DATE:%d %b %Y} – {END_DATE:%d %b %Y}",
    f"{len(active_segments)} of 12 segments",
    f"{flight_mode}",
]

# Forecast tables restricted to the active segments (date / flight filters do not apply to forecasts)
scope_test = test_predictions[test_predictions["segment_id"].isin(active_segments)].copy()
scope_future = future_predictions[future_predictions["segment_id"].isin(active_segments)].copy()


# =============================================================================
# 5. SHARED ANALYTICS (cached where heavy)
# =============================================================================
PRIOR_BETA = 0.6  # default diminishing-returns assumption (used for shrinkage and as the "conservative" option)


@st.cache_data
def estimate_elasticities(hist):
    """Spend elasticity of qualified leads per segment.

    log(QL + 1) = a + beta * log(spend) + flight + day-of-week + trend   (clean days only)
    beta = % change in qualified leads for a 1 % change in spend. Because some segments barely vary
    their spend, the raw estimate is shrunk toward PRIOR_BETA in proportion to how little the spend
    varies, then clipped to [0.2, 0.9] (diminishing returns). This is a planning assumption, not a model.
    """
    clean = hist[hist["quality_ok"] & (hist["event_note"] == "normal") & (hist["ad_spend_usd"] > 0)]
    rows = []
    for seg, s in clean.groupby("segment_id"):
        dow = pd.get_dummies(s["day_of_week"], drop_first=True, dtype=float).to_numpy()
        trend = ((s["date"] - s["date"].min()).dt.days / 365.0).to_numpy()
        X = np.column_stack([np.ones(len(s)), np.log(s["ad_spend_usd"]), s["campaign_flight"], dow, trend])
        y = np.log1p(s["value"].to_numpy())
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        cv = s["ad_spend_usd"].std() / s["ad_spend_usd"].mean()
        weight = float(min(1.0, cv / 0.5))
        beta = float(np.clip(weight * coef[1] + (1 - weight) * PRIOR_BETA, 0.2, 0.9))
        rows.append({"segment_id": seg, "beta_raw": float(coef[1]), "spend_cv": float(cv),
                     "data_weight": weight, "beta": beta})
    return pd.DataFrame(rows)


@st.cache_data
def detect_anomalies(hist):
    """Robust anomaly score per segment-day.

    Expected value = median of the same weekday over the previous 8 weeks.
    Spread = the largest of 1.4826 * MAD, 20 % of the expected value, and 2 leads (so that tiny or very
    stable series do not raise false alarms).
    A day is flagged when |robust z| >= 4 and the gap is at least 5 qualified leads; tracking-outage rows
    are always flagged. Each flag is then classified so that DATA ERRORS, BUSINESS EVENTS and CAMPAIGN
    FLIGHTS are separated from genuinely unexplained behaviour.
    """
    out = []
    flight_days = hist.groupby("date")["campaign_flight"].max()
    flight_window = set()  # flight days + 7 days after each flight day (ramp-down)
    for day, flag in flight_days.items():
        if flag == 1:
            for k in range(0, 8):
                flight_window.add(day + pd.Timedelta(days=k))
    for seg, s in hist.sort_values("date").groupby("segment_id"):
        s = s.copy()
        dow_groups = s.groupby(s["date"].dt.day_of_week)["value"]
        s["expected"] = dow_groups.transform(lambda v: v.shift(1).rolling(8, min_periods=4).median())
        s["mad"] = dow_groups.transform(
            lambda v: v.shift(1).rolling(8, min_periods=4).apply(lambda w: np.median(np.abs(w - np.median(w))), raw=True)
        )
        spread = np.maximum.reduce([(1.4826 * s["mad"]).fillna(0).to_numpy(),
                                    (0.2 * s["expected"]).fillna(0).to_numpy(), np.full(len(s), 2.0)])
        s["robust_z"] = (s["value"] - s["expected"]) / spread
        flagged = s[((s["robust_z"].abs() >= 4) & ((s["value"] - s["expected"]).abs() >= 5))
                    | (s["data_quality_flag"] != "ok")]
        out.append(flagged)
    an = pd.concat(out) if out else hist.iloc[0:0]
    if an.empty:
        return an

    event_window = set()  # (segment, day) for event days and the 7 days after (rebound)
    for _, ev in hist[hist["event_note"] != "normal"].iterrows():
        for k in range(0, 8):
            event_window.add((ev["segment_id"], ev["date"] + pd.Timedelta(days=k)))

    def classify(row):
        if row["data_quality_flag"] != "ok":
            return "Data-quality error"
        if row["event_note"] != "normal" or (row["segment_id"], row["date"]) in event_window:
            return "Known business event"
        if row["date"] in flight_window:
            return "Campaign flight effect"
        return "Unexplained — investigate"

    an = an.assign(classification=an.apply(classify, axis=1))
    return an[["date", "segment_id", "channel", "campaign_category", "value", "expected", "robust_z",
               "classification", "event_note", "data_quality_flag"]]


def next14_summary(segments):
    """Model forecast (simulated) for the next 14 days vs the last 14 observed days."""
    fut = future_predictions[future_predictions["segment_id"].isin(segments)]
    total_fc = fut["predicted"].sum()
    last14 = historical[(historical["date"] > pd.Timestamp(MAX_DATE) - pd.Timedelta(days=14))
                        & historical["segment_id"].isin(segments)]
    total_last = last14["value"].sum()
    by_day = fut.groupby("date")["predicted"].sum()
    return total_fc, total_last, by_day


def forecast_with_band(segments):
    """Future forecast per day for these segments, with an empirical error band.

    Band = 80th percentile of the absolute backtest error of the aggregated series,
    separately for horizons 1–7 and 8–14 days (so it widens in week 2).
    Returns (agg_t, agg_f): backtest rows and future rows with lower / upper.
    """
    t = test_predictions[test_predictions["segment_id"].isin(segments)]
    f = future_predictions[future_predictions["segment_id"].isin(segments)]
    agg_t = t.groupby(["date", "forecast_origin", "horizon"], as_index=False)[["actual", "predicted"]].sum()
    agg_f = f.groupby(["date", "horizon"], as_index=False)["predicted"].sum()
    agg_t["abs_err"] = (agg_t["predicted"] - agg_t["actual"]).abs()
    q80 = {b: agg_t.loc[agg_t["horizon"].between(*r), "abs_err"].quantile(0.8)
           for b, r in {"h1_7": (1, 7), "h8_14": (8, 14)}.items()}
    agg_f["band"] = np.where(agg_f["horizon"] <= 7, q80["h1_7"], q80["h8_14"])
    agg_f["lower"] = (agg_f["predicted"] - agg_f["band"]).clip(lower=0)
    agg_f["upper"] = agg_f["predicted"] + agg_f["band"]
    return agg_t, agg_f


def backtest_total_error_range(segments):
    """For each of the 6 backtest origins: % error of the 14-day TOTAL for these segments."""
    t = test_predictions[test_predictions["segment_id"].isin(segments)]
    by_origin = t.groupby("forecast_origin")[["actual", "predicted"]].sum()
    pct = (by_origin["predicted"] - by_origin["actual"]) / by_origin["actual"].replace(0, np.nan) * 100
    return pct.dropna()


def cpql_alerts(segments, end_date, recent_days=14, base_days=56, warn=15.0, crit=30.0):
    """Compare each segment's recent cost per qualified lead with its own baseline."""
    end_date = pd.Timestamp(end_date)
    r_start = end_date - pd.Timedelta(days=recent_days - 1)
    b_end = r_start - pd.Timedelta(days=1)
    b_start = b_end - pd.Timedelta(days=base_days - 1)
    base = historical[historical["quality_ok"] & historical["segment_id"].isin(segments)]
    recent = base[base["date"].between(r_start, end_date)].groupby("segment_id")[["ad_spend_usd", "value"]].sum()
    before = base[base["date"].between(b_start, b_end)].groupby("segment_id")[["ad_spend_usd", "value"]].sum()
    tbl = pd.DataFrame({
        "recent_cpql": recent["ad_spend_usd"] / recent["value"].replace(0, np.nan),
        "baseline_cpql": before["ad_spend_usd"] / before["value"].replace(0, np.nan),
    }).dropna()
    if tbl.empty:
        return tbl
    tbl["change_pct"] = (tbl["recent_cpql"] / tbl["baseline_cpql"] - 1) * 100
    tbl["status"] = np.where(tbl["change_pct"] >= crit, "critical", np.where(tbl["change_pct"] >= warn, "warning", "good"))
    tbl = tbl.reset_index().rename(columns={"index": "segment_id"})
    tbl["window"] = f"{r_start:%d %b} – {end_date:%d %b %Y} vs {b_start:%d %b} – {b_end:%d %b %Y}"
    return tbl.sort_values("change_pct", ascending=False)


ELASTICITIES = estimate_elasticities(historical)


# =============================================================================
# 6. PAGES
# =============================================================================

# -----------------------------------------------------------------------------
# PAGE 1 — EXECUTIVE OVERVIEW  (CHALLENGE 2: KPI cards + headline story)
# -----------------------------------------------------------------------------
def page_overview():
    hero(
        "Executive Overview",
        "What is happening to spend, qualified leads and customers — and what sales should expect next.",
        scope_badges + [f"!Forecasts are {PROVENANCE.lower()}"],
    )

    k, kp = summarise(filtered), summarise(previous) if HAS_PREV and not previous.empty else None

    def delta(key):
        if kp is None:
            return None
        ch = pct_change(k[key], kp[key])
        return None if pd.isna(ch) else f"{ch:+.1f}%"

    # ---- Key takeaways first (inverted pyramid: the answer before the evidence) ----
    total_fc, total_last, by_day = next14_summary(active_segments)
    ch = pct_change(total_fc, total_last)
    seg = add_ratios(filtered.groupby("segment_id")[SUM_COLS].sum().reset_index())
    cat = add_ratios(filtered.groupby("campaign_category")[SUM_COLS].sum().reset_index())
    short, insights = [], []
    if len(seg) > 1 and seg["cpql"].notna().any():
        best, worst = seg.loc[seg["cpql"].idxmin()], seg.loc[seg["cpql"].idxmax()]
        short.append(f"<b>{SEG_LABEL[best['segment_id']]}</b> brings the cheapest qualified leads "
                     f"({fmt_money(best['cpql'], 2)} each); <b>{SEG_LABEL[worst['segment_id']]}</b> the most expensive "
                     f"({fmt_money(worst['cpql'], 2)}).")
        insights.append(f"**Cheapest qualified leads:** {SEG_LABEL[best['segment_id']]} at "
                        f"{fmt_money(best['cpql'], 2)} per lead — the most expensive is {SEG_LABEL[worst['segment_id']]} "
                        f"at {fmt_money(worst['cpql'], 2)} ({worst['cpql'] / best['cpql']:.0f}× more).")
    if len(seg) > 1 and seg["roas"].notna().any():
        top_r = seg.loc[seg["roas"].idxmax()]
        insights.append(f"**Highest return on spend:** {SEG_LABEL[top_r['segment_id']]} returns "
                        f"{top_r['roas']:.1f}× its spend in first-year revenue.")
    if "Brand Awareness" in cat["campaign_category"].values and len(cat) > 1:
        aw = cat.set_index("campaign_category").loc["Brand Awareness"]
        share_spend = aw["ad_spend_usd"] / cat["ad_spend_usd"].sum() * 100
        share_ql = aw["value"] / cat["value"].sum() * 100
        short.append(f"<b>Brand Awareness</b> takes {share_spend:.0f}% of spend but brings {share_ql:.0f}% of qualified "
                     "leads — judge it by its effect on other campaigns, not by its own cost per lead.")
        insights.append(f"**Awareness is a spend-heavy, lead-light investment:** {share_spend:.0f}% of spend but "
                        f"{share_ql:.0f}% of qualified leads. Judge it by its halo on other campaigns "
                        "(see Flights & Budget), not by its own CPQL.")
    if pd.notna(k["qual_rate"]):
        insights.append(f"**Funnel leak:** {fmt_pct(k['ctr'], 2)} of impressions are clicked, {fmt_pct(k['click_to_lead'])} "
                        f"of clicks become leads, {fmt_pct(k['qual_rate'])} of leads pass lead scoring and "
                        f"{fmt_pct(k['ql_to_customer'])} of qualified leads become customers.")
    if pd.notna(ch):
        short.append(f"Sales should expect about <b>{fmt_int(total_fc)} qualified leads</b> in the next 14 days "
                     f"({ch:+.0f}% vs the last 14 days, simulated {MODEL_NAME}).")
        insights.append(f"**Next two weeks:** the simulated {MODEL_NAME} expects {fmt_int(total_fc)} qualified leads "
                        f"({ch:+.0f}% vs the last 14 observed days) — plan sales capacity accordingly "
                        "(see Budget Planner → Sales capacity).")
    if short:
        items = "".join(f"<li>{x}</li>" for x in short[:3])
        st.markdown(f"<div class='ciq-takeaways'><div class='ciq-takeaways-title'>Key takeaways for this selection</div>"
                    f"<ol>{items}</ol></div>", unsafe_allow_html=True)
        with st.expander("All findings and details"):
            for line in insights:
                st.markdown(f"- {line}")

    st.markdown("##### Headline KPIs for the selected period")
    if HAS_PREV:
        cmp_note = f" Delta compares with {PREV_START:%d %b %Y} – {PREV_END:%d %b %Y} (same length, same filters)."
    else:
        cmp_note = " No delta: the previous period of the same length would start before the data begins (1 Jan 2024)."
    wk = add_ratios(resample_sum(filtered, "Weekly"))  # weekly trend shown as a sparkline in each card
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    kpi_card(c1, ":material/payments: Ad spend", fmt_money(k["spend"]), delta("spend"), wk["ad_spend_usd"],
             delta_color="off", help="Sum of ad_spend_usd." + cmp_note)
    kpi_card(c2, ":material/how_to_reg: Qualified leads", fmt_int(k["ql"]), delta("ql"), wk["value"],
             help="Sum of value = marketing-qualified leads accepted by lead scoring." + cmp_note)
    kpi_card(c3, ":material/sell: Cost per QL", fmt_money(k["cpql"], 2), delta("cpql"), wk["cpql"], delta_color="inverse",
             help="Ad spend ÷ qualified leads. Lower is better (a rise shows in red)." + cmp_note)
    kpi_card(c4, ":material/handshake: Customers won", fmt_int(k["customers"]), delta("customers"), wk["conversions"],
             help="Sum of conversions (paying customers, attributed to the lead's creation day)." + cmp_note)
    kpi_card(c5, ":material/trending_up: ROAS", f"{k['roas']:.2f}×" if pd.notna(k["roas"]) else "–", delta("roas"),
             wk["roas"], help="Attributed first-year revenue ÷ ad spend. 3.0× means $3 of revenue per $1 of spend."
             + cmp_note)
    kpi_card(c6, ":material/conversion_path: Conversion", fmt_pct(k["lead_to_customer"], 2),
             delta("lead_to_customer"), wk["lead_to_customer"],
             help="Lead → customer rate: conversions ÷ all leads (before qualification)." + cmp_note)

    # ---- Forecast + alerts row ----
    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("##### Next 14 days — expected qualified leads")
        m1, m2, m3 = st.columns(3)
        m1.metric("Forecast, 14 days", fmt_int(total_fc), None if pd.isna(ch) else f"{ch:+.1f}%",
                  help="Sum of the future forecasts for 31 Dec 2025 – 13 Jan 2026, selected segments "
                       "(simulated LSTM outputs). Delta = change vs the last 14 observed days.")
        m2.metric("Per day", fmt_int(total_fc / 14), help="Average forecast per day over the next 14 days.")
        err = backtest_total_error_range(active_segments)
        if not err.empty:
            lo, hi = total_fc / (1 + err.max() / 100), total_fc / (1 + err.min() / 100)
            rng = f"{lo / 1e3:.1f}–{hi / 1e3:.1f}K" if hi >= 1000 else f"{lo:.0f}–{hi:.0f}"
            m3.metric("Likely range", rng,
                      help="In the 6 backtests the 14-day total was off by between "
                           f"{err.min():+.1f}% and {err.max():+.1f}%. Applying those past errors gives this range. "
                           "It is an empirical guide, not a calibrated prediction interval.")
        fig = go.Figure()
        hist_tail = (historical[historical["segment_id"].isin(active_segments)
                                & (historical["date"] > pd.Timestamp(MAX_DATE) - pd.Timedelta(days=42))]
                     .groupby("date")["value"].sum())
        fig.add_trace(go.Scatter(x=hist_tail.index, y=hist_tail.values, name="Actual (observed)",
                                 line=dict(color=ACTUAL_COLOR, width=2),
                                 hovertemplate="%{x|%a %d %b}<br>Actual: %{y:,.0f} QL<extra></extra>"))
        _, band = forecast_with_band(active_segments)
        fig.add_trace(go.Scatter(x=list(band["date"]) + list(band["date"][::-1]),
                                 y=list(band["upper"]) + list(band["lower"][::-1]), fill="toself",
                                 fillcolor=MODEL_BAND, line=dict(width=0), hoverinfo="skip",
                                 name="Likely range (80% of past misses)"))
        fig.add_trace(go.Scatter(x=by_day.index, y=by_day.values, name=f"Future forecast ({MODEL_NAME}, simulated)",
                                 line=dict(color=MODEL_COLOR, width=2, dash="dash"), mode="lines+markers",
                                 marker=dict(size=8, symbol="diamond"),
                                 hovertemplate="%{x|%a %d %b}<br>Forecast: %{y:,.0f} QL<extra></extra>"))
        fig.add_vrect(x0=by_day.index.min().strftime("%Y-%m-%d"), x1=by_day.index.max().strftime("%Y-%m-%d"),
                      fillcolor=MODEL_FILL, line_width=0, layer="below")
        fig.add_annotation(x=by_day.index.min().strftime("%Y-%m-%d"), y=1, yref="paper", text="Future · not yet observed",
                           showarrow=False, xanchor="left", yanchor="top", font=dict(size=10, color=NEUTRAL))
        style_fig(fig, "Daily qualified leads: last 6 weeks and the next 14 days", height=330,
                  y_title="Qualified leads per day")
        show_chart(fig, "ov_forecast")

    with right:
        st.markdown("##### Cost-per-lead alerts")
        alerts = cpql_alerts(active_segments, END_DATE)
        if alerts.empty:
            st.info("Not enough history before the selected end date to compute CPQL alerts.")
        else:
            n_crit = int((alerts["status"] == "critical").sum())
            n_warn = int((alerts["status"] == "warning").sum())
            st.caption(f"Last 14 days vs the 8 weeks before, ending {END_DATE:%d %b %Y}. "
                       "Warning ≥ +15 %, critical ≥ +30 % (adjustable in Budget Planner).")
            a1, a2, a3 = st.columns(3)
            a1.metric("Critical", n_crit)
            a2.metric("Warning", n_warn)
            a3.metric("On track", len(alerts) - n_crit - n_warn)
            top = alerts.head(5).copy()
            top["Status"] = top["status"].map(lambda s: STATUS[s][0])
            top["Segment"] = top["segment_id"].map(SEG_LABEL)
            show_table(
                status_styler(top[["Status", "Segment", "recent_cpql", "change_pct"]]),
                column_config={
                    "recent_cpql": st.column_config.NumberColumn("CPQL last 14 d", format="$%.2f"),
                    "change_pct": st.column_config.NumberColumn("Change", format="%+.1f%%"),
                },
            )

    # ---- Weekly trend by channel ----
    wk = resample_sum(filtered, "Weekly", "channel")
    fig = px.line(wk, x="date", y="value", color="channel", color_discrete_map=CHANNEL_COLORS,
                  category_orders={"channel": CHANNEL_ORDER}, markers=False,
                  labels={"date": "Week starting", "value": "Qualified leads per week", "channel": "Channel"})
    fig.update_traces(line=dict(width=2), hovertemplate="%{x|%d %b %Y}<br>%{y:,.0f} qualified leads<extra>%{fullData.name}</extra>")
    if HAS_PREV and not previous.empty:
        # previous period of the same length, moved forward so both periods share one time axis
        pw = resample_sum(previous, "Weekly", "channel")
        pw["date"] = pw["date"] + pd.Timedelta(days=PERIOD_DAYS)
        for ch_name in CHANNEL_ORDER:
            sub = pw[pw["channel"] == ch_name]
            if sub.empty:
                continue
            fig.add_trace(go.Scatter(
                x=sub["date"], y=sub["value"], mode="lines", name=f"{ch_name} · previous period",
                line=dict(color=rgba(CHANNEL_COLORS[ch_name], 0.45), width=1.5, dash="dot"),
                showlegend=False, legendgroup=ch_name,
                customdata=(sub["date"] - pd.Timedelta(days=PERIOD_DAYS)).dt.strftime("%d %b %Y"),
                hovertemplate="Week of %{customdata}<br>%{y:,.0f} qualified leads<extra>" + ch_name + " · previous period</extra>"))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name="Previous period (dotted)",
                                 line=dict(color=NEUTRAL, width=1.5, dash="dot"), hoverinfo="skip"))
    fig.for_each_trace(lambda t: t.update(legendgroup=t.name) if t.name in CHANNEL_ORDER else None)
    add_context_bands(fig, START_DATE, END_DATE)
    style_fig(fig, "Weekly qualified leads by channel", height=380,
              subtitle=("Dotted = same weeks of the previous period · " if HAS_PREV else "")
              + "grey bands = flights · red band = Display budget freeze")
    show_chart(fig, "ov_trend")


# -----------------------------------------------------------------------------
# PAGE 2 — FUNNEL & EFFICIENCY  (CHALLENGE 4 · business questions 1 and 2)
# -----------------------------------------------------------------------------
def page_funnel():
    hero(
        "Funnel & Efficiency",
        "Q1 · Where does the funnel leak?   Q2 · Which channels and campaign types give the cheapest leads and the best return?",
        scope_badges,
    )
    k = summarise(filtered)
    stages = ["Impressions", "Clicks", "Leads", "Qualified leads", "Customers"]
    values = [k["impressions"], k["clicks"], k["leads"], k["ql"], k["customers"]]
    rates = [None] + [safe_div(values[i], values[i - 1]) * 100 for i in range(1, 5)]

    col1, col2 = st.columns([1, 1])
    with col1:
        text = [f"<b>{fmt_big(v)}</b>" + (f"  ·  {r:.1f}% of previous" if r is not None and pd.notna(r) else "")
                for v, r in zip(values, rates)]
        fig = go.Figure(go.Funnel(
            y=stages, x=[np.log10(max(v, 1)) for v in values], text=text, textinfo="text",
            textposition="inside", textfont=dict(color=FUNNEL_TEXT, size=13),
            marker=dict(color=FUNNEL_RAMP), connector=dict(line=dict(color=NEUTRAL, width=1)),
            customdata=[[fmt_int(v), "" if r is None else f"{r:.2f}% of previous stage"] for v, r in zip(values, rates)],
            hovertemplate="<b>%{y}</b><br>%{customdata[0]}<br>%{customdata[1]}<extra></extra>",
        ))
        fig.update_xaxes(visible=False)
        style_fig(fig, "Marketing funnel — impressions to customers", height=400, legend=False,
                  subtitle="Bar widths on a log scale so all five stages stay visible; labels show real counts")
        show_chart(fig, "fn_funnel")
    with col2:
        leak = pd.DataFrame({
            "Stage transition": ["Impression → click", "Click → lead", "Lead → qualified", "Qualified → customer"],
            "Pass rate": rates[1:],
        })
        leak["Lost at this step"] = 100 - leak["Pass rate"]
        seg = add_ratios(filtered.groupby("segment_id")[SUM_COLS].sum().reset_index())
        best_cols = ["ctr", "click_to_lead", "qual_rate", "ql_to_customer"]
        leak["Best segment"] = [
            f"{SEG_LABEL[seg.loc[seg[c].idxmax(), 'segment_id']]}" if seg[c].notna().any() else "–" for c in best_cols
        ]
        st.markdown("##### Leak table")
        show_table(leak, column_config={
            "Stage transition": st.column_config.TextColumn("Step", width="medium"),
            "Pass rate": st.column_config.NumberColumn("Pass", format="%.1f%%", width="small"),
            "Lost at this step": st.column_config.ProgressColumn("Lost here", format="%.0f%%", min_value=0,
                                                                 max_value=100, width="small"),
            "Best segment": st.column_config.TextColumn(width="medium", help="Segment with the highest pass rate "
                                                        "at this step (see the heatmap below for every segment)"),
        })
        worst_internal = leak.iloc[1:].sort_values("Pass rate").iloc[0]
        callout(
            f"<b>Reading the funnel.</b> Losing most impressions is normal for paid media (CTR {fmt_pct(k['ctr'], 2)}). "
            f"The leak marketing can act on is <b>{worst_internal['Stage transition'].lower()}</b>: only "
            f"{worst_internal['Pass rate']:.1f}% pass. Lead qualification is {fmt_pct(k['qual_rate'])} overall but differs "
            "strongly by campaign type — Brand Awareness leads qualify far less often than Retargeting leads (see heatmap)."
        )

    # ---- Stage-rate heatmap (relative to average) ----
    st.markdown("---")
    seg = seg.set_index("segment_id").reindex([s for s in SEGMENT_ORDER if s in seg["segment_id"].values])
    overall = {c: k[c] for c in best_cols}
    idx = pd.DataFrame({c: seg[c] / overall[c] for c in best_cols})
    z = np.log2(idx.clip(lower=0.25, upper=4)).to_numpy()
    txt = seg[best_cols].apply(lambda col: col.map(lambda v: f"{v:.1f}%" if pd.notna(v) else "–")).to_numpy()
    fig = go.Figure(go.Heatmap(
        z=z, x=["CTR<br>(click ÷ impression)", "Click → lead", "Lead → qualified", "Qualified → customer"],
        y=[SEG_LABEL[s] for s in seg.index], text=txt, texttemplate="%{text}",
        colorscale=DIVERGING_SCALE, textfont=dict(color=HEAT_TEXT), zmid=0, zmin=-2, zmax=2, xgap=2, ygap=2,
        customdata=idx.to_numpy(),
        hovertemplate="<b>%{y}</b><br>%{x}: %{text}<br>%{customdata:.2f}× the selection average<extra></extra>",
        colorbar=dict(title="vs average", tickvals=[-2, -1, 0, 1, 2], ticktext=["¼×", "½×", "1×", "2×", "4×"]),
    ))
    fig.update_yaxes(autorange="reversed")
    style_fig(fig, "Where each segment leaks — stage pass rates compared with the selection average",
              height=max(320, 40 * len(seg) + 120), legend=False,
              subtitle="Blue = better than average · red = worse · cell text = actual pass rate")
    show_chart(fig, "fn_heat")

    # ---- Efficiency map ----
    st.markdown("---")
    c1, c2 = st.columns([1.25, 1])
    with c1:
        em = seg.reset_index().dropna(subset=["cpql", "roas"])
        em["channel"] = em["segment_id"].map(SEG_CHANNEL)
        em["campaign_category"] = em["segment_id"].map(SEG_CATEGORY)
        em["label"] = em["segment_id"].map(SEG_LABEL)
        fig = channel_scatter(
            em, "cpql", "roas", size_col="ad_spend_usd",
            custom_cols=["label", "ad_spend_usd", "value"],
            hovertemplate="<b>%{customdata[0]}</b><br>CPQL: $%{x:,.2f}<br>ROAS: %{y:.2f}×"
                          "<br>Spend: $%{customdata[1]:,.0f}<br>Qualified leads: %{customdata[2]:,.0f}<extra></extra>",
        )
        fig.update_xaxes(type="log", title_text="Cost per qualified lead (USD, log scale)",
                         tickvals=[1, 2, 5, 10, 20, 50, 100, 200, 500], ticktext=["$1", "$2", "$5", "$10", "$20", "$50",
                                                                               "$100", "$200", "$500"])
        fig.update_yaxes(type="log", title_text="ROAS — revenue ÷ spend (log scale)",
                         tickvals=[0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200],
                         ticktext=["0.2×", "0.5×", "1×", "2×", "5×", "10×", "20×", "50×", "100×", "200×"])
        if pd.notna(k["cpql"]):
            fig.add_vline(x=k["cpql"], line=dict(color=NEUTRAL, width=1, dash="dot"))
        if pd.notna(k["roas"]):
            fig.add_hline(y=k["roas"], line=dict(color=NEUTRAL, width=1, dash="dot"))
        fig.add_annotation(x=0.01, y=0.99, xref="paper", yref="paper", text="← cheaper leads · higher return ↑",
                           showarrow=False, xanchor="left", yanchor="top", font=dict(size=11, color=NEUTRAL))
        style_fig(fig, "Efficiency map — cost per qualified lead vs return on ad spend", height=520,
                  subtitle="Bubble size = spend · dotted lines = selection average", legend_right=True)
        show_chart(fig, "fn_bubble")
    with c2:
        st.markdown("##### Efficiency league table")
        lt = seg.reset_index()
        lt["Segment"] = lt["segment_id"].map(SEG_LABEL)
        lt = lt.sort_values("cpql")
        show_table(
            lt[["Segment", "ad_spend_usd", "value", "cpql", "roas"]],
            column_config={
                "Segment": st.column_config.TextColumn(width="medium",
                                                       help="Sorted by cost per qualified lead, cheapest first"),
                "ad_spend_usd": st.column_config.NumberColumn("Spend", format="$%,.0f", width="small"),
                "value": st.column_config.NumberColumn("QL", format="%,d", width="small", help="Qualified leads"),
                "cpql": st.column_config.NumberColumn("$/QL", format="$%.2f", width="small",
                                                      help="Cost per qualified lead (sum ÷ sum over the period)"),
                "roas": st.column_config.ProgressColumn("ROAS", format="%.1f×", min_value=0, width="small",
                                                        max_value=float(max(lt["roas"].max(), 1))),
            },
            height=36 * (len(lt) + 1) + 4,
        )


# -----------------------------------------------------------------------------
# PAGE 3 — FLIGHTS & BUDGET  (CHALLENGE 4 · business question 3)
# -----------------------------------------------------------------------------
def page_flights():
    hero(
        "Flights & Budget",
        "Q3 · How do awareness flights and budget changes move lead volume?",
        scope_badges,
    )
    c1, c2, c3 = st.columns([1, 1, 1])
    metric = c1.selectbox("Metric", ["Qualified leads", "Ad spend (USD)", "Cost per qualified lead (USD)", "Customers won"])
    gran = c2.radio("Granularity", ["Daily", "Weekly", "Monthly"], index=1, horizontal=True)
    split = c3.radio("Split by", ["Channel", "Campaign type", "Total"], horizontal=True)

    by = {"Channel": "channel", "Campaign type": "campaign_category", "Total": None}[split]
    ts = add_ratios(resample_sum(filtered, gran, by))
    col = {"Qualified leads": "value", "Ad spend (USD)": "ad_spend_usd",
           "Cost per qualified lead (USD)": "cpql", "Customers won": "conversions"}[metric]
    if by:
        cmap = CHANNEL_COLORS if by == "channel" else CATEGORY_COLORS
        order = CHANNEL_ORDER if by == "channel" else CATEGORY_ORDER
        fig = px.line(ts, x="date", y=col, color=by, color_discrete_map=cmap, category_orders={by: order},
                      labels={"date": "Period start", col: metric, by: split})
    else:
        fig = px.line(ts, x="date", y=col, labels={"date": "Period start", col: metric})
        fig.update_traces(line_color=ACCENT)
    fig.update_traces(line=dict(width=2))
    add_context_bands(fig, START_DATE, END_DATE)
    style_fig(fig, f"{metric} — {gran.lower()} trend with campaign flights and budget events", height=420,
              subtitle="Grey bands = company-wide Brand Awareness flights · red band = Display budget freeze (Aug 2025)")
    show_chart(fig, "fl_trend")

    # ---- Flight lift per segment ----
    st.markdown("---")
    base = historical[historical["date"].between(START_DATE, END_DATE)
                      & historical["segment_id"].isin(active_segments) & historical["quality_ok"]
                      & (historical["event_note"] == "normal")]
    lift = base.groupby(["segment_id", "campaign_flight"])[["value", "ad_spend_usd"]].mean().unstack()
    col_a, col_b = st.columns([1.3, 1])
    with col_a:
        if lift.shape[1] < 4 or lift.isna().all().any():
            st.info("The selected period contains no flight days (or only flight days), so the flight lift "
                    "cannot be measured. Choose a longer period such as *Year 2025*.")
        else:
            lf = pd.DataFrame({
                "segment_id": lift.index,
                "Daily qualified leads": (lift[("value", 1)] / lift[("value", 0)] - 1) * 100,
                "Daily ad spend": (lift[("ad_spend_usd", 1)] / lift[("ad_spend_usd", 0)] - 1) * 100,
            }).dropna()
            lf["Segment"] = lf["segment_id"].map(SEG_LABEL)
            lf["is_aw"] = lf["segment_id"].map(SEG_CATEGORY).eq("Brand Awareness")
            panels = [(t, lf[lf["is_aw"] == flag]) for t, flag in [
                ("Brand Awareness — spend is scaled up during flights", True),
                ("Lead Gen & Retargeting — spend unchanged: the halo effect", False)] if (lf["is_aw"] == flag).any()]
            fig = make_subplots(rows=len(panels), cols=1, row_heights=[len(d) for _, d in panels],
                                vertical_spacing=0.2 if len(panels) > 1 else 0.05,
                                subplot_titles=[t for t, _ in panels])
            for r, (_, d) in enumerate(panels, start=1):
                d = d.set_index("Segment").reindex([l for l in LABEL_ORDER if l in d["Segment"].values])
                for measure, color in [("Daily ad spend", NEUTRAL), ("Daily qualified leads", ACCENT)]:
                    fig.add_trace(go.Bar(
                        y=d.index, x=d[measure], name=measure, orientation="h", marker_color=color,
                        marker_line_width=0, showlegend=(r == 1), legendgroup=measure,
                        text=d[measure].map(lambda v: f"{v:+.0f}%") if measure == "Daily qualified leads" else None,
                        textposition="outside", cliponaxis=False, textfont=dict(size=11),
                        hovertemplate="%{y}<br>%{x:+.1f}%<extra>" + measure + "</extra>"), row=r, col=1)
                fig.update_yaxes(autorange="reversed", row=r, col=1)
                fig.add_vline(x=0, line=dict(color=NEUTRAL, width=1), row=r, col=1)
            fig.update_xaxes(title_text="Change on flight days vs non-flight days (%)", row=len(panels), col=1)
            fig.update_annotations(font=dict(size=12), xanchor="left", x=0)
            style_fig(fig, "Flight lift — what changes on flight days", height=560,
                      subtitle="Average per day, flight vs non-flight days in the selected period (clean days only)")
            fig.update_layout(barmode="group", bargap=0.25, bargroupgap=0.08, margin=dict(t=140, r=56),
                              legend=dict(traceorder="reversed", y=1.09, yanchor="bottom"))
            show_chart(fig, "fl_lift")
            non_aw = lf[~lf["segment_id"].str.contains("AWARE")]
            aw = lf[lf["segment_id"].str.contains("AWARE")]
            msg = []
            if not aw.empty:
                msg.append(f"Awareness segments multiply their spend by about {1 + aw['Daily ad spend'].mean() / 100:.1f}× "
                           f"during a flight and their own qualified leads by {1 + aw['Daily qualified leads'].mean() / 100:.1f}×.")
            if not non_aw.empty:
                msg.append(f"<b>Halo effect:</b> Lead Gen and Retargeting segments gain "
                           f"{non_aw['Daily qualified leads'].mean():+.1f}% qualified leads per day on flight days while "
                           f"their own spend changes only {non_aw['Daily ad spend'].mean():+.1f}%. "
                           "Part of the value of awareness spend shows up in other campaigns.")
            if msg:
                callout(" ".join(msg))
    with col_b:
        # ---- distribution: flight vs non-flight by campaign type ----
        dist = base.groupby(["date", "campaign_category", "campaign_flight"])["value"].sum().reset_index()
        dist["Flight status"] = dist["campaign_flight"].map({1: "Flight day", 0: "No flight"})
        fig = px.box(dist, x="campaign_category", y="value", color="Flight status",
                     color_discrete_map={"Flight day": ACCENT, "No flight": NEUTRAL},
                     category_orders={"campaign_category": CATEGORY_ORDER, "Flight status": ["No flight", "Flight day"]},
                     labels={"campaign_category": "Campaign type", "value": "Qualified leads per day"}, points=False)
        style_fig(fig, "Daily qualified leads by campaign type", height=470,
                  subtitle="Box = middle 50% of days · line = median")
        show_chart(fig, "fl_box")

    # ---- Spend vs leads response ----
    st.markdown("---")
    c1, c2 = st.columns([1, 1])
    with c1:
        default_seg = "SEARCH_LEADGEN" if "SEARCH_LEADGEN" in active_segments else active_segments[0]
        seg_pick = st.selectbox("Segment for the spend–response chart", active_segments,
                                index=active_segments.index(default_seg), format_func=lambda s: SEG_LABEL[s])
        sp = filtered[filtered["segment_id"] == seg_pick].copy()
        if sp.empty:
            st.info("No days for this segment under the current filters.")
        else:
            sp["Day type"] = np.where(sp["event_note"] != "normal", "Business event",
                                      np.where(sp["campaign_flight"] == 1, "Flight day", "Normal day"))
            fig = px.scatter(sp, x="ad_spend_usd", y="value", color="Day type",
                             color_discrete_map={"Normal day": NEUTRAL, "Flight day": ACCENT, "Business event": NEG_COLOR},
                             category_orders={"Day type": ["Normal day", "Flight day", "Business event"]},
                             labels={"ad_spend_usd": "Ad spend that day (USD)", "value": "Qualified leads that day"},
                             custom_data=["date", "day_of_week", "event_note"])
            fig.update_traces(marker=dict(size=8, opacity=0.75, line=dict(width=1, color=RING)),
                              hovertemplate="%{customdata[0]|%d %b %Y} (%{customdata[1]})<br>Spend $%{x:,.0f}"
                                            "<br>%{y} qualified leads<br>%{customdata[2]}<extra></extra>")
            beta = float(ELASTICITIES.set_index("segment_id").loc[seg_pick, "beta"])
            s_mean, q_mean = sp["ad_spend_usd"].mean(), sp["value"].mean()
            grid = np.linspace(max(sp["ad_spend_usd"].min(), 1), sp["ad_spend_usd"].max(), 60)
            fig.add_trace(go.Scatter(x=grid, y=q_mean * (grid / s_mean) ** beta, name=f"Planning curve (β = {beta:.2f})",
                                     line=dict(color=ACTUAL_COLOR, width=2), hoverinfo="skip"))
            style_fig(fig, f"Spend vs qualified leads — {SEG_LABEL[seg_pick]}", height=430,
                      subtitle="Each dot is a day · curve = the Budget Planner's diminishing-returns assumption")
            show_chart(fig, "fl_scatter")
    with c2:
        st.markdown("##### Budget & data events")
        def _affected(segs):
            """'Display (3 segments)' instead of listing every segment, so the table fits."""
            chans = [c for c in CHANNEL_ORDER if any(SEG_CHANNEL[s] == c for s in segs)]
            return ", ".join(chans) + f" ×{len(segs)}"

        def _when(a, b):
            """'01–21 Aug 2025' / '12 Nov 2025' — short date range."""
            if a == b:
                return f"{a:%d %b %Y}"
            if a.month == b.month:
                return f"{a:%d}–{b:%d %b %Y}"
            return f"{a:%d %b} – {b:%d %b %Y}"

        rows = []
        for note, grp in EVENT_ROWS.groupby("event_note"):
            segs = sorted(grp["segment_id"].unique())
            e_start, e_end = grp["date"].min(), grp["date"].max()
            days = (e_end - e_start).days + 1
            before = historical[historical["segment_id"].isin(segs)
                                & historical["date"].between(e_start - pd.Timedelta(days=28), e_start - pd.Timedelta(days=1))]
            during = historical[historical["segment_id"].isin(segs) & historical["date"].between(e_start, e_end)]
            same_dow = before[before["date"].dt.day_of_week.isin(during["date"].dt.day_of_week.unique())]
            b_ql = same_dow.groupby("date")["value"].sum().mean()
            b_sp = same_dow.groupby("date")["ad_spend_usd"].sum().mean()
            d_ql = during.groupby("date")["value"].sum().mean()
            d_sp = during.groupby("date")["ad_spend_usd"].sum().mean()
            rows.append({"Event": note.replace("Product webinar email campaign", "Webinar email campaign"), "When": _when(e_start, e_end),
                         "Affected": _affected(segs),
                         "Spend / day": pct_change(d_sp, b_sp), "Qualified leads / day": pct_change(d_ql, b_ql)})
        if OUTAGE_DAYS:
            o = historical[~historical["quality_ok"]]
            rows.append({"Event": "Tracking outage",
                         "When": _when(o["date"].min(), o["date"].max()),
                         "Affected": _affected(sorted(o["segment_id"].unique())),
                         "Spend / day": np.nan, "Qualified leads / day": -100.0})
        ev = pd.DataFrame(rows)
        show_table(ev, column_config={
            "Affected": st.column_config.TextColumn(help="Channels hit by the event (×n = number of segments)"),
            "Spend / day": st.column_config.NumberColumn("Spend", format="%+.0f%%", help="Change in daily spend"),
            "Qualified leads / day": st.column_config.NumberColumn("Leads", format="%+.0f%%",
                                                                   help="Change in daily qualified leads"),
        })
        st.caption("Change vs the 4 weeks before the event (same weekdays), affected segments only. "
                   "These events are shown regardless of the filters.")
        callout("<b>Budget lesson:</b> the 3-week Display budget freeze cut Display spend by roughly 80% and its "
                "qualified leads fell by a similar share — Display leads respond almost proportionally to budget. "
                "The tracking outage is <i>not</i> a demand drop: it is excluded from KPIs when the outage toggle (More filters) is on.")


# -----------------------------------------------------------------------------
# PAGE 4 — SEGMENT COMPARISON  (CHALLENGE 6)
# -----------------------------------------------------------------------------
CMP_METRICS = {  # name: (column, python formatter, direction)
    "Cost per qualified lead (USD)": ("cpql", lambda v: f"${v:,.2f}", "lower is better"),
    "Return on ad spend (ROAS, ×)": ("roas", lambda v: f"{v:,.2f}×", "higher is better"),
    "Qualified leads per $1,000 spend": ("ql_per_k", lambda v: f"{v:,.1f}", "higher is better"),
    "Customers per $1,000 spend": ("cust_per_k", lambda v: f"{v:,.2f}", "higher is better"),
    "Cost per customer (USD)": ("cpa", lambda v: f"${v:,.0f}", "lower is better"),
    "Click-through rate (%)": ("ctr", lambda v: f"{v:.2f}%", "higher is better"),
    "Lead qualification rate (%)": ("qual_rate", lambda v: f"{v:.1f}%", "higher is better"),
    "Lead-to-customer conversion (%)": ("lead_to_customer", lambda v: f"{v:.2f}%", "higher is better"),
    "Revenue per customer (USD)": ("rev_per_customer", lambda v: f"${v:,.0f}", "higher is better"),
}


def page_segments():
    hero(
        "Segment Comparison",
        "Fair comparisons across channels and campaign types — normalised per dollar, per lead and per customer.",
        scope_badges,
    )
    c1, c2 = st.columns([1, 1.4])
    level = c1.radio("Compare by", ["Channel", "Campaign type", "Channel × campaign segment"], horizontal=True)
    metric_name = c2.selectbox("Normalised metric", list(CMP_METRICS))
    col, fmt, direction = CMP_METRICS[metric_name]
    group = {"Channel": "channel", "Campaign type": "campaign_category", "Channel × campaign segment": "segment_id"}[level]

    g = add_ratios(filtered.groupby(group)[SUM_COLS].sum().reset_index())
    g["Group"] = g[group].map(SEG_LABEL) if group == "segment_id" else g[group]
    g["share_spend"] = g["ad_spend_usd"] / g["ad_spend_usd"].sum() * 100
    g["share_ql"] = g["value"] / g["value"].sum() * 100
    g["share_rev"] = g["attributed_revenue_usd"] / g["attributed_revenue_usd"].sum() * 100
    if group == "segment_id":
        g["color_key"] = g["segment_id"].map(SEG_CHANNEL)
    elif group == "channel":
        g["color_key"] = g["channel"]
    else:
        g["color_key"] = "All channels"

    callout(
        "<b>Why normalise?</b> Segments differ hugely in size (Paid Search spends ~18× more than Email Retargeting), "
        "so raw totals mostly measure budget. Every metric here is a <b>ratio of sums</b> over the selected period — "
        "e.g. CPQL = total spend ÷ total qualified leads — so large and small segments are compared on equal terms."
    )

    left, right = st.columns([1, 1])
    with left:
        gs = g.dropna(subset=[col]).sort_values(col, ascending=(direction == "lower is better"))
        cmap = dict(CHANNEL_COLORS, **{"All channels": ACCENT})
        fig = px.bar(gs, x=col, y="Group", orientation="h", color="color_key", color_discrete_map=cmap,
                     text=gs[col].map(fmt),
                     labels={col: metric_name, "Group": "", "color_key": "Channel"})
        fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0,
                          hovertemplate="%{y}<br>" + metric_name + ": %{x:,.2f}<extra></extra>")
        fig.update_yaxes(categoryorder="array", categoryarray=gs["Group"].tolist()[::-1])
        fig.update_xaxes(range=[0, float(gs[col].max()) * 1.2])
        style_fig(fig, f"{metric_name} by {level.lower()}", height=max(330, 38 * len(gs) + 140),
                  legend=(group == "segment_id"), subtitle=f"Best at the top · {direction}")
        show_chart(fig, "sg_bar")
    with right:
        sh = g.melt(id_vars=["Group"], value_vars=["share_spend", "share_ql"], var_name="Share", value_name="pct")
        sh["Share"] = sh["Share"].map({"share_spend": "Share of spend", "share_ql": "Share of qualified leads"})
        fig = px.bar(sh, x="pct", y="Group", color="Share", barmode="group", orientation="h",
                     color_discrete_map={"Share of spend": NEUTRAL, "Share of qualified leads": ACCENT},
                     category_orders={"Share": ["Share of spend", "Share of qualified leads"]},
                     labels={"pct": "Share of the selection total (%)", "Group": ""})
        fig.update_traces(hovertemplate="%{y}<br>%{x:.1f}%<extra>%{fullData.name}</extra>", marker_line_width=0)
        fig.update_yaxes(categoryorder="array", categoryarray=gs["Group"].tolist()[::-1])
        style_fig(fig, "Share of spend vs share of qualified leads", height=max(330, 38 * len(gs) + 140),
                  subtitle="Navy longer than grey = the group delivers more leads than its budget share")
        fig.update_layout(bargap=0.25, bargroupgap=0.06)
        show_chart(fig, "sg_share")

    # ---- Channel × campaign type heatmap ----
    hm = add_ratios(filtered.groupby(["channel", "campaign_category"])[SUM_COLS].sum().reset_index())
    pv = hm.pivot(index="channel", columns="campaign_category", values=col)
    pv = pv.reindex(index=[c for c in CHANNEL_ORDER if c in pv.index], columns=[c for c in CATEGORY_ORDER if c in pv.columns])
    scale = SEQ_SCALE if direction == "higher is better" else SEQ_SCALE[::-1]
    scale = [[0, scale[0][1]], [1, scale[-1][1]]]
    text = pv.apply(lambda c: c.map(lambda v: "–" if pd.isna(v) else fmt(v))).to_numpy()
    fig = go.Figure(go.Heatmap(z=pv.to_numpy(), x=pv.columns, y=pv.index, text=text, texttemplate="%{text}",
                               colorscale=scale, xgap=3, ygap=3, textfont=dict(color=HEAT_TEXT),
                               hovertemplate="%{y} · %{x}<br>" + metric_name + ": %{text}<extra></extra>",
                               colorbar=dict(title="")))
    fig.update_yaxes(autorange="reversed")
    style_fig(fig, f"{metric_name} — channel × campaign type matrix", height=360, legend=False,
              subtitle=f"Stronger colour = better ({direction})")
    show_chart(fig, "sg_heat")

    st.markdown("##### Full comparison table")
    tbl = g[["Group", "ad_spend_usd", "value", "conversions", "attributed_revenue_usd", "share_spend", "share_ql",
             "share_rev", "cpql", "cpa", "roas", "ctr", "qual_rate", "lead_to_customer"]]
    show_table(tbl.sort_values("ad_spend_usd", ascending=False), column_config={
        "ad_spend_usd": st.column_config.NumberColumn("Spend", format="$%,.0f"),
        "value": st.column_config.NumberColumn("Qualified leads", format="%,d"),
        "conversions": st.column_config.NumberColumn("Customers", format="%,d"),
        "attributed_revenue_usd": st.column_config.NumberColumn("Revenue", format="$%,.0f"),
        "share_spend": st.column_config.NumberColumn("% of spend", format="%.1f%%"),
        "share_ql": st.column_config.NumberColumn("% of QL", format="%.1f%%"),
        "share_rev": st.column_config.NumberColumn("% of revenue", format="%.1f%%"),
        "cpql": st.column_config.NumberColumn("Cost / QL", format="$%.2f"),
        "cpa": st.column_config.NumberColumn("Cost / customer", format="$%,.0f"),
        "roas": st.column_config.NumberColumn("ROAS", format="%.2f×"),
        "ctr": st.column_config.NumberColumn("CTR", format="%.2f%%"),
        "qual_rate": st.column_config.NumberColumn("Qualified rate", format="%.1f%%"),
        "lead_to_customer": st.column_config.NumberColumn("Lead → customer", format="%.2f%%"),
    })
    st.download_button("Download this comparison (CSV)", to_csv_bytes(tbl), "campaigniq_segment_comparison.csv",
                       "text/csv")


# -----------------------------------------------------------------------------
# PAGE 5 — LEAD FORECAST  (CHALLENGE 5 · business question 4)
# -----------------------------------------------------------------------------
def page_forecast():
    hero(
        "Lead Forecast",
        "Q4 · How many qualified leads should sales expect over the next 14 days — and how far can we trust it?",
        [f"{len(active_segments)} of 12 segments", f"Model context: {MODEL_NAME}",
         f"!{PROVENANCE.capitalize()} — no network was trained"],
    )
    callout(
        f"<span class='tag-model'>MODEL OUTPUT · SIMULATED</span>&nbsp; The “{MODEL_NAME}” predictions are "
        f"<b>simulated model outputs</b> made for teaching: a seasonal baseline (weekday profile, recent level, damped trend, "
        "last-year ratio) plus random noise that mimics a neural forecaster. They use only data up to each forecast origin. "
        "<b>Test</b> rows can be checked against real actuals; <b>future</b> rows have no actuals yet."
    )

    view_opts = ["All selected segments (total)"] + active_segments
    view = st.selectbox("Show", view_opts, format_func=lambda s: s if s == view_opts[0] else SEG_LABEL[s])
    segs = active_segments if view == view_opts[0] else [view]
    t = test_predictions[test_predictions["segment_id"].isin(segs)]
    # Empirical error band from the backtest (by horizon bucket, on the aggregated series)
    agg_t, agg_f = forecast_with_band(segs)

    # ---- headline cards ----
    total_fc = agg_f["predicted"].sum()
    last14 = historical[(historical["date"] > pd.Timestamp(MAX_DATE) - pd.Timedelta(days=14))
                        & historical["segment_id"].isin(segs)]["value"].sum()
    m = forecast_metrics(t)
    naive_mae = METRICS_INFO.get("benchmark_seasonal_naive", {}).get("MAE")
    c1, c2, c3, c4, c5, c6 = st.columns(6)
    c1.metric("Next 14 days", fmt_int(total_fc), None if last14 == 0 else f"{pct_change(total_fc, last14):+.1f}%",
              help="Sum of future forecasts 31 Dec 2025 – 13 Jan 2026 (simulated). "
                   "Delta = change vs the last 14 observed days (17–30 Dec, a holiday-season low).")
    c2.metric("Week 1", fmt_int(agg_f.loc[agg_f["horizon"] <= 7, "predicted"].sum()),
              help="Forecast total for 31 Dec – 6 Jan (horizons 1–7 days after the 30 Dec 2025 origin).")
    c3.metric("Week 2", fmt_int(agg_f.loc[agg_f["horizon"] > 7, "predicted"].sum()),
              help="Forecast total for 7 – 13 Jan (horizons 8–14 days). Less certain than week 1.")
    c4.metric("MAE (leads)", f"{m['MAE']:.2f}",
              help="Backtest mean absolute error per segment-day, in qualified leads (84-day test period).")
    c5.metric("RMSE (leads)", f"{m['RMSE']:.2f}", help="Backtest root mean squared error — punishes big misses more.")
    c6.metric("sMAPE", f"{m['sMAPE']:.1f}%", help="Backtest symmetric MAPE on a 0–200 % scale. High for small counts.")

    # ---- main chart ----
    show_bt = st.toggle("Show backtest predictions", value=False, key="fc_show_backtest",
                        help="Adds the model's past predictions for the 6 backtest windows, so you can compare them "
                             "with what really happened. Hidden by default to keep the chart readable.")
    ctx_start = TEST_START - pd.Timedelta(days=56)
    ctx = historical[historical["segment_id"].isin(segs) & (historical["date"] >= ctx_start)].groupby("date")["value"].sum()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=ctx.index, y=ctx.values, name="Actual qualified leads (observed)",
                             line=dict(color=ACTUAL_COLOR, width=2),
                             hovertemplate="%{x|%a %d %b %Y}<br>Actual: %{y:,.0f}<extra></extra>"))
    if show_bt:
        fig.add_trace(go.Scatter(x=agg_t["date"], y=agg_t["predicted"], name="Backtest prediction (test split)",
                                 mode="lines+markers", line=dict(color=MODEL_COLOR, width=1.5),
                                 marker=dict(size=4), opacity=0.75, customdata=agg_t[["horizon", "actual"]],
                                 hovertemplate="%{x|%a %d %b %Y}<br>Predicted: %{y:,.1f}<br>Actual: %{customdata[1]:,.0f}"
                                               "<br>Horizon: %{customdata[0]} days ahead<extra></extra>"))
    fig.add_trace(go.Scatter(x=list(agg_f["date"]) + list(agg_f["date"][::-1]),
                             y=list(agg_f["upper"]) + list(agg_f["lower"][::-1]), fill="toself",
                             fillcolor=MODEL_BAND, line=dict(width=0), hoverinfo="skip",
                             name="Backtest error range (80% of past misses)"))
    fig.add_trace(go.Scatter(x=agg_f["date"], y=agg_f["predicted"], name="Future forecast (no actuals yet)",
                             mode="lines+markers", line=dict(color=MODEL_COLOR, width=2.5, dash="dash"),
                             marker=dict(size=9, symbol="diamond", line=dict(width=1.5, color=RING)),
                             customdata=agg_f[["horizon", "lower", "upper"]],
                             hovertemplate="%{x|%a %d %b %Y}<br>Forecast: %{y:,.1f}<br>Range: %{customdata[1]:,.0f} – "
                                           "%{customdata[2]:,.0f}<br>Horizon: %{customdata[0]} days ahead<extra></extra>"))
    if show_bt:
        for o in TEST_ORIGINS:
            fig.add_vline(x=pd.Timestamp(o).strftime("%Y-%m-%d"), line=dict(color=NEUTRAL, width=1, dash="dot"))
    fig.add_vrect(x0=(FUTURE_ORIGIN + pd.Timedelta(hours=12)).strftime("%Y-%m-%d %H:%M"),
                  x1=(agg_f["date"].max() + pd.Timedelta(days=1)).strftime("%Y-%m-%d"),
                  fillcolor=MODEL_FILL, line_width=0, layer="below")
    fig.add_annotation(x=(FUTURE_ORIGIN + pd.Timedelta(days=1)).strftime("%Y-%m-%d"), y=1, yref="paper",
                       text="<b>Future</b> · simulated forecast", showarrow=False, xanchor="left", yanchor="top",
                       font=dict(size=11, color=MODEL_COLOR))
    if show_bt:
        fig.add_annotation(x=TEST_START.strftime("%Y-%m-%d"), y=1, yref="paper", text="<b>Backtest</b> · 6 origins × 14 days",
                           showarrow=False, xanchor="left", yanchor="top", font=dict(size=11, color=NEUTRAL))
    add_context_bands(fig, ctx_start, agg_f["date"].max(), freezes=False, label=False)
    style_fig(fig, f"Qualified leads — actual vs {MODEL_NAME} (simulated) — "
                   f"{'all selected segments' if len(segs) > 1 else SEG_LABEL[segs[0]]}",
              height=470, y_title="Qualified leads per day",
              subtitle=("Dotted lines = backtest forecast origins · " if show_bt else "Turn on “Show backtest predictions” "
                        "to compare past predictions with actuals · ") + "grey band = awareness flight · shaded right = future")
    show_chart(fig, "fc_main")

    # ---- metrics & horizon ----
    c1, c2 = st.columns([1, 1.15])
    with c1:
        st.markdown("##### Accuracy on the test split")
        rows = []
        for name, sub in [("All horizons", t), ("Horizon 1–7 days", t[t["horizon"] <= 7]),
                          ("Horizon 8–14 days", t[t["horizon"] >= 8])]:
            mm = forecast_metrics(sub)
            rows.append({"Scope": name, "MAE": mm["MAE"], "RMSE": mm["RMSE"], "sMAPE (%)": mm["sMAPE"],
                         "Bias": mm["bias"], "n": mm["n"]})
        show_table(pd.DataFrame(rows), column_config={
            "MAE": st.column_config.NumberColumn(format="%.2f"), "RMSE": st.column_config.NumberColumn(format="%.2f"),
            "sMAPE (%)": st.column_config.NumberColumn(format="%.1f"), "Bias": st.column_config.NumberColumn(format="%+.2f"),
        })
        all_m = METRICS_INFO
        if len(segs) == 12:
            st.caption(f"Recomputed values match model_info.json (MAE {all_m.get('MAE')}, RMSE {all_m.get('RMSE')}, "
                       f"sMAPE {all_m.get('sMAPE')}).")
        if naive_mae and len(segs) == 12:
            st.success(f"Against a **seasonal-naive benchmark** (same weekday last week) the simulated {MODEL_NAME} cuts "
                       f"MAE from {naive_mae:.2f} to {m['MAE']:.2f} ({pct_change(m['MAE'], naive_mae):+.0f}%).")
        elif naive_mae:
            st.caption(f"Seasonal-naive benchmark (all segments only, from model_info.json): MAE {naive_mae:.2f}.")
        st.caption("Units: MAE, RMSE and bias in qualified leads per segment-day; bias = mean(predicted − actual), "
                   "positive = over-forecast. sMAPE on a 0–200 % scale.")
    with c2:
        by_h = pd.DataFrame([dict(horizon=h, **forecast_metrics(t[t["horizon"] == h])) for h in range(1, 15)])
        fig = go.Figure(go.Bar(x=by_h["horizon"], y=by_h["MAE"], marker_color=MODEL_COLOR, marker_line_width=0,
                               hovertemplate="Horizon %{x} days<br>MAE %{y:.2f} QL<extra></extra>", name="MAE"))
        for lo, hi in [(1, 7), (8, 14)]:
            v = forecast_metrics(t[t["horizon"].between(lo, hi)])["MAE"]
            fig.add_shape(type="line", x0=lo - 0.45, x1=hi + 0.45, y0=v, y1=v, line=dict(color=ACTUAL_COLOR, width=2))
            fig.add_annotation(x=(lo + hi) / 2, y=v, text=f"avg {v:.2f}", showarrow=False, yshift=10,
                               font=dict(size=11, color=ACTUAL_COLOR))
        fig.update_xaxes(dtick=1)
        style_fig(fig, "Error grows with the forecast horizon", height=330, legend=False,
                  x_title="Horizon (days after the forecast origin)", y_title="MAE (qualified leads)",
                  subtitle="Mean absolute error per horizon on the test split · lines = average for week 1 and week 2")
        show_chart(fig, "fc_horizon")

    with st.expander("What is the forecast horizon? (read me)", expanded=False):
        st.markdown(
            f"""
- The **forecast origin** is the last day of data the model was allowed to see.
- The **horizon** *h* is how many days after the origin a forecast is for: *h = target date − origin* (1 to 14).
- **Backtest design:** {HORIZON_INFO.get('test_design', '')} Origins: {', '.join(HORIZON_INFO.get('test_forecast_origins', []))}.
- **Future design:** {HORIZON_INFO.get('future_design', '')} Origin: {HORIZON_INFO.get('future_forecast_origin', '')}.
- Forecasts further ahead are usually less accurate because more can change after the origin (new flights, budget moves,
  events). Here MAE rises from **{forecast_metrics(t[t['horizon'] <= 7])['MAE']:.2f}** (days 1–7) to
  **{forecast_metrics(t[t['horizon'] >= 8])['MAE']:.2f}** (days 8–14) for the selected segments.
- The shaded band around the future forecast is **not a calibrated prediction interval**. It is the size of 80 % of the
  backtest misses at a similar horizon, added on both sides as a practical planning guide.
            """
        )

    # ---- future table ----
    st.markdown("##### Future forecast — day by day (for sales planning)")
    fut_pv = (future_predictions[future_predictions["segment_id"].isin(segs)]
              .assign(Segment=lambda d: d["segment_id"].map(SEG_LABEL))
              .pivot_table(index=["date", "horizon"], columns="Segment", values="predicted", aggfunc="sum"))
    fut_pv = fut_pv[[l for l in LABEL_ORDER if l in fut_pv.columns]]
    fut_pv.insert(0, "Total forecast", fut_pv.sum(axis=1))
    fut_pv = fut_pv.reset_index()
    fut_pv.insert(1, "Weekday", fut_pv["date"].dt.strftime("%a"))
    fut_pv["date"] = fut_pv["date"].dt.date
    fut_pv = fut_pv.merge(agg_f[["horizon", "lower", "upper"]].round(0), on="horizon", how="left")
    fut_pv = fut_pv.rename(columns={"date": "Date", "horizon": "Horizon (days)", "lower": "Range low", "upper": "Range high"})
    show_table(fut_pv.round(1), column_config={"Total forecast": st.column_config.NumberColumn(format="%.0f")})
    st.download_button("Download the 14-day forecast (CSV)", to_csv_bytes(fut_pv),
                       "campaigniq_future_forecast_simulated.csv", "text/csv")


# -----------------------------------------------------------------------------
# PAGE 6 — MODEL DIAGNOSTICS  (CHALLENGE 7)
# -----------------------------------------------------------------------------
def page_diagnostics():
    hero(
        "Model Diagnostics",
        "Where and why the forecast misses — separating model errors from data errors and real business events.",
        [f"{len(active_segments)} of 12 segments", f"!{PROVENANCE.capitalize()}"],
    )
    t = scope_test.copy()
    t["error"] = t["predicted"] - t["actual"]
    t["abs_error"] = t["error"].abs()

    # ---- error over time ----
    agg = t.groupby("date", as_index=False)[["actual", "predicted", "error"]].sum()
    agg["Direction"] = np.where(agg["error"] >= 0, "Over-forecast (predicted > actual)", "Under-forecast (predicted < actual)")
    fig = px.bar(agg, x="date", y="error", color="Direction",
                 color_discrete_map={"Over-forecast (predicted > actual)": NEG_COLOR,
                                     "Under-forecast (predicted < actual)": POS_COLOR},
                 labels={"date": "Date", "error": "Error = predicted − actual (qualified leads)"},
                 custom_data=["actual", "predicted"])
    fig.update_traces(marker_line_width=0,
                      hovertemplate="%{x|%a %d %b %Y}<br>Error: %{y:+,.0f}<br>Actual %{customdata[0]:,.0f} · "
                                    "Predicted %{customdata[1]:,.0f}<extra></extra>")
    for o in TEST_ORIGINS:
        fig.add_vline(x=pd.Timestamp(o).strftime("%Y-%m-%d"), line=dict(color=NEUTRAL, width=1, dash="dot"))
    add_context_bands(fig, TEST_START, test_predictions["date"].max(), freezes=False)
    for _, ev in EVENT_ROWS[EVENT_ROWS["date"] >= TEST_START].drop_duplicates("event_note").iterrows():
        if ev["segment_id"] in active_segments:
            fig.add_annotation(x=ev["date"].strftime("%Y-%m-%d"), y=0, text=f"{ev['event_note']}", showarrow=True,
                               arrowhead=0, ax=60, ay=-70, font=dict(size=11, color=ACTUAL_COLOR))
    style_fig(fig, "Daily forecast error over the test period (selected segments, summed)", height=400,
              subtitle="Dotted lines = forecast origins · grey band = Brand Awareness flight (3–23 Nov 2025)")
    show_chart(fig, "dg_time")

    c1, c2 = st.columns(2)
    with c1:
        by_h = t.groupby("horizon").agg(MAE=("abs_error", "mean"), Bias=("error", "mean")).reset_index()
        long = by_h.melt(id_vars="horizon", var_name="Measure", value_name="v")
        fig = px.line(long, x="horizon", y="v", color="Measure", markers=True,
                      color_discrete_map={"MAE": MODEL_COLOR, "Bias": NEUTRAL},
                      labels={"horizon": "Horizon (days ahead)", "v": "Qualified leads per segment-day"})
        fig.add_hline(y=0, line=dict(color=NEUTRAL, width=1))
        fig.update_traces(marker=dict(size=8), line=dict(width=2))
        fig.update_xaxes(dtick=1)
        style_fig(fig, "Error trend by horizon", height=380,
                  subtitle="MAE = typical miss size · bias = average direction (+ over, − under)")
        show_chart(fig, "dg_horizon")
    with c2:
        seg_m = pd.DataFrame([dict(segment_id=s, **forecast_metrics(t[t["segment_id"] == s])) for s in active_segments])
        seg_m["label"] = seg_m["segment_id"].map(SEG_LABEL)
        seg_m["channel"] = seg_m["segment_id"].map(SEG_CHANNEL)
        seg_m["campaign_category"] = seg_m["segment_id"].map(SEG_CATEGORY)
        seg_m["mean_actual"] = seg_m["segment_id"].map(t.groupby("segment_id")["actual"].mean())
        fig = channel_scatter(
            seg_m, "MAE", "sMAPE", custom_cols=["label", "mean_actual", "RMSE"],
            hovertemplate="<b>%{customdata[0]}</b><br>MAE %{x:.2f} · RMSE %{customdata[2]:.2f}<br>"
                          "sMAPE %{y:.1f}%<br>Avg actual %{customdata[1]:.1f} QL/day<extra></extra>",
        )
        fig.update_xaxes(title_text="MAE (qualified leads per segment-day)")
        fig.update_yaxes(title_text="sMAPE (%)")
        style_fig(fig, "Accuracy by segment — absolute vs percentage error", height=420,
                  subtitle="Small-volume Awareness segments: small misses in leads, large misses in %", legend_right=True)
        show_chart(fig, "dg_segments")

    # ---- anomaly radar ----
    st.markdown("---")
    an = detect_anomalies(historical)
    an_f = an[an["segment_id"].isin(active_segments) & an["date"].between(START_DATE, END_DATE)] if not an.empty else an
    st.markdown("##### Anomaly radar — unusual days in the history (uses the date filter)")
    show_flight = st.toggle("Also show deviations caused by campaign flights", value=False, key="dg_show_flight",
                            help="Flights explain most large swings in Brand Awareness leads. They are hidden by default "
                                 "so that data errors, business events and unexplained days stand out.")
    if an_f.empty:
        st.info("No unusual days were detected for the selected segments and period. Try *Full history (2 years)*.")
    else:
        an_f = an_f.assign(Segment=an_f["segment_id"].map(SEG_LABEL),
                           size=an_f["robust_z"].abs().clip(lower=4, upper=15).fillna(8))
        counts = an_f["classification"].value_counts()
        plot_df = an_f if show_flight else an_f[an_f["classification"] != "Campaign flight effect"]
        cls_colors = {"Data-quality error": STATUS["critical"][1], "Known business event": ACCENT,
                      "Campaign flight effect": NEUTRAL, "Unexplained — investigate": STATUS["warning"][1]}
        cls_symbol = {"Data-quality error": "x", "Known business event": "star", "Campaign flight effect": "circle",
                      "Unexplained — investigate": "diamond"}
        fig = px.scatter(plot_df, x="date", y="Segment", color="classification", symbol="classification", size="size",
                         color_discrete_map=cls_colors, symbol_map=cls_symbol, size_max=16,
                         category_orders={"Segment": [l for l in LABEL_ORDER if l in set(SEG_LABEL[s] for s in active_segments)],
                                          "classification": list(cls_colors)},
                         labels={"date": "Date", "Segment": "", "classification": "Type"},
                         custom_data=["value", "expected", "robust_z", "event_note"])
        fig.update_traces(hovertemplate="%{x|%a %d %b %Y} · %{y}<br>Actual %{customdata[0]} vs expected ~%{customdata[1]:.0f}"
                                        "<br>Robust z = %{customdata[2]:+.1f}<br>%{customdata[3]}<extra></extra>")
        add_context_bands(fig, START_DATE, END_DATE, label=False)
        fig.update_yaxes(categoryorder="array",
                         categoryarray=[l for l in LABEL_ORDER if l in set(SEG_LABEL[s] for s in active_segments)][::-1])
        style_fig(fig, "Days that broke the usual pattern, classified by cause", height=440,
                  subtitle="Expected = median of the same weekday over the previous 8 weeks · flagged when |robust z| ≥ 4 "
                           "and the gap is ≥ 5 leads · grey bands = flights")
        show_chart(fig, "dg_anomaly")
        cols = st.columns(4)
        for col, (cls, icon) in zip(cols, [("Data-quality error", ""), ("Known business event", ""),
                                           ("Campaign flight effect", ""), ("Unexplained — investigate", "")]):
            col.metric(cls, int(counts.get(cls, 0)))
        st.caption("Read it like a triage list: data errors are excluded from KPIs, events and flights have a "
                   "known cause, and only unexplained days need a marketer to investigate.")
        with st.expander("List of flagged days"):
            show_table(an_f.sort_values("date")[["date", "Segment", "value", "expected", "robust_z", "classification",
                                                 "event_note", "data_quality_flag"]].assign(date=lambda d: d["date"].dt.date),
                       column_config={"expected": st.column_config.NumberColumn(format="%.0f"),
                                      "robust_z": st.column_config.NumberColumn("robust z", format="%+.1f")})

    # ---- biggest misses in the test split ----
    st.markdown("##### Biggest forecast misses — model error or business event?")
    seg_mae = t.groupby("segment_id")["abs_error"].transform("mean")
    big = t[t["abs_error"] >= 3 * seg_mae].copy()
    if big.empty:
        st.info("No forecast miss is larger than 3× its segment's typical error.")
    else:
        hist_cols = historical[["date", "segment_id", "event_note", "campaign_flight"]]
        big = big.merge(hist_cols, on=["date", "segment_id"], how="left")
        flight_edges = {d + pd.Timedelta(days=k) for s, e in FLIGHTS for d in (s, e + pd.Timedelta(days=1)) for k in range(4)}
        big["Likely cause"] = np.where(big["event_note"] != "normal", "Business event: " + big["event_note"],
                                       np.where(big["date"].isin(flight_edges), "Flight start/end — model lags",
                                                "Model error (no known cause)"))
        big["Segment"] = big["segment_id"].map(SEG_LABEL)
        show_table(big.sort_values("abs_error", ascending=False)[
                       ["date", "Segment", "horizon", "actual", "predicted", "error", "Likely cause"]
                   ].assign(date=lambda d: d["date"].dt.date).head(15),
                   column_config={"predicted": st.column_config.NumberColumn(format="%.1f"),
                                  "error": st.column_config.NumberColumn("error (pred − actual)", format="%+.1f")})

    # ---- limitation evidence: flights ----
    st.markdown("---")
    st.markdown("##### Model limitation, with evidence: the forecaster does not know about future flights")
    c1, c2 = st.columns([1, 1.1])
    test_flight = [(s, e) for s, e in FLIGHTS if e >= TEST_START]
    with c1:
        if not test_flight:
            st.info("No flight falls inside the test period.")
        else:
            f_start, f_end = test_flight[0]
            t["Period"] = np.select(
                [t["date"].between(f_start, f_start + pd.Timedelta(days=6)),
                 t["date"].between(f_end + pd.Timedelta(days=1), f_end + pd.Timedelta(days=7))],
                ["First week of the flight", "First week after the flight"], "All other test days")
            t["Campaign type"] = t["segment_id"].map(SEG_CATEGORY)
            ev = t.groupby(["Campaign type", "Period"])["abs_error"].mean().reset_index()
            ev = ev[ev["Campaign type"].isin(CATEGORY_ORDER)]
            fig = px.bar(ev, x="Campaign type", y="abs_error", color="Period", barmode="group",
                         category_orders={"Period": ["All other test days", "First week of the flight",
                                                     "First week after the flight"], "Campaign type": CATEGORY_ORDER},
                         color_discrete_map={"All other test days": NEUTRAL, "First week of the flight": NEG_COLOR,
                                             "First week after the flight": POS_COLOR},
                         labels={"abs_error": "MAE (qualified leads)", "Campaign type": ""})
            fig.update_traces(marker_line_width=0, hovertemplate="%{x}<br>MAE %{y:.2f}<extra>%{fullData.name}</extra>")
            style_fig(fig, f"MAE around the {f_start:%d %b}–{f_end:%d %b %Y} flight", height=360,
                      subtitle="Selected segments, test split")
            show_chart(fig, "dg_flight")
    with c2:
        aw = t[t["segment_id"].map(SEG_CATEGORY).eq("Brand Awareness")] if test_flight else t.iloc[0:0]
        txt = ""
        if not aw.empty and test_flight:
            f_start = test_flight[0][0]
            wk1 = aw[aw["date"].between(f_start, f_start + pd.Timedelta(days=6))]["abs_error"].mean()
            other = aw[t.loc[aw.index, "Period"].eq("All other test days")]["abs_error"].mean()
            if pd.notna(wk1) and pd.notna(other) and other > 0:
                txt = (f" For the selected Brand Awareness segments, the typical miss in the first flight week is "
                       f"<b>{wk1:.1f}</b> leads vs <b>{other:.1f}</b> on other days (<b>{wk1 / other:.1f}×</b>).")
        callout(
            "<b>Limitation.</b> The simulated forecaster only sees the past. It does not know that an awareness flight "
            "will start (or stop), so the first days of a flight are under-forecast: awareness leads triple and the "
            "model catches up only after the next origin." + txt +
            "<br><br><b>What to do:</b> share the flight calendar with sales, add the planned flight flag and planned "
            "spend as model inputs, and treat forecasts made just before a flight change as too low."
        )
        st.markdown(
            "- **Data errors vs model errors:** the 6–7 May 2025 Social tracking outage recorded zero leads. "
            "These are excluded from KPIs (outage toggle under More filters) and should never be used to judge the model.\n"
            "- **Business events:** the 12 Nov 2025 product webinar email sent Email Lead Gen to ~159 qualified leads vs "
            "~41 forecast. A one-off planned event is not something a history-only model can foresee.\n"
            "- **Small counts:** Brand Awareness segments average only a few leads per day, so sMAPE looks bad (40–60 %) "
            "even though misses are tiny in absolute terms. Read MAE alongside sMAPE."
        )
    with st.expander("All documented limitations (model_info.json)"):
        for lim in model_info.get("limitations", []):
            st.markdown(f"- {lim}")


# -----------------------------------------------------------------------------
# PAGE 7 — BUDGET PLANNER  (CHALLENGE 8 · business question 5)
# -----------------------------------------------------------------------------
def planner_baseline(window):
    """Average daily spend, leads, customers and revenue per active segment for the chosen baseline window."""
    if window == "Last 28 days of data":
        b_start, b_end = pd.Timestamp(MAX_DATE) - pd.Timedelta(days=27), pd.Timestamp(MAX_DATE)
    elif window == "Last 90 days of data":
        b_start, b_end = pd.Timestamp(MAX_DATE) - pd.Timedelta(days=89), pd.Timestamp(MAX_DATE)
    else:
        b_start, b_end = START_DATE, END_DATE
    b = historical[historical["segment_id"].isin(active_segments) & historical["date"].between(b_start, b_end)
                   & historical["quality_ok"] & (historical["event_note"] == "normal")]
    g = b.groupby("segment_id").agg(days=("date", "nunique"), spend=("ad_spend_usd", "sum"), ql=("value", "sum"),
                                    customers=("conversions", "sum"), revenue=("attributed_revenue_usd", "sum"))
    g = g[g["days"] > 0]
    for c in ["spend", "ql", "customers", "revenue"]:
        g[c] = g[c] / g["days"]
    g = g[(g["spend"] > 0) & (g["ql"] > 0)]
    g = g.join(ELASTICITIES.set_index("segment_id")[["beta", "beta_raw", "data_weight"]])
    g["rev_per_ql"] = g["revenue"] / g["ql"]
    g["cust_per_ql"] = g["customers"] / g["ql"]
    g["cpql"] = g["spend"] / g["ql"]
    return g.reindex([s for s in SEGMENT_ORDER if s in g.index]), b_start, b_end


def scenario_outcome(base, new_spend, beta):
    """Diminishing-returns response: QL_new = QL_base × (spend_new / spend_base) ^ beta."""
    ratio = np.where(base["spend"] > 0, new_spend / base["spend"], 1.0)
    ql = base["ql"] * np.power(np.maximum(ratio, 0), beta)
    return pd.DataFrame({"spend": new_spend, "ql": ql, "customers": ql * base["cust_per_ql"],
                         "revenue": ql * base["rev_per_ql"]}, index=base.index)


def optimise_allocation(base, beta, weight, budget, lower, upper):
    """Maximise Σ weight·QL(spend) subject to Σ spend = budget and bounds (water-filling on the marginal value)."""
    b = np.asarray(beta, dtype=float)
    k = np.asarray(weight * base["ql"] * b / np.power(base["spend"], b), dtype=float)
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if budget <= lo.sum():
        return lo, "below"
    if budget >= hi.sum():
        return hi, "above"

    def alloc(lam):
        with np.errstate(divide="ignore", over="ignore"):
            s = np.power(np.maximum(k, 1e-12) / lam, 1.0 / (1.0 - b))
        return np.clip(s, lo, hi)

    lam_lo, lam_hi = 1e-12, 1e12
    for _ in range(200):
        lam = np.sqrt(lam_lo * lam_hi)
        if alloc(lam).sum() > budget:
            lam_lo = lam
        else:
            lam_hi = lam
    return alloc(np.sqrt(lam_lo * lam_hi)), "ok"


def page_planner():
    hero(
        "Budget Planner",
        "Q5 · Where should the next dollar go? Test reallocations, check sales capacity and watch cost-per-lead alerts.",
        [f"{len(active_segments)} of 12 segments", "!Results on this page are scenarios built on stated assumptions"],
    )
    labels = list(PLANNER_TABS.values())
    try:  # newer Streamlit can open a given tab (used by the ?tab= deep link)
        tab1, tab2, tab3, tab4 = st.tabs(labels, default=PLANNER_TABS.get(_query_param("tab"), labels[0]))
    except TypeError:
        tab1, tab2, tab3, tab4 = st.tabs(labels)

    # ---------------- TAB 1: next-dollar ranking ----------------
    with tab1:
        c1, c2 = st.columns([1, 1])
        window = c1.selectbox("Baseline period", ["Last 28 days of data", "Last 90 days of data", "Selected period (filter bar)"],
                              key="pl_window", help="Average daily spend and results are measured over this period.")
        value_basis = c2.radio("Value one extra dollar by", ["Qualified leads", "Customers", "Revenue"], horizontal=True,
                               key="pl_basis")
        base, b_start, b_end = planner_baseline(window)
        if base.empty:
            st.warning("No clean baseline days for the selected segments in this period — choose another baseline.")
            return
        callout(
            "<span class='tag-scenario'>SCENARIO</span>&nbsp; Each segment is assumed to follow a "
            "<b>diminishing-returns curve</b>: QL = QL<sub>today</sub> × (spend ÷ spend<sub>today</sub>)<sup>β</sup>. "
            "β is estimated from two years of daily data (controlling for weekday, flights and trend), pulled toward "
            f"{PRIOR_BETA} when a segment's spend barely varies, and capped between 0.2 and 0.9. "
            "To stay inside the spend levels we have actually observed, each segment is tested with a <b>+10 % budget "
            "step</b>: what would those extra dollars buy, and at what cost per extra lead?",
            kind="scenario",
        )
        step = 0.10
        base = base.copy()
        base["extra_spend"] = base["spend"] * step
        base["extra_ql"] = base["ql"] * ((1 + step) ** base["beta"] - 1)
        base["extra_customers"] = base["extra_ql"] * base["cust_per_ql"]
        base["extra_revenue"] = base["extra_ql"] * base["rev_per_ql"]
        base["inc_cpql"] = base["extra_spend"] / base["extra_ql"]
        base["inc_cpa"] = base["extra_spend"] / base["extra_customers"].replace(0, np.nan)
        base["inc_roas"] = base["extra_revenue"] / base["extra_spend"]
        basis_col, basis_lbl, ascending, fmt = {
            "Qualified leads": ("inc_cpql", "Cost of each extra qualified lead (USD)", True, lambda v: f"${v:,.2f}"),
            "Customers": ("inc_cpa", "Cost of each extra customer (USD)", True, lambda v: f"${v:,.0f}"),
            "Revenue": ("inc_roas", "Revenue per extra dollar (incremental ROAS, ×)", False, lambda v: f"{v:,.1f}×"),
        }[value_basis]
        rk = base.reset_index().dropna(subset=[basis_col]).sort_values(basis_col, ascending=ascending)
        rk["Segment"] = rk["segment_id"].map(SEG_LABEL)
        rk["channel"] = rk["segment_id"].map(SEG_CHANNEL)
        fig = px.bar(rk, x=basis_col, y="Segment", orientation="h", color="channel", color_discrete_map=CHANNEL_COLORS,
                     category_orders={"channel": CHANNEL_ORDER},
                     labels={basis_col: basis_lbl, "Segment": "", "channel": "Channel"},
                     text=rk[basis_col].map(fmt), custom_data=["extra_spend", "extra_ql"])
        fig.update_traces(textposition="outside", cliponaxis=False, marker_line_width=0,
                          hovertemplate="%{y}<br>" + basis_lbl + ": %{x:,.2f}<br>+10% budget = +$%{customdata[0]:,.0f}/day"
                                        " → +%{customdata[1]:.1f} qualified leads/day<extra></extra>")
        fig.update_yaxes(categoryorder="array", categoryarray=rk["Segment"].tolist()[::-1])
        if value_basis != "Revenue":
            ticks = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000]
            fig.update_xaxes(type="log", tickvals=ticks, ticktext=[f"${t:,}" for t in ticks])
        style_fig(fig, f"Where the next dollar works hardest — measured in {value_basis.lower()}",
                  height=max(330, 38 * len(rk) + 140),
                  subtitle=f"SCENARIO · +10% budget step per segment · baseline {b_start:%d %b} – {b_end:%d %b %Y} · "
                           f"best at the top{' · log scale' if value_basis != 'Revenue' else ''}")
        show_chart(fig, "pl_rank")
        top, bottom = rk.iloc[0], rk.iloc[-1]
        big = rk.sort_values("extra_spend", ascending=False)
        big_good = big[big[basis_col] <= rk[basis_col].median()] if ascending else big[big[basis_col] >= rk[basis_col].median()]
        absorb = big_good.iloc[0] if not big_good.empty else top
        st.markdown(
            f"**Reading:** the next dollar works hardest in **{top['Segment']}** — a +10 % step (+{fmt_money(top['extra_spend'])}"
            f"/day) buys {top['extra_ql']:.1f} extra qualified leads/day at about **{fmt_money(top['inc_cpql'], 2)} each**, "
            f"vs {fmt_money(bottom['inc_cpql'], 2)} in {bottom['Segment']}. "
            f"Small budgets cannot absorb much money, though: for larger amounts, **{absorb['Segment']}** combines good "
            f"efficiency with room to spend (+{fmt_money(absorb['extra_spend'])}/day per 10 % step). "
            "Brand Awareness ranks low on direct leads by design — its value is the halo on other campaigns during flights."
        )
        show_table(rk[["Segment", "spend", "ql", "cpql", "beta", "extra_spend", "extra_ql", "inc_cpql", "inc_roas"]],
                   column_config={
                       "spend": st.column_config.NumberColumn("Spend / day", format="$%,.0f"),
                       "ql": st.column_config.NumberColumn("QL / day", format="%.1f"),
                       "cpql": st.column_config.NumberColumn("Avg cost / QL", format="$%.2f"),
                       "beta": st.column_config.NumberColumn("β (assumed)", format="%.2f"),
                       "extra_spend": st.column_config.NumberColumn("+10% budget ($/day)", format="$%,.0f"),
                       "extra_ql": st.column_config.NumberColumn("Extra QL / day", format="%.1f"),
                       "inc_cpql": st.column_config.NumberColumn("Cost per extra QL", format="$%.2f"),
                       "inc_roas": st.column_config.NumberColumn("Incremental ROAS", format="%.1f×"),
                   })

    # ---------------- TAB 2: reallocation simulator ----------------
    with tab2:
        base, b_start, b_end = planner_baseline(st.session_state.get("pl_window", "Last 28 days of data"))
        if base.empty:
            st.warning("No clean baseline days for the selected segments — choose another baseline in the first tab.")
        else:
            callout(
                "<span class='tag-scenario'>SCENARIO — NOT A MODEL FORECAST</span>&nbsp; Outcomes come from the "
                "diminishing-returns assumption above, applied to your baseline. They ignore competition, seasonality "
                "and creative fatigue. Keep changes moderate: beyond ±30 % we are extrapolating outside observed spend.",
                kind="scenario",
            )
            mode = st.radio("Mode", ["Optimise automatically", "Move budget manually"], horizontal=True, key="pl_mode")
            c1, c2, c3 = st.columns(3)
            horizon = c1.select_slider("Planning horizon", options=[14, 30, 60, 90], value=30, key="pl_h",
                                       format_func=lambda d: f"{d} days")
            beta_mode = c2.selectbox("Diminishing-returns assumption (β)",
                                     ["Estimated per segment (recommended)", "Same for all segments"], key="pl_beta_mode")
            beta_all = c3.slider("β if the same for all", 0.2, 0.9, PRIOR_BETA, 0.05, key="pl_beta",
                                 disabled=beta_mode.startswith("Estimated"),
                                 help="1.0 = leads grow in proportion to spend; 0.5 = doubling spend gives ~41 % more leads.")
            beta = base["beta"] if beta_mode.startswith("Estimated") else pd.Series(beta_all, index=base.index)
            new_spend = base["spend"].copy()
            status_msg = None

            if mode.startswith("Optimise"):
                c1, c2, c3, c4 = st.columns(4)
                budget_change = c1.slider("Total budget change", -30, 30, 0, 5, key="pl_budget", format="%d%%")
                cap = c2.slider("Max change per segment", 10, 60, 30, 5, key="pl_cap", format="±%d%%")
                objective = c3.selectbox("Maximise", ["Qualified leads", "Customers", "Revenue"], key="pl_obj")
                lock_aw = c4.toggle("Lock Awareness budgets", value=True, key="pl_lock",
                                    help="Awareness is judged on reach and halo, not on its own leads.")
                weight = {"Qualified leads": pd.Series(1.0, index=base.index), "Customers": base["cust_per_ql"],
                          "Revenue": base["rev_per_ql"]}[objective]
                locked = pd.Series([lock_aw and SEG_CATEGORY[s] == "Brand Awareness" for s in base.index], index=base.index)
                lower = np.where(locked, base["spend"], base["spend"] * (1 - cap / 100))
                upper = np.where(locked, base["spend"], base["spend"] * (1 + cap / 100))
                total_budget = base["spend"].sum() * (1 + budget_change / 100)
                alloc, flag = optimise_allocation(base, beta, weight, total_budget, lower, upper)
                new_spend = pd.Series(alloc, index=base.index)
                if flag == "below":
                    status_msg = "The budget cut is larger than the per-segment limit allows — every segment is at its minimum."
                elif flag == "above":
                    status_msg = "The budget increase is larger than the per-segment limit allows — every segment is at its maximum."
            else:
                c1, c2, c3 = st.columns(3)
                opts = list(base.index)
                from_seg = c1.selectbox("Take budget from", opts, index=len(opts) - 1 if len(opts) > 1 else 0,
                                        format_func=lambda s: SEG_LABEL[s], key="pl_from")
                to_opts = [s for s in opts if s != from_seg] or opts
                to_seg = c2.selectbox("Give it to", to_opts, format_func=lambda s: SEG_LABEL[s], key="pl_to")
                max_move = float(base.loc[from_seg, "spend"]) * 0.5
                amount = c3.slider("Amount moved per day (USD)", 0.0, max(round(max_move, -1), 10.0),
                                   min(200.0, max_move), 10.0, key="pl_amt")
                if from_seg != to_seg:
                    new_spend.loc[from_seg] -= amount
                    new_spend.loc[to_seg] += amount
                else:
                    status_msg = "Select at least two segments in the filter bar to move budget between them."

            if status_msg:
                st.warning(status_msg)
            now = scenario_outcome(base, base["spend"], beta) * horizon
            sc = scenario_outcome(base, new_spend, beta) * horizon
            tot_now, tot_sc = now.sum(), sc.sum()
            st.markdown(f"##### <span class='tag-scenario'>SCENARIO</span> Outcome over {horizon} days vs keeping today's mix",
                        unsafe_allow_html=True)
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Total spend", fmt_money(tot_sc["spend"]), signed_money(tot_sc['spend'] - tot_now['spend']) if abs(tot_sc['spend'] - tot_now['spend']) >= 1 else None,
                      delta_color="off")
            m2.metric("Qualified leads", fmt_int(tot_sc["ql"]), f"{tot_sc['ql'] - tot_now['ql']:+,.0f}")
            m3.metric("Customers", fmt_int(tot_sc["customers"]), f"{tot_sc['customers'] - tot_now['customers']:+,.1f}")
            m4.metric("Revenue (1st year)", fmt_money(tot_sc["revenue"]), signed_money(tot_sc['revenue'] - tot_now['revenue']))
            cp_now, cp_sc = safe_div(tot_now["spend"], tot_now["ql"]), safe_div(tot_sc["spend"], tot_sc["ql"])
            m5.metric("Cost per QL", fmt_money(cp_sc, 2), signed_money(cp_sc - cp_now, 2), delta_color="inverse")

            res = pd.DataFrame({
                "segment_id": base.index,
                "Segment": [SEG_LABEL[s] for s in base.index],
                "Today $/day": base["spend"].values,
                "Scenario $/day": new_spend.values,
                "β": beta.values,
            })
            res["Change $/day"] = res["Scenario $/day"] - res["Today $/day"]
            res["Change %"] = res["Change $/day"] / res["Today $/day"] * 100
            res[f"Leads ({horizon} d)"] = (sc["ql"] - now["ql"]).values
            res[f"Revenue ({horizon} d)"] = (sc["revenue"] - now["revenue"]).values
            res["Direction"] = np.where(res["Change $/day"] > 0.5, "Increase", np.where(res["Change $/day"] < -0.5, "Decrease", "No change"))
            # biggest increase first, biggest cut last: the answer reads top to bottom
            res = res.sort_values("Change $/day", ascending=False).reset_index(drop=True)
            with st.container():
                fig = px.bar(res, x="Change $/day", y="Segment", color="Direction", orientation="h",
                             color_discrete_map={"Increase": POS_COLOR, "Decrease": NEG_COLOR, "No change": NEUTRAL},
                             category_orders={"Segment": list(res["Segment"]),
                                              "Direction": ["Increase", "Decrease", "No change"]},
                             custom_data=["Change %", f"Leads ({horizon} d)"],
                             labels={"Change $/day": "Change in daily spend (USD)", "Segment": ""})
                fig.update_traces(marker_line_width=0,
                                  hovertemplate="%{y}<br>%{x:+,.0f} $/day (%{customdata[0]:+.0f}%)<br>"
                                                "%{customdata[1]:+,.0f} qualified leads<extra></extra>")
                fig.add_vline(x=0, line=dict(color=NEUTRAL, width=1))
                style_fig(fig, "Scenario — recommended shift in daily spend", height=max(330, 30 * len(res) + 140),
                          subtitle="Sorted from biggest increase to biggest cut · blue = spend more · red = spend less")
                show_chart(fig, "pl_shift")
            with st.container():
                st.markdown("##### Scenario detail by segment")
                show_table(res.drop(columns=["segment_id", "Direction"]), column_config={
                    "Segment": st.column_config.TextColumn(width="medium"),
                    "Today $/day": st.column_config.NumberColumn(format="$%,.0f", help="Average daily spend in the baseline"),
                    "Scenario $/day": st.column_config.NumberColumn(format="$%,.0f", help="Daily spend in this scenario"),
                    "β": st.column_config.NumberColumn(format="%.2f", help="Diminishing-returns assumption"),
                    "Change $/day": st.column_config.NumberColumn(format="%+.0f"),
                    "Change %": st.column_config.NumberColumn(format="%+.0f%%"),
                    f"Leads ({horizon} d)": st.column_config.NumberColumn(
                        format="%+.0f", help=f"Change in qualified leads over {horizon} days"),
                    f"Revenue ({horizon} d)": st.column_config.NumberColumn(
                        f"Revenue $ ({horizon} d)", format="%+,.0f",
                        help=f"Change in first-year revenue over {horizon} days, in USD"),
                }, height=36 * (len(res) + 1) + 4)
                export = res.assign(scenario_label="SCENARIO - rule-based assumption, not a model forecast",
                                    baseline=f"{b_start:%Y-%m-%d} to {b_end:%Y-%m-%d}", horizon_days=horizon)
                st.download_button("Download this scenario (CSV)", to_csv_bytes(export),
                                   "campaigniq_budget_scenario.csv", "text/csv")

    # ---------------- TAB 3: sales capacity ----------------
    with tab3:
        fut = scope_future.groupby("date")["predicted"].sum()
        callout(
            "<span class='tag-model'>MODEL</span> bars = simulated LSTM forecast of qualified leads per day. "
            "<span class='tag-scenario'>SCENARIO</span> line = your assumption of how many qualified leads the sales "
            "team can contact per day. Leads above capacity roll over to the next day as a backlog.",
            kind="scenario",
        )
        if fut.empty:
            st.info("No future forecasts for the selected segments.")
            return
        c1, c2, c3 = st.columns(3)
        per_rep = c1.number_input("Qualified leads one sales rep can handle per day", 5, 200, 40, 5, key="cap_rep")
        weekend = c3.toggle("Weekend coverage", value=False, key="cap_weekend")
        working = pd.Series([weekend or d.day_of_week < 5 for d in fut.index], index=fut.index)
        default_reps = int(np.ceil(fut.sum() / (per_rep * max(int(working.sum()), 1))))
        reps = c2.number_input("Sales reps available", 1, 500, max(default_reps, 1), 1, key="cap_n",
                               help="Starts at the head-count that matches total forecast volume over the working days.")

        def simulate(n):
            cap_n = working.astype(float) * n * per_rep
            carry, out = 0.0, []
            for d in fut.index:
                carry = max(0.0, carry + fut[d] - cap_n[d])
                out.append(carry)
            return cap_n, pd.Series(out, index=fut.index)

        cap, backlog = simulate(reps)

        def needed_reps():
            """Fewest reps so that, on every working day, the backlog left is at most one day of that team's capacity."""
            for n in range(1, 1000):
                cap_n, bl = simulate(n)
                if (bl[working] <= n * per_rep + 0.5).all():
                    return n
            return None

        need = needed_reps()
        worst_wait = (backlog[working] / max(reps * per_rep, 1)).max() if working.any() else np.nan
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Forecast QL, 14 days", fmt_int(fut.sum()))
        m2.metric("Capacity, 14 days", fmt_int(cap.sum()))
        m3.metric("Worst backlog", f"{worst_wait:.1f} working days" if pd.notna(worst_wait) else "–",
                  help="Largest backlog left at the end of a working day, expressed in days of team capacity.")
        m4.metric("Reps needed (scenario)", need if need else "> 999",
                  help="Fewest reps so that every qualified lead is contacted within about one working day.")
        fig = go.Figure()
        over = fut > cap
        fig.add_trace(go.Bar(x=fut.index, y=fut.values, name="Forecast qualified leads (simulated model)",
                             marker_color=[NEG_COLOR if o else MODEL_COLOR for o in over], marker_line_width=0,
                             hovertemplate="%{x|%a %d %b}<br>Forecast %{y:,.0f} QL<extra></extra>"))
        fig.add_trace(go.Scatter(x=fut.index, y=cap.values, name="Sales capacity (scenario)", mode="lines",
                                 line=dict(color=ACTUAL_COLOR, width=2, shape="hvh"),
                                 hovertemplate="%{x|%a %d %b}<br>Capacity %{y:,.0f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=backlog.index, y=backlog.values, name="Backlog carried over (scenario)",
                                 mode="lines+markers", line=dict(color=STATUS["warning"][1], width=2, dash="dot"),
                                 hovertemplate="%{x|%a %d %b}<br>Backlog %{y:,.0f}<extra></extra>"))
        style_fig(fig, "Next 14 days: will sales keep up?", height=400, y_title="Qualified leads per day",
                  subtitle="Red bars = forecast leads exceed that day's capacity (weekends without cover are always red)")
        show_chart(fig, "pl_capacity")
        if need:
            st.markdown(f"**Reading:** with {per_rep} leads per rep per day"
                        f"{' and weekend cover' if weekend else ' and no weekend cover'}, about **{need} reps** are needed "
                        f"to work the {fmt_int(fut.sum())} forecast leads without a growing backlog. "
                        "Remember the forecast has no calibrated interval — keep 10–20 % slack (see the backtest range on "
                        "Lead Forecast).")

    # ---------------- TAB 4: CPQL alerts ----------------
    with tab4:
        c1, c2, c3, c4 = st.columns(4)
        recent = c1.select_slider("Recent window", [7, 14, 28], 14, key="al_recent", format_func=lambda d: f"{d} days")
        basewin = c2.select_slider("Compared with the previous", [28, 56, 90], 56, key="al_base",
                                   format_func=lambda d: f"{d} days")
        warn = c3.slider("Warning when CPQL rises by", 5, 50, 15, 5, key="al_warn", format="%d%%")
        crit = c4.slider("Critical when CPQL rises by", 10, 100, 30, 5, key="al_crit", format="%d%%")
        if crit <= warn:
            st.warning("The critical threshold should be higher than the warning threshold.")
        al = cpql_alerts(active_segments, END_DATE, recent, basewin, warn, crit)
        if al.empty:
            st.info("Not enough history before the selected end date to compute alerts — move the end date later.")
        else:
            al["Segment"] = al["segment_id"].map(SEG_LABEL)
            al["Status"] = al["status"].map(lambda s: STATUS[s][0])
            fig = px.bar(al, x="change_pct", y="Segment", orientation="h", color="Status",
                         color_discrete_map={v[0]: v[1] for v in STATUS.values()},
                         category_orders={"Segment": al["Segment"].tolist(),
                                          "Status": [v[0] for v in STATUS.values()]},
                         labels={"change_pct": "Change in cost per qualified lead (%)", "Segment": ""},
                         custom_data=["recent_cpql", "baseline_cpql"])
            fig.update_traces(marker_line_width=0,
                              hovertemplate="%{y}<br>%{x:+.1f}%<br>Recent $%{customdata[0]:.2f} vs baseline "
                                            "$%{customdata[1]:.2f}<extra></extra>")
            fig.add_vline(x=warn, line=dict(color=STATUS["warning"][1], width=1, dash="dot"))
            fig.add_vline(x=crit, line=dict(color=STATUS["critical"][1], width=1, dash="dot"))
            fig.add_vline(x=0, line=dict(color=NEUTRAL, width=1))
            style_fig(fig, "Cost-per-qualified-lead alert board", height=max(320, 34 * len(al) + 140),
                      subtitle=f"{al['window'].iloc[0]} · dotted lines = your thresholds · ends at the selected end date")
            show_chart(fig, "pl_alerts")
            show_table(status_styler(al[["Status", "Segment", "recent_cpql", "baseline_cpql", "change_pct"]]), column_config={
                "recent_cpql": st.column_config.NumberColumn("CPQL recent", format="$%.2f"),
                "baseline_cpql": st.column_config.NumberColumn("CPQL baseline", format="$%.2f"),
                "change_pct": st.column_config.NumberColumn("Change", format="%+.1f%%"),
            })
            st.caption("Rule-based alert (a scenario threshold you set), not a model output. Tracking-outage days are "
                       "always excluded here.")


# -----------------------------------------------------------------------------
# PAGE 8 — DATA, EXPORT & METHOD  (CHALLENGE 9)
# -----------------------------------------------------------------------------
def page_data():
    hero(
        "Data, Export & Method",
        "Download exactly what you see, check data quality and read how every number is calculated.",
        scope_badges,
    )
    st.markdown("##### Downloads (all respect the filters at the top)")
    c1, c2, c3, c4 = st.columns(4)
    export_cols = ["date", "segment_id", "channel", "campaign_category", "ad_spend_usd", "impressions", "clicks",
                   "leads", "value", "conversions", "attributed_revenue_usd", "cost_per_lead_usd", "campaign_flight",
                   "day_of_week", "event_note", "data_quality_flag"]
    daily = filtered[export_cols].rename(columns={"value": "qualified_leads"})
    c1.download_button("Filtered daily data", to_csv_bytes(daily.assign(date=daily["date"].dt.date)),
                       "campaigniq_filtered_daily.csv", "text/csv", help=f"{len(daily):,} rows")
    seg = add_ratios(filtered.groupby(["segment_id", "channel", "campaign_category"])[SUM_COLS].sum().reset_index())
    c2.download_button("Segment KPI summary", to_csv_bytes(seg.rename(columns={"value": "qualified_leads"})),
                       "campaigniq_segment_summary.csv", "text/csv", help=f"{len(seg)} segments")
    fc = pd.concat([scope_test, scope_future]).sort_values(["split", "date", "segment_id"])
    c3.download_button("Forecasts (test + future)", to_csv_bytes(fc.assign(date=fc["date"].dt.date,
                                                                          forecast_origin=fc["forecast_origin"].dt.date)),
                       "campaigniq_forecasts_simulated.csv", "text/csv",
                       help="Includes output_type = SIMULATED MODEL OUTPUT on every row")
    an = detect_anomalies(historical)
    an = an[an["segment_id"].isin(active_segments)] if not an.empty else an
    c4.download_button("Anomaly log", to_csv_bytes(an.assign(date=an["date"].dt.date) if not an.empty else an),
                       "campaigniq_anomalies.csv", "text/csv")

    st.markdown("##### Preview of the filtered data")
    st.caption(f"{len(filtered):,} rows · {filtered['date'].nunique()} days · {filtered['segment_id'].nunique()} segments")
    show_table(daily.head(500).assign(date=lambda d: d["date"].dt.date), height=320)

    st.markdown("##### Data quality checks")
    h = historical
    checks = pd.DataFrame([
        {"Check": "Rows = 12 segments × 730 days", "Result": f"{len(h):,} rows", "OK": len(h) == 8760},
        {"Check": "One row per date and segment", "Result": f"{h.duplicated(['date', 'segment_id']).sum()} duplicates",
         "OK": not h.duplicated(["date", "segment_id"]).any()},
        {"Check": "Clicks ≤ impressions", "Result": f"{(h['clicks'] > h['impressions']).sum()} violations",
         "OK": not (h["clicks"] > h["impressions"]).any()},
        {"Check": "Qualified leads ≤ leads", "Result": f"{(h['value'] > h['leads']).sum()} violations",
         "OK": not (h["value"] > h["leads"]).any()},
        {"Check": "Customers ≤ qualified leads", "Result": f"{(h['conversions'] > h['value']).sum()} violations",
         "OK": not (h["conversions"] > h["value"]).any()},
        {"Check": "Cost per lead empty only when leads = 0",
         "Result": f"{h['cost_per_lead_usd'].isna().sum()} empty values",
         "OK": bool((h.loc[h['cost_per_lead_usd'].isna(), 'leads'] == 0).all())},
        {"Check": "Tracking-outage rows (data errors)", "Result": f"{(~h['quality_ok']).sum()} rows (Social, 6–7 May 2025)",
         "OK": True},
        {"Check": "Future forecasts have no actuals", "Result": f"{future_predictions['actual'].notna().sum()} actuals present",
         "OK": future_predictions["actual"].isna().all()},
    ])
    checks["OK"] = checks["OK"].map({True: "Pass", False: "Fail"})
    show_table(checks)

    st.markdown("##### How the numbers are calculated")
    st.markdown(
        """
| KPI | Formula | Unit |
|---|---|---|
| Ad spend | Σ ad_spend_usd | USD |
| Qualified leads (target) | Σ value | leads |
| Cost per qualified lead (CPQL) | Σ spend ÷ Σ qualified leads | USD |
| ROAS | Σ attributed revenue ÷ Σ spend | × |
| Click-through rate | Σ clicks ÷ Σ impressions | % |
| Lead → customer conversion | Σ conversions ÷ Σ leads | % |
| Forecast MAE / RMSE | mean\\|F − A\\| / √mean(F − A)² | leads |
| sMAPE | 100/n · Σ 2\\|F − A\\| ÷ (\\|A\\| + \\|F\\|) | % (0–200) |

All ratios are **ratios of sums** over the selected rows (never averages of daily ratios). KPI deltas compare with the
previous period of the same length under the same filters. Conversions and revenue are attributed to the day the lead was
created (same-day attribution, as defined in the data).
        """
    )
    st.markdown("##### Provenance & honesty notes")
    st.markdown(
        f"- **Data:** synthetic, generated for teaching (seed {model_info.get('data_generation', {}).get('random_seed_data', '–')}). "
        "It imitates realistic behaviour but describes no real company.\n"
        f"- **Predictions:** {model_info.get('prediction_description', '')}\n"
        "- **Scenarios:** everything on Budget Planner uses explicit assumptions you can change. Those results are "
        "labelled SCENARIO and must not be read as model forecasts.\n"
        "- **Currency:** the brief mentions euros, but every amount in the data is in US dollars, so the dashboard uses USD."
    )
    with st.expander("Raw model metadata (model_info.json)"):
        st.json(model_info, expanded=False)


# =============================================================================
# 7. ROUTER
# =============================================================================
ROUTES = {
    PAGES[0]: page_overview,
    PAGES[1]: page_funnel,
    PAGES[2]: page_flights,
    PAGES[3]: page_segments,
    PAGES[4]: page_forecast,
    PAGES[5]: page_diagnostics,
    PAGES[6]: page_planner,
    PAGES[7]: page_data,
}

try:
    ROUTES.get(page, page_overview)()
except Exception as error:  # last-resort guard so the manager never sees a raw traceback
    st.error(
        "Something went wrong while drawing this page. Try widening the filters or pressing **Reset**. "
        f"\n\nTechnical detail: `{type(error).__name__}: {error}`"
    )
