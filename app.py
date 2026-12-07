"""Profitability Decision Support - Streamlit application.

Upload an e-commerce order CSV to diagnose what drives contribution profit,
test what-if scenarios, goal-seek a profit or margin target and prioritise
interventions. Uploaded data is processed in memory for the current browser
session only: it is never written to disk, cached across sessions, logged or
sent to any external service.
"""
from __future__ import annotations

import html
from dataclasses import asdict

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import analytics as an

st.set_page_config(page_title="Profitability Decision Support", page_icon="📊", layout="wide")

# ---------------------------------------------------------------------------
# Visual constants (validated reference palette; fixed slot order)
# ---------------------------------------------------------------------------
# Dark "glass" theme. Pairs used together were checked on the dark surface
# (contrast >= 4.5:1; teal/red and gold/violet clear the CVD separation floor).
SURFACE = "#0f1a1b"
GOLD, TEAL, RED, VIOLET, ORANGE = "#d9b26a", "#3cc9a5", "#eb6263", "#9887ef", "#e76624"
GREY = "#7f9190"
POS, NEG = TEAL, RED
INK, INK_2 = "#e6ecea", "#9fb2b0"
DIVERGING = [[0.0, RED], [0.5, "#2c3839"], [1.0, TEAL]]  # negative <-> positive, neutral at zero
# heatmaps: one hue dark (low) -> bright (high); diverging red <-> teal with neutral zero.
# Ends kept deep so the light cell labels stay readable.
HEAT_DIV = [[0.0, "#b23a3c"], [0.5, "#26302f"], [1.0, "#178a6e"]]
HEAT_SEQ = [[0.0, "#122a27"], [1.0, "#1f9e80"]]
# validated dark categorical slots, fixed order (adjacent pairs separate under CVD)
COMPONENT_COLORS = {"Discounts": "#338ced", "Returned sales reversed": "#e76624", "Product cost": "#00a888",
                    "Delivery cost": "#d28e05", "Return handling": "#e24d8b", "Contribution profit": "#0aac23"}

FONT = 'Inter, "Segoe UI", system-ui, -apple-system, sans-serif'

st.markdown("""<style>
/* ---------- canvas ---------- */
.stApp {
  background:
    radial-gradient(1100px 680px at 18% 42%, rgba(46,104,96,0.22), transparent 62%),
    radial-gradient(900px 560px at 88% 8%, rgba(70,120,110,0.16), transparent 60%),
    radial-gradient(700px 500px at 60% 110%, rgba(217,178,106,0.06), transparent 60%),
    linear-gradient(180deg, #0a1011 0%, #0b1314 55%, #0a1011 100%);
  background-attachment: fixed;
}
header[data-testid="stHeader"] {background: transparent;}
.block-container {padding-top: 1.6rem; max-width: 1500px;}
h1, h2, h3, h4 {letter-spacing: -0.01em; font-weight: 500 !important; color: #eef3f2;}
h3 {font-size: 1.35rem !important;}
[data-testid="stCaptionContainer"], .stCaption {color: #8ea3a1 !important;}
hr {border-color: rgba(255,255,255,0.07) !important;}

/* ---------- glass surfaces ---------- */
[data-testid="stMetric"], [data-testid="stPlotlyChart"], [data-testid="stExpander"] details,
.glass {
  background: linear-gradient(155deg, rgba(42,68,68,0.50) 0%, rgba(18,29,30,0.78) 70%);
  border: 1px solid rgba(255,255,255,0.075);
  border-radius: 20px;
  box-shadow: 0 14px 34px rgba(0,0,0,0.38), inset 0 1px 0 rgba(255,255,255,0.05);
  backdrop-filter: blur(14px);
}
[data-testid="stMetric"] {padding: 16px 18px 14px; transition: border-color .2s, box-shadow .2s;}
[data-testid="stMetric"]:hover {border-color: rgba(217,178,106,0.45); box-shadow: 0 0 0 1px rgba(217,178,106,0.15), 0 14px 34px rgba(0,0,0,0.4);}
[data-testid="stMetricLabel"] p {color: #9fb2b0 !important; font-size: 0.86rem !important;}
[data-testid="stMetricValue"] {font-size: 1.7rem !important; font-weight: 400 !important; color: #f2f6f5;}
[data-testid="stPlotlyChart"] {padding: 0; overflow: hidden;}
[data-testid="stExpander"] details {border-radius: 16px;}
[data-testid="stExpander"] summary {font-weight: 500;}
[data-testid="stDataFrame"] {border-radius: 14px; overflow: hidden; border: 1px solid rgba(255,255,255,0.07);}

/* ---------- tabs as a pill toolbar ---------- */
.stTabs [role="tablist"] {
  gap: 6px; padding: 6px; border-radius: 18px; width: fit-content; max-width: 100%; overflow-x: auto;
  background: rgba(16,27,28,0.85); border: 1px solid rgba(255,255,255,0.08) !important;
  box-shadow: 0 10px 28px rgba(0,0,0,0.35);
}
.stTabs [role="tablist"] > :not([role="tab"]) {display: none !important;}  /* default underline */
.stTabs [role="tab"] {
  min-height: 40px; padding: 0 12px !important; border-radius: 13px; color: #9fb2b0;
  border: 1px solid transparent !important; background: transparent; white-space: nowrap;
  display: flex; align-items: center; margin: 0 !important;
}
.stTabs [role="tab"]::after, .stTabs [role="tab"]::before {display: none !important;}
.stTabs [role="tab"] p {font-size: 0.88rem;}
.stTabs [role="tab"]:hover {color: #e6ecea; background: rgba(255,255,255,0.04);}
.stTabs [role="tab"][aria-selected="true"] {
  color: #f6e8c8 !important; background: linear-gradient(180deg, rgba(217,178,106,0.16), rgba(217,178,106,0.05));
  border-color: rgba(217,178,106,0.6) !important;
  box-shadow: 0 0 18px rgba(217,178,106,0.22), inset 0 0 10px rgba(217,178,106,0.08);
}
.stTabs [role="tabpanel"] {padding-top: 1.2rem;}

/* ---------- buttons ---------- */
.stButton > button, .stDownloadButton > button {
  border-radius: 12px; border: 1px solid rgba(217,178,106,0.45); color: #f0e2c2;
  background: linear-gradient(180deg, rgba(30,44,45,0.9), rgba(17,27,28,0.9));
  box-shadow: inset 0 1px 0 rgba(255,255,255,0.05);
}
.stButton > button:hover {border-color: #d9b26a; color: #fff3da; box-shadow: 0 0 16px rgba(217,178,106,0.25);}
.stButton > button[kind="primary"], [data-testid="stBaseButton-primary"] {
  background: linear-gradient(180deg, rgba(217,178,106,0.30), rgba(217,178,106,0.10)) !important;
  border: 1px solid #d9b26a !important; color: #fff3da !important; box-shadow: 0 0 22px rgba(217,178,106,0.25);
}

/* ---------- sidebar ---------- */
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(14,23,24,0.97), rgba(9,15,16,0.98));
  border-right: 1px solid rgba(255,255,255,0.06);
}
[data-testid="stSidebar"] h2 {font-size: 1.02rem !important; color: #d9b26a; text-transform: uppercase; letter-spacing: .08em;}
[data-testid="stFileUploaderDropzone"] {border-radius: 16px; border: 1px dashed rgba(217,178,106,0.45); background: rgba(217,178,106,0.04);}
[data-testid="stAlert"] {border-radius: 16px;}
[data-testid="stMultiSelectTagsContainer"] > span > span {
  background: rgba(217,178,106,0.14) !important; border: 1px solid rgba(217,178,106,0.55); border-radius: 8px !important;}
[data-testid="stMultiSelectTagsContainer"] > span > span * {color: #f6e8c8 !important; fill: #f6e8c8 !important;}
.st-key-levers, [class*="st-key-panel_"] {
  background: linear-gradient(155deg, rgba(42,68,68,0.50) 0%, rgba(18,29,30,0.78) 70%);
  border: 1px solid rgba(255,255,255,0.075); border-radius: 20px; padding: 18px 18px 14px;
  box-shadow: 0 14px 34px rgba(0,0,0,0.38), inset 0 1px 0 rgba(255,255,255,0.05);
}
.st-key-levers h5 {color: #d9b26a; font-weight: 500 !important;}
[class*="st-key-panel_"] {height: 100%;}
.st-key-galaxy_chart, .st-key-galaxy_chart [data-testid="stPlotlyChart"] {
  background: radial-gradient(520px 420px at 12% 50%, rgba(98,80,200,0.16), transparent 65%),
              radial-gradient(700px 520px at 70% 50%, rgba(60,201,165,0.06), transparent 70%),
              linear-gradient(160deg, rgba(10,16,17,0.92), rgba(16,26,27,0.92)) !important;
  border-radius: 22px;
}
.legend-row {color:#8ea3a1; font-size:.8rem; margin: 6px 4px 18px;}
.seg-title {font-size: 1.6rem; color:#f2f6f5; margin: 6px 0 12px; line-height:1.2;}
.tiles {display:grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-top: 12px;}
.tile {border-radius: 14px; padding: 10px 12px; background: rgba(255,255,255,0.03); border:1px solid rgba(255,255,255,0.07);}
.tv {font-size: 1.25rem; color:#f2f6f5;}
.tl {font-size: .78rem; color:#8ea3a1;}
.focus {margin-top: 12px; border-radius: 14px; padding: 12px 14px; background: rgba(255,255,255,0.03);
  border:1px solid rgba(255,255,255,0.07); color:#c9d6d4; font-size:.9rem;}
.focus ul {margin: 6px 0 6px 18px; padding:0;} .focus li {margin: 2px 0; color:#a9bbb9;}
[data-testid="stButtonGroup"] button {border-radius: 12px !important;}

/* ---------- custom components ---------- */
.topbar {display:flex; align-items:center; justify-content:space-between; gap:16px; margin: 0 0 18px; flex-wrap: wrap;}
.brand {display:flex; align-items:center; gap:12px;}
.brand-name {font-size: 1.05rem; line-height: 1.15; color:#eef3f2;}
.brand-name b {color:#d9b26a; font-weight:600;}
.brand-name span {display:block; font-size: .82rem; color:#9fb2b0;}
.crumb {padding: 9px 18px; border-radius: 14px; color:#c9d6d4; font-size: .88rem;
  background: rgba(20,32,33,0.75); border: 1px solid rgba(255,255,255,0.12);
  box-shadow: inset 0 0 0 1px rgba(255,255,255,0.02), 0 8px 22px rgba(0,0,0,0.3);}
.hero {display:grid; grid-template-columns: 1.15fr 1fr; gap: 18px; padding: 22px 24px; margin-bottom: 18px;}
@media (max-width: 900px) {.hero {grid-template-columns: 1fr;}}
.eyebrow {color:#d9b26a; font-size:.95rem; display:flex; gap:8px; align-items:center;}
.hero-title {font-size: 1.85rem; line-height:1.25; color:#f2f6f5; margin: 10px 0 14px; font-weight: 400;}
.hero-title em {font-style: normal; color:#f3dfb4;}
.status-box {border:1px solid rgba(255,255,255,0.08); border-radius:14px; padding: 10px 14px; color:#9fb2b0; font-size:.88rem;}
.status-box b {color:#e6ecea; font-weight:500;}
.chip {display:inline-block; padding: 2px 10px; border-radius: 8px; font-size: .78rem; margin-right: 8px;
  color:#bff3e3; background: rgba(60,201,165,0.12); border: 1px solid rgba(60,201,165,0.45);}
.chip.gold {color:#f6e8c8; background: rgba(217,178,106,0.12); border-color: rgba(217,178,106,0.55);}
.chip.red {color:#ffd2d2; background: rgba(235,98,99,0.12); border-color: rgba(235,98,99,0.5);}
.gauge {border-radius: 18px; padding: 18px 20px; position: relative; overflow: hidden;
  background: radial-gradient(400px 180px at 0% 100%, rgba(235,98,99,0.10), transparent 70%),
              linear-gradient(160deg, rgba(10,16,17,0.9), rgba(22,34,35,0.85));
  border: 1px solid rgba(255,255,255,0.07);}
.gauge-head {display:flex; justify-content:space-between; align-items:center; color:#f3dfb4; font-size: 1.05rem;}
.gauge-row {display:flex; align-items:flex-end; justify-content:space-between; gap: 12px; margin-top: 8px;}
.gauge-big {font-size: 3rem; line-height: 1; color:#f6f9f8; font-weight: 300;}
.gauge-sub {font-size: .85rem; color:#8ea3a1; margin-left: 10px;}
.gauge-sub .up {color:#3cc9a5;} .gauge-sub .down {color:#eb6263;}
.feature {padding: 20px 22px; height: 100%;}
.feature h4 {margin: 8px 0 6px; font-size: 1.1rem;}
.feature p {color:#9fb2b0; font-size: .92rem; margin:0;}
.feature .num {color:#d9b26a; font-size: .85rem; letter-spacing:.1em;}
.orb {width: 150px; height: 150px; border-radius: 50%; margin: 6px auto 0;
  background: radial-gradient(circle at 35% 30%, #e9dcff 0%, #a98bf0 22%, #5b45b8 50%, #1a1640 78%);
  box-shadow: 0 0 0 10px rgba(90,70,180,0.10), 0 0 0 26px rgba(60,201,165,0.05), 0 0 80px rgba(152,135,239,0.45);}
.landing {display:grid; grid-template-columns: 1.6fr 1fr; gap: 24px; align-items:center; padding: 30px 32px; margin-bottom: 18px;}
@media (max-width: 900px) {.landing {grid-template-columns: 1fr;}}
.landing h1 {font-size: 2.3rem; margin: 6px 0 10px; font-weight: 300 !important;}
.landing p {color:#a9bbb9; font-size: 1rem;}
</style>""", unsafe_allow_html=True)

PRIVACY = ("🔒 **Public classroom app — do not upload confidential or personal data.** Files are processed "
           "in memory for your session only; they are not saved, shared with other users or sent anywhere.")

LOGO_SVG = """<svg width="40" height="40" viewBox="0 0 40 40" fill="none" aria-hidden="true">
<path d="M14 4h12v6h6a4 4 0 0 1 4 4v12h-6v6a4 4 0 0 1-4 4H14v-6H8a4 4 0 0 1-4-4V14h6V8a4 4 0 0 1 4-4z"
 stroke="#d9b26a" stroke-width="2.2" fill="none"/>
<path d="M20 12l2.2 5.8L28 20l-5.8 2.2L20 28l-2.2-5.8L12 20l5.8-2.2z" fill="#f3dfb4"/></svg>"""


def topbar(crumb: str | None = None):
    """Brand bar with an optional breadcrumb pill (text is HTML-escaped)."""
    pill = f'<div class="crumb">{html.escape(crumb)}</div>' if crumb else ""
    st.markdown(f'<div class="topbar"><div class="brand">{LOGO_SVG}<div class="brand-name"><b>Profit</b> '
                f'Intelligence<span>Decision Support Platform</span></div></div>{pill}</div>',
                unsafe_allow_html=True)


def style(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(
        height=height, margin=dict(l=18, r=22, t=64 if title else 28, b=18), barcornerradius=4,
        title=dict(text=title, font=dict(size=15, color=INK, family=FONT), x=0.02, y=0.97) if title else None,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=INK_2, size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(color=INK_2)),
        hoverlabel=dict(font_size=13, bgcolor="#132022", bordercolor=GOLD, font=dict(color=INK, family=FONT)),
        bargap=0.28)
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="rgba(255,255,255,0.12)", tickfont=dict(color=INK_2),
                     title_font=dict(color=INK_2), automargin=True)
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.06)", zeroline=True, zerolinecolor="rgba(255,255,255,0.22)",
                     tickfont=dict(color=INK_2), title_font=dict(color=INK_2), automargin=True)
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", theme=None, config={"displaylogo": False})


def lakh(v):
    return np.asarray(v, dtype=float) / 1e5


def memo(name, fn, *args):
    """Per-session memo for results that depend only on the uploaded data and filters.

    Stored in this browser session's own session_state (never a shared/global cache),
    and discarded whenever the data or filters change.
    """
    sig = st.session_state.get("_fsig")
    store = st.session_state.get("_memo")
    if store is None or store.get("__sig__") != sig:
        store = {"__sig__": sig}
        st.session_state["_memo"] = store
    key = (name, args)
    if key not in store:
        store[key] = fn(*args)
    return store[key]


# ---------------------------------------------------------------------------
# Session-scoped data handling
# ---------------------------------------------------------------------------
KEEP_KEYS = {"uploader", "merge_syn"}


def reset_session(keep=KEEP_KEYS):
    for k in list(st.session_state.keys()):
        if k not in keep:
            del st.session_state[k]


def load_upload():
    """Return (df, report) for this session's upload, or None after rendering guidance."""
    with st.sidebar:
        st.header("1 · Upload order data")
        up = st.file_uploader("Order data (CSV file, any file name)", type=["csv", "txt"], key="uploader",
                              help="Upload an order-level CSV. See 'Expected columns' on the start page.")
        st.info(PRIVACY)
        with st.expander("Cleaning options"):
            st.checkbox("Merge alternative city spellings (e.g. old and new names) when both occur", value=True,
                        key="merge_syn")

    if up is None:
        if "data_sig" in st.session_state:
            reset_session()
        landing_page()
        return None

    sig = (getattr(up, "file_id", None) or f"{up.name}:{up.size}", bool(st.session_state.get("merge_syn", True)))
    if st.session_state.get("data_sig") != sig:
        reset_session()
        st.session_state["data_sig"] = sig
        try:
            raw = an.read_csv_bytes(up.getvalue())
            df, rep = an.prepare(raw, merge_city_synonyms=sig[1])
            st.session_state["df"], st.session_state["report"] = df, rep
        except an.DataError as e:
            st.session_state["load_error"] = str(e)
        except Exception as e:  # unexpected parsing problem: show type only, never data
            st.session_state["load_error"] = (f"The file could not be processed ({type(e).__name__}). "
                                              "Please check that it is a valid order CSV.")
    if "load_error" in st.session_state:
        topbar("Upload check")
        st.error(f"**This file cannot be analysed.** {st.session_state['load_error']}")
        st.markdown("Upload a corrected file (it replaces this one), or remove it to see the expected format.")
        expected_columns_table()
        return None
    return st.session_state["df"], st.session_state["report"]


def expected_columns_table():
    rows = [{"Column": col, "Required": "Yes" if req else "Optional", "Meaning": desc}
            for col, desc, req in an.SCHEMA.values()]
    with st.expander("Expected columns", expanded=True):
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
        st.caption("Column names are matched ignoring upper/lower case, spaces and punctuation. "
                   "Optional columns unlock extra analyses (e.g. delivery delays, ratings, campaigns).")


def landing_page():
    topbar("Profitability decision support · waiting for data")
    st.markdown(
        '<div class="glass landing"><div>'
        '<div class="eyebrow">✦ Profitability Decision Support</div>'
        '<h1>Turn strong sales into strong profit</h1>'
        '<p>Sales are strong but profit is disappointing? This tool shows <b>what is driving profitability</b>, '
        '<b>where to intervene</b>, and <b>which actions could reach your profit target</b>.</p>'
        '</div><div><div class="orb"></div></div></div>', unsafe_allow_html=True)
    st.info("⬅️ **To begin, upload your order data (CSV) using the panel on the left.** "
            "Nothing is analysed until you upload a file.")
    cards = [("01", "Diagnose", "KPIs, profit bridge and profitability by campaign, product, category, channel, "
                                "city, discount depth and delivery performance."),
             ("02", "Simulate", "Change discount policy, returns, delivery and costs; compare scenarios with "
                                "today's results."),
             ("03", "Decide", "Goal-seek a profit or margin target and see interventions ranked by estimated "
                              "impact and effort.")]
    for col, (num, head, body) in zip(st.columns(3), cards):
        col.markdown(f'<div class="glass feature"><div class="num">{num}</div><h4>{head}</h4><p>{body}</p></div>',
                     unsafe_allow_html=True)
    st.write("")
    st.warning(PRIVACY)
    expected_columns_table()


# ---------------------------------------------------------------------------
# Filters
# ---------------------------------------------------------------------------
FILTER_DIMS = [("campaign", "Campaign"), ("category", "Category"), ("product", "Product"),
               ("channel", "Sales channel"), ("city", "City")]


def clear_filters():
    for k in list(st.session_state.keys()):
        if k.startswith("f_"):
            del st.session_state[k]


def apply_filters(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    active = []
    mask = pd.Series(True, index=df.index)
    with st.sidebar:
        st.header("2 · Focus on a segment")
        st.caption("Leave a box empty to include everything. Filters apply to every tab.")
        if "order_date" in df and df["order_date"].notna().any():
            dmin, dmax = df["order_date"].min().date(), df["order_date"].max().date()
            st.session_state.setdefault("f_date", (dmin, dmax))
            rng = st.date_input("Order date range", min_value=dmin, max_value=dmax, key="f_date",
                                format="YYYY-MM-DD")
            if isinstance(rng, (tuple, list)) and len(rng) >= 1:
                start, end = rng[0], (rng[1] if len(rng) > 1 else rng[0])
                if (start, end) != (dmin, dmax):
                    mask &= df["order_date"].between(pd.Timestamp(start), pd.Timestamp(end))
                    active.append(f"dates {start} to {end}")
        for col, label in FILTER_DIMS:
            if col not in df:
                continue
            base = df
            if col == "product" and st.session_state.get("f_category"):
                base = df[df["category"].isin(st.session_state["f_category"])]
            opts = sorted(base[col].dropna().unique().tolist())
            if f"f_{col}" in st.session_state:  # drop stale selections no longer offered
                st.session_state[f"f_{col}"] = [v for v in st.session_state[f"f_{col}"] if v in opts]
            sel = st.multiselect(label, opts, key=f"f_{col}", placeholder="All")
            if sel:
                mask &= df[col].isin(sel)
                active.append(f"{label.lower()}: {', '.join(map(str, sel[:4]))}{'…' if len(sel) > 4 else ''}")
        hi = float(np.ceil(df["discount_pct"].max()))
        if hi > 0:
            st.session_state.setdefault("f_disc", (0.0, hi))
            lo_, hi_ = st.slider("Discount range (%)", 0.0, hi, step=0.5, key="f_disc")
            if (lo_, hi_) != (0.0, hi):
                mask &= df["discount_pct"].between(lo_ - 1e-9, hi_ + 1e-9)
                active.append(f"discount {lo_:g}–{hi_:g}%")
        st.button("Reset filters", on_click=clear_filters, width="stretch")
    return df[mask], active


# ---------------------------------------------------------------------------
# Tab: Overview
# ---------------------------------------------------------------------------
def kpi_block(k: dict, ref: dict | None):
    def d(key, fmt, invert=False):
        if ref is None or key not in ref or key not in k or not np.isfinite(k[key]) or not np.isfinite(ref[key]):
            return None
        diff = k[key] - ref[key]
        return fmt(diff)

    pp = lambda x: f"{x * 100:+.1f} pp vs all"  # noqa: E731
    r1 = st.columns(5)
    r1[0].metric("Gross sales (list price)", an.inr(k["gross"]), help="Σ Gross_Sales = units × list price, before discounts.")
    r1[1].metric("Net sales (after discount)", an.inr(k["net_sales"]), help="Σ Net_Sales: ordered value after discounts, before returns.")
    r1[2].metric("Contribution profit", an.inr(k["profit"]),
                 help="Net sales − returned sales − product cost − delivery cost − return handling cost.")
    r1[3].metric("Profit margin", an.pct(k["margin"]), d("margin", pp),
                 help="Contribution profit ÷ net sales (after discount, before returns).")
    r1[4].metric("Orders", f"{k['orders']:,}", help="Order lines after data cleaning.")
    r2 = st.columns(5)
    r2[0].metric("Return rate", an.pct(k["return_rate"]), d("return_rate", pp), delta_color="inverse",
                 help="Returned orders ÷ all orders.")
    if "avg_rating" in k:
        r2[1].metric("Avg customer rating", f"{k['avg_rating']:.2f} / 5" if np.isfinite(k["avg_rating"]) else "n/a",
                     d("avg_rating", lambda x: f"{x:+.2f} vs all"),
                     help=f"Mean of ratings given; {an.pct(k['rating_coverage'], 0)} of orders were rated.")
    if "on_time_rate" in k:
        r2[2].metric("On-time delivery", an.pct(k["on_time_rate"]), d("on_time_rate", pp),
                     help="Orders delivered within the promised hours ÷ orders with delivery data.")
    r2[3].metric("Average discount", an.pct(k["discount_rate"]), d("discount_rate", pp), delta_color="inverse",
                 help="Total discount ÷ gross sales.")
    r2[4].metric("Loss-making orders", f"{k['loss_making_orders']:,}",
                 f"{k['loss_making_orders'] / k['orders'] * 100:.1f}% of orders", delta_color="off",
                 help="Orders with negative contribution profit (includes all returned orders).")


def bridge_chart(k: dict, title="Profit bridge: from list-price sales to contribution profit"):
    steps = an.profit_bridge(k)
    fig = go.Figure(go.Waterfall(
        x=[s[0] for s in steps], y=lakh([s[1] for s in steps]),
        measure=["absolute"] + ["relative"] * (len(steps) - 2) + ["total"],
        text=[an.inr(s[1]) for s in steps], textposition="outside",
        decreasing=dict(marker=dict(color=NEG)), increasing=dict(marker=dict(color=POS)),
        totals=dict(marker=dict(color=GOLD if k["profit"] >= 0 else RED)),
        connector=dict(line=dict(color="rgba(128,128,128,0.4)", width=1)),
        hovertemplate="%{x}: %{text}<extra></extra>"))
    fig.update_yaxes(title="₹ lakh")
    return style(fig, 420, title)


def dot_sparkline(values: np.ndarray, width: int = 300, height: int = 64) -> str:
    """Dotted column sparkline (inline SVG) - each column's dot count encodes the value."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)][-60:]
    if len(v) < 2:
        return ""
    lo, hi = v.min(), v.max()
    levels = np.round(1 + 9 * ((v - lo) / (hi - lo) if hi > lo else np.full(len(v), 0.5))).astype(int)
    step = width / len(v)
    r = max(1.1, min(2.0, step / 3))
    dots = []
    for i, n in enumerate(levels):
        x = i * step + step / 2
        color = GOLD if i == len(v) - 1 else ("#5c6f6e" if n < 6 else "#93a6a4")
        for j in range(n):
            dots.append(f'<circle cx="{x:.1f}" cy="{height - 3 - j * 6.2:.1f}" r="{r:.1f}" fill="{color}"/>')
    return (f'<svg width="100%" height="{height}" viewBox="0 0 {width} {height}" preserveAspectRatio="none" '
            f'role="img" aria-label="Profit margin trend">{"".join(dots)}</svg>')


def hero(f: pd.DataFrame, k: dict, ref: dict | None):
    """Headline panel (all values computed from the current selection)."""
    m = k["margin"]
    if not np.isfinite(m):
        return
    badge, cls = ("Strong", "") if m >= 0.20 else (("Moderate", "gold") if m >= 0.10 else ("Weak", "red"))
    leak = {"Discounts": k["discount"], "Returns (reversed sales + handling)": k["returned_sales"] + k["return_handling"],
            "Delivery cost": k["delivery"]}
    leak_name = max(leak, key=leak.get)
    period = "All orders in the file"
    trend = ""
    if "order_date" in f and f["order_date"].notna().sum() > 1:
        d = f[f["order_date"].notna()]
        period = f"Orders dated <b>{d['order_date'].min():%d %b %Y}</b> to <b>{d['order_date'].max():%d %b %Y}</b>"
        span = (d["order_date"].max() - d["order_date"].min()).days
        g = d.groupby(pd.Grouper(key="order_date", freq="W-MON" if span > 62 else "D"))[["profit", "net_sales"]].sum()
        g = g[g["net_sales"] > 0]
        trend = dot_sparkline((g["profit"] / g["net_sales"]).to_numpy())
    if ref is not None:
        dm = (m - ref["margin"]) * 100
        sub = f'<span class="{"up" if dm >= 0 else "down"}">{dm:+.1f} pp</span> vs all orders'
    else:
        sub = "on net sales"
    raw = f"""
<div class="glass hero">
  <div>
    <div class="eyebrow">✦ Profitability overview</div>
    <div class="hero-title">Contribution profit <em>{html.escape(an.inr(k['profit']))}</em><br>
      on {html.escape(an.inr(k['net_sales']))} net sales</div>
    <div class="status-box"><span class="chip">Active</span>{period} · <b>{k['orders']:,}</b> orders<br>
      Biggest controllable leakage: <b>{html.escape(leak_name)}</b>
      ({leak[leak_name] / k['gross'] * 100:.1f}% of gross sales)</div>
  </div>
  <div class="gauge">
    <div class="gauge-head"><span>Profit margin</span><span class="chip {cls}" title="Strong ≥ 20%, Moderate 10–20%,
      Weak &lt; 10% (margin on net sales)">{badge}</span></div>
    <div class="gauge-row">
      <div><span class="gauge-big">{m * 100:.1f}%</span><span class="gauge-sub">{sub}</span></div>
      <div style="flex:1; max-width:320px">{trend}</div>
    </div>
  </div>
</div>"""
    st.markdown(" ".join(line.strip() for line in raw.splitlines()), unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Profit constellation ("solar system" view)
# ---------------------------------------------------------------------------
GALAXY_DIMS = ["campaign", "category", "product", "channel", "city", "discount_band", "delay_band"]
DIM_ICON = {"campaign": "📣", "category": "🗂️", "product": "📦", "channel": "🛒", "city": "📍",
            "discount_band": "🏷️", "delay_band": "🚚"}
DIM_PLURAL = {"campaign": "Campaigns", "category": "Categories", "product": "Products", "channel": "Sales channels",
              "city": "Cities", "discount_band": "Discount bands", "delay_band": "Delivery-delay bands"}
AMBER = "#e9a23b"
MAX_FAN = 18


def margin_tier(m: float) -> tuple[str, str, int]:
    """(label, colour, bars) - colour is always paired with a text label and bar count."""
    if m is None or not np.isfinite(m):
        return "No data", GREY, 0
    if m >= 0.20:
        return "Strong", TEAL, 3
    if m >= 0.10:
        return "Moderate", GOLD, 2
    if m >= 0:
        return "Weak", AMBER, 1
    return "Loss-making", RED, 1


def _rgba(hex_color: str, a: float) -> str:
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def _rounded_rect(x0, y0, x1, y1, rx, ry):
    return (f"M {x0 + rx},{y0} L {x1 - rx},{y0} Q {x1},{y0} {x1},{y0 + ry} L {x1},{y1 - ry} Q {x1},{y1} {x1 - rx},{y1} "
            f"L {x0 + rx},{y1} Q {x0},{y1} {x0},{y1 - ry} L {x0},{y0 + ry} Q {x0},{y0} {x0 + rx},{y0} Z")


def galaxy_cards(f: pd.DataFrame) -> list[dict]:
    dims = {d: an.DIMENSIONS[d] for d in GALAXY_DIMS if d in f and f[d].notna().any()}
    ds = memo("galaxy_strength", lambda: an.driver_strength(f, dims))
    cards = []
    for _, r in ds.iterrows():
        cards.append({"dim": r["dim"], "label": r["Dimension"], "n": int(r["Segments"]),
                      "disp": float(r["Margin dispersion (pp)"]), "worst": str(r["Worst segment"]),
                      "worst_m": float(r["Worst margin"])})
    return cards[:7]


def galaxy_figure(k: dict, cards: list[dict], sel_dim: str, t: pd.DataFrame, sel_seg: str | None,
                  W: int = 800, H: int = 660) -> go.Figure:
    ux, uy = W / 100, H / 100  # pixels per axis unit (approximate; keeps rings round)
    ox, oy = 11.5, 50.0
    fig = go.Figure()
    rng = np.random.default_rng(11)  # decorative only (star field / particle ring)

    def deco(**kw):
        fig.add_trace(go.Scatter(hoverinfo="skip", showlegend=False, **kw))

    deco(x=rng.uniform(0, 100, 150), y=rng.uniform(0, 100, 150), mode="markers",
         marker=dict(size=rng.uniform(1, 2.6, 150), color="rgba(220,235,230,0.22)"))
    for size, a in ((900, 0.05), (640, 0.06), (420, 0.08)):  # orbit rings
        deco(x=[ox], y=[oy], mode="markers",
             marker=dict(size=size, color="rgba(0,0,0,0)", line=dict(color=f"rgba(170,205,195,{a})", width=1)))
    # glowing particle ring around the planet
    ang = rng.uniform(0, 2 * np.pi, 260)
    rad = rng.normal(76, 6, 260)
    deco(x=ox + rad * np.cos(ang) / ux, y=oy + rad * np.sin(ang) / uy, mode="markers",
         marker=dict(size=rng.uniform(1.5, 3.4, 260),
                     color=np.where(rng.random(260) < 0.5, "rgba(152,135,239,0.55)", "rgba(60,201,165,0.45)")))
    for size, a in ((210, 0.06), (165, 0.10), (130, 0.18)):  # glow
        deco(x=[ox], y=[oy], mode="markers", marker=dict(size=size, color=f"rgba(152,135,239,{a})", line=dict(width=0)))

    # --- connections planet -> dimension cards
    n = len(cards)
    gap = min(13.5, 72 / max(n - 1, 1))
    cx, cw, ch = 34.0, 15.0, 9.0
    ys = [50 + (n - 1) / 2 * gap - i * gap for i in range(n)]
    shapes, ann = [], []
    for c, cy in zip(cards, ys):
        sel = c["dim"] == sel_dim
        shapes.append(dict(type="path", layer="below",
                           path=f"M {ox + 52 / ux},{oy} C {ox + 14},{oy} {cx - cw / 2 - 6},{cy} {cx - cw / 2},{cy}",
                           line=dict(color=GOLD if sel else "rgba(170,200,192,0.35)", width=2 if sel else 1.2)))
    # --- fan from the selected card to its segments
    sel_y = next((cy for c, cy in zip(cards, ys) if c["dim"] == sel_dim), 50)
    fan = t.sort_values("net_sales", ascending=False).head(MAX_FAN).sort_values("margin", ascending=False)
    m = len(fan)
    # nodes evenly spaced in height along an elliptical arc (keeps labels from colliding)
    span = min(44.0, 3.2 * (m - 1)) if m > 1 else 0.0
    ny = np.linspace(50 + span, 50 - span, m) if m > 1 else np.array([50.0])
    nx = 57 + 12 * np.sqrt(np.clip(1 - ((ny - 50) / 47) ** 2, 0, 1))
    ay = np.linspace(97, 3, 120)
    deco(x=57 + 12 * np.sqrt(np.clip(1 - ((ay - 50) / 47) ** 2, 0, 1)), y=ay, mode="lines",
         line=dict(color="rgba(217,178,106,0.18)", width=1, shape="spline"))
    max_share = max(float(fan["net_sales"].max()), 1.0) if m else 1.0
    for (_, r), x1, y1 in zip(fan.iterrows(), nx, ny):
        _, col, _ = margin_tier(r["margin"])
        w = 0.8 + 3.2 * float(r["net_sales"]) / max_share
        shapes.append(dict(type="path", layer="below",
                           path=f"M {cx + cw / 2},{sel_y} C {cx + cw / 2 + 7},{sel_y} {x1 - 8},{y1} {x1},{y1}",
                           line=dict(color=_rgba(col, 0.75), width=w)))

    # --- dimension cards
    for c, cy in zip(cards, ys):
        sel = c["dim"] == sel_dim
        x0, x1, y0, y1 = cx - cw / 2, cx + cw / 2, cy - ch / 2, cy + ch / 2
        if sel:
            shapes.append(dict(type="path", path=_rounded_rect(x0 - 0.5, y0 - 0.8, x1 + 0.5, y1 + 0.8, 1.6, 2.2),
                               line=dict(color="rgba(217,178,106,0.25)", width=6), fillcolor="rgba(0,0,0,0)"))
        shapes.append(dict(type="path", path=_rounded_rect(x0, y0, x1, y1, 1.4, 2.0),
                           line=dict(color=GOLD if sel else "rgba(255,255,255,0.12)", width=1.6 if sel else 1),
                           fillcolor="rgba(217,178,106,0.10)" if sel else "rgba(22,35,36,0.92)"))
        ann.append(dict(x=x0 + 1.2, y=cy, xanchor="left", yanchor="middle", showarrow=False, align="left",
                        text=(f"{DIM_ICON.get(c['dim'], '◆')} <b style='font-size:19px;color:#f2f6f5'>{c['n']}</b><br>"
                              f"<span style='font-size:11px;color:{'#f3dfb4' if sel else INK_2}'>"
                              f"{DIM_PLURAL.get(c['dim'], c['label'])}</span>")))
    fig.add_trace(go.Scatter(
        x=[cx] * n, y=ys, mode="markers", showlegend=False,
        marker=dict(symbol="square", size=int(cw * ux * 0.95), color="rgba(0,0,0,0.01)"),
        customdata=[["dim", c["dim"]] for c in cards],
        text=[f"<b>{html.escape(c['label'])}</b>: {c['n']} segments<br>Margin spread {c['disp']:.1f} pp<br>"
              f"Weakest: {html.escape(c['worst'])} ({c['worst_m'] * 100:.1f}%)<br><i>Click to explore</i>"
              for c in cards],
        hovertemplate="%{text}<extra></extra>"))

    # --- segment nodes and labels
    if m:
        cols, sizes, hover = [], [], []
        for (_, r), x1, y1 in zip(fan.iterrows(), nx, ny):
            lab, col, bars = margin_tier(r["margin"])
            name = str(r[sel_dim])
            is_sel = name == sel_seg
            cols.append(col)
            sizes.append(16 if is_sel else 10)
            short = name if len(name) <= 20 else name[:19] + "…"
            ann.append(dict(
                x=x1 + 1.4, y=y1, xanchor="left", yanchor="middle", showarrow=False, align="left",
                text=(f"<span style='font-size:12.5px;color:{'#f6e8c8' if is_sel else INK}'>{html.escape(short)}</span><br>"
                      f"<span style='font-size:9.5px;color:{INK_2}'>MARGIN {r['margin'] * 100:.1f}%  </span>"
                      f"<span style='font-size:9px;color:{col}'>{'▮' * bars}</span>"
                      f"<span style='font-size:9px;color:#33403f'>{'▮' * (3 - bars)}</span>")))
            late = f"<br>Late deliveries {r['late_rate'] * 100:.1f}%" if "late_rate" in r and pd.notna(r.get("late_rate")) else ""
            hover.append(f"<b>{html.escape(name)}</b> · {lab}<br>Profit {an.inr(r['profit'])} · margin "
                         f"{r['margin'] * 100:.1f}%<br>Net sales {an.inr(r['net_sales'])} · {int(r['orders']):,} orders"
                         f"<br>Discount {r['discount_rate'] * 100:.1f}% · returns {r['return_rate'] * 100:.1f}%{late}"
                         f"<br><i>Click for details</i>")
        glow = [i for i, (_, r) in enumerate(fan.iterrows()) if str(r[sel_dim]) == sel_seg]
        if glow:
            deco(x=[nx[glow[0]]], y=[ny[glow[0]]], mode="markers",
                 marker=dict(size=34, color="rgba(217,178,106,0.18)", line=dict(width=0)))
        fig.add_trace(go.Scatter(
            x=nx, y=ny, mode="markers", showlegend=False,
            marker=dict(size=sizes, color="#f3dfb4", line=dict(color=cols, width=3)),
            customdata=[["seg", str(v)] for v in fan[sel_dim]], text=hover, hovertemplate="%{text}<extra></extra>"))
        if len(t) > m:
            ann.append(dict(x=57, y=1.5, showarrow=False, text=f"+{len(t) - m} smaller segments not shown",
                            font=dict(size=10, color=INK_2)))

    # --- the planet (core) and its labels
    fig.add_trace(go.Scatter(
        x=[ox], y=[oy], mode="markers", showlegend=False, customdata=[["orb", ""]],
        marker=dict(size=96, color="#24195e", gradient=dict(type="radial", color="#d9c9ff"),
                    line=dict(color="rgba(233,220,255,0.35)", width=1)),
        hovertemplate=(f"<b>All selected orders</b><br>Profit {an.inr(k['profit'])} · margin {an.pct(k['margin'])}"
                       f"<br>Net sales {an.inr(k['net_sales'])} · {k['orders']:,} orders<extra></extra>")))
    tl, tcol, tb = margin_tier(k["margin"])
    ann += [
        dict(x=ox, y=oy + 130 / uy, showarrow=False, align="center",
             text=f"<span style='font-size:13px;color:{INK}'><b>Contribution profit</b></span><br>"
                  f"<span style='font-size:13px;color:#f3dfb4'><b>{an.inr(k['profit'])}</b></span>"
                  f"<span style='font-size:12px;color:{INK_2}'> of {an.inr(k['net_sales'])}</span>"),
        dict(x=ox, y=oy - 118 / uy, showarrow=False, bgcolor="rgba(20,32,33,0.9)", bordercolor="rgba(255,255,255,0.25)",
             borderwidth=1, borderpad=3, font=dict(size=10, color=INK),
             text=f"MARGIN {k['margin'] * 100:.1f}%"),
        dict(x=ox, y=oy - 148 / uy, showarrow=False, font=dict(size=11),
             text=f"<span style='color:{tcol}'>{'▮' * tb}</span><span style='color:#33403f'>{'▮' * (3 - tb)}</span>"
                  f"<span style='color:{INK_2}'> {tl}</span>"),
    ]
    fig.update_layout(
        height=H, margin=dict(l=0, r=0, t=0, b=0), shapes=shapes, annotations=ann, showlegend=False,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", dragmode=False, hovermode="closest",
        font=dict(family=FONT, color=INK), hoverlabel=dict(bgcolor="#132022", bordercolor=GOLD,
                                                           font=dict(color=INK, family=FONT, size=12)),
        xaxis=dict(range=[0, 100], visible=False, fixedrange=True),
        yaxis=dict(range=[0, 100], visible=False, fixedrange=True))
    return fig


def _apply_galaxy_click():
    """Turn a click on the constellation into a dimension / segment selection (before widgets render)."""
    try:
        pts = st.session_state["galaxy_chart"]["selection"]["points"]
    except (KeyError, TypeError, AttributeError):
        return
    sig = repr(pts)
    if sig == st.session_state.get("_gal_sig"):
        return
    st.session_state["_gal_sig"] = sig
    if not pts:
        return
    cd = pts[0].get("customdata")
    if isinstance(cd, (list, tuple)) and len(cd) == 2:
        if cd[0] == "dim":
            st.session_state["gal_dim"] = cd[1]
            st.session_state.pop("gal_seg", None)
        elif cd[0] == "seg":
            st.session_state["gal_seg"] = cd[1]


def segment_focus(r: pd.Series, k: dict) -> tuple[str, list[str]]:
    """Rule-based reading of a segment versus the overall business (no causal claim)."""
    notes = []
    if r["discount_rate"] - k["discount_rate"] > 0.03:
        notes.append(f"Discounts are deeper than average ({an.pct(r['discount_rate'])} vs {an.pct(k['discount_rate'])}).")
    if r["return_rate"] - k["return_rate"] > 0.02:
        notes.append(f"Returns are above average ({an.pct(r['return_rate'])} vs {an.pct(k['return_rate'])}).")
    if "late_rate" in r and pd.notna(r["late_rate"]) and "late_rate" in k and r["late_rate"] - k["late_rate"] > 0.05:
        notes.append(f"Late deliveries are above average ({an.pct(r['late_rate'])} vs {an.pct(k['late_rate'])}).")
    if r["net_sales"] > 0 and r["cogs"] / r["net_sales"] - k["cogs"] / k["net_sales"] > 0.05:
        notes.append(f"Product cost takes {an.pct(r['cogs'] / r['net_sales'])} of net sales "
                     f"(vs {an.pct(k['cogs'] / k['net_sales'])} overall).")
    if r["margin"] < 0:
        head = "Stop the losses"
    elif notes:
        head = "Fix the leakage"
    elif r["margin"] >= k["margin"]:
        head = "Protect and grow"
        notes.append("Margin is at or above the overall level with no unusual leakage.")
    else:
        head = "Review the mix"
        notes.append("Margin is below average without a single dominant cause.")
    return head, notes[:3]


def galaxy_section(f: pd.DataFrame, k: dict):
    cards = galaxy_cards(f)
    if not cards:
        return
    _apply_galaxy_click()
    dims = [c["dim"] for c in cards]
    if st.session_state.get("gal_dim") not in dims:
        st.session_state["gal_dim"] = dims[0]
    labels = {c["dim"]: f"{DIM_ICON.get(c['dim'], '')} {c['label']}" for c in cards}
    st.markdown("<div class='eyebrow'>🪐 Profit constellation — the business at the centre, its segments in orbit</div>",
                unsafe_allow_html=True)
    sel_dim = st.segmented_control("Explore by", dims, format_func=labels.get, key="gal_dim",
                                   label_visibility="collapsed") or dims[0]
    t = memo(f"seg_{sel_dim}", lambda: an.segment_table(f, sel_dim))
    t = t[t["orders"] > 0].copy()
    t[sel_dim] = t[sel_dim].astype(str)
    names = t.sort_values("margin")[sel_dim].tolist()
    if st.session_state.get("gal_seg") not in names:
        st.session_state["gal_seg"] = names[0]  # default: weakest segment
    c1, c2 = st.columns([2.15, 1], gap="medium")
    with c2, st.container(key="panel_galaxy"):
        sel_seg = st.selectbox("Segment", names, key="gal_seg", label_visibility="collapsed")
        r = t[t[sel_dim] == sel_seg].iloc[0]
        lab, col, bars = margin_tier(r["margin"])
        dm = (r["margin"] - k["margin"]) * 100
        trend = ""
        if "order_date" in f and f["order_date"].notna().any():
            d = f[(f[sel_dim].astype(str) == sel_seg) & f["order_date"].notna()]
            if len(d) > 1:
                span = (d["order_date"].max() - d["order_date"].min()).days
                g = d.groupby(pd.Grouper(key="order_date", freq="W-MON" if span > 62 else "D"))[
                    ["profit", "net_sales"]].sum()
                g = g[g["net_sales"] > 0]
                trend = dot_sparkline((g["profit"] / g["net_sales"]).to_numpy(), width=260, height=48)
        head, notes = segment_focus(r, k)
        chip_cls = {"Strong": "", "Moderate": "gold"}.get(lab, "red")
        late = (f"<div class='tile'><div class='tv'>{an.pct(r['late_rate'])}</div><div class='tl'>Late deliveries</div></div>"
                if "late_rate" in r and pd.notna(r["late_rate"]) else "")
        rating = (f"<div class='tile'><div class='tv'>{r['avg_rating']:.2f}</div><div class='tl'>Avg rating</div></div>"
                  if "avg_rating" in r and pd.notna(r["avg_rating"]) else "")
        panel = f"""
<div class="seg-panel">
<div class="eyebrow">{DIM_ICON.get(sel_dim, '◆')} {html.escape(an.DIMENSIONS[sel_dim])}</div>
<div class="seg-title">{html.escape(sel_seg)}</div>
<div class="status-box"><span class="chip {chip_cls}">{lab}</span>{an.pct(r['net_sales_share'])} of net sales ·
<b>{int(r['orders']):,}</b> orders</div>
<div class="gauge" style="margin-top:12px">
<div class="gauge-head"><span>Profit margin</span><span class="chip {chip_cls}">{'▮' * bars}{'▯' * (3 - bars)}</span></div>
<div class="gauge-row"><div><span class="gauge-big" style="font-size:2.4rem">{r['margin'] * 100:.1f}%</span>
<span class="gauge-sub"><span class="{'up' if dm >= 0 else 'down'}">{dm:+.1f} pp</span> vs overall</span></div></div>
<div style="margin-top:6px">{trend}</div>
</div>
<div class="tiles">
<div class="tile"><div class="tv">{html.escape(an.inr(r['profit']))}</div><div class="tl">Contribution profit</div></div>
<div class="tile"><div class="tv">{html.escape(an.inr(r['net_sales']))}</div><div class="tl">Net sales</div></div>
<div class="tile"><div class="tv">{an.pct(r['return_rate'])}</div><div class="tl">Return rate</div></div>
<div class="tile"><div class="tv">{an.pct(r['discount_rate'])}</div><div class="tl">Average discount</div></div>
{late}{rating}
</div>
<div class="focus"><div class="eyebrow">✧ Analysis</div><b>{head}</b>
<ul>{''.join(f'<li>{html.escape(n_)}</li>' for n_ in notes)}</ul>
<span class="tl">Rule-based comparison with the overall business; an association, not proof of cause.</span></div>
</div>"""
        st.markdown(" ".join(line.strip() for line in panel.splitlines()), unsafe_allow_html=True)
    with c1:
        fig = galaxy_figure(k, cards, sel_dim, t, sel_seg)
        st.plotly_chart(fig, width="stretch", theme=None, key="galaxy_chart", on_select="rerun",
                        selection_mode="points", config={"displaylogo": False, "displayModeBar": False})
        st.markdown(
            f"<div class='legend-row'>Line colour = segment margin: "
            f"<span style='color:{TEAL}'>▮▮▮</span> Strong ≥ 20% · <span style='color:{GOLD}'>▮▮</span> Moderate 10–20% · "
            f"<span style='color:{AMBER}'>▮</span> Weak 0–10% · <span style='color:{RED}'>▮</span> Loss-making &lt; 0%. "
            f"Line thickness = share of net sales. Click a card or a planet-node to explore.</div>",
            unsafe_allow_html=True)


def tab_overview(f: pd.DataFrame, full: pd.DataFrame, filtered: bool):
    k = an.kpis(f)
    ref = an.kpis(full) if filtered else None
    hero(f, k, ref)
    galaxy_section(f, k)
    kpi_block(k, ref)
    st.caption("Profit margin denominator = **net sales (after discount, before returns)**. "
               f"Margin on revenue actually kept (after returns) is {an.pct(k['margin_on_revenue'])}.")
    c1, c2 = st.columns([3, 2])
    with c1:
        show(bridge_chart(k))
    with c2:
        dims = {d: l for d, l in an.available_dimensions(f).items() if d != "return_reason"}
        ds = memo("driver_strength", lambda: an.driver_strength(f, dims))
        if len(ds):
            ds = ds.sort_values("Margin dispersion (pp)")
            fig = go.Figure(go.Bar(
                x=ds["Margin dispersion (pp)"], y=ds["Dimension"], orientation="h", marker_color=GOLD,
                customdata=np.stack([ds["Worst segment"], ds["Worst margin"] * 100, ds["Best segment"],
                                     ds["Best margin"] * 100], axis=1),
                hovertemplate="%{y}: %{x:.1f} pp<br>Worst: %{customdata[0]} (%{customdata[1]:.1f}%)"
                              "<br>Best: %{customdata[2]} (%{customdata[3]:.1f}%)<extra></extra>"))
            fig.update_xaxes(title="Avg. gap from overall margin (percentage points)")
            show(style(fig, 420, "Which dimensions drive margin differences?"))
            st.caption("Longer bar = segments of this dimension differ more in profit margin "
                       "(net-sales-weighted average gap from the overall margin). An association, not proof of cause.")
    if "order_date" in f and f["order_date"].notna().sum() > 1:
        dated = f[f["order_date"].notna()]
        span = (dated["order_date"].max() - dated["order_date"].min()).days
        freq, lab = ("W-MON", "week") if span > 62 else ("D", "day")
        g = dated.groupby(pd.Grouper(key="order_date", freq=freq)).agg(
            net_sales=("net_sales", "sum"), profit=("profit", "sum"), orders=("units", "size"),
            returns=("returned", "sum")).reset_index()
        g = g[g["orders"] > 0]
        g["margin"] = g["profit"] / g["net_sales"]
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=g["order_date"], y=lakh(g["net_sales"]), name="Net sales",
                                     line=dict(color=GOLD, width=2), hovertemplate="%{x|%d %b %Y}: ₹%{y:.2f} L"))
            fig.add_trace(go.Scatter(x=g["order_date"], y=lakh(g["profit"]), name="Contribution profit",
                                     line=dict(color=VIOLET, width=2, dash="dot"), hovertemplate="%{x|%d %b %Y}: ₹%{y:.2f} L"))
            fig.update_yaxes(title="₹ lakh")
            fig.update_layout(hovermode="x unified")
            show(style(fig, 340, f"Net sales and profit per {lab}"))
        with c2:
            fig = go.Figure(go.Scatter(x=g["order_date"], y=g["margin"] * 100, name="Margin",
                                       line=dict(color=TEAL, width=2),
                                       hovertemplate="%{x|%d %b %Y}: %{y:.1f}%<extra></extra>"))
            fig.add_hline(y=k["margin"] * 100, line_dash="dot", line_color=GREY,
                          annotation_text=f"Period average {k['margin'] * 100:.1f}%",
                          annotation_position="top left", annotation_font_color=INK_2)
            fig.update_yaxes(title="Profit margin (%)")
            show(style(fig, 340, f"Profit margin per {lab}"))


# ---------------------------------------------------------------------------
# Tab: Profit drivers
# ---------------------------------------------------------------------------
def fmt_segment_table(t: pd.DataFrame, dim: str, label: str):
    cols = {dim: label, "orders": "Orders", "net_sales": "Net sales (₹)", "profit": "Profit (₹)",
            "margin": "Margin %", "discount_rate": "Discount %", "return_rate": "Return %",
            "profit_per_order": "Profit / order (₹)", "profit_share": "Share of profit %"}
    if "late_rate" in t:
        cols["late_rate"] = "Late delivery %"
    if "avg_rating" in t:
        cols["avg_rating"] = "Avg rating"
    out = t[list(cols)].rename(columns=cols).copy()
    out[label] = out[label].astype(str)
    for c in ["Margin %", "Discount %", "Return %", "Share of profit %", "Late delivery %"]:
        if c in out:
            out[c] = out[c] * 100
    cfg = {c: st.column_config.NumberColumn(format="%.1f%%") for c in
           ["Margin %", "Discount %", "Return %", "Share of profit %", "Late delivery %"]}
    cfg.update({c: st.column_config.NumberColumn(format="localized") for c in
                ["Net sales (₹)", "Profit (₹)", "Profit / order (₹)", "Orders"]})
    cfg["Avg rating"] = st.column_config.NumberColumn(format="%.2f")
    st.dataframe(out, hide_index=True, width="stretch", column_config=cfg)


ORDERED_DIMS = {"discount_band", "delay_band", "units_band", "daypart", "distance_band", "delivery_status"}


def segment_charts(f: pd.DataFrame, dim: str, label: str):
    t = an.segment_table(f, dim)
    t = t[t["orders"] > 0]
    if dim not in ORDERED_DIMS:  # ordered bands keep their natural order
        t = t.sort_values("profit")
    t[dim] = t[dim].astype(str)
    lim = float(np.nanmax(np.abs(t["margin"]))) if len(t) else 1.0
    c1, c2 = st.columns(2)
    with c1:
        fig = go.Figure(go.Bar(
            y=t[dim], x=lakh(t["profit"]), orientation="h",
            marker=dict(color=t["margin"] * 100, colorscale=DIVERGING, cmin=-lim * 100, cmax=lim * 100, cmid=0,
                        colorbar=dict(title="Margin %", thickness=12)),
            customdata=np.stack([t["margin"] * 100, t["orders"], lakh(t["net_sales"])], axis=1),
            hovertemplate="<b>%{y}</b><br>Profit ₹%{x:.2f} L<br>Margin %{customdata[0]:.1f}%<br>"
                          "Net sales ₹%{customdata[2]:.2f} L<br>Orders %{customdata[1]:,}<extra></extra>"))
        fig.update_xaxes(title="Contribution profit (₹ lakh)")
        show(style(fig, max(320, 28 * len(t) + 120), f"Profit by {label.lower()} (colour = margin)"))
    with c2:
        comp = pd.DataFrame({
            "Discounts": t["discount"], "Returned sales reversed": t["returned_sales"], "Product cost": t["cogs"],
            "Delivery cost": t["delivery"], "Return handling": t["return_handling"],
            "Contribution profit": t["profit"]}).div(t["gross"].to_numpy(), axis=0) * 100
        fig = go.Figure()
        for name in comp.columns:
            fig.add_trace(go.Bar(y=t[dim], x=comp[name], name=name, orientation="h",
                                 marker=dict(color=COMPONENT_COLORS[name], line=dict(width=2, color=SURFACE)),
                                 hovertemplate=f"{name}: %{{x:.1f}}% of gross<extra>%{{y}}</extra>"))
        fig.update_xaxes(title="% of gross (list-price) sales")
        style(fig, max(360, 28 * len(t) + 170), "Where each segment's gross sales go")
        fig.update_layout(barmode="relative",
                          legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0))
        show(fig)
    fmt_segment_table(t, dim, label)


def tab_drivers(f: pd.DataFrame):
    dims = an.available_dimensions(f)
    dims.pop("return_reason", None)
    st.subheader("Profitability by segment")
    dim = st.selectbox("Analyse profitability by", list(dims), format_func=dims.get, key="drv_dim")
    segment_charts(f, dim, dims[dim])

    st.divider()
    st.subheader("Discount depth")
    t = an.segment_table(f, "discount_band")
    t = t[t["orders"] > 0]
    t["discount_band"] = t["discount_band"].astype(str)
    c1, c2, c3 = st.columns(3)
    with c1:
        fig = go.Figure(go.Bar(x=t["discount_band"], y=t["margin"] * 100,
                               marker_color=[POS if m >= 0 else NEG for m in t["margin"]],
                               hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
        fig.update_yaxes(title="Profit margin (%)")
        show(style(fig, 320, "Margin by discount band"))
    with c2:
        fig = go.Figure(go.Bar(x=t["discount_band"], y=t["return_rate"] * 100, marker_color=ORANGE,
                               hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
        fig.update_yaxes(title="Return rate (%)")
        show(style(fig, 320, "Return rate by discount band"))
    with c3:
        fig = go.Figure(go.Bar(x=t["discount_band"], y=t["orders"], marker_color=GREY,
                               hovertemplate="%{x}: %{y:,} orders<extra></extra>"))
        fig.update_yaxes(title="Orders")
        show(style(fig, 320, "Orders by discount band"))

    if "late" in f and f["delivery_known"].any():
        st.divider()
        st.subheader("Delivery performance and satisfaction")
        known = f[f["delivery_known"]]
        t = an.segment_table(known, "delay_band")
        t = t[t["orders"] > 0]
        t["delay_band"] = t["delay_band"].astype(str)
        c1, c2, c3 = st.columns(3)
        with c1:
            fig = go.Figure(go.Bar(x=t["delay_band"], y=t["return_rate"] * 100, marker_color=ORANGE,
                                   hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
            fig.update_yaxes(title="Return rate (%)")
            show(style(fig, 320, "Return rate by delivery delay"))
        with c2:
            if "avg_rating" in t:
                fig = go.Figure(go.Bar(x=t["delay_band"], y=t["avg_rating"], marker_color=VIOLET,
                                       hovertemplate="%{x}: %{y:.2f}<extra></extra>"))
                fig.update_yaxes(title="Average rating (1–5)", range=[0, 5])
                show(style(fig, 320, "Customer rating by delivery delay"))
        with c3:
            fig = go.Figure(go.Bar(x=t["delay_band"], y=t["margin"] * 100,
                                   marker_color=[POS if m >= 0 else NEG for m in t["margin"]],
                                   hovertemplate="%{x}: %{y:.1f}%<extra></extra>"))
            fig.update_yaxes(title="Profit margin (%)")
            show(style(fig, 320, "Margin by delivery delay"))

    if "return_reason" in f and f["returned"].any():
        st.divider()
        st.subheader("Returns")
        rr = f[f["returned"]].groupby("return_reason").agg(returns=("units", "size"), loss=("profit", "sum"),
                                                          lost_sales=("net_sales", "sum")).reset_index()
        rr["loss"] = -rr["loss"]
        rr = rr.sort_values("loss")
        c1, c2 = st.columns(2)
        with c1:
            fig = go.Figure(go.Bar(y=rr["return_reason"], x=lakh(rr["loss"]), orientation="h", marker_color=RED,
                                   customdata=rr["returns"],
                                   hovertemplate="%{y}: loss ₹%{x:.2f} L from %{customdata:,} returns<extra></extra>"))
            fig.update_xaxes(title="Net loss on returned orders (₹ lakh)")
            show(style(fig, 340, "Profit lost on returned orders, by reason"))
        with c2:
            if "category" in f:
                h = pd.crosstab(f.loc[f["returned"], "category"], f.loc[f["returned"], "return_reason"])
                share = h.div(f.groupby("category").size().reindex(h.index), axis=0) * 100
                fig = go.Figure(go.Heatmap(z=share.values, x=share.columns, y=share.index,
                                           colorscale=HEAT_SEQ,
                                           colorbar=dict(title="% of orders", thickness=12),
                                           hovertemplate="%{y} / %{x}: %{z:.1f}% of orders<extra></extra>"))
                show(style(fig, 340, "Return rate by category and reason"))
        st.caption("Loss on a returned order = reversed sale is lost, while product cost (not recovered in the "
                   "data), delivery and return handling are still paid.")

    st.divider()
    st.subheader("Cross-analysis")
    keys = list(dims)
    c1, c2, c3 = st.columns(3)
    rdim = c1.selectbox("Rows", keys, index=0, format_func=dims.get, key="hm_r")
    cdim = c2.selectbox("Columns", keys, index=min(1, len(keys) - 1), format_func=dims.get, key="hm_c")
    metrics = {"margin": "Profit margin %", "profit": "Profit (₹ lakh)", "return_rate": "Return rate %",
               "discount_rate": "Discount %"}
    if "late" in f:
        metrics["late_rate"] = "Late delivery %"
    if "rating" in f:
        metrics["avg_rating"] = "Avg rating"
    met = c3.selectbox("Measure", list(metrics), format_func=metrics.get, key="hm_m")
    if rdim == cdim:
        st.info("Choose two different dimensions.")
    else:
        t = an.segment_table(f, [rdim, cdim])
        t = t[t["orders"] > 0]
        z = t.pivot(index=rdim, columns=cdim, values=met)
        n = t.pivot(index=rdim, columns=cdim, values="orders")
        scale = 100 if met in ("margin", "return_rate", "discount_rate", "late_rate") else (
            1e-5 if met == "profit" else 1)
        zz = z.to_numpy(float) * scale
        diverging = met in ("margin", "profit")
        lim = np.nanmax(np.abs(zz)) if np.isfinite(zz).any() else 1
        fig = go.Figure(go.Heatmap(
            z=zz, x=[str(c) for c in z.columns], y=[str(i) for i in z.index], customdata=n.to_numpy(),
            colorscale=HEAT_DIV if diverging else HEAT_SEQ,
            zmid=0 if diverging else None, zmin=-lim if diverging else None, zmax=lim if diverging else None,
            texttemplate="%{z:.1f}", textfont=dict(color="#f2f6f5"), colorbar=dict(title=metrics[met], thickness=12),
            hovertemplate="%{y} × %{x}<br>" + metrics[met] + ": %{z:.2f}<br>Orders: %{customdata:,}<extra></extra>"))
        show(style(fig, max(340, 34 * len(z.index) + 140), f"{metrics[met]}: {dims[rdim]} × {dims[cdim]}"))
        st.caption("Cells with few orders are less reliable; hover to see the order count.")


# ---------------------------------------------------------------------------
# Tab: Insights
# ---------------------------------------------------------------------------
def tab_insights(f: pd.DataFrame):
    st.subheader("Management Insights")
    st.caption("Generated automatically from the data currently selected (filters apply). "
               "Figures are historical results, not forecasts.")
    for ins in memo("insights", lambda: an.generate_insights(f)):
        box = {"warning": st.warning, "info": st.info, "caution": st.caption, "success": st.success}[ins["kind"]]
        if ins["kind"] == "caution":
            st.markdown(f"**⚠️ {ins['title']}.** {ins['body']}")
        else:
            box(f"**{ins['title']}.** {ins['body']}")


# ---------------------------------------------------------------------------
# Scenario controls (shared by What-if, Goal seek and Priorities)
# ---------------------------------------------------------------------------
S_DEFAULTS = {"s_cap": 100.0, "s_cut": 0.0, "s_ret": 0.0, "s_late": 0.0, "s_cost": 0.0, "s_deliv": 0.0,
              "s_salv": 0.0, "s_vol": 1.0, "s_link": True}
LEVER_KEY = {"discount_cap_pct": "s_cap", "discount_cut_pp": "s_cut", "return_prevent_pct": "s_ret",
             "late_fix_pct": "s_late", "product_cost_cut_pct": "s_cost", "delivery_cost_cut_pct": "s_deliv",
             "salvage_pct": "s_salv"}


def reset_scenario():
    for k, v in S_DEFAULTS.items():
        st.session_state[k] = v
    for k in ("s_camp", "s_reasons", "s_cats"):
        st.session_state.pop(k, None)


def options(df, col):
    return sorted(df[col].dropna().astype(str).unique().tolist()) if col in df else []


def scenario_inputs(full: pd.DataFrame) -> tuple[an.Levers, an.Scope, an.Assumptions]:
    for k, v in S_DEFAULTS.items():
        st.session_state.setdefault(k, v)
    camps, reasons, cats = options(full, "campaign"), options(full, "return_reason"), options(full, "category")
    for key, opts in (("s_camp", camps), ("s_reasons", reasons), ("s_cats", cats)):
        st.session_state.setdefault(key, list(opts))
        st.session_state[key] = [v for v in st.session_state[key] if v in opts]

    st.markdown("##### 💸 Discount policy")
    st.slider("Maximum discount allowed (%)", 0.0, 100.0, step=0.1, key="s_cap",
              help="100 = no cap. Discounts above the cap are reduced to the cap.")
    st.slider("Reduce discounts by (percentage points)", 0.0, 30.0, step=0.1, key="s_cut",
              help="Applied to every discount in the campaigns selected below; never below 0%.")
    if camps:
        st.multiselect("…in these campaigns", camps, key="s_camp")
    st.markdown("##### ↩️ Returns")
    st.slider("Returns prevented (%)", 0.0, 100.0, step=0.1, key="s_ret",
              help="Share of returns with the selected reasons that are avoided.")
    if reasons:
        st.multiselect("…for these return reasons", reasons, key="s_reasons")
    st.slider("Product cost recovered on returned items (%)", 0.0, 100.0, step=0.1, key="s_salv",
              help="Restock, refurbish or liquidate returned goods. The data implies 0% today.")
    st.markdown("##### 🚚 Delivery")
    st.slider("Late deliveries made on time (%)", 0.0, 100.0, step=0.1, key="s_late")
    st.slider("Delivery cost reduction (%)", 0.0, 50.0, step=0.1, key="s_deliv")
    st.markdown("##### 🏭 Product cost")
    st.slider("Product (unit) cost reduction (%)", 0.0, 30.0, step=0.1, key="s_cost")
    if cats:
        st.multiselect("…for these categories", cats, key="s_cats")
    with st.expander("⚙️ Assumptions", expanded=False):
        st.number_input("Orders lost per percentage point of discount removed (%)", 0.0, 10.0, step=0.1,
                        key="s_vol", help="Demand response. 1.0 means removing 10 points of discount from an order "
                                          "loses 10% of such orders. Not estimated from the data — set it from "
                                          "experience or tests.")
        st.checkbox("Fixing late deliveries also prevents returns whose reason mentions late/delay", key="s_link")
    st.button("↺ Reset scenario to today", on_click=reset_scenario, width="stretch")

    lev = an.Levers(discount_cap_pct=float(st.session_state.s_cap), discount_cut_pp=float(st.session_state.s_cut),
                    return_prevent_pct=float(st.session_state.s_ret), late_fix_pct=float(st.session_state.s_late),
                    product_cost_cut_pct=float(st.session_state.s_cost),
                    delivery_cost_cut_pct=float(st.session_state.s_deliv), salvage_pct=float(st.session_state.s_salv))
    scope = an.Scope(cut_campaigns=tuple(st.session_state.s_camp) if camps else None,
                     return_reasons=tuple(st.session_state.s_reasons) if reasons else None,
                     cost_categories=tuple(st.session_state.s_cats) if cats else None)
    asm = an.Assumptions(volume_loss_per_pp=float(st.session_state.s_vol),
                         late_fix_prevents_late_returns=bool(st.session_state.s_link))
    return lev, scope, asm


COMPARE_ROWS = [("orders", "Orders (expected)", "n"), ("gross", "Gross sales", "inr"),
                ("discount", "Discounts", "inr"), ("net_sales", "Net sales", "inr"),
                ("returned_sales", "Returned sales reversed", "inr"), ("revenue", "Revenue kept", "inr"),
                ("cogs", "Product cost", "inr"), ("salvage", "Product cost recovered", "inr"),
                ("delivery", "Delivery cost", "inr"), ("return_handling", "Return handling", "inr"),
                ("profit", "Contribution profit", "inr"), ("margin", "Profit margin", "pct"),
                ("return_rate", "Return rate", "pct"), ("discount_rate", "Average discount", "pct"),
                ("on_time_rate", "On-time delivery", "pct")]


def fmt_val(v, kind, signed=False):
    if v is None or not np.isfinite(v):
        return "n/a"
    if kind == "inr":
        return an.inr(v, signed)
    if kind == "pct":
        return f"{v * 100:+.1f} pp" if signed else an.pct(v)
    return f"{v:+,.0f}" if signed else f"{v:,.0f}"


def comparison_table(cols: dict[str, dict]) -> pd.DataFrame:
    names = list(cols)
    base = cols[names[0]]
    rows = []
    for key, label, kind in COMPARE_ROWS:
        r = {"Measure": label}
        for nm in names:
            r[nm] = fmt_val(cols[nm].get(key), kind)
        if len(names) == 2:
            r["Change"] = fmt_val(cols[names[1]].get(key, np.nan) - base.get(key, np.nan), kind, signed=True)
        rows.append(r)
    return pd.DataFrame(rows)


def tab_whatif(f: pd.DataFrame, lev, scope, asm, controls_col, results_col):
    model = an.ScenarioModel(f, scope, asm)
    base = model.evaluate(an.Levers())
    scen, rows = model.standalone(lev)
    with results_col:
        if lev.is_baseline():
            st.info("All levers are at today's settings, so the scenario equals the actual (historical) results. "
                    "Move a slider on the left to create a scenario.")
        st.markdown("**Actual (historical) vs. scenario (hypothetical estimate)**")
        m = st.columns(4)
        m[0].metric("Contribution profit", an.inr(scen["profit"]), an.inr(scen["profit"] - base["profit"], True))
        m[1].metric("Profit margin", an.pct(scen["margin"]),
                    f"{(scen['margin'] - base['margin']) * 100:+.1f} pp" if np.isfinite(base["margin"]) else None)
        m[2].metric("Net sales", an.inr(scen["net_sales"]), an.inr(scen["net_sales"] - base["net_sales"], True))
        m[3].metric("Return rate", an.pct(scen["return_rate"]),
                    f"{(scen['return_rate'] - base['return_rate']) * 100:+.1f} pp", delta_color="inverse")
        c1, c2 = st.columns([3, 2])
        with c1:
            if rows:
                x = ["Actual profit"] + [r["Lever"] for r in rows] + ["Scenario profit"]
                y = [base["profit"]] + [r["Profit change"] for r in rows] + [scen["profit"]]
                fig = go.Figure(go.Waterfall(
                    x=x, y=lakh(y), measure=["absolute"] + ["relative"] * len(rows) + ["total"],
                    text=[an.inr(v, i not in (0, len(y) - 1)) for i, v in enumerate(y)], textposition="outside",
                    increasing=dict(marker=dict(color=POS)), decreasing=dict(marker=dict(color=NEG)),
                    totals=dict(marker=dict(color=GOLD)), connector=dict(line=dict(color=GREY, width=1)),
                    hovertemplate="%{x}: %{text}<extra></extra>"))
                fig.update_yaxes(title="₹ lakh")
                fig.update_xaxes(tickangle=-20)
                show(style(fig, 420, "What contributes to the change in profit"))
                st.caption("Each bar is the lever's effect on its own. 'Interaction' corrects for overlaps "
                           "(e.g. a prevented return on an order that is no longer placed), so the bars add up "
                           "exactly to the scenario total — no benefit is counted twice.")
        with c2:
            st.dataframe(comparison_table({"Actual": base, "Scenario": scen}), hide_index=True, width="stretch",
                         height=560)

        st.markdown("**Save and compare scenarios**")
        saved = st.session_state.setdefault("saved_scenarios", {})
        cc1, cc2, cc3 = st.columns([3, 1, 1])
        name = cc1.text_input("Scenario name", value=f"Scenario {len(saved) + 1}", key="scen_name",
                              label_visibility="collapsed", max_chars=40)
        if cc2.button("Save scenario", width="stretch"):
            nm = (name or "").strip()
            if not nm:
                st.warning("Please enter a scenario name.")
            elif len(saved) >= 6 and nm not in saved:
                st.warning("You can keep up to 6 saved scenarios. Clear them to save more.")
            else:
                saved[nm] = (lev, scope, asm)
                st.toast(f"Saved '{nm}'")
        if cc3.button("Clear saved", width="stretch"):
            saved.clear()
        if saved:
            cols = {"Actual": base}
            for nm, (l_, s_, a_) in saved.items():
                cols[nm] = an.ScenarioModel(f, s_, a_).evaluate(l_)
            st.dataframe(comparison_table(cols), hide_index=True, width="stretch")
            lv = pd.DataFrame({nm: {an.LEVERS[k][0]: v for k, v in asdict(l_).items()}
                               for nm, (l_, _, _) in saved.items()})
            with st.expander("Lever settings of saved scenarios"):
                st.dataframe(lv, width="stretch")
            st.caption("Saved scenarios are recalculated for the currently filtered data.")

        with st.expander("ℹ️ How the scenario is calculated (assumptions)", expanded=False):
            st.markdown(f"""
- **Starting point:** the actual historical orders in the current filter ({len(f):,} orders). With every lever
  at today's setting the model reproduces the actual results exactly.
- **All levers are applied together to each order**, so interactions are included and nothing is double counted.
- **Discounts:** a lower discount raises the order's net sales. Fewer such orders are expected:
  {asm.volume_loss_per_pp:.1f}% of affected orders are assumed lost per percentage point of discount removed
  (a demand assumption you set; it is *not* estimated from the data). Return behaviour is assumed unchanged.
- **Returns prevented:** the order is kept, so its net sales are earned and its return handling cost is avoided;
  product and delivery costs are unchanged.
- **Late deliveries fixed:** improves on-time delivery. It only affects profit through returns whose reason
  mentions late/delay{' (enabled)' if asm.late_fix_prevents_late_returns else ' (disabled)'}. No rating or
  repeat-purchase effect is assumed.
- **Cost recovery on returns:** recovers that share of product cost on items still returned.
- Results are **expected values from historical data, not guaranteed outcomes**. Historical associations
  (e.g. between discounts and returns) are not treated as causal.
""")


# ---------------------------------------------------------------------------
# Tab: Goal seek
# ---------------------------------------------------------------------------
GS_DEFAULTS = {"discount_cap_pct": 25.0, "discount_cut_pp": 10.0, "return_prevent_pct": 30.0, "late_fix_pct": 50.0,
               "product_cost_cut_pct": 5.0, "delivery_cost_cut_pct": 10.0, "salvage_pct": 25.0}
GS_MAX = {"discount_cap_pct": 100.0, "discount_cut_pp": 30.0, "return_prevent_pct": 100.0, "late_fix_pct": 100.0,
          "product_cost_cut_pct": 30.0, "delivery_cost_cut_pct": 50.0, "salvage_pct": 100.0}


def load_plan(plan: dict):
    for k, v in plan.items():
        st.session_state[LEVER_KEY[k]] = float(v)


def tab_goal(f: pd.DataFrame, scope, asm):
    model = an.ScenarioModel(f, scope, asm)
    base = model.evaluate(an.Levers())
    st.subheader("Goal seek: what would it take to reach a target?")
    st.caption("Uses the campaign / reason / category selections and assumptions from the What-if tab.")
    c1, c2 = st.columns([1, 2])
    with c1, st.container(key="panel_gs_target"):
        kind = st.radio("Target type", ["margin", "profit"], key="gs_kind", horizontal=True,
                        format_func={"margin": "Profit margin (%)", "profit": "Contribution profit (₹)"}.get)
        if kind == "margin":
            default = round((base["margin"] if np.isfinite(base["margin"]) else 0) * 100 + 5, 1)
            tgt = st.number_input("Target profit margin (%)", -99.0, 99.0, value=float(min(max(default, -99), 99)),
                                  step=0.5, key="gs_tm")
            target = tgt / 100
            st.caption(f"Actual margin: {an.pct(base['margin'])} on net sales.")
        else:
            default = float(round(max(base["profit"], 0) * 1.2 + 1, -3))
            target = st.number_input("Target contribution profit (₹)", value=default, step=100000.0,
                                     format="%.0f", key="gs_tp")
            st.caption(f"Actual profit: {an.inr(base['profit'])}.")
    with c2, st.container(key="panel_gs_levers"):
        st.markdown("**Levers management is willing to use, and their limits**")
        limits = {}
        g1, g2 = st.columns(2)
        for i, key in enumerate(an.GOAL_LEVERS):
            col = g1 if i % 2 == 0 else g2
            with col:
                use = st.checkbox(an.LEVERS[key][0], value=True, key=f"gs_use_{key}")
                if key == "discount_cap_pct":
                    lim = st.slider("Lowest acceptable discount cap (%)", 0.0, 100.0, GS_DEFAULTS[key], 0.5,
                                    key=f"gs_lim_{key}", disabled=not use)
                else:
                    lim = st.slider(f"Maximum ({an.LEVERS[key][1]})", 0.0, GS_MAX[key], GS_DEFAULTS[key], 0.5,
                                    key=f"gs_lim_{key}", disabled=not use)
                if use:
                    limits[key] = lim
    sig = (kind, round(float(target), 6), tuple(sorted(limits.items())), scope, asm, len(f), float(base["profit"]))
    run = st.button("🎯 Find a plan", type="primary", disabled=not limits)
    if not limits:
        st.warning("Select at least one lever.")
    if run:
        with st.spinner("Searching…"):
            st.session_state["gs_result"] = (sig, an.goal_seek(model, kind, float(target), limits))
    res = st.session_state.get("gs_result")
    if not res:
        return
    if res[0] != sig:
        st.info("Inputs or filters have changed since the last search — click **Find a plan** to update.")
        return
    r: an.GoalResult = res[1]
    tgt_txt = an.pct(r.target) if r.target_kind == "margin" else an.inr(r.target)
    if r.status == "invalid":
        st.error(r.message)
        return
    if r.status == "already_met":
        st.success(f"✅ Target {tgt_txt}: {r.message}")
        return
    if r.status == "found":
        st.success(f"✅ Target {tgt_txt}: {r.message}")
        plan = {k: getattr(r.plan, k) for k in limits}
        rows = []
        for k, v in plan.items():
            unchanged = (v >= 100 or v >= model.max_discount_pct) if k == "discount_cap_pct" else v == 0
            rows.append({"Lever": an.LEVERS[k][0],
                         "Required setting": "no change" if unchanged else f"{v:.1f} {an.LEVERS[k][1]}",
                         "Your limit": f"{limits[k]:.1f} {an.LEVERS[k][1]}"})
        c1, c2 = st.columns([1, 1])
        with c1:
            st.markdown("**Suggested combination (smallest changes found that reach the target)**")
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.button("Load this plan into the What-if tab", on_click=load_plan, args=(plan,))
        with c2:
            st.markdown("**Estimated result (hypothetical)**")
            st.dataframe(comparison_table({"Actual": r.baseline, "With plan": r.plan_totals}), hide_index=True,
                         width="stretch")
    elif r.status == "proven_unattainable":
        st.error(f"⛔ Target {tgt_txt}: **not achievable within these limits (proven).** {r.message}")
    else:
        st.warning(f"⚠️ Target {tgt_txt}: **no solution found (not proven impossible).** {r.message}")
    if r.status in ("proven_unattainable", "not_found") and r.best_found:
        b = r.best_found
        st.markdown(f"Best result found within limits: profit **{an.inr(b['profit'])}**, margin "
                    f"**{an.pct(b['margin'])}**.")
    if r.single_lever:
        st.markdown("**Could a single lever reach the target on its own (within its limit)?**")
        st.dataframe(pd.DataFrame([{
            "Lever": an.LEVERS[s["lever"]][0],
            "Alone?": "Yes" if s["reachable"] else "No",
            "Setting needed": f"{s['level']:.1f} {an.LEVERS[s['lever']][1]}" if s["reachable"] else "—",
            "Best margin alone": an.pct(s["best_margin"]), "Best profit alone": an.inr(s["best_profit"])}
            for s in r.single_lever]), hide_index=True, width="stretch")
    with st.expander("ℹ️ Method and how to read the result"):
        st.markdown("""
- The search uses the same order-level scenario model as the What-if tab (same assumptions, interactions included).
- It first finds the best combination within your limits (coordinate search), then scales all changes back towards
  today's settings and trims each lever to the smallest value that still meets the target.
- **Proven unattainable** means a mathematical upper bound — computed by optimising every order individually, which
  is more favourable than any real policy — is still below the target. No combination within the limits can reach it
  *under this model's assumptions*.
- **No solution found** means the search failed but the upper bound does not rule a solution out.
- A plan shows *one* feasible way to reach the target, not the only one, and its benefits are estimates, not guarantees.
""")


# ---------------------------------------------------------------------------
# Tab: Action priorities
# ---------------------------------------------------------------------------
REF_STEP = {"discount_cap_pct": 35.0, "discount_cut_pp": 5.0, "return_prevent_pct": 20.0, "late_fix_pct": 50.0,
            "product_cost_cut_pct": 3.0, "delivery_cost_cut_pct": 10.0, "salvage_pct": 25.0}
EFFORT_DEFAULT = {"discount_cap_pct": "Low", "discount_cut_pp": "Low", "return_prevent_pct": "Medium",
                  "late_fix_pct": "High", "product_cost_cut_pct": "Medium", "delivery_cost_cut_pct": "Medium",
                  "salvage_pct": "Medium"}
CONFIDENCE = {"discount_cap_pct": "Medium – depends on how customers react to smaller discounts",
              "discount_cut_pp": "Medium – depends on how customers react to smaller discounts",
              "return_prevent_pct": "Medium – depends on how many returns are truly avoidable",
              "late_fix_pct": "Low – profit effect limited to late-delivery returns",
              "product_cost_cut_pct": "High – direct arithmetic, if supplier terms are achieved",
              "delivery_cost_cut_pct": "High – direct arithmetic, if logistics savings are achieved",
              "salvage_pct": "Medium – depends on resale/refurbishment channels"}
ACTION_TEXT = {"discount_cap_pct": "Cap the deepest discounts", "discount_cut_pp": "Make campaign discounts shallower",
               "return_prevent_pct": "Reduce avoidable returns (size guides, quality checks, accurate listings)",
               "late_fix_pct": "Improve delivery reliability (esp. during campaigns)",
               "product_cost_cut_pct": "Renegotiate supplier prices / sourcing",
               "delivery_cost_cut_pct": "Cut delivery cost (routing, carrier mix, batching)",
               "salvage_pct": "Recover value from returned goods (restock, refurbish, liquidate)"}


def evidence(f: pd.DataFrame, key: str, step: float) -> str:
    k = an.kpis(f)
    if key == "discount_cap_pct":
        above = f[f["discount_pct"] > step]
        return (f"{len(above):,} orders ({len(above) / len(f) * 100:.0f}%) had discounts above {step:g}%; "
                f"their profit was {an.inr(above['profit'].sum())}.")
    if key == "discount_cut_pp":
        return f"Discounts consumed {an.pct(k['discount_rate'])} of gross sales ({an.inr(k['discount'])})."
    if key == "return_prevent_pct":
        return f"Returned orders lost {an.inr(k['loss_on_returns'])} ({an.pct(k['return_rate'])} of orders returned)."
    if key == "late_fix_pct":
        if "late_rate" not in k:
            return "No delivery-time data."
        lr = f[f["returned"] & f.get("return_reason", pd.Series("", index=f.index)).fillna("").astype(str)
               .str.contains(an.LATE_REASON)]
        return (f"{an.pct(k['late_rate'])} of orders were late; returns citing late delivery lost "
                f"{an.inr(-lr['profit'].sum())}.")
    if key == "product_cost_cut_pct":
        return f"Product cost is {an.pct(k['cogs'] / k['net_sales'])} of net sales ({an.inr(k['cogs'])})."
    if key == "delivery_cost_cut_pct":
        return f"Delivery cost is {an.pct(k['delivery'] / k['net_sales'])} of net sales ({an.inr(k['delivery'])})."
    if key == "salvage_pct":
        return f"Product cost written off on returned items: {an.inr(f.loc[f['returned'], 'cogs'].sum())}."
    return ""


def tab_priorities(f: pd.DataFrame, scope, asm):
    st.subheader("Which interventions should management prioritise?")
    st.caption("Each intervention is evaluated on its own at a reference step you can adjust, using the What-if "
               "selections and assumptions. Effort is your judgement; impact is estimated from the data.")
    model = an.ScenarioModel(f, scope, asm)
    base = model.evaluate(an.Levers())
    with st.expander("Adjust reference steps and effort ratings", expanded=False):
        cols = st.columns(2)
        steps, effort = {}, {}
        for i, key in enumerate(an.GOAL_LEVERS):
            with cols[i % 2]:
                lo, hi = (0.0, 100.0)
                steps[key] = st.number_input(f"{an.LEVERS[key][0]} ({an.LEVERS[key][1]})", lo, hi,
                                             REF_STEP[key], 0.5, key=f"pr_step_{key}")
                effort[key] = st.select_slider("Effort / difficulty", ["Low", "Medium", "High"],
                                               EFFORT_DEFAULT[key], key=f"pr_eff_{key}")
    rows = []
    for key in an.GOAL_LEVERS:
        lev = an.Levers(**{key: steps[key]})
        t = model.evaluate(lev)
        up = t["profit"] - base["profit"]
        w = {"Low": 1, "Medium": 2, "High": 3}[effort[key]]
        rows.append({"key": key, "Intervention": ACTION_TEXT[key],
                     "Reference step": (f"cap at {steps[key]:g}%" if key == "discount_cap_pct"
                                        else f"{steps[key]:g} {an.LEVERS[key][1]}"),
                     "Profit uplift": up, "Margin change (pp)": (t["margin"] - base["margin"]) * 100,
                     "Effort": effort[key], "Priority score": up / w if up > 0 else up,
                     "Confidence": CONFIDENCE[key], "Evidence from data": evidence(f, key, steps[key])})
    pr = pd.DataFrame(rows).sort_values("Priority score", ascending=False).reset_index(drop=True)
    pr.insert(0, "Rank", range(1, len(pr) + 1))
    combo = an.Levers(**steps)
    tot, parts = model.standalone(combo)
    inter = next((p["Profit change"] for p in parts if p["lever"] == "interaction"), 0.0)
    c1, c2 = st.columns([3, 2])
    with c1:
        d = pr.sort_values("Profit uplift")
        fig = go.Figure(go.Bar(y=d["Intervention"], x=lakh(d["Profit uplift"]), orientation="h",
                               marker_color=[POS if v >= 0 else NEG for v in d["Profit uplift"]],
                               customdata=d["Effort"],
                               hovertemplate="%{y}<br>Uplift ₹%{x:.2f} L<br>Effort: %{customdata}<extra></extra>"))
        fig.update_xaxes(title="Estimated profit uplift (₹ lakh), each on its own")
        show(style(fig, 400, "Estimated impact of each intervention"))
    with c2:
        st.metric("All interventions together (estimate)", an.inr(tot["profit"]),
                  an.inr(tot["profit"] - base["profit"], True))
        st.metric("Margin with all interventions", an.pct(tot["margin"]),
                  f"{(tot['margin'] - base['margin']) * 100:+.1f} pp")
        st.caption(f"Overlap between interventions: {an.inr(inter, True)} — the combined effect is not simply "
                   "the sum of the individual effects.")
        st.markdown("**Suggested sequence**")
        for _, r in pr[pr["Profit uplift"] > 0].head(4).iterrows():
            st.markdown(f"{r['Rank']}. **{r['Intervention']}** — {an.inr(r['Profit uplift'], True)} "
                        f"({r['Effort'].lower()} effort)")
    show_cols = ["Rank", "Intervention", "Reference step", "Profit uplift", "Margin change (pp)", "Effort",
                 "Confidence", "Evidence from data"]
    st.dataframe(pr[show_cols], hide_index=True, width="stretch", column_config={
        "Profit uplift": st.column_config.NumberColumn("Profit uplift (₹)", format="localized"),
        "Margin change (pp)": st.column_config.NumberColumn(format="%+.2f")})
    st.caption("Ranking = estimated uplift ÷ effort (Low 1, Medium 2, High 3). Estimates are hypothetical and rest on "
               "the stated assumptions; pilot interventions before scaling them.")

    # where to look first: loss-making / weakest segments
    dims = [d for d in ("campaign", "category", "product", "channel", "city") if d in f]
    if len(dims) >= 2:
        st.markdown("**Where to look first: weakest segment combinations**")

        def weakest():
            combos = []
            for i in range(len(dims)):
                for j in range(i + 1, len(dims)):
                    t = an.segment_table(f, [dims[i], dims[j]], min_orders=max(20, int(0.002 * len(f))))
                    for _, r in t.iterrows():
                        combos.append({"Segment": f"{an.DIMENSIONS[dims[i]]}: {r[dims[i]]} · "
                                                  f"{an.DIMENSIONS[dims[j]]}: {r[dims[j]]}",
                                       "Orders": int(r["orders"]), "Net sales": r["net_sales"],
                                       "Profit": r["profit"], "Margin %": r["margin"] * 100,
                                       "Return %": r["return_rate"] * 100, "Discount %": r["discount_rate"] * 100})
            return pd.DataFrame(combos)

        cdf = memo("weakest_combos", weakest)
        if len(cdf):
            cdf = cdf.sort_values("Profit").head(10)
            st.dataframe(cdf, hide_index=True, width="stretch", column_config={
                "Net sales": st.column_config.NumberColumn("Net sales (₹)", format="localized"),
                "Profit": st.column_config.NumberColumn("Profit (₹)", format="localized"),
                **{c: st.column_config.NumberColumn(format="%.1f%%") for c in ["Margin %", "Return %", "Discount %"]}})
            st.caption("Two-way segments with the lowest total profit (at least "
                       f"{max(20, int(0.002 * len(f)))} orders each).")


# ---------------------------------------------------------------------------
# Tab: Definitions & data quality
# ---------------------------------------------------------------------------
def tab_definitions(f: pd.DataFrame, rep: an.QualityReport):
    k = an.kpis(f)
    st.subheader("Financial measures and calculation logic")
    st.markdown("""
| Measure | Calculation |
|---|---|
| **Gross sales** | Σ `Gross_Sales_INR` (units × list price) |
| **Discounts** | Gross sales − Net sales (effective discount actually given) |
| **Net sales** | Σ `Net_Sales_INR` — ordered value after discounts, **before** returns |
| **Returned sales reversed** | Net sales of orders with `Returned = Yes` (refunded, so not earned) |
| **Revenue kept** | Net sales − returned sales reversed |
| **Product cost** | Σ `Units × Unit_Cost_INR` for **all** orders (returned items are assumed not recovered, consistent with the dataset) |
| **Delivery cost** | Σ `Delivery_Cost_INR` for all orders (paid whether or not the order is returned) |
| **Return handling** | Σ `Return_Handling_Cost_INR` |
| **Contribution profit** | Revenue kept − product cost − delivery cost − return handling |
| **Profit margin** | Contribution profit ÷ **Net sales** (after discount, before returns) |
| **Return rate** | Returned orders ÷ orders |
| **On-time delivery** | Orders with actual ≤ promised delivery hours ÷ orders with delivery data |
| **Avg rating** | Mean of `Customer_Rating` over orders that were rated (missing ratings are not imputed) |
""")
    st.markdown("**Reconciliation of the current selection** — each line is counted exactly once:")
    rec = pd.DataFrame([{"Line": n, "Amount": an.inr(v, True) if i else an.inr(v)}
                        for i, (n, v) in enumerate(an.profit_bridge(k))])
    st.dataframe(rec, hide_index=True, width="stretch")
    check = k["gross"] - k["discount"] - k["returned_sales"] - k["cogs"] - k["delivery"] - k["return_handling"]
    st.caption(f"Check: gross − discounts − returned sales − product cost − delivery − return handling = "
               f"{an.inr(check)}; contribution profit = {an.inr(k['profit'])}; difference "
               f"₹{abs(check - k['profit']):.2f}.")
    r = rep.reconciliation
    if r:
        msg = (f"The file's own `Contribution_Profit_INR` matches the app's calculation for "
               f"**{r['match_rate'] * 100:.2f}%** of {r['rows_compared']:,} rows (largest difference "
               f"₹{r['max_abs_diff']:,.2f}; totals {an.inr(r['app_total'])} vs {an.inr(r['file_total'])}).")
        (st.success if r["match_rate"] > 0.99 else st.warning)(msg + (
            "" if r["match_rate"] > 0.99 else " The file seems to define profit differently; the app uses the "
                                               "documented definition above."))
    st.subheader("Data quality (whole uploaded file)")
    st.markdown(f"Rows uploaded: **{rep.rows_in:,}** · rows analysed: **{rep.rows_out:,}** · "
                f"excluded: **{rep.rows_in - rep.rows_out:,}**. The original file is never modified.")
    if rep.issues:
        st.dataframe(pd.DataFrame(rep.issues), hide_index=True, width="stretch")
    else:
        st.success("No data-quality issues detected.")
    for n in rep.notes:
        st.markdown(f"- {n}")
    st.subheader("Key assumptions")
    st.markdown("""
- Each row is one order line; `Unit_Cost` is per unit (verified when the file's own profit column reconciles).
- Returned items are not resold (no cost recovery) in the historical figures; the What-if tab lets you test recovery.
- All findings are historical associations; they do not prove cause and effect.
- Scenario and goal-seek results are hypothetical estimates under the assumptions shown in those tabs.
""")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    loaded = load_upload()
    if loaded is None:
        return
    df, rep = loaded
    f, active = apply_filters(df)
    st.session_state["_fsig"] = (st.session_state.get("data_sig"),) + tuple(
        sorted((k, repr(v)) for k, v in st.session_state.items() if k.startswith("f_")))

    up = st.session_state.get("uploader")
    topbar(f"Profitability overview · {getattr(up, 'name', 'uploaded data')}")
    if f.empty:
        st.warning("**No orders match the selected filters.** Widen the filters or click *Reset filters* in the "
                   "sidebar.")
        return
    share = f["net_sales"].sum() / df["net_sales"].sum() if df["net_sales"].sum() else float("nan")
    st.caption(f"Analysing **{len(f):,}** of {len(df):,} orders ({an.pct(share)} of net sales)"
               + (f" · Filters: {'; '.join(active)}" if active else " · No filters applied") +
               " · All figures are computed from your uploaded file.")
    if len(f) < 30:
        st.warning("Fewer than 30 orders are selected — results may not be reliable.")

    tabs = st.tabs(["📈 Overview", "🔍 Profit drivers", "💡 Management Insights", "🧪 What-if scenarios",
                    "🎯 Goal seek", "✅ Action priorities", "📘 Definitions & data quality"])
    with tabs[0]:
        tab_overview(f, df, bool(active))
    with tabs[1]:
        tab_drivers(f)
    with tabs[2]:
        tab_insights(f)
    with tabs[3]:
        st.subheader("What-if scenarios")
        st.caption("Adjust the decision levers to estimate the effect on profitability. Scenario figures are "
                   "**hypothetical estimates**; 'Actual' figures are historical results for the current filter.")
        cl, cr = st.columns([1, 2.4], gap="large")
        with cl, st.container(key="levers"):
            lev, scope, asm = scenario_inputs(df)
        tab_whatif(f, lev, scope, asm, cl, cr)
    with tabs[4]:
        tab_goal(f, scope, asm)
    with tabs[5]:
        tab_priorities(f, scope, asm)
    with tabs[6]:
        tab_definitions(f, rep)


main()
