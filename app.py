"""Profitability Decision Support - Streamlit application.

Upload an e-commerce order CSV to diagnose what drives contribution profit,
test what-if scenarios, goal-seek a profit or margin target and prioritise
interventions. Uploaded data is processed in memory for the current browser
session only: it is never written to disk, cached across sessions, logged or
sent to any external service.
"""
from __future__ import annotations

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
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
GREY = "#9c9c9c"
DIVERGING = [[0.0, RED], [0.5, "#c8c8c8"], [1.0, BLUE]]  # negative <-> positive, grey at zero
COMPONENT_COLORS = {"Discounts": BLUE, "Returned sales reversed": ORANGE, "Product cost": AQUA,
                    "Delivery cost": YELLOW, "Return handling": MAGENTA, "Contribution profit": GREEN}

st.markdown("""<style>
div[data-testid="stMetricValue"] {font-size: 1.55rem;}
.small-note {font-size: 0.85rem; opacity: 0.8;}
</style>""", unsafe_allow_html=True)

PRIVACY = ("🔒 **Public classroom app — do not upload confidential or personal data.** Files are processed "
           "in memory for your session only; they are not saved, shared with other users or sent anywhere.")


def style(fig: go.Figure, height: int = 380, title: str | None = None) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50 if title else 20, b=10), barcornerradius=4,
                      title=dict(text=title, font=dict(size=15)) if title else None,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
                      hoverlabel=dict(font_size=13), bargap=0.25)
    fig.update_xaxes(showgrid=False, zeroline=False)
    fig.update_yaxes(gridcolor="rgba(128,128,128,0.18)", zeroline=True, zerolinecolor="rgba(128,128,128,0.45)")
    return fig


def show(fig):
    st.plotly_chart(fig, width="stretch", config={"displaylogo": False})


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
        st.title("📊 Profitability Decision Support")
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
    st.title("📊 Profitability Decision Support")
    st.markdown(
        "Sales are strong but profit is disappointing? This tool shows **what is driving profitability**, "
        "**where to intervene**, and **which actions could reach your profit target**.")
    st.info("⬅️ **To begin, upload your order data (CSV) using the panel on the left.** "
            "Nothing is analysed until you upload a file.")
    c1, c2, c3 = st.columns(3)
    c1.markdown("**1. Diagnose**  \nKPIs, profit bridge and profitability by campaign, product, category, "
                "channel, city, discount depth and delivery performance.")
    c2.markdown("**2. Simulate**  \nChange discount policy, returns, delivery and costs; compare scenarios "
                "with today's results.")
    c3.markdown("**3. Decide**  \nGoal-seek a profit or margin target and see interventions ranked by "
                "estimated impact and effort.")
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
        decreasing=dict(marker=dict(color=RED)), increasing=dict(marker=dict(color=BLUE)),
        totals=dict(marker=dict(color=GREEN if k["profit"] >= 0 else RED)),
        connector=dict(line=dict(color="rgba(128,128,128,0.4)", width=1)),
        hovertemplate="%{x}: %{text}<extra></extra>"))
    fig.update_yaxes(title="₹ lakh")
    return style(fig, 420, title)


def tab_overview(f: pd.DataFrame, full: pd.DataFrame, filtered: bool):
    k = an.kpis(f)
    ref = an.kpis(full) if filtered else None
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
                x=ds["Margin dispersion (pp)"], y=ds["Dimension"], orientation="h", marker_color=BLUE,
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
                                     line=dict(color=BLUE, width=2), hovertemplate="%{x|%d %b %Y}: ₹%{y:.2f} L"))
            fig.add_trace(go.Scatter(x=g["order_date"], y=lakh(g["profit"]), name="Contribution profit",
                                     line=dict(color=ORANGE, width=2), hovertemplate="%{x|%d %b %Y}: ₹%{y:.2f} L"))
            fig.update_yaxes(title="₹ lakh")
            fig.update_layout(hovermode="x unified")
            show(style(fig, 340, f"Net sales and profit per {lab}"))
        with c2:
            fig = go.Figure(go.Scatter(x=g["order_date"], y=g["margin"] * 100, name="Margin",
                                       line=dict(color=VIOLET, width=2),
                                       hovertemplate="%{x|%d %b %Y}: %{y:.1f}%<extra></extra>"))
            fig.add_hline(y=k["margin"] * 100, line_dash="dot", line_color=GREY,
                          annotation_text=f"Period average {k['margin'] * 100:.1f}%")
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
                                 marker=dict(color=COMPONENT_COLORS[name], line=dict(width=1, color="white")),
                                 hovertemplate=f"{name}: %{{x:.1f}}% of gross<extra>%{{y}}</extra>"))
        fig.update_layout(barmode="relative")
        fig.update_xaxes(title="% of gross (list-price) sales")
        show(style(fig, max(320, 28 * len(t) + 120), "Where each segment's gross sales go"))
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
                               marker_color=[BLUE if m >= 0 else RED for m in t["margin"]],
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
                                   marker_color=[BLUE if m >= 0 else RED for m in t["margin"]],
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
                                           colorscale=[[0, "#cce3fd"], [1, "#0e3d7e"]],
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
            colorscale=DIVERGING if diverging else [[0, "#cce3fd"], [1, "#0e3d7e"]],
            zmid=0 if diverging else None, zmin=-lim if diverging else None, zmax=lim if diverging else None,
            texttemplate="%{z:.1f}", colorbar=dict(title=metrics[met], thickness=12),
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
                    increasing=dict(marker=dict(color=BLUE)), decreasing=dict(marker=dict(color=RED)),
                    totals=dict(marker=dict(color=GREEN)), connector=dict(line=dict(color=GREY, width=1)),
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
    with c1:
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
    with c2:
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
                               marker_color=[BLUE if v >= 0 else RED for v in d["Profit uplift"]],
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

    st.title("📊 Profitability Decision Support")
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
        with cl:
            lev, scope, asm = scenario_inputs(df)
        tab_whatif(f, lev, scope, asm, cl, cr)
    with tabs[4]:
        tab_goal(f, scope, asm)
    with tabs[5]:
        tab_priorities(f, scope, asm)
    with tabs[6]:
        tab_definitions(f, rep)


main()
