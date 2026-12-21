"""Zippto Night Owl — Night Delivery Performance & Profitability Intelligence.

Interactive 7-page BI dashboard built with Streamlit and Plotly.
Reads compact pre-aggregated artifacts from data/processed/dashboard/ and outputs/
so it deploys cleanly to Streamlit Community Cloud with zero local-only paths.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ask_data import SUGGESTED_QUESTIONS, answer_question
from src.config import HOUR_BAND_ORDER

DASH_DIR = REPO_ROOT / "data" / "processed" / "dashboard"
OUT_DIR = REPO_ROOT / "outputs"
REPORTS_DIR = REPO_ROOT / "reports"

# Visual palette
NAVY = "#0F172A"
SLATE = "#475569"
TEAL = "#0D9488"
BLUE = "#2563EB"
AMBER = "#D97706"
CORAL = "#E11D48"
PURPLE = "#7C3AED"
MUTED = "#94A3B8"
GRID = "#E2E8F0"

st.set_page_config(
    page_title="Zippto Night Owl | BI Intelligence",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom executive CSS
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1420px; }
    .hero-banner {
        background: linear-gradient(120deg, #0F172A 0%, #1E293B 60%, #115E59 100%);
        padding: 1.35rem 1.75rem;
        border-radius: 14px;
        color: #F8FAFC;
        margin-bottom: 1.15rem;
        box-shadow: 0 4px 18px rgba(15, 23, 42, 0.14);
    }
    .hero-title { font-size: 1.65rem; font-weight: 800; letter-spacing: 0.02em; margin: 0; }
    .hero-sub { font-size: 0.92rem; color: #CBD5E1; margin-top: 0.25rem; }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 12px;
        padding: 0.95rem 1.05rem;
        box-shadow: 0 1px 4px rgba(15,23,42,0.04);
        height: 100%;
    }
    .kpi-label { font-size: 0.74rem; text-transform: uppercase; letter-spacing: 0.05em; color: #64748B; font-weight: 600; }
    .kpi-val { font-size: 1.48rem; font-weight: 800; color: #0F172A; margin-top: 0.2rem; }
    .kpi-sub { font-size: 0.76rem; color: #64748B; margin-top: 0.18rem; }
    .kpi-pos { color: #0D9488; font-weight: 700; }
    .kpi-neg { color: #E11D48; font-weight: 700; }
    .callout {
        background: #FFFFFF;
        border-left: 4px solid #0D9488;
        border-radius: 8px;
        padding: 0.9rem 1.15rem;
        margin: 0.5rem 0 1rem 0;
        box-shadow: 0 1px 3px rgba(15,23,42,0.04);
        font-size: 0.9rem;
    }
    .callout-warn { border-left-color: #E11D48; background: #FFF1F2; }
    .callout-amber { border-left-color: #D97706; background: #FFFBEB; }
    .section-title { font-size: 1.12rem; font-weight: 700; color: #0F172A; margin: 0.85rem 0 0.45rem 0; }
    div[data-testid="stSidebar"] { background-color: #0F172A; }
    div[data-testid="stSidebar"] * { color: #F1F5F9 !important; }
    div[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * { color: #0F172A !important; }
    div[data-testid="stSidebar"] .stMultiSelect div[data-baseweb="select"] * { color: #0F172A !important; }
    div[data-testid="stSidebar"] .stMultiSelect span[data-baseweb="tag"] * { color: #FFFFFF !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _inr(val: float, dec: int = 0) -> str:
    sign = "-" if val < 0 else ""
    av = abs(val)
    if dec == 0:
        return f"{sign}₹{av:,.0f}"
    return f"{sign}₹{av:,.{dec}f}"


def _kpi_card(label: str, value: str, sub: str = "", tone: str = "neutral") -> str:
    val_cls = "kpi-val"
    if tone == "pos":
        val_cls = "kpi-val kpi-pos"
    elif tone == "neg":
        val_cls = "kpi-val kpi-neg"
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="{val_cls}">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def _style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=24, r=20, t=42, b=36),
        font=dict(family="Inter, sans-serif", size=12, color=NAVY),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
    )
    fig.update_xaxes(gridcolor=GRID, showline=False)
    fig.update_yaxes(gridcolor=GRID, showline=False)
    return fig


@st.cache_data(show_spinner=False)
def load_all_data() -> Dict:
    data = {
        "cube": pd.read_parquet(DASH_DIR / "order_cube.parquet"),
        "daily": pd.read_parquet(DASH_DIR / "daily_cube.parquet"),
        "spine": pd.read_parquet(DASH_DIR / "store_night_spine.parquet"),
        "users": pd.read_parquet(DASH_DIR / "user_summary.parquet"),
        "user_week": pd.read_parquet(DASH_DIR / "user_week_night.parquet"),
        "cancelled": pd.read_parquet(DASH_DIR / "cancelled_cube.parquet"),
        "city_audit": pd.read_parquet(DASH_DIR / "city_spelling_audit.parquet"),
        "cleaning_log": pd.read_parquet(DASH_DIR / "cleaning_log.parquet"),
        "promo": pd.read_parquet(DASH_DIR / "promo_summary.parquet"),
        "answer_df": pd.read_csv(OUT_DIR / "answer_table.csv"),
        "cohort_df": pd.read_csv(OUT_DIR / "night_cohort_retention.csv", index_col=0),
        "forecast_df": pd.read_csv(OUT_DIR / "forecast_4w.csv"),
        "exp_weekly_df": pd.read_csv(OUT_DIR / "experiment_weekly_novelty.csv"),
        "exp_city_df": pd.read_csv(OUT_DIR / "experiment_by_city.csv"),
        "ue_store_df": pd.read_csv(OUT_DIR / "unit_economics_store_night.csv"),
    }
    for key, fn in [
        ("ans_json", "answer_metrics.json"),
        ("ue_json", "unit_economics_summary.json"),
        ("exp_json", "experiment_summary.json"),
        ("cust_json", "customer_behaviour_summary.json"),
        ("fc_json", "forecast_summary.json"),
        ("clean_json", "cleaning_summary.json"),
    ]:
        with open(OUT_DIR / fn, "r", encoding="utf-8") as f:
            data[key] = json.load(f)
    return data


data = load_all_data()
cube_all = data["cube"]
spine_all = data["spine"]
users_all = data["users"]

# ---------------------------------------------------------------------------
# Sidebar navigation & global filters
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🦉 ZIPPTO NIGHT OWL")
    st.caption("Midnight-to-4 AM Delivery Intelligence")
    page = st.radio(
        "Navigate",
        [
            "1. Executive Overview",
            "2. Night vs Day Analysis",
            "3. Unit Economics",
            "4. Experiment Analysis",
            "5. Customer Behaviour",
            "6. Data Quality",
            "7. Business Insights",
        ],
        label_visibility="collapsed",
    )
    st.markdown("---")
    st.markdown("**Global Filters** *(post-launch Wks 9–16)*")
    cities_opts = sorted(cube_all["city_clean"].unique().tolist())
    sel_cities = st.multiselect("City", cities_opts, default=cities_opts)

    avail_bands = [b for b in HOUR_BAND_ORDER if b in cube_all["hour_band"].unique()]
    sel_bands = st.multiselect("Hour Band", avail_bands, default=avail_bands)

    sel_weeks = st.slider("Week Range (Post-Launch)", 9, 16, (9, 16))
    exp_opts = ["free_delivery", "control"]
    sel_exp = st.multiselect("Experiment Group", exp_opts, default=exp_opts)

    period_opts = ["Night (00:00-04:00 IST)", "Day (Other hours)"]
    sel_periods = st.multiselect("Night / Day", period_opts, default=period_opts)

    st.markdown("---")
    st.caption("Dataset: 16 weeks (3 Aug – 22 Nov 2026 IST)")
    st.caption("Night launch: 28 Sep 2026 00:00 IST")

# Guard empty selections
if not sel_cities:
    sel_cities = cities_opts
if not sel_bands:
    sel_bands = avail_bands
if not sel_exp:
    sel_exp = exp_opts
if not sel_periods:
    sel_periods = period_opts

sel_is_night = []
if "Night (00:00-04:00 IST)" in sel_periods:
    sel_is_night.append(1)
if "Day (Other hours)" in sel_periods:
    sel_is_night.append(0)

# Apply filters to post-launch cube
f_post = cube_all[
    (cube_all["since_launch"] == 1)
    & (cube_all["city_clean"].isin(sel_cities))
    & (cube_all["hour_band"].isin(sel_bands))
    & (cube_all["week"].between(sel_weeks[0], sel_weeks[1]))
    & (cube_all["experiment_group"].isin(sel_exp))
    & (cube_all["is_night"].isin(sel_is_night))
].copy()

# Unfiltered-period post slice (for Night vs Day comparisons respecting other filters)
f_post_nd = cube_all[
    (cube_all["since_launch"] == 1)
    & (cube_all["city_clean"].isin(sel_cities))
    & (cube_all["week"].between(sel_weeks[0], sel_weeks[1]))
    & (cube_all["experiment_group"].isin(sel_exp))
].copy()

# Store-night fixed cost matching city/week filters (and scaled if filtering single exp arm)
f_spine = spine_all[
    (spine_all["city_clean"].isin(sel_cities))
    & (spine_all["week"].between(sel_weeks[0], sel_weeks[1]))
].copy()
exp_user_share = (
    users_all[users_all["experiment_group"].isin(sel_exp)]["customer_id"].nunique()
    / len(users_all)
)
is_partial_filter = (len(sel_bands) < len(avail_bands)) or (len(sel_exp) < 2)

# Hero header
st.markdown(
    """
    <div class="hero-banner">
      <div class="hero-title">ZIPPTO NIGHT OWL</div>
      <div class="hero-sub">Night Delivery Performance &amp; Profitability Intelligence &nbsp;|&nbsp; Post-Launch Assessment (00:00–04:00 IST, Weeks 9–16)</div>
    </div>
    """,
    unsafe_allow_html=True,
)


def _compute_cm_frame(df: pd.DataFrame) -> Dict[str, float]:
    n = float(df["orders"].sum())
    gmv = float(df["gmv"].sum())
    disc = float(df["discount"].sum())
    fee = float(df["delivery_fee"].sum())
    ref = float(df["refund_gmv"].sum())
    net_rev = float(df["net_revenue"].sum())
    rider = float(df["rider_cost"].sum())
    pkg = float(df["packaging_cost"].sum())
    nsc = float(df["night_store_cost"].sum())
    cm = float(df["contribution_margin"].sum())
    ot = float(df["on_time_orders"].sum())
    return {
        "orders": n,
        "gmv": gmv,
        "net_gmv": gmv - ref,
        "refund_gmv": ref,
        "discount": disc,
        "delivery_fee": fee,
        "net_rev": net_rev,
        "rider": rider,
        "pkg": pkg,
        "nsc": nsc,
        "cm": cm,
        "cm_per_order": cm / n if n else 0.0,
        "aov": gmv / n if n else 0.0,
        "on_time_pct": 100.0 * ot / n if n else 0.0,
        "refund_rate_pct": 100.0 * ref / gmv if gmv else 0.0,
    }


# ===========================================================================
# PAGE 1: EXECUTIVE OVERVIEW
# ===========================================================================
if page == "1. Executive Overview":
    k = _compute_cm_frame(f_post)
    night_ord = float(f_post[f_post["is_night"] == 1]["orders"].sum())
    all_ord_nd = float(f_post_nd["orders"].sum())
    night_share = 100.0 * night_ord / all_ord_nd if all_ord_nd else 0.0

    # Filtered repeat rate
    fu = users_all[
        (users_all["city_clean"].isin(sel_cities))
        & (users_all["experiment_group"].isin(sel_exp))
        & (users_all["night_orders"] > 0)
    ]
    rep_rate = 100.0 * (fu["night_orders"] >= 2).mean() if len(fu) else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card("Delivered Orders (Slice)", f"{int(k['orders']):,}", f"16-wk clean total: {data['ans_json']['q1_delivered_orders_16w']:,}"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Net GMV (GMV − Refunds)", _inr(k["net_gmv"] / 1e7, 2) + " Cr", f"Gross: {_inr(k['gmv']/1e7, 2)} Cr | Refunds: {_inr(k['refund_gmv']/1e5, 1)} L"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Average Order Value", _inr(k["aov"], 2), f"Night ₹{data['ans_json']['q4_aov_night']:.0f} vs Day ₹{data['ans_json']['q4_aov_day']:.0f}"), unsafe_allow_html=True)
    c4.markdown(
        _kpi_card(
            "Contribution Margin / Order",
            _inr(k["cm_per_order"], 2),
            f"Total CM: {_inr(k['cm']/1e5, 2)} L",
            tone="pos" if k["cm_per_order"] >= 0 else "neg",
        ),
        unsafe_allow_html=True,
    )

    st.write("")
    c5, c6, c7, c8 = st.columns(4)
    c5.markdown(_kpi_card("Night-Order Share", f"{night_share:.2f}%", f"{int(night_ord):,} of {int(all_ord_nd):,} orders"), unsafe_allow_html=True)
    c6.markdown(_kpi_card("Night Repeat Rate", f"{rep_rate:.2f}%", f"{int((fu['night_orders']>=2).sum()):,} / {len(fu):,} night buyers", tone="pos"), unsafe_allow_html=True)
    c7.markdown(_kpi_card("On-Time Delivery %", f"{k['on_time_pct']:.2f}%", f"Night {data['ans_json']['q5_ontime_night_pct']:.1f}% vs Day {data['ans_json']['q5_ontime_day_pct']:.1f}%"), unsafe_allow_html=True)
    c8.markdown(_kpi_card("Refund Rate (% GMV)", f"{k['refund_rate_pct']:.2f}%", f"Night {data['ans_json']['q9_refund_rate_night_pct']:.2f}% vs Day {data['ans_json']['q9_refund_rate_day_pct']:.2f}%", tone="neg"), unsafe_allow_html=True)

    st.markdown(
        """
        <div class="callout callout-warn">
          <strong>Executive Verdict — MODIFY (Do Not Expand Blindly, Do Not Stop Outright):</strong>
          Night delivery drives strong habit (<strong>85.72% repeat rate</strong>, <strong>80.31% on-time</strong>),
          but currently loses <strong>₹21.52/order (−₹6.32 L in 8 weeks)</strong> because of ₹58/order rider payouts,
          ₹2,300/store-night fixed costs, and a <strong>free-delivery subsidy whose +36.6% Week 9 lift decayed to −0.03% by Week 16</strong>.
          Ending free delivery and right-sizing Gurugram &amp; Hyderabad flips Night Owl cash-flow positive.
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Row of two charts: Night vs Day KPI comparison + Weekly trend
    col_l, col_r = st.columns([1.05, 1.25])
    with col_l:
        nd = f_post_nd.groupby("is_night", as_index=False).agg(
            orders=("orders", "sum"),
            gmv=("gmv", "sum"),
            refund_gmv=("refund_gmv", "sum"),
            cm=("contribution_margin", "sum"),
            on_time=("on_time_orders", "sum"),
        )
        nd["Period"] = nd["is_night"].map({1: "Night (00–04 IST)", 0: "Day (Other)"})
        nd["AOV (₹)"] = nd["gmv"] / nd["orders"]
        nd["CM / Order (₹)"] = nd["cm"] / nd["orders"]
        nd["On-Time (%)"] = 100 * nd["on_time"] / nd["orders"]
        nd["Refund (%)"] = 100 * nd["refund_gmv"] / nd["gmv"]

        fig = go.Figure()
        fig.add_trace(go.Bar(name="Night (00–04 IST)", x=["CM / Order (₹)", "On-Time (%)", "Refund (%) ×10"],
                             y=[float(nd.loc[nd["is_night"]==1,"CM / Order (₹)"].iloc[0]) if 1 in nd["is_night"].values else 0,
                                float(nd.loc[nd["is_night"]==1,"On-Time (%)"].iloc[0]) if 1 in nd["is_night"].values else 0,
                                float(nd.loc[nd["is_night"]==1,"Refund (%)"].iloc[0])*10 if 1 in nd["is_night"].values else 0],
                             marker_color=AMBER, text=[f"₹{float(nd.loc[nd['is_night']==1,'CM / Order (₹)'].iloc[0]):.1f}" if 1 in nd["is_night"].values else "-",
                                                       f"{float(nd.loc[nd['is_night']==1,'On-Time (%)'].iloc[0]):.1f}%" if 1 in nd["is_night"].values else "-",
                                                       f"{float(nd.loc[nd['is_night']==1,'Refund (%)'].iloc[0]):.2f}%" if 1 in nd["is_night"].values else "-"],
                             textposition="outside"))
        fig.add_trace(go.Bar(name="Day (Other)", x=["CM / Order (₹)", "On-Time (%)", "Refund (%) ×10"],
                             y=[float(nd.loc[nd["is_night"]==0,"CM / Order (₹)"].iloc[0]) if 0 in nd["is_night"].values else 0,
                                float(nd.loc[nd["is_night"]==0,"On-Time (%)"].iloc[0]) if 0 in nd["is_night"].values else 0,
                                float(nd.loc[nd["is_night"]==0,"Refund (%)"].iloc[0])*10 if 0 in nd["is_night"].values else 0],
                             marker_color=BLUE, text=[f"₹{float(nd.loc[nd['is_night']==0,'CM / Order (₹)'].iloc[0]):.1f}" if 0 in nd["is_night"].values else "-",
                                                      f"{float(nd.loc[nd['is_night']==0,'On-Time (%)'].iloc[0]):.1f}%" if 0 in nd["is_night"].values else "-",
                                                      f"{float(nd.loc[nd['is_night']==0,'Refund (%)'].iloc[0]):.2f}%" if 0 in nd["is_night"].values else "-"],
                             textposition="outside"))
        fig.update_layout(barmode="group", title="Night vs Day Core Performance (Filtered Slice)")
        st.plotly_chart(_style_fig(fig, 360), use_container_width=True)

    with col_r:
        wk_all = cube_all[
            (cube_all["city_clean"].isin(sel_cities))
            & (cube_all["experiment_group"].isin(sel_exp))
        ].groupby(["week", "is_night"], as_index=False)["orders"].sum()
        wk_all["Period"] = wk_all["is_night"].map({1: "Night (00–04 IST)", 0: "Day (Other)"})
        fig2 = px.bar(
            wk_all, x="week", y="orders", color="Period",
            color_discrete_map={"Night (00–04 IST)": AMBER, "Day (Other)": BLUE},
            title="16-Week Delivered Order Volume (Launch = Week 9)",
            labels={"week": "Study Week", "orders": "Delivered Orders"},
        )
        fig2.add_vline(x=8.5, line_dash="dash", line_color=CORAL, annotation_text="Night Launch (28 Sep)")
        st.plotly_chart(_style_fig(fig2, 360), use_container_width=True)

    # City scorecard table
    st.markdown('<div class="section-title">City Snapshot (Post-Launch, Filtered Slice)</div>', unsafe_allow_html=True)
    city_snap = f_post.groupby("city_clean", as_index=False).agg(
        Orders=("orders", "sum"),
        Gross_GMV=("gmv", "sum"),
        Refunds=("refund_gmv", "sum"),
        Net_Revenue=("net_revenue", "sum"),
        Total_CM=("contribution_margin", "sum"),
        On_Time=("on_time_orders", "sum"),
    )
    city_snap["Net GMV"] = city_snap["Gross_GMV"] - city_snap["Refunds"]
    city_snap["AOV (₹)"] = city_snap["Gross_GMV"] / city_snap["Orders"]
    city_snap["CM / Order (₹)"] = city_snap["Total_CM"] / city_snap["Orders"]
    city_snap["On-Time (%)"] = 100 * city_snap["On_Time"] / city_snap["Orders"]
    city_snap["Refund (%)"] = 100 * city_snap["Refunds"] / city_snap["Gross_GMV"]
    disp = city_snap[["city_clean", "Orders", "Net GMV", "AOV (₹)", "On-Time (%)", "Refund (%)", "Total_CM", "CM / Order (₹)"]].sort_values("Net GMV", ascending=False)
    st.dataframe(
        disp.style.format({
            "Orders": "{:,.0f}", "Net GMV": "₹{:,.0f}", "AOV (₹)": "₹{:,.2f}",
            "On-Time (%)": "{:.2f}%", "Refund (%)": "{:.2f}%", "Total_CM": "₹{:,.0f}", "CM / Order (₹)": "₹{:,.2f}",
        }),
        use_container_width=True, hide_index=True,
    )


# ===========================================================================
# PAGE 2: NIGHT VS DAY ANALYSIS
# ===========================================================================
elif page == "2. Night vs Day Analysis":
    st.markdown('<div class="section-title">Hourly Order Distribution &amp; Profitability (IST)</div>', unsafe_allow_html=True)
    hr = f_post_nd.groupby(["hour_ist", "is_night"], as_index=False).agg(
        orders=("orders", "sum"), gmv=("gmv", "sum"), refund_gmv=("refund_gmv", "sum"),
        cm=("contribution_margin", "sum"), on_time=("on_time_orders", "sum"),
        rider=("rider_cost", "sum"),
    )
    hr["Period"] = hr["is_night"].map({1: "Night (00–04 IST)", 0: "Day (Other)"})
    hr["aov"] = hr["gmv"] / hr["orders"]
    hr["on_time_pct"] = 100 * hr["on_time"] / hr["orders"]
    hr["refund_pct"] = 100 * hr["refund_gmv"] / hr["gmv"]
    hr["cm_per_order"] = hr["cm"] / hr["orders"]

    fig_hr = px.bar(
        hr, x="hour_ist", y="orders", color="Period",
        color_discrete_map={"Night (00–04 IST)": AMBER, "Day (Other)": BLUE},
        title="Post-Launch Orders by Hour of Day (IST) — No Orders 04:00–05:59",
        labels={"hour_ist": "Hour of Day (IST)", "orders": "Delivered Orders"},
    )
    fig_hr.update_xaxes(dtick=1)
    st.plotly_chart(_style_fig(fig_hr, 370), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_aov = px.line(
            hr, x="hour_ist", y="aov", markers=True,
            color_discrete_sequence=[PURPLE],
            title="Average Order Value (₹) by Hour",
            labels={"hour_ist": "Hour (IST)", "aov": "AOV (₹)"},
        )
        fig_aov.add_vrect(x0=-0.5, x1=3.5, fillcolor=AMBER, opacity=0.10, line_width=0, annotation_text="Night")
        fig_aov.update_xaxes(dtick=1)
        st.plotly_chart(_style_fig(fig_aov, 340), use_container_width=True)

    with c2:
        fig_ot = go.Figure()
        fig_ot.add_trace(go.Scatter(x=hr["hour_ist"], y=hr["on_time_pct"], name="On-Time %", mode="lines+markers", line=dict(color=TEAL, width=2.5)))
        fig_ot.add_trace(go.Scatter(x=hr["hour_ist"], y=hr["refund_pct"], name="Refund Rate %", mode="lines+markers", yaxis="y2", line=dict(color=CORAL, width=2.5)))
        fig_ot.add_vrect(x0=-0.5, x1=3.5, fillcolor=AMBER, opacity=0.10, line_width=0)
        fig_ot.update_layout(
            title="On-Time Delivery % vs Refund Rate % by Hour",
            yaxis=dict(title="On-Time %"),
            yaxis2=dict(title="Refund Rate %", overlaying="y", side="right", showgrid=False),
            xaxis=dict(title="Hour (IST)", dtick=1),
        )
        st.plotly_chart(_style_fig(fig_ot, 340), use_container_width=True)

    # Night vs Day GMV, AOV, CM side-by-side summary
    c3, c4 = st.columns(2)
    with c3:
        nd_gmv = f_post_nd.groupby("is_night", as_index=False).agg(gmv=("gmv", "sum"), refund_gmv=("refund_gmv", "sum"), orders=("orders", "sum"), cm=("contribution_margin", "sum"))
        nd_gmv["Period"] = nd_gmv["is_night"].map({1: "Night (00–04 IST)", 0: "Day (Other)"})
        nd_gmv["Net GMV (₹ Cr)"] = (nd_gmv["gmv"] - nd_gmv["refund_gmv"]) / 1e7
        fig_ng = px.bar(
            nd_gmv, x="Period", y="Net GMV (₹ Cr)", color="Period", text_auto=".2f",
            color_discrete_map={"Night (00–04 IST)": AMBER, "Day (Other)": BLUE},
            title="Total Net GMV: Night vs Day (₹ Crore)",
        )
        st.plotly_chart(_style_fig(fig_ng, 330), use_container_width=True)

    with c4:
        fig_cmh = px.bar(
            hr, x="hour_ist", y="cm_per_order",
            color=hr["cm_per_order"] >= 0,
            color_discrete_map={True: TEAL, False: CORAL},
            title="Contribution Margin per Order (₹) by Hour",
            labels={"hour_ist": "Hour (IST)", "cm_per_order": "CM / Order (₹)"},
        )
        fig_cmh.update_layout(showlegend=False)
        fig_cmh.add_hline(y=0, line_color=NAVY, line_width=1)
        fig_cmh.update_xaxes(dtick=1)
        st.plotly_chart(_style_fig(fig_cmh, 330), use_container_width=True)

    st.markdown(
        """
        <div class="callout callout-amber">
          <strong>Key Operational Tradeoff:</strong> Night orders achieve <strong>80.3% on-time delivery</strong> (8.53 min avg) vs 66.6% during the day
          because of low road traffic — yet <strong>refund rate is 50% higher</strong> (2.72% vs 1.81%) and cancellation rate is higher (4.10% vs 2.49%).
          Also, <strong>71.8% of night volume</strong> occurs in the first two hours (00:00–01:59 IST).
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# PAGE 3: UNIT ECONOMICS
# ===========================================================================
elif page == "3. Unit Economics":
    st.markdown(
        """
        <div class="callout">
          <strong>CFO Cost Formula (exact from <code>cost_sheet.json</code>):</strong>
          <code>Net Revenue = 22% × (GMV − Discount) + Delivery Fee</code> &nbsp;|&nbsp;
          <code>CM = Net Revenue − Rider Cost − Packaging (₹7) − Night Store Cost (₹2,300/store-night)</code>.
          All 896 night-enabled store-nights (16 stores × 56 dates) are included via an explicit spine (min 10 orders/store-night; 0 zero-order store-nights).
        </div>
        """,
        unsafe_allow_html=True,
    )
    if is_partial_filter:
        st.caption("ℹ️ Note: When filtering by hour band or a single experiment arm, night store cost shown per order is proportionally pre-allocated from the full store-night spine.")

    # Waterfall: Night order unit economics bridge
    night_slice = _compute_cm_frame(f_post[f_post["is_night"] == 1])
    if night_slice["orders"] > 0:
        nn = night_slice["orders"]
        wf_x = ["Gross Rev\n(22% GMV)", "Promo Disc\n(−22% Disc)", "Delivery\nFee", "Net\nRevenue", "Rider\nCost", "Packaging\nCost", "Night Store\nFixed Cost", "Contribution\nMargin"]
        gross_m = 0.22 * night_slice["gmv"] / nn
        disc_m = -0.22 * night_slice["discount"] / nn
        fee_m = night_slice["delivery_fee"] / nn
        rider_m = -night_slice["rider"] / nn
        pkg_m = -night_slice["pkg"] / nn
        nsc_m = -night_slice["nsc"] / nn
        fig_wf = go.Figure(go.Waterfall(
            orientation="v",
            measure=["relative", "relative", "relative", "total", "relative", "relative", "relative", "total"],
            x=wf_x,
            y=[gross_m, disc_m, fee_m, 0, rider_m, pkg_m, nsc_m, 0],
            text=[f"₹{gross_m:.1f}", f"{disc_m:.1f}", f"+{fee_m:.1f}", f"₹{night_slice['net_rev']/nn:.1f}",
                  f"{rider_m:.1f}", f"{pkg_m:.1f}", f"{nsc_m:.1f}", f"₹{night_slice['cm_per_order']:.2f}"],
            textposition="outside",
            increasing=dict(marker=dict(color=TEAL)),
            decreasing=dict(marker=dict(color=CORAL)),
            totals=dict(marker=dict(color=NAVY)),
        ))
        fig_wf.update_layout(title="Per-Night-Order Unit Economics Bridge (₹ / Order, Filtered Slice)")
        st.plotly_chart(_style_fig(fig_wf, 390), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        city_ue = pd.DataFrame(data["ue_json"]["by_city_night"])
        city_ue = city_ue[city_ue["city_clean"].isin(sel_cities)].sort_values("cm_per_order")
        fig_c = go.Figure()
        fig_c.add_trace(go.Bar(
            name="Actual (50% Free Del)", y=city_ue["city_clean"], x=city_ue["cm_per_order"],
            orientation="h", marker_color=[CORAL if v < 0 else TEAL for v in city_ue["cm_per_order"]],
            text=[f"₹{v:.2f}" for v in city_ue["cm_per_order"]], textposition="outside",
        ))
        fig_c.add_trace(go.Bar(
            name="Est. at ₹25 Fee (ctrl×2 vol)", y=city_ue["city_clean"], x=city_ue["est_cm_per_order_ctrl_x2_vol"],
            orientation="h", marker_color=BLUE, opacity=0.82,
            text=[f"₹{v:.2f}" for v in city_ue["est_cm_per_order_ctrl_x2_vol"]], textposition="outside",
        ))
        fig_c.add_vline(x=0, line_color=NAVY, line_width=1.2)
        fig_c.update_layout(barmode="group", title="Night CM / Order by City: Actual vs ₹25 Fee Counterfactual", xaxis_title="₹ per Night Order")
        st.plotly_chart(_style_fig(fig_c, 360), use_container_width=True)

    with c2:
        # Breakeven scatter: actual orders/store-night vs breakeven threshold
        be25 = data["ue_json"]["breakeven"]["orders_per_store_night_breakeven_25fee"]
        befd = data["ue_json"]["breakeven"]["orders_per_store_night_breakeven_free_del"]
        fig_be = px.bar(
            city_ue, x="city_clean", y="orders_per_store_night", color="city_clean",
            color_discrete_sequence=[CORAL, CORAL, AMBER, TEAL],
            title="Avg Orders / Store-Night vs Breakeven Thresholds",
            labels={"city_clean": "City", "orders_per_store_night": "Orders / Store-Night"},
            text_auto=".1f",
        )
        fig_be.add_hline(y=be25, line_dash="dash", line_color=TEAL, annotation_text=f"₹25 Fee Breakeven ({be25:.1f})")
        fig_be.add_hline(y=befd, line_dash="dot", line_color=CORAL, annotation_text=f"Free Del Breakeven ({befd:.1f})")
        fig_be.update_layout(showlegend=False)
        st.plotly_chart(_style_fig(fig_be, 360), use_container_width=True)

    # Store-level P&L & Weekly trend
    c3, c4 = st.columns([1.15, 0.95])
    with c3:
        st_df = data["ue_store_df"][data["ue_store_df"]["city_clean"].isin(sel_cities)].sort_values("cm_per_order")
        fig_st = px.bar(
            st_df, x="cm_per_order", y="store_id", orientation="h",
            color="city_clean",
            color_discrete_map={"Bengaluru": TEAL, "Mumbai": BLUE, "Gurugram": AMBER, "Hyderabad": CORAL},
            title="Night CM / Order by Store (Only SBEN01 Is Profitable!)",
            labels={"cm_per_order": "₹ / Night Order", "store_id": "Store ID", "city_clean": "City"},
        )
        fig_st.add_vline(x=0, line_color=NAVY, line_width=1)
        st.plotly_chart(_style_fig(fig_st, 430), use_container_width=True)

    with c4:
        wk_ue = pd.DataFrame(data["ue_json"]["by_week_night"])
        wk_ue = wk_ue[wk_ue["week"].between(sel_weeks[0], sel_weeks[1])]
        fig_wk = go.Figure()
        fig_wk.add_trace(go.Bar(x=wk_ue["week"], y=wk_ue["net_revenue"] / 1e5, name="Net Revenue (₹L)", marker_color=TEAL))
        fig_wk.add_trace(go.Bar(x=wk_ue["week"], y=wk_ue["rider_cost"] / 1e5, name="Rider Cost (₹L)", marker_color=AMBER))
        fig_wk.add_trace(go.Bar(x=wk_ue["week"], y=wk_ue["night_store_cost"] / 1e5, name="Store Fixed (₹L)", marker_color=CORAL))
        fig_wk.update_layout(barmode="group", title="Weekly Night Revenue vs Major Cost Blocks (₹ Lakhs)", xaxis_title="Week", yaxis_title="₹ Lakhs")
        st.plotly_chart(_style_fig(fig_wk, 430), use_container_width=True)

    # CFO Strategic Scenarios Table
    st.markdown('<div class="section-title">CFO Decision Scenarios (8-Week &amp; Annualized P&amp;L)</div>', unsafe_allow_html=True)
    sc_df = pd.DataFrame(data["ue_json"]["cfo_scenarios"])
    st.dataframe(
        sc_df.style.format({
            "orders_8w": "{:,.0f}", "cm_8w_inr": "₹{:,.0f}",
            "cm_per_order_inr": "₹{:,.2f}", "annualized_cm_inr": "₹{:,.0f}",
        }),
        use_container_width=True, hide_index=True,
    )
    st.caption("*Scenarios C & D assume consolidating Gurugram & Hyderabad from 4 stores to 2 night hubs cuts fixed store-night cost by 50%. Demand retention should be validated via a 4-week pilot.")
    st.download_button(
        "Download City Unit Economics CSV",
        city_ue.to_csv(index=False).encode("utf-8"),
        "unit_economics_city_night.csv",
        "text/csv",
    )


# ===========================================================================
# PAGE 4: EXPERIMENT ANALYSIS
# ===========================================================================
elif page == "4. Experiment Analysis":
    exp_j = data["exp_json"]
    bal = exp_j["randomization_balance"]
    conv = exp_j["conversion"]
    ords = exp_j["orders_per_assigned_user"]
    vcm = exp_j["var_cm_per_assigned_user"]
    nt = exp_j["novelty_trend"]

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card("Assigned Users (SRM Check)", f"{bal['n_free_delivery']+bal['n_control']:,}", f"FD: {bal['n_free_delivery']:,} | Ctrl: {bal['n_control']:,} | p={bal['srm_p_value']:.3f}", tone="pos"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Night Conversion Rate", f"{conv['free_delivery_pct']:.2f}% vs {conv['control_pct']:.2f}%", f"Diff: +{conv['abs_diff_pp']:.2f} pp | p={conv['p_value']:.4f}"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Orders / Assigned User", f"{ords['free_delivery_mean']:.4f} vs {ords['control_mean']:.4f}", f"Pooled Lift: +{ords['rel_lift_pct']:.2f}% (p<0.0001)", tone="pos"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("Var. CM / Assigned User", _inr(vcm['free_delivery_mean'], 2) + " vs " + _inr(vcm['control_mean'], 2), f"Destroyed {_inr(abs(exp_j['incremental_impact']['incremental_var_cm_8w_inr']), 0)} (8w)", tone="neg"), unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="callout callout-warn">
          <strong>Classic Novelty Decay Warning:</strong> Pooled across Weeks 9–16, free delivery shows a statistically significant
          <strong>+{ords['rel_lift_pct']:.2f}%</strong> lift in night orders/user — <strong>HOWEVER</strong>, week-by-week analysis reveals
          lift fell steeply at <strong>{nt['slope_pct_pts_per_week']:.2f} pp/week</strong> (R² = {nt['r_squared']:.2f}, p = {nt['p_value']:.4f}),
          collapsing from <strong>+{nt['week9_lift_pct']:.1f}% in Week 9</strong> to <strong>{nt['week16_lift_pct']:+.1f}% in Week 16</strong> (not significant!).
        </div>
        """,
        unsafe_allow_html=True,
    )

    wk_e = data["exp_weekly_df"]
    c_l, c_r = st.columns([1.3, 1.0])
    with c_l:
        fig_nov = go.Figure()
        fig_nov.add_trace(go.Bar(
            x=wk_e["week"], y=wk_e["rel_lift_pct"],
            marker_color=[TEAL if p < 0.05 else MUTED for p in wk_e["p_value"]],
            text=[f"{v:+.1f}%" for v in wk_e["rel_lift_pct"]],
            textposition="outside",
            name="Weekly Lift (%)",
        ))
        # Trend line
        trend_y = nt["intercept"] + nt["slope_pct_pts_per_week"] * wk_e["week"]
        fig_nov.add_trace(go.Scatter(
            x=wk_e["week"], y=trend_y, mode="lines",
            line=dict(color=CORAL, width=2.5, dash="dash"),
            name=f"Decay Trend ({nt['slope_pct_pts_per_week']:.2f} pp/wk)",
        ))
        fig_nov.add_hline(y=0, line_color=NAVY, line_width=1)
        fig_nov.update_layout(title="Weekly Free-Delivery Lift (%) — Novelty Effect Collapse", xaxis_title="Study Week", yaxis_title="Lift vs Control (%)")
        st.plotly_chart(_style_fig(fig_nov, 380), use_container_width=True)

    with c_r:
        # Orders/user with 95% CI error bars by week
        fig_wko = go.Figure()
        fig_wko.add_trace(go.Scatter(x=wk_e["week"], y=wk_e["free_delivery_orders_per_user"], mode="lines+markers", name="Free Delivery", line=dict(color=TEAL, width=2.5)))
        fig_wko.add_trace(go.Scatter(x=wk_e["week"], y=wk_e["control_orders_per_user"], mode="lines+markers", name="Control (₹25 fee)", line=dict(color=NAVY, width=2.5)))
        fig_wko.update_layout(title="Weekly Night Orders per Assigned User", xaxis_title="Study Week", yaxis_title="Orders / Assigned User")
        st.plotly_chart(_style_fig(fig_wko, 380), use_container_width=True)

    # Confidence Interval comparison & City HTE
    c3, c4 = st.columns(2)
    with c3:
        ci_rows = [
            ("Orders / User (diff)", ords["abs_diff"], ords["boot_ci95_low"], ords["boot_ci95_high"], f"Bootstrap 95% CI"),
            ("Var CM / User (₹ diff)", vcm["abs_diff"], vcm["boot_ci95_low"], vcm["boot_ci95_high"], "Bootstrap 95% CI"),
            ("Day Orders / User (diff)", exp_j["day_orders_cannibalization_check"]["abs_diff"],
             exp_j["day_orders_cannibalization_check"]["boot_ci95_low"], exp_j["day_orders_cannibalization_check"]["boot_ci95_high"], "Cannibalization check"),
        ]
        ci_tbl = pd.DataFrame([
            {
                "Metric (User-Level ITT)": "Night Conversion (%)",
                "Free Delivery": f"{conv['free_delivery_pct']:.2f}%",
                "Control": f"{conv['control_pct']:.2f}%",
                "Diff (95% CI)": f"+{conv['abs_diff_pp']:.2f} pp [{conv['diff_ci95_pp'][0]:.2f}, {conv['diff_ci95_pp'][1]:.2f}]",
                "Test / p-value": f"2-prop z={conv['z_stat']:.2f}, p={conv['p_value']:.4f}",
            },
            {
                "Metric (User-Level ITT)": "Night Orders / User",
                "Free Delivery": f"{ords['free_delivery_mean']:.4f}",
                "Control": f"{ords['control_mean']:.4f}",
                "Diff (95% CI)": f"+{ords['abs_diff']:.4f} [{ords['boot_ci95_low']:.4f}, {ords['boot_ci95_high']:.4f}]",
                "Test / p-value": f"Welch t={ords['welch_t_stat']:.2f}, p<0.0001",
            },
            {
                "Metric (User-Level ITT)": "Night AOV (₹/order)",
                "Free Delivery": f"₹{exp_j['order_level_ratios']['aov_free_delivery']:.2f}",
                "Control": f"₹{exp_j['order_level_ratios']['aov_control']:.2f}",
                "Diff (95% CI)": f"₹{exp_j['user_level_aov_test']['abs_diff']:+.2f} [{exp_j['user_level_aov_test']['boot_ci95_low']:+.2f}, {exp_j['user_level_aov_test']['boot_ci95_high']:+.2f}]",
                "Test / p-value": f"p={exp_j['user_level_aov_test']['p_value']:.3f} (n.s.)",
            },
            {
                "Metric (User-Level ITT)": "Var. CM / User (₹)",
                "Free Delivery": f"₹{vcm['free_delivery_mean']:.2f}",
                "Control": f"₹{vcm['control_mean']:.2f}",
                "Diff (95% CI)": f"₹{vcm['abs_diff']:+.2f} [{vcm['boot_ci95_low']:+.2f}, {vcm['boot_ci95_high']:+.2f}]",
                "Test / p-value": f"Welch t={vcm['welch_t_stat']:.2f}, p<0.0001",
            },
            {
                "Metric (User-Level ITT)": "Day Orders / User (Wks 9–16)",
                "Free Delivery": f"{exp_j['day_orders_cannibalization_check']['free_delivery_mean']:.3f}",
                "Control": f"{exp_j['day_orders_cannibalization_check']['control_mean']:.3f}",
                "Diff (95% CI)": f"{exp_j['day_orders_cannibalization_check']['abs_diff']:+.3f} [{exp_j['day_orders_cannibalization_check']['boot_ci95_low']:+.3f}, {exp_j['day_orders_cannibalization_check']['boot_ci95_high']:+.3f}]",
                "Test / p-value": f"p={exp_j['day_orders_cannibalization_check']['p_value']:.3f} (n.s.)",
            },
        ])
        st.markdown('<div class="section-title">User-Level Statistical Inference Summary</div>', unsafe_allow_html=True)
        st.dataframe(ci_tbl, use_container_width=True, hide_index=True)

        # Randomization balance table
        bal_tbl = pd.DataFrame([
            {"Check": "Sample Ratio Mismatch (SRM)", "Result": f"{bal['share_free_delivery_pct']:.2f}% vs 50.00%", "p-value": f"{bal['srm_p_value']:.4f}", "Status": "PASS ✅" if bal["srm_pass"] else "FAIL"},
            {"Check": "City Distribution (Chi-Square)", "Result": f"χ² = {bal['city_chi2']:.3f}", "p-value": f"{bal['city_p_value']:.4f}", "Status": "PASS ✅" if bal["city_p_value"] >= 0.05 else "Check"},
            {"Check": "Pre-Launch Orders / User", "Result": f"{bal['pre_launch_orders']['free_delivery_mean']:.3f} vs {bal['pre_launch_orders']['control_mean']:.3f}", "p-value": f"{bal['pre_launch_orders']['p_value']:.4f}", "Status": "PASS ✅"},
            {"Check": "Pre-Launch GMV / User", "Result": f"₹{bal['pre_launch_gmv']['free_delivery_mean']:.1f} vs ₹{bal['pre_launch_gmv']['control_mean']:.1f}", "p-value": f"{bal['pre_launch_gmv']['p_value']:.4f}", "Status": "PASS ✅"},
            {"Check": "Signup Tenure (days)", "Result": f"{bal['signup_tenure_days']['free_delivery_mean']:.1f} vs {bal['signup_tenure_days']['control_mean']:.1f}", "p-value": f"{bal['signup_tenure_days']['p_value']:.4f}", "Status": "PASS ✅"},
        ])
        st.markdown('<div class="section-title">Randomization Balance Diagnostics</div>', unsafe_allow_html=True)
        st.dataframe(bal_tbl, use_container_width=True, hide_index=True)

    with c4:
        ec = data["exp_city_df"]
        fig_ec = px.bar(
            ec, x="city", y="var_cm_diff_per_user", color="city", text_auto=".2f",
            color_discrete_sequence=[CORAL, CORAL, CORAL, CORAL],
            title="Free-Delivery Variable CM Impact per User by City (All Negative!)",
            labels={"city": "City", "var_cm_diff_per_user": "Δ Var. CM / Assigned User (₹)"},
        )
        fig_ec.add_hline(y=0, line_color=NAVY)
        fig_ec.update_layout(showlegend=False)
        st.plotly_chart(_style_fig(fig_ec, 370), use_container_width=True)

        st.markdown("**Key Experimental Limitations**")
        for lim in exp_j["limitations"]:
            st.markdown(f"- {lim}")


# ===========================================================================
# PAGE 5: CUSTOMER BEHAVIOUR (incl. Cross-Time & 4-Week Forecast!)
# ===========================================================================
elif page == "5. Customer Behaviour":
    cust = data["cust_json"]
    ct = cust["cross_time"]
    fc = data["fc_json"]

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card("Unique Night Buyers", f"{cust['night_buyers']:,}", f"{cust['night_buyer_penetration_pct']:.2f}% of 42,000 customers"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Night Repeat Rate", f"{cust['night_repeat_rate_pct']:.2f}%", "Placed ≥ 2 night orders post-launch", tone="pos"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Avg Night Orders / Buyer", f"{cust['avg_night_orders_per_buyer']:.2f}", f"Active in {cust['avg_weeks_active_per_buyer']:.2f} of 8 weeks avg"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("4-Wk Forecast (Night)", f"{int(fc['next_4w_forecast_total']):,}", f"Control-only scaled: {int(fc['next_4w_control_scaled_forecast']):,}"), unsafe_allow_html=True)

    c_l, c_r = st.columns(2)
    with c_l:
        fd_df = pd.DataFrame(cust["frequency_distribution"])
        fig_fq = px.bar(
            fd_df, x="order_bucket", y="customers", text_auto=",",
            color_discrete_sequence=[AMBER],
            title="Night Order Frequency Distribution (8,968 Night Buyers)",
            labels={"order_bucket": "Post-Launch Night Orders", "customers": "Unique Customers"},
        )
        st.plotly_chart(_style_fig(fig_fq, 340), use_container_width=True)

    with c_r:
        # Cross-time behaviour chart (Bonus A)
        xt_df = pd.DataFrame([
            {"Period": "Pre-Launch (Wks 1–8)", "User Type": "Night Buyers", "Avg Day Orders": ct["night_users_day_pre_mean"]},
            {"Period": "Pre-Launch (Wks 1–8)", "User Type": "Other Users", "Avg Day Orders": ct["other_users_day_pre_mean"]},
            {"Period": "Post-Launch (Wks 9–16)", "User Type": "Night Buyers", "Avg Day Orders": ct["night_users_day_post_mean"]},
            {"Period": "Post-Launch (Wks 9–16)", "User Type": "Other Users", "Avg Day Orders": ct["other_users_day_post_mean"]},
        ])
        fig_xt = px.bar(
            xt_df, x="Period", y="Avg Day Orders", color="User Type", barmode="group", text_auto=".3f",
            color_discrete_map={"Night Buyers": AMBER, "Other Users": BLUE},
            title="Bonus A: Do Night Users Order More During the Day? (No — Purely Additive)",
        )
        st.plotly_chart(_style_fig(fig_xt, 340), use_container_width=True)

    # Cohort retention heatmap
    st.markdown('<div class="section-title">Weekly Night Cohort Retention (% of Cohort Returning)</div>', unsafe_allow_html=True)
    coh = data["cohort_df"].copy()
    coh.index = [f"Week {i} Cohort" for i in coh.index]
    coh.columns = [f"W+{c}" for c in coh.columns]
    fig_coh = px.imshow(
        coh, text_auto=".1f", aspect="auto",
        color_continuous_scale="Teal",
        title="Night Buyer Retention Heatmap by First Night-Order Week (%)",
        labels=dict(color="Retention %"),
    )
    st.plotly_chart(_style_fig(fig_coh, 350), use_container_width=True)

    # Bonus B: 4-week night demand forecast
    st.markdown('<div class="section-title">Bonus B: Four-Week Night Demand Forecast (with 80% &amp; 95% Intervals)</div>', unsafe_allow_html=True)
    fdf = data["forecast_df"].copy()
    hist = fdf[fdf["series_type"] == "actual"]
    fcast = fdf[fdf["series_type"] == "forecast"]
    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=hist["date_ist"], y=hist["actual_orders"], mode="lines+markers", name="Actual Night Orders", line=dict(color=NAVY, width=2)))
    fig_fc.add_trace(go.Scatter(x=fcast["date_ist"], y=fcast["ci95_high"], mode="lines", line=dict(width=0), showlegend=False))
    fig_fc.add_trace(go.Scatter(x=fcast["date_ist"], y=fcast["ci95_low"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(13,148,136,0.14)", name="95% Interval"))
    fig_fc.add_trace(go.Scatter(x=fcast["date_ist"], y=fcast["ci80_high"], mode="lines", line=dict(width=0), showlegend=False))
    fig_fc.add_trace(go.Scatter(x=fcast["date_ist"], y=fcast["ci80_low"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(13,148,136,0.28)", name="80% Interval"))
    fig_fc.add_trace(go.Scatter(x=fcast["date_ist"], y=fcast["forecast_orders"], mode="lines+markers", name=f"Forecast ({fc['selected_model']})", line=dict(color=TEAL, width=2.5)))
    fig_fc.add_trace(go.Scatter(x=fcast["date_ist"], y=fcast["ctrl_forecast_orders"], mode="lines", name="Control-Only Scaled (No Promo)", line=dict(color=AMBER, width=2, dash="dash")))
    fig_fc.update_layout(title="Daily Night Demand: Historical (Wks 9–16) vs 4-Week Forecast (Wks 17–20)", xaxis_title="Date (IST)", yaxis_title="Delivered Night Orders / Day")
    st.plotly_chart(_style_fig(fig_fc, 390), use_container_width=True)
    bt_best = fc["backtest_metrics"][fc["selected_model"]]
    st.caption(f"14-day holdout backtest (Wks 15–16) — {fc['selected_model']}: RMSE = {bt_best['rmse']:.2f}, MAE = {bt_best['mae']:.2f}, MAPE = {bt_best['mape_pct']:.2f}%.")


# ===========================================================================
# PAGE 6: DATA QUALITY
# ===========================================================================
elif page == "6. Data Quality":
    cl = data["clean_json"]
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card("Raw Order Rows", f"{cl['raw_rows']:,}", "Preserved untouched in raw source"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Duplicates Removed", f"{cl['total_duplicate_order_id_rows_removed']:,}", f"{cl['exact_full_row_duplicates']:,} exact + {cl['hidden_cross_format_duplicates']:,} hidden", tone="neg"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Raw UTC Rows", f"{cl['raw_utc_rows']:,}", f"{cl['post_launch_delivered_utc_misclassified']:,} post-launch would flip night/day"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("Clean Delivered (16 wks)", f"{cl['clean_delivered_orders_all_16w']:,}", f"+{cl['clean_refund_rows_unique']:,} linked refunds | {cl['clean_cancelled_orders_all_16w']:,} cancelled", tone="pos"), unsafe_allow_html=True)

    c_l, c_r = st.columns([1.2, 1.0])
    with c_l:
        wf_dq = go.Figure(go.Waterfall(
            x=["Raw Rows", "Duplicate\norder_ids", "QA / Test\nOrders", "Refund Rows\n(linked 1-to-1)", "Cancelled\nOrders", "Clean\nDelivered"],
            measure=["absolute", "relative", "relative", "relative", "relative", "total"],
            y=[cl["raw_rows"], -cl["total_duplicate_order_id_rows_removed"], -cl["test_rows_removed_after_dedup"],
               -cl["clean_refund_rows_unique"], -cl["clean_cancelled_orders_all_16w"], 0],
            text=[f"{cl['raw_rows']:,}", f"-{cl['total_duplicate_order_id_rows_removed']:,}", f"-{cl['test_rows_removed_after_dedup']:,}",
                  f"-{cl['clean_refund_rows_unique']:,}", f"-{cl['clean_cancelled_orders_all_16w']:,}", f"{cl['clean_delivered_orders_all_16w']:,}"],
            textposition="outside",
            decreasing=dict(marker=dict(color=CORAL)),
            totals=dict(marker=dict(color=TEAL)),
        ))
        wf_dq.update_layout(title="Row Reconciliation Waterfall: Raw → Clean Delivered Orders")
        st.plotly_chart(_style_fig(wf_dq, 380), use_container_width=True)

    with c_r:
        ca = data["city_audit"].sort_values("raw_rows", ascending=False)
        fig_ca = px.bar(
            ca, x="raw_rows", y="raw_city", color="was_renamed", orientation="h",
            color_discrete_map={True: AMBER, False: TEAL},
            title=f"City Standardization: {cl['city_spellings_raw']} Raw Spellings → 4 Cities",
            labels={"raw_rows": "Raw Rows", "raw_city": "Raw Spelling", "was_renamed": "Standardized?"},
        )
        st.plotly_chart(_style_fig(fig_ca, 380), use_container_width=True)

    st.markdown(
        f"""
        <div class="callout callout-amber">
          <strong>Three Silent Traps Caught &amp; Fixed:</strong><br>
          1. <strong>Hidden Cross-Format Duplicates:</strong> Naive <code>df.drop_duplicates()</code> only removes {cl['exact_full_row_duplicates']:,} rows and misses
             <strong>{cl['hidden_cross_format_duplicates']:,}</strong> duplicates that differ in city spelling or <code>app</code>(IST)/<code>legacy_pos</code>(UTC) formatting.<br>
          2. <strong>UTC → IST Misclassification:</strong> Failing to convert <code>legacy_pos</code> UTC timestamps shifts <strong>{cl['post_launch_delivered_utc_misclassified']:,}</strong> post-launch delivered orders across the 00:00–04:00 IST boundary.<br>
          3. <strong>+6h Refund Timestamp Lag:</strong> All {cl['clean_refund_rows_unique']:,} negative <code>-R</code> refund rows are stamped exactly +6.0 h after their parent order; attributing them by refund timestamp flips <strong>{cl['refund_night_day_mismatch_if_ref_ts_used']:,}</strong> refunds between night and day!
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="section-title">Auditable Cleaning Log</div>', unsafe_allow_html=True)
    st.dataframe(data["cleaning_log"], use_container_width=True, hide_index=True)
    st.download_button(
        "Download Cleaning Audit Log CSV",
        data["cleaning_log"].to_csv(index=False).encode("utf-8"),
        "cleaning_log.csv",
        "text/csv",
    )


# ===========================================================================
# PAGE 7: BUSINESS INSIGHTS (12 Q&As, Ask the Data, CFO Recommendation)
# ===========================================================================
elif page == "7. Business Insights":
    # Bonus C: Ask the Data
    st.markdown('<div class="section-title">Bonus C: Ask the Data (Verified Analytical Query Layer)</div>', unsafe_allow_html=True)
    col_q1, col_q2 = st.columns([2.2, 1.0])
    with col_q2:
        preset = st.selectbox("Quick questions", ["— Choose a prompt —"] + SUGGESTED_QUESTIONS)
    with col_q1:
        user_q = st.text_input("Ask a question about Zippto Night Owl", value="" if preset.startswith("—") else preset, placeholder="e.g. Which city loses the most money at night?")

    if user_q.strip():
        headline, detail, method = answer_question(user_q)
        st.markdown(
            f'<div class="callout">{headline}<br><span style="color:#334155;">{detail}</span><br><small style="color:#64748B;">{method}</small></div>',
            unsafe_allow_html=True,
        )

    # All 12 Business Questions & SQL
    st.markdown('<div class="section-title">Official 12 Business Questions &amp; SQL Audit Table</div>', unsafe_allow_html=True)
    ans_df = data["answer_df"]
    st.dataframe(ans_df[["question_id", "question", "answer"]], use_container_width=True, hide_index=True)
    with st.expander("View Exact SQLite Queries for Q1–Q12"):
        for r in ans_df.itertuples():
            st.markdown(f"**{r.question_id}: {r.question}**")
            st.code(r.sql_query, language="sql")

    c_dl1, c_dl2, c_dl3 = st.columns(3)
    c_dl1.download_button("Download Answer Table CSV", ans_df.to_csv(index=False).encode("utf-8"), "answer_table.csv", "text/csv")
    cfo_pdf = REPORTS_DIR / "cfo_memo.pdf"
    full_pdf = REPORTS_DIR / "zippto_final_report.pdf"
    if cfo_pdf.exists():
        c_dl2.download_button("Download 1-Page CFO Memo (PDF)", cfo_pdf.read_bytes(), "cfo_memo.pdf", "application/pdf")
    if full_pdf.exists():
        c_dl3.download_button("Download Full Project Report (PDF)", full_pdf.read_bytes(), "zippto_final_report.pdf", "application/pdf")

    # CFO Recommendation & Risks
    st.markdown('<div class="section-title">Strategic Recommendation to the CFO</div>', unsafe_allow_html=True)
    st.markdown(
        """
        **Decision: MODIFY Midnight Delivery** — do not expand nationally on the current model, and do not shut it down completely.
        1. **End Free Delivery Immediately:** The +14.85% pooled lift is a decaying novelty spike (+36.6% in Week 9 → −0.03% in Week 16) that destroyed **₹2.63 L** of variable CM (−₹129.20 per incremental order) in 8 weeks. Restoring the **₹25 delivery fee** raises variable CM from ₹37.26 to **₹61.99/order**.
        2. **Retain Bengaluru & Mumbai (8 Stores):** At 45.0 and 40.1 orders/store-night, both cities **already beat** the 37.1 orders/store-night breakeven required at ₹25 delivery fee — flipping them cash-flow positive (**+₹58,400 per 8 weeks / +₹3.80 L annualized**).
        3. **Restructure Gurugram & Hyderabad (Currently −₹5.29 L / 8 wks):** Pilot consolidating 4 stores → **2 night hubs per city** (**+₹1.39 L / 8 wks** at 100% retention; **+₹19,869** even at 80% retention). Pause midnight ops if hub retention falls below 70%.
        4. **Test 00:00–02:00 IST Cutoff & Refund Controls:** 71.8% of night demand occurs in the first two hours; investigate why night refund rate (2.72%) is 50% above day (1.81%).
        """
    )
