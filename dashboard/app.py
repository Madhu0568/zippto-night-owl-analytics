"""Zippto Night Owl — Night Delivery Performance & Profitability Intelligence.

Interactive 7-page BI dashboard built with Streamlit and Plotly.
Reads compact pre-aggregated artifacts from data/processed/dashboard/ and outputs/
so it deploys cleanly to Streamlit Community Cloud with zero local-only paths.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.ask_data import SUGGESTED_QUESTIONS, answer_question
from src.config import HOUR_BAND_ORDER

DASH_DIR = REPO_ROOT / "data" / "processed" / "dashboard"
OUT_DIR = REPO_ROOT / "outputs"
REPORTS_DIR = REPO_ROOT / "reports"

# Restrained executive palette (semantic consistency across all 7 pages)
NAVY = "#0F172A"
SLATE = "#475569"
TEAL = "#0D9488"
BLUE = "#2563EB"
AMBER = "#D97706"
CORAL = "#E11D48"
MUTED = "#94A3B8"
GRID = "#E2E8F0"

st.set_page_config(
    page_title="Zippto Night Owl | BI Intelligence",
    page_icon="🦉",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean, responsive desktop & mobile CSS
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.25rem; padding-bottom: 2.25rem; max-width: 1400px; }
    .hero-banner {
        background: linear-gradient(120deg, #0F172A 0%, #1E293B 68%, #115E59 100%);
        padding: 1.2rem 1.6rem;
        border-radius: 12px;
        color: #F8FAFC;
        margin-bottom: 0.75rem;
        box-shadow: 0 3px 14px rgba(15, 23, 42, 0.12);
    }
    .hero-title { font-size: 1.55rem; font-weight: 800; letter-spacing: 0.02em; margin: 0; line-height: 1.2; }
    .hero-sub { font-size: 0.88rem; color: #CBD5E1; margin-top: 0.25rem; }
    .scope-strip {
        background: #F1F5F9;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.45rem 0.85rem;
        font-size: 0.78rem;
        color: #334155;
        margin-bottom: 0.9rem;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 3px rgba(15,23,42,0.04);
        height: 100%;
    }
    .kpi-scope {
        display: inline-block;
        font-size: 0.63rem;
        font-weight: 700;
        letter-spacing: 0.04em;
        text-transform: uppercase;
        color: #475569;
        background: #F1F5F9;
        border-radius: 4px;
        padding: 0.1rem 0.38rem;
        margin-bottom: 0.3rem;
    }
    .kpi-scope-night { color: #92400E; background: #FEF3C7; }
    .kpi-label { font-size: 0.73rem; text-transform: uppercase; letter-spacing: 0.04em; color: #64748B; font-weight: 600; }
    .kpi-val { font-size: 1.42rem; font-weight: 800; color: #0F172A; margin-top: 0.16rem; line-height: 1.2; }
    .kpi-sub { font-size: 0.75rem; color: #64748B; margin-top: 0.22rem; line-height: 1.3; }
    .kpi-pos { color: #0D9488; font-weight: 800; }
    .kpi-neg { color: #E11D48; font-weight: 800; }
    .callout {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0D9488;
        border-radius: 8px;
        padding: 0.85rem 1.05rem;
        margin: 0.55rem 0 0.9rem 0;
        font-size: 0.88rem;
        line-height: 1.45;
        color: #1E293B;
    }
    .callout-warn { border-left-color: #E11D48; background: #FFF1F2; border-color: #FECDD3; }
    .callout-amber { border-left-color: #D97706; background: #FFFBEB; border-color: #FDE68A; }
    .section-title { font-size: 1.06rem; font-weight: 700; color: #0F172A; margin: 0.95rem 0 0.4rem 0; }
    div[data-testid="stSidebar"] { background-color: #0F172A; }
    div[data-testid="stSidebar"] * { color: #F1F5F9 !important; }
    div[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * { color: #0F172A !important; }
    div[data-testid="stSidebar"] .stMultiSelect div[data-baseweb="select"] * { color: #0F172A !important; }
    div[data-testid="stSidebar"] .stMultiSelect span[data-baseweb="tag"] * { color: #FFFFFF !important; }
    @media (max-width: 768px) {
        .block-container { padding-top: 0.8rem; padding-left: 0.8rem; padding-right: 0.8rem; }
        .hero-banner { padding: 0.95rem 1.05rem; }
        .hero-title { font-size: 1.25rem; }
        .kpi-card { margin-bottom: 0.5rem; }
        .kpi-val { font-size: 1.22rem; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def _inr(val: float, dec: int = 0) -> str:
    sign = "−" if val < 0 else ""
    av = abs(val)
    return f"{sign}₹{av:,.{dec}f}"


def _inr_signed(val: float, dec: int = 2) -> str:
    sign = "+" if val > 0 else ("−" if val < 0 else "")
    return f"{sign}₹{abs(val):,.{dec}f}"


def _kpi_card(
    label: str,
    value: str,
    sub: str = "",
    tone: str = "neutral",
    scope: str = "",
    night_scope: bool = False,
) -> str:
    val_cls = "kpi-val kpi-pos" if tone == "pos" else ("kpi-val kpi-neg" if tone == "neg" else "kpi-val")
    scope_cls = "kpi-scope kpi-scope-night" if night_scope else "kpi-scope"
    scope_html = f'<div class="{scope_cls}">{scope}</div>' if scope else ""
    return (
        f'<div class="kpi-card">'
        f"{scope_html}"
        f'<div class="kpi-label">{label}</div>'
        f'<div class="{val_cls}">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f"</div>"
    )


def _style_fig(fig: go.Figure, height: int = 360) -> go.Figure:
    fig.update_layout(
        template="plotly_white",
        height=height,
        margin=dict(l=20, r=20, t=46, b=38),
        font=dict(family="Inter, sans-serif", size=12, color=NAVY),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
    )
    fig.update_xaxes(gridcolor=GRID, showline=False)
    fig.update_yaxes(gridcolor=GRID, showline=False)
    return fig


def _fmt_df(df: pd.DataFrame) -> pd.DataFrame:
    """Format INR columns cleanly with proper minus sign (−₹) when needed."""
    return df.copy()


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
    st.markdown("**Global Filters** *(Weeks 9–16 IST)*")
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
    st.caption("Full dataset: 3 Aug – 22 Nov 2026 (16 wks)")
    st.caption("Night launch: 28 Sep 2026, 00:00 IST")
    st.caption("Tip: clear a filter box to reset all.")

# Safe fallback if user clears a multiselect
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

# Apply global filters to post-launch cube
f_post = cube_all[
    (cube_all["since_launch"] == 1)
    & (cube_all["city_clean"].isin(sel_cities))
    & (cube_all["hour_band"].isin(sel_bands))
    & (cube_all["week"].between(sel_weeks[0], sel_weeks[1]))
    & (cube_all["experiment_group"].isin(sel_exp))
    & (cube_all["is_night"].isin(sel_is_night))
].copy()

# Post-launch slice with both Night & Day kept (for fair Night vs Day comparisons)
f_post_nd = cube_all[
    (cube_all["since_launch"] == 1)
    & (cube_all["city_clean"].isin(sel_cities))
    & (cube_all["week"].between(sel_weeks[0], sel_weeks[1]))
    & (cube_all["experiment_group"].isin(sel_exp))
].copy()

# Night-only filtered slice (respecting City, Hour Band, Week, Experiment Group)
f_post_night = cube_all[
    (cube_all["since_launch"] == 1)
    & (cube_all["is_night"] == 1)
    & (cube_all["city_clean"].isin(sel_cities))
    & (cube_all["hour_band"].isin(sel_bands))
    & (cube_all["week"].between(sel_weeks[0], sel_weeks[1]))
    & (cube_all["experiment_group"].isin(sel_exp))
].copy()

f_spine = spine_all[
    (spine_all["city_clean"].isin(sel_cities))
    & (spine_all["week"].between(sel_weeks[0], sel_weeks[1]))
].copy()

is_partial_filter = (len(sel_bands) < len(avail_bands)) or (len(sel_exp) < 2)
city_label = "All 4 cities" if len(sel_cities) == 4 else ", ".join(sel_cities)
exp_label = "Both arms" if len(sel_exp) == 2 else sel_exp[0]
period_label = "Night + Day" if len(sel_is_night) == 2 else ("Night only" if sel_is_night == [1] else "Day only")

# Hero header + explicit active-scope strip
st.markdown(
    """
    <div class="hero-banner">
      <div class="hero-title">ZIPPTO NIGHT OWL</div>
      <div class="hero-sub">Midnight-to-4 AM Delivery Intelligence &nbsp;|&nbsp; Profitability, Habit Formation &amp; Free-Delivery Experiment</div>
    </div>
    """,
    unsafe_allow_html=True,
)
st.markdown(
    f'<div class="scope-strip">'
    f'<strong>Active Filter Scope:</strong> Weeks {sel_weeks[0]}–{sel_weeks[1]} (Post-Launch IST) &nbsp;·&nbsp; '
    f'{city_label} &nbsp;·&nbsp; {period_label} &nbsp;·&nbsp; Experiment: {exp_label} &nbsp;·&nbsp; '
    f'Hour bands: {len(sel_bands)}/{len(avail_bands)}'
    f"</div>",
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
    cm_ref_margin = float(df["cm_refund_margin_adj"].sum())
    cm_ref_full = float(df["cm_full_refund_adj"].sum())
    ot = float(df["on_time_orders"].sum())
    # Implied free-delivery subsidy = ₹25 waived per free-delivery night order
    fd_night_n = float(df[(df["is_night"] == 1) & (df["experiment_group"] == "free_delivery")]["orders"].sum())
    fd_subsidy = fd_night_n * 25.0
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
        "cm_ref_margin": cm_ref_margin,
        "cm_ref_margin_per_order": cm_ref_margin / n if n else 0.0,
        "cm_ref_full": cm_ref_full,
        "cm_ref_full_per_order": cm_ref_full / n if n else 0.0,
        "aov": gmv / n if n else 0.0,
        "on_time_pct": 100.0 * ot / n if n else 0.0,
        "refund_rate_pct": 100.0 * ref / gmv if gmv else 0.0,
        "fd_subsidy": fd_subsidy,
    }


# ===========================================================================
# PAGE 1: EXECUTIVE OVERVIEW
# ===========================================================================
if page == "1. Executive Overview":
    k_slice = _compute_cm_frame(f_post)
    k_night = _compute_cm_frame(f_post_night)
    k_day = _compute_cm_frame(f_post_nd[f_post_nd["is_night"] == 0])
    all_ord_nd = float(f_post_nd["orders"].sum())
    night_ord = float(f_post_nd[f_post_nd["is_night"] == 1]["orders"].sum())
    night_share = 100.0 * night_ord / all_ord_nd if all_ord_nd else 0.0

    fu = users_all[
        (users_all["city_clean"].isin(sel_cities))
        & (users_all["experiment_group"].isin(sel_exp))
        & (users_all["night_orders"] > 0)
    ]
    rep_rate = 100.0 * (fu["night_orders"] >= 2).mean() if len(fu) else 0.0

    # Row 1: Combined Filtered Slice vs Night-Only Profitability (eliminates scope confusion!)
    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(
        _kpi_card(
            "Filtered Delivered Orders",
            f"{int(k_slice['orders']):,}",
            f"16-wk clean total: {data['ans_json']['q1_delivered_orders_16w']:,} (incl. Wks 1–8)",
            scope="Filtered Slice",
        ),
        unsafe_allow_html=True,
    )
    c2.markdown(
        _kpi_card(
            "Net GMV (GMV − Refunds)",
            f"₹{k_slice['net_gmv'] / 1e7:.2f} Cr",
            f"Gross: ₹{k_slice['gmv']/1e7:.2f} Cr · Refunds: ₹{k_slice['refund_gmv']/1e5:.2f} L",
            scope="Filtered Slice",
        ),
        unsafe_allow_html=True,
    )
    c3.markdown(
        _kpi_card(
            "Overall CM / Order (Combined)",
            _inr(k_slice["cm_per_order"], 2),
            f"Day: {_inr_signed(k_day['cm_per_order'])} · Total CM: {_inr(k_slice['cm']/1e5, 2)} L",
            tone="pos" if k_slice["cm_per_order"] >= 0 else "neg",
            scope=f"Slice ({period_label})",
        ),
        unsafe_allow_html=True,
    )
    c4.markdown(
        _kpi_card(
            "Night CM / Order (Loss)",
            _inr(k_night["cm_per_order"], 2),
            f"Total Night CM: {_inr(k_night['cm']/1e5, 2)} L ({int(k_night['orders']):,} orders)" if k_night["orders"] else "No night orders in filter",
            tone="pos" if k_night["cm_per_order"] >= 0 else "neg",
            scope="Night Only (00–04 IST)",
            night_scope=True,
        ),
        unsafe_allow_html=True,
    )

    st.write("")
    c5, c6, c7, c8 = st.columns(4)
    c5.markdown(
        _kpi_card(
            "Night-Order Share",
            f"{night_share:.2f}%",
            f"{int(night_ord):,} of {int(all_ord_nd):,} post-launch orders",
            scope="Post-Launch (Night ÷ All)",
            night_scope=True,
        ),
        unsafe_allow_html=True,
    )
    c6.markdown(
        _kpi_card(
            "Night Repeat Rate",
            f"{rep_rate:.2f}%",
            f"{int((fu['night_orders']>=2).sum()):,} of {len(fu):,} buyers (≥2 orders, Wks 9–16)",
            tone="pos",
            scope="Night Buyers (Wks 9–16)",
            night_scope=True,
        ),
        unsafe_allow_html=True,
    )
    c7.markdown(
        _kpi_card(
            "On-Time Delivery %",
            f"{k_slice['on_time_pct']:.2f}%",
            f"Night: {k_night['on_time_pct']:.2f}% · Day: {k_day['on_time_pct']:.2f}%",
            scope="Filtered Slice",
        ),
        unsafe_allow_html=True,
    )
    c8.markdown(
        _kpi_card(
            "Refund Rate (% of GMV)",
            f"{k_slice['refund_rate_pct']:.2f}%",
            f"Night: {k_night['refund_rate_pct']:.2f}% · Day: {k_day['refund_rate_pct']:.2f}%",
            tone="neg",
            scope="Filtered Slice",
        ),
        unsafe_allow_html=True,
    )

    # Clear executive verdict distinguishing overall vs night economics
    ans_j = data["ans_json"]
    exp_j = data["exp_json"]
    ue_j = data["ue_json"]
    st.markdown(
        f"""
        <div class="callout callout-warn">
          <strong>Executive Verdict — MODIFY (Do Not Expand Blindly, Do Not Stop Outright):</strong><br>
          Combined post-launch CM appears healthy at <strong>+₹77.13/order</strong> (+₹1.34 Cr) only because profitable daytime orders
          (<strong>+₹97.17/order</strong>) mask <strong>night-only losses of −₹21.52/order (−₹6.32 L in 8 weeks)</strong>.
          Yet core night demand is sticky (<strong>{ans_j['q8_night_repeat_rate_pct']:.2f}% repeat rate</strong>,
          <strong>{ans_j['q5_ontime_night_pct']:.2f}% on-time SLA</strong>). Because the free-delivery test's
          +{exp_j['novelty_trend']['week9_lift_pct']:.1f}% Week 9 lift decayed to <strong>{exp_j['novelty_trend']['week16_lift_pct']:+.2f}% by Week 16</strong>
          while waiving ₹3.94 L in delivery fees (−₹2.63 L net variable CM impact), the evidence-backed path is to
          <strong>(1) end free delivery</strong>, <strong>(2) keep Bengaluru &amp; Mumbai (4 stores each — projected +{_inr(ue_j['cfo_scenarios'][2]['cm_8w_inr'], 0)} / 8 wks)</strong>,
          and <strong>(3) pilot 2-hub consolidation in Gurugram &amp; Hyderabad</strong> (currently −₹5.29 L / 8 wks).
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Properly scaled Night vs Day comparison (no misleading ×10 hack!) + 16-week trend
    col_l, col_r = st.columns([1.15, 1.25])
    with col_l:
        fig_nd = make_subplots(
            rows=1, cols=3,
            subplot_titles=("CM / Order (₹)", "On-Time (%)", "Refund Rate (%)"),
            horizontal_spacing=0.11,
        )
        periods_x = ["Night", "Day"]
        bar_cols = [AMBER, BLUE]
        fig_nd.add_trace(
            go.Bar(x=periods_x, y=[k_night["cm_per_order"], k_day["cm_per_order"]], marker_color=bar_cols,
                   text=[_inr(k_night["cm_per_order"], 1), _inr_signed(k_day["cm_per_order"], 1)], textposition="outside", showlegend=False),
            row=1, col=1,
        )
        fig_nd.add_trace(
            go.Bar(x=periods_x, y=[k_night["on_time_pct"], k_day["on_time_pct"]], marker_color=bar_cols,
                   text=[f"{k_night['on_time_pct']:.1f}%", f"{k_day['on_time_pct']:.1f}%"], textposition="outside", showlegend=False),
            row=1, col=2,
        )
        fig_nd.add_trace(
            go.Bar(x=periods_x, y=[k_night["refund_rate_pct"], k_day["refund_rate_pct"]], marker_color=bar_cols,
                   text=[f"{k_night['refund_rate_pct']:.2f}%", f"{k_day['refund_rate_pct']:.2f}%"], textposition="outside", showlegend=False),
            row=1, col=3,
        )
        fig_nd.update_yaxes(range=[-40, 125], row=1, col=1)
        fig_nd.update_yaxes(range=[0, 102], row=1, col=2)
        fig_nd.update_yaxes(range=[0, 3.8], row=1, col=3)
        fig_nd.add_hline(y=0, line_color=NAVY, line_width=0.9, row=1, col=1)
        fig_nd.update_layout(title="Night vs Day Core Metrics (Independent Scales)")
        st.plotly_chart(_style_fig(fig_nd, 355), use_container_width=True)

    with col_r:
        wk_all = cube_all[
            (cube_all["city_clean"].isin(sel_cities))
            & (cube_all["experiment_group"].isin(sel_exp))
        ].groupby(["week", "is_night"], as_index=False)["orders"].sum()
        wk_all["Period"] = wk_all["is_night"].map({1: "Night (00–04 IST)", 0: "Day (Other)"})
        fig2 = px.bar(
            wk_all, x="week", y="orders", color="Period",
            color_discrete_map={"Night (00–04 IST)": AMBER, "Day (Other)": BLUE},
            title="16-Week Delivered Orders (Full History; Launch = Week 9)",
            labels={"week": "Study Week", "orders": "Delivered Orders"},
        )
        fig2.add_vline(x=8.5, line_dash="dash", line_color=CORAL, annotation_text="Launch (28 Sep)")
        fig2.update_xaxes(dtick=1)
        st.plotly_chart(_style_fig(fig2, 355), use_container_width=True)

    # City snapshot table (explicitly showing Combined CM vs Night-Only CM side by side!)
    st.markdown('<div class="section-title">City Snapshot — Combined Slice vs Night-Only CM</div>', unsafe_allow_html=True)
    city_all = f_post.groupby("city_clean", as_index=False).agg(
        Orders=("orders", "sum"),
        Gross_GMV=("gmv", "sum"),
        Refunds=("refund_gmv", "sum"),
        Total_CM=("contribution_margin", "sum"),
        On_Time=("on_time_orders", "sum"),
    )
    city_n = f_post_night.groupby("city_clean", as_index=False).agg(
        Night_Orders=("orders", "sum"),
        Night_CM=("contribution_margin", "sum"),
    )
    city_snap = city_all.merge(city_n, on="city_clean", how="left").fillna(0)
    city_snap["Net GMV"] = city_snap["Gross_GMV"] - city_snap["Refunds"]
    city_snap["AOV"] = city_snap["Gross_GMV"] / city_snap["Orders"]
    city_snap["On-Time"] = 100 * city_snap["On_Time"] / city_snap["Orders"]
    city_snap["Refund Rate"] = 100 * city_snap["Refunds"] / city_snap["Gross_GMV"]
    city_snap["Combined CM/Ord"] = city_snap["Total_CM"] / city_snap["Orders"]
    city_snap["Night CM/Ord"] = city_snap.apply(
        lambda r: r["Night_CM"] / r["Night_Orders"] if r["Night_Orders"] > 0 else 0.0, axis=1
    )
    city_snap = city_snap.sort_values("Net GMV", ascending=False)
    disp = pd.DataFrame({
        "City": city_snap["city_clean"],
        "Orders (Slice)": city_snap["Orders"].map(lambda v: f"{int(v):,}"),
        "Net GMV": city_snap["Net GMV"].map(lambda v: _inr(v, 0)),
        "AOV": city_snap["AOV"].map(lambda v: _inr(v, 2)),
        "On-Time %": city_snap["On-Time"].map(lambda v: f"{v:.2f}%"),
        "Refund %": city_snap["Refund Rate"].map(lambda v: f"{v:.2f}%"),
        "Combined CM / Ord": city_snap["Combined CM/Ord"].map(lambda v: _inr_signed(v, 2)),
        "Night Orders": city_snap["Night_Orders"].map(lambda v: f"{int(v):,}"),
        "Night CM / Ord": city_snap["Night CM/Ord"].map(lambda v: _inr_signed(v, 2)),
    })
    st.dataframe(disp, use_container_width=True, hide_index=True)


# ===========================================================================
# PAGE 2: NIGHT VS DAY ANALYSIS
# ===========================================================================
elif page == "2. Night vs Day Analysis":
    st.markdown('<div class="section-title">Hourly Order Distribution &amp; Profitability (Post-Launch IST)</div>', unsafe_allow_html=True)
    hr = f_post_nd.groupby(["hour_ist", "is_night"], as_index=False).agg(
        orders=("orders", "sum"), gmv=("gmv", "sum"), refund_gmv=("refund_gmv", "sum"),
        cm=("contribution_margin", "sum"), on_time=("on_time_orders", "sum"),
    )
    hr["Period"] = hr["is_night"].map({1: "Night (00–04 IST)", 0: "Day (Other)"})
    hr["aov"] = hr["gmv"] / hr["orders"]
    hr["on_time_pct"] = 100 * hr["on_time"] / hr["orders"]
    hr["refund_pct"] = 100 * hr["refund_gmv"] / hr["gmv"]
    hr["cm_per_order"] = hr["cm"] / hr["orders"]

    fig_hr = px.bar(
        hr, x="hour_ist", y="orders", color="Period",
        color_discrete_map={"Night (00–04 IST)": AMBER, "Day (Other)": BLUE},
        title="Orders by Hour of Day (IST) — Stores Closed 04:00–05:59 IST",
        labels={"hour_ist": "Hour of Day (IST)", "orders": "Delivered Orders"},
    )
    fig_hr.update_xaxes(dtick=1)
    st.plotly_chart(_style_fig(fig_hr, 360), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        fig_aov = px.line(
            hr, x="hour_ist", y="aov", markers=True,
            color_discrete_sequence=[BLUE],
            title="Average Order Value (₹) by Hour",
            labels={"hour_ist": "Hour (IST)", "aov": "AOV (₹)"},
        )
        fig_aov.add_vrect(x0=-0.5, x1=3.5, fillcolor=AMBER, opacity=0.10, line_width=0, annotation_text="Night")
        fig_aov.update_xaxes(dtick=1)
        st.plotly_chart(_style_fig(fig_aov, 335), use_container_width=True)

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
        st.plotly_chart(_style_fig(fig_ot, 335), use_container_width=True)

    c3, c4 = st.columns(2)
    with c3:
        nd_gmv = f_post_nd.groupby("is_night", as_index=False).agg(gmv=("gmv", "sum"), refund_gmv=("refund_gmv", "sum"))
        nd_gmv["Period"] = nd_gmv["is_night"].map({1: "Night (00–04 IST)", 0: "Day (Other)"})
        nd_gmv["Net GMV (₹ Cr)"] = (nd_gmv["gmv"] - nd_gmv["refund_gmv"]) / 1e7
        fig_ng = px.bar(
            nd_gmv, x="Period", y="Net GMV (₹ Cr)", color="Period", text_auto=".2f",
            color_discrete_map={"Night (00–04 IST)": AMBER, "Day (Other)": BLUE},
            title="Net GMV: Night vs Day (₹ Crore)",
        )
        fig_ng.update_layout(showlegend=False)
        st.plotly_chart(_style_fig(fig_ng, 325), use_container_width=True)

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
        st.plotly_chart(_style_fig(fig_cmh, 325), use_container_width=True)

    st.markdown(
        """
        <div class="callout callout-amber">
          <strong>Key Operational Tradeoff (Post-Launch Full Baseline):</strong>
          Night on-time % appears higher (<strong>80.31%</strong> vs 66.58% day) <strong>because the promised SLA is 50% longer at night (15.0 min vs 10.0 min day)</strong> —
          actual delivery is actually <strong>37% slower</strong> (<strong>12.51 min</strong> night vs <strong>9.12 min</strong> day).
          Meanwhile, <strong>refund rate is 50% higher</strong> (2.72% vs 1.81%), cancellations rise (4.10% vs 2.49%),
          and <strong>71.8% of night volume</strong> concentrates in 00:00–01:59 IST.
        </div>
        """,
        unsafe_allow_html=True,
    )


# ===========================================================================
# PAGE 3: UNIT ECONOMICS
# ===========================================================================
elif page == "3. Unit Economics":
    ns = _compute_cm_frame(f_post_night)
    nn = ns["orders"]

    # Explicit Cost Component KPI Strip (filtered night slice)
    u1, u2, u3, u4, u5 = st.columns(5)
    u1.markdown(_kpi_card("Rider Payouts", _inr(ns["rider"] / 1e5, 2) + " L", f"{_inr(ns['rider']/nn, 2)}/ord (vs ₹34 day)" if nn else "—", scope="Night Slice", night_scope=True), unsafe_allow_html=True)
    u2.markdown(_kpi_card("Store Fixed Cost", _inr(ns["nsc"] / 1e5, 2) + " L", f"{_inr(ns['nsc']/nn, 2)}/ord (₹2,300/store-night)" if nn else "—", scope="Night Slice", night_scope=True), unsafe_allow_html=True)
    u3.markdown(_kpi_card("Free-Del Subsidy Waived", _inr(ns["fd_subsidy"] / 1e5, 2) + " L", "₹25 waived × free-delivery orders", scope="Night Slice", night_scope=True), unsafe_allow_html=True)
    u4.markdown(_kpi_card("Refunded GMV", _inr(ns["refund_gmv"] / 1e5, 2) + " L", f"22% margin loss ≈ {_inr(0.22*ns['refund_gmv']/1e5, 2)} L", tone="neg", scope="Night Slice", night_scope=True), unsafe_allow_html=True)
    u5.markdown(_kpi_card("Night CM (Ex-Refund)", _inr(ns["cm"] / 1e5, 2) + " L", f"{_inr(ns['cm_per_order'], 2)}/ord (cost_sheet formula)" if nn else "—", tone="pos" if ns["cm"] >= 0 else "neg", scope="Night Slice", night_scope=True), unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="callout">
          <strong>Why Night Delivery Loses Money (Formula from <code>cost_sheet.json</code>):</strong>
          <code>Net Revenue = 22% × (GMV − Discount) + Delivery Fee</code> &nbsp;|&nbsp;
          <code>CM = Net Revenue − Rider Payout − Packaging (₹7) − Night Store Cost (₹2,300/store-night)</code>.<br>
          Compared to daytime, night orders earn <strong>lower gross margin</strong> (₹475 vs ₹575 AOV), face <strong>71% higher rider cost</strong> (₹58 vs ₹34),
          absorb <strong>₹70.23/order in fixed store-night cost</strong> (all 896 store-nights included via spine; 0 zero-order store-nights),
          and waive <strong>₹25/order</strong> on free-delivery orders.
          <strong>Refund sensitivity (post-launch night):</strong> −₹21.52/order (formula) → <strong>−₹24.36/order</strong> (less 22% lost margin on refunds) → <strong>−₹34.44/order</strong> (less 100% of refunded GMV).
        </div>
        """,
        unsafe_allow_html=True,
    )
    if is_partial_filter:
        st.caption("ℹ️ When filtering by hour band or a single experiment arm, night store cost shown per order is proportionally pre-allocated from the full store-night spine.")

    if nn > 0:
        wf_x = ["Gross Rev\n(22% GMV)", "Promo Disc\n(−22% Disc)", "Delivery\nFee", "Net\nRevenue", "Rider\nCost", "Packaging\nCost", "Night Store\nFixed Cost", "Contribution\nMargin"]
        gross_m = 0.22 * ns["gmv"] / nn
        disc_m = -0.22 * ns["discount"] / nn
        fee_m = ns["delivery_fee"] / nn
        rider_m = -ns["rider"] / nn
        pkg_m = -ns["pkg"] / nn
        nsc_m = -ns["nsc"] / nn
        fig_wf = go.Figure(go.Waterfall(
            orientation="v",
            measure=["relative", "relative", "relative", "total", "relative", "relative", "relative", "total"],
            x=wf_x,
            y=[gross_m, disc_m, fee_m, 0, rider_m, pkg_m, nsc_m, 0],
            text=[f"₹{gross_m:.1f}", f"−₹{abs(disc_m):.1f}", f"+₹{fee_m:.1f}", f"₹{ns['net_rev']/nn:.1f}",
                  f"−₹{abs(rider_m):.1f}", f"−₹{abs(pkg_m):.1f}", f"−₹{abs(nsc_m):.1f}", _inr(ns["cm_per_order"], 2)],
            textposition="outside",
            increasing=dict(marker=dict(color=TEAL)),
            decreasing=dict(marker=dict(color=CORAL)),
            totals=dict(marker=dict(color=NAVY)),
        ))
        fig_wf.update_layout(title="Per-Night-Order Profit Bridge (₹ / Order, Filtered Night Slice)")
        st.plotly_chart(_style_fig(fig_wf, 385), use_container_width=True)

    # Plain-English Breakeven Callout
    be = data["ue_json"]["breakeven"]
    st.markdown(
        f"""
        <div class="callout callout-amber">
          <strong>Stakeholder Break-Even Guide (per Night-Enabled Store per Night):</strong>
          Every open night store costs <strong>₹2,300/night</strong> before its first order.
          At the <strong>₹25 delivery fee</strong>, each order contributes <strong>₹{be['var_cm_control_25fee_inr']:.2f}</strong> toward fixed cost →
          needs <strong>{be['orders_per_store_night_breakeven_25fee']:.1f} orders/store-night</strong> to break even.
          With <strong>free delivery (₹0 fee)</strong>, variable contribution drops to <strong>₹{be['var_cm_free_delivery_inr']:.2f}/order</strong> →
          needs <strong>{be['orders_per_store_night_breakeven_free_del']:.1f} orders/store-night</strong> (+66% more volume!).
          <strong>Result:</strong> Bengaluru (45.0) &amp; Mumbai (40.1) already beat the ₹25-fee break-even; Hyderabad (22.6) &amp; Gurugram (23.4) fall far short.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        # Dynamic city P&L from filtered night slice alongside ₹25-fee baseline counterfactual
        city_ue_full = pd.DataFrame(data["ue_json"]["by_city_night"])
        city_filt = f_post_night.groupby("city_clean", as_index=False).agg(
            filt_orders=("orders", "sum"), filt_cm=("contribution_margin", "sum")
        )
        city_filt["filt_cm_per_ord"] = city_filt["filt_cm"] / city_filt["filt_orders"]
        city_ue = city_ue_full[city_ue_full["city_clean"].isin(sel_cities)].merge(city_filt, on="city_clean", how="left").sort_values("filt_cm_per_ord")
        fig_c = go.Figure()
        fig_c.add_trace(go.Bar(
            name="Filtered Night CM / Ord", y=city_ue["city_clean"], x=city_ue["filt_cm_per_ord"],
            orientation="h", marker_color=[CORAL if v < 0 else TEAL for v in city_ue["filt_cm_per_ord"]],
            text=[_inr(v, 2) for v in city_ue["filt_cm_per_ord"]], textposition="outside",
        ))
        fig_c.add_trace(go.Bar(
            name="Baseline @ ₹25 Fee (ctrl×2)", y=city_ue["city_clean"], x=city_ue["est_cm_per_order_ctrl_x2_vol"],
            orientation="h", marker_color=BLUE, opacity=0.82,
            text=[_inr_signed(v, 2) for v in city_ue["est_cm_per_order_ctrl_x2_vol"]], textposition="outside",
        ))
        fig_c.add_vline(x=0, line_color=NAVY, line_width=1.2)
        fig_c.update_layout(barmode="group", title="Night CM / Order by City: Filtered vs ₹25 Fee Estimate", xaxis_title="₹ per Night Order")
        st.plotly_chart(_style_fig(fig_c, 355), use_container_width=True)

    with c2:
        be25 = be["orders_per_store_night_breakeven_25fee"]
        befd = be["orders_per_store_night_breakeven_free_del"]
        fig_be = px.bar(
            city_ue, x="city_clean", y="orders_per_store_night", color="city_clean",
            color_discrete_map={"Hyderabad": CORAL, "Gurugram": AMBER, "Mumbai": BLUE, "Bengaluru": TEAL},
            title="Avg Orders / Store-Night vs Break-Even (Full Wks 9–16)",
            labels={"city_clean": "City", "orders_per_store_night": "Orders / Store-Night"},
            text_auto=".1f",
        )
        fig_be.add_hline(y=be25, line_dash="dash", line_color=TEAL, annotation_text=f"₹25 Fee BE ({be25:.1f})")
        fig_be.add_hline(y=befd, line_dash="dot", line_color=CORAL, annotation_text=f"Free Del BE ({befd:.1f})")
        fig_be.update_yaxes(range=[0, 72])
        fig_be.update_layout(showlegend=False)
        st.plotly_chart(_style_fig(fig_be, 355), use_container_width=True)

    c3, c4 = st.columns([1.15, 0.95])
    with c3:
        st_df = data["ue_store_df"][data["ue_store_df"]["city_clean"].isin(sel_cities)].sort_values("cm_per_order")
        fig_st = px.bar(
            st_df, x="cm_per_order", y="store_id", orientation="h",
            color="city_clean",
            color_discrete_map={"Bengaluru": TEAL, "Mumbai": BLUE, "Gurugram": AMBER, "Hyderabad": CORAL},
            title="Night CM / Order by Store (Full Wks 9–16 — Only SBEN01 > ₹0)",
            labels={"cm_per_order": "₹ / Night Order", "store_id": "Store ID", "city_clean": "City"},
        )
        fig_st.add_vline(x=0, line_color=NAVY, line_width=1)
        st.plotly_chart(_style_fig(fig_st, 420), use_container_width=True)

    with c4:
        wk_ue = f_post_night.groupby("week", as_index=False).agg(
            net_revenue=("net_revenue", "sum"),
            rider_cost=("rider_cost", "sum"),
            night_store_cost=("night_store_cost", "sum"),
        )
        fig_wk = go.Figure()
        fig_wk.add_trace(go.Bar(x=wk_ue["week"], y=wk_ue["net_revenue"] / 1e5, name="Net Rev (₹L)", marker_color=TEAL))
        fig_wk.add_trace(go.Bar(x=wk_ue["week"], y=wk_ue["rider_cost"] / 1e5, name="Rider (₹L)", marker_color=AMBER))
        fig_wk.add_trace(go.Bar(x=wk_ue["week"], y=wk_ue["night_store_cost"] / 1e5, name="Store Fixed (₹L)", marker_color=CORAL))
        fig_wk.update_layout(barmode="group", title="Weekly Night Revenue vs Cost Blocks (Filtered, ₹L)", xaxis_title="Week", yaxis_title="₹ Lakhs")
        fig_wk.update_xaxes(dtick=1)
        st.plotly_chart(_style_fig(fig_wk, 420), use_container_width=True)

    st.markdown('<div class="section-title">CFO Decision Scenarios (8-Week &amp; Annualized CM — Full Baseline)</div>', unsafe_allow_html=True)
    sc_raw = pd.DataFrame(data["ue_json"]["cfo_scenarios"])
    sc_disp = pd.DataFrame({
        "Scenario": sc_raw["scenario"],
        "8w Orders": sc_raw["orders_8w"].map(lambda v: f"{int(v):,}"),
        "8w CM": sc_raw["cm_8w_inr"].map(lambda v: _inr_signed(v, 0)),
        "CM / Order": sc_raw["cm_per_order_inr"].map(lambda v: _inr_signed(v, 2)),
        "Annualized CM": sc_raw["annualized_cm_inr"].map(lambda v: _inr_signed(v, 0)),
    })
    st.dataframe(sc_disp, use_container_width=True, hide_index=True)
    st.caption("*Scenarios C & D assume consolidating Gurugram & Hyderabad from 4 stores to 2 night hubs cuts fixed store-night cost by 50%. Validate actual demand retention with a 4-week pilot.")
    st.download_button(
        "Download City Unit Economics CSV",
        city_ue_full.to_csv(index=False).encode("utf-8"),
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

    st.markdown(
        f"""
        <div class="callout">
          <strong>Experimental Design (Full Randomized ITT Population — Unfiltered for Valid Causality):</strong>
          On <strong>28 Sep 2026</strong>, all <strong>42,000 customers</strong> were randomly assigned at user level:
          <strong>Treatment (Free Delivery):</strong> {bal['n_free_delivery']:,} users (₹0 night delivery fee) vs
          <strong>Control:</strong> {bal['n_control']:,} users (₹25 night delivery fee).
          Daytime delivery fee remained ₹15 for both groups. Analysis uses <code>customer_id</code> (not individual orders) with Welch t-tests,
          two-proportion z-test, and 3,000-iteration bootstrap 95% CIs.
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card("Assigned Users (SRM Check)", f"{bal['n_free_delivery']+bal['n_control']:,}", f"FD: {bal['n_free_delivery']:,} · Ctrl: {bal['n_control']:,} · p={bal['srm_p_value']:.3f}", tone="pos", scope="Randomization Check"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Night Conversion Rate", f"{conv['free_delivery_pct']:.2f}% vs {conv['control_pct']:.2f}%", f"Diff: +{conv['abs_diff_pp']:.2f} pp · p={conv['p_value']:.3f} (Not Sig.)", scope="ITT · 2-Prop Z"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Orders / Assigned User", f"{ords['free_delivery_mean']:.4f} vs {ords['control_mean']:.4f}", f"Pooled Lift: +{ords['rel_lift_pct']:.2f}% · W16: {nt['week16_lift_pct']:+.2f}%", tone="pos", scope="ITT · Wks 9–16"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("Var. CM / Assigned User", f"{_inr(vcm['free_delivery_mean'], 2)} vs {_inr(vcm['control_mean'], 2)}", f"Net Impact: {_inr(exp_j['incremental_impact']['incremental_var_cm_8w_inr'], 0)} (8w)", tone="neg", scope="ITT · Wks 9–16"), unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="callout callout-warn">
          <strong>Did Free Delivery Produce a Meaningful Business Improvement? NO.</strong>
          (1) <strong>No new-buyer lift:</strong> night buyer conversion was {conv['free_delivery_pct']:.2f}% vs {conv['control_pct']:.2f}% (p = {conv['p_value']:.3f}, not significant).
          (2) <strong>Novelty collapse:</strong> pooled +{ords['rel_lift_pct']:.2f}% order lift decayed at <strong>{nt['slope_pct_pts_per_week']:.2f} pp/week</strong>
          (R² = {nt['r_squared']:.2f}, p = {nt['p_value']:.4f}), falling from <strong>+{nt['week9_lift_pct']:.2f}% (W9)</strong> to
          <strong>{nt['week16_lift_pct']:+.2f}% (W16, p = {exp_j['weekly_novelty'][-1]['p_value']:.3f}, not significant)</strong>.
          (3) <strong>Margin destruction:</strong> incremental orders earned ₹37.26 vs ₹61.99 variable CM on control orders — losing <strong>₹2,63,248</strong> in variable CM (₹129.20 destroyed per incremental order).
        </div>
        """,
        unsafe_allow_html=True,
    )

    wk_e = data["exp_weekly_df"]
    c_l, c_r = st.columns([1.25, 1.0])
    with c_l:
        fig_nov = go.Figure()
        fig_nov.add_trace(go.Bar(
            x=wk_e["week"], y=wk_e["rel_lift_pct"],
            marker_color=[TEAL if p < 0.05 else MUTED for p in wk_e["p_value"]],
            text=[f"{v:+.2f}%" if abs(v) < 0.5 else f"{v:+.1f}%" for v in wk_e["rel_lift_pct"]],
            textposition="outside",
            name="Weekly Lift (teal: p<0.05, gray: n.s.)",
        ))
        trend_y = nt["intercept"] + nt["slope_pct_pts_per_week"] * wk_e["week"]
        fig_nov.add_trace(go.Scatter(
            x=wk_e["week"], y=trend_y, mode="lines",
            line=dict(color=CORAL, width=2.2, dash="dash"),
            name=f"Linear Trend ({nt['slope_pct_pts_per_week']:.2f} pp/wk)",
        ))
        fig_nov.add_hline(y=0, line_color=NAVY, line_width=1)
        fig_nov.update_yaxes(range=[-6, 45])
        fig_nov.update_xaxes(dtick=1)
        fig_nov.update_layout(title="Weekly Free-Delivery Lift (%) — Novelty Decay", xaxis_title="Study Week", yaxis_title="Lift vs Control (%)")
        st.plotly_chart(_style_fig(fig_nov, 370), use_container_width=True)

    with c_r:
        fig_wko = go.Figure()
        fig_wko.add_trace(go.Scatter(x=wk_e["week"], y=wk_e["free_delivery_orders_per_user"], mode="lines+markers", name="Free Delivery (₹0)", line=dict(color=TEAL, width=2.5)))
        fig_wko.add_trace(go.Scatter(x=wk_e["week"], y=wk_e["control_orders_per_user"], mode="lines+markers", name="Control (₹25)", line=dict(color=NAVY, width=2.5)))
        fig_wko.update_xaxes(dtick=1)
        fig_wko.update_layout(title="Weekly Night Orders per Assigned User", xaxis_title="Study Week", yaxis_title="Orders / Assigned User")
        st.plotly_chart(_style_fig(fig_wko, 370), use_container_width=True)

    c3, c4 = st.columns([1.25, 0.95])
    with c3:
        ci_tbl = pd.DataFrame([
            {
                "Metric (User-Level ITT)": "Night Conversion (%)",
                "Treatment (FD)": f"{conv['free_delivery_pct']:.2f}%",
                "Control (₹25)": f"{conv['control_pct']:.2f}%",
                "Effect (95% CI)": f"+{conv['abs_diff_pp']:.2f} pp [{conv['diff_ci95_pp'][0]:.2f}, {conv['diff_ci95_pp'][1]:.2f}]",
                "p-value / Sig.": f"p={conv['p_value']:.3f} — No",
            },
            {
                "Metric (User-Level ITT)": "Night Orders / User",
                "Treatment (FD)": f"{ords['free_delivery_mean']:.4f}",
                "Control (₹25)": f"{ords['control_mean']:.4f}",
                "Effect (95% CI)": f"+{ords['abs_diff']:.4f} [{ords['boot_ci95_low']:.4f}, {ords['boot_ci95_high']:.4f}]",
                "p-value / Sig.": "p<0.0001 — Yes (decays)",
            },
            {
                "Metric (User-Level ITT)": "Night AOV (₹/order)",
                "Treatment (FD)": _inr(exp_j["order_level_ratios"]["aov_free_delivery"], 2),
                "Control (₹25)": _inr(exp_j["order_level_ratios"]["aov_control"], 2),
                "Effect (95% CI)": f"{_inr_signed(exp_j['user_level_aov_test']['abs_diff'], 2)} [{exp_j['user_level_aov_test']['boot_ci95_low']:+.2f}, {exp_j['user_level_aov_test']['boot_ci95_high']:+.2f}]",
                "p-value / Sig.": f"p={exp_j['user_level_aov_test']['p_value']:.3f} — No",
            },
            {
                "Metric (User-Level ITT)": "Var. CM / User (₹)",
                "Treatment (FD)": _inr(vcm["free_delivery_mean"], 2),
                "Control (₹25)": _inr(vcm["control_mean"], 2),
                "Effect (95% CI)": f"{_inr_signed(vcm['abs_diff'], 2)} [{vcm['boot_ci95_low']:+.2f}, {vcm['boot_ci95_high']:+.2f}]",
                "p-value / Sig.": "p<0.0001 — Yes (neg.)",
            },
            {
                "Metric (User-Level ITT)": "Day Orders / User (Wks 9–16)",
                "Treatment (FD)": f"{exp_j['day_orders_cannibalization_check']['free_delivery_mean']:.3f}",
                "Control (₹25)": f"{exp_j['day_orders_cannibalization_check']['control_mean']:.3f}",
                "Effect (95% CI)": f"{exp_j['day_orders_cannibalization_check']['abs_diff']:+.3f} [{exp_j['day_orders_cannibalization_check']['boot_ci95_low']:+.3f}, {exp_j['day_orders_cannibalization_check']['boot_ci95_high']:+.3f}]",
                "p-value / Sig.": f"p={exp_j['day_orders_cannibalization_check']['p_value']:.3f} — No",
            },
        ])
        st.markdown('<div class="section-title">User-Level Statistical Inference Summary</div>', unsafe_allow_html=True)
        st.dataframe(ci_tbl, use_container_width=True, hide_index=True)

        bal_tbl = pd.DataFrame([
            {"Check": "Sample Ratio Mismatch (SRM)", "Result": f"{bal['share_free_delivery_pct']:.2f}% vs 50.00%", "p-value": f"{bal['srm_p_value']:.4f}", "Status": "PASS" if bal["srm_pass"] else "FAIL"},
            {"Check": "City Distribution (χ²)", "Result": f"χ² = {bal['city_chi2']:.3f}", "p-value": f"{bal['city_p_value']:.4f}", "Status": "PASS" if bal["city_p_value"] >= 0.05 else "CHECK"},
            {"Check": "Pre-Launch Orders / User", "Result": f"{bal['pre_launch_orders']['free_delivery_mean']:.3f} vs {bal['pre_launch_orders']['control_mean']:.3f}", "p-value": f"{bal['pre_launch_orders']['p_value']:.4f}", "Status": "PASS"},
            {"Check": "Pre-Launch GMV / User", "Result": f"₹{bal['pre_launch_gmv']['free_delivery_mean']:.1f} vs ₹{bal['pre_launch_gmv']['control_mean']:.1f}", "p-value": f"{bal['pre_launch_gmv']['p_value']:.4f}", "Status": "PASS"},
            {"Check": "Signup Tenure (days)", "Result": f"{bal['signup_tenure_days']['free_delivery_mean']:.1f} vs {bal['signup_tenure_days']['control_mean']:.1f}", "p-value": f"{bal['signup_tenure_days']['p_value']:.4f}", "Status": "PASS"},
        ])
        st.markdown('<div class="section-title">Randomization Balance Diagnostics</div>', unsafe_allow_html=True)
        st.dataframe(bal_tbl, use_container_width=True, hide_index=True)

    with c4:
        ec = data["exp_city_df"].sort_values("var_cm_diff_per_user")
        fig_ec = px.bar(
            ec, x="city", y="var_cm_diff_per_user",
            color_discrete_sequence=[CORAL],
            text=[_inr_signed(v, 2) for v in ec["var_cm_diff_per_user"]],
            title="Δ Var. CM / Assigned User by City (All Negative)",
            labels={"city": "City", "var_cm_diff_per_user": "Δ Var. CM / User (₹)"},
        )
        fig_ec.update_traces(textposition="outside")
        fig_ec.update_yaxes(range=[min(ec["var_cm_diff_per_user"]) * 1.25, 2])
        fig_ec.add_hline(y=0, line_color=NAVY)
        st.plotly_chart(_style_fig(fig_ec, 340), use_container_width=True)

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

    # Dynamic user-level slice respecting City & Experiment filters
    u_filt = users_all[
        (users_all["city_clean"].isin(sel_cities))
        & (users_all["experiment_group"].isin(sel_exp))
    ]
    nu = u_filt[u_filt["night_orders"] > 0]
    non_nu = u_filt[u_filt["night_orders"] == 0]
    rep_cnt = int((nu["night_orders"] >= 2).sum())
    rep_pct = 100.0 * rep_cnt / len(nu) if len(nu) else 0.0

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card("Unique Night Buyers", f"{len(nu):,}", f"{100*len(nu)/len(u_filt):.2f}% of {len(u_filt):,} users" if len(u_filt) else "—", scope="City/Exp Filtered", night_scope=True), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Night Repeat Rate", f"{rep_pct:.2f}%", f"{rep_cnt:,} / {len(nu):,} buyers placed ≥2 orders", tone="pos", scope="City/Exp Filtered", night_scope=True), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Avg Night Orders / Buyer", f"{nu['night_orders'].mean():.2f}" if len(nu) else "0.00", f"Active in {nu['night_weeks_active'].mean():.2f} of 8 wks avg" if len(nu) else "—", scope="City/Exp Filtered", night_scope=True), unsafe_allow_html=True)
    c4.markdown(_kpi_card("4-Wk Night Forecast", f"{int(fc['next_4w_forecast_total']):,}", f"Control-only scaled: {int(fc['next_4w_control_scaled_forecast']):,}", scope="Full Baseline W17–20"), unsafe_allow_html=True)

    st.markdown(
        f"""
        <div class="callout">
          <strong>Explicit Repeat-Rate Definition:</strong>
          <code>Night Repeat Rate = (Customers with ≥ 2 delivered night orders) ÷ (Customers with ≥ 1 delivered night order)</code>
          between <strong>28 Sep and 22 Nov 2026 IST</strong> (overall: 7,687 ÷ 8,968 = <strong>85.72%</strong>).
        </div>
        """,
        unsafe_allow_html=True,
    )

    c_l, c_r = st.columns(2)
    with c_l:
        bins = [0, 1, 2, 3, 5, 1000]
        labels = ["1 order", "2 orders", "3 orders", "4–5 orders", "6+ orders"]
        fd_df = pd.cut(nu["night_orders"], bins=bins, labels=labels).value_counts().reindex(labels, fill_value=0).reset_index()
        fd_df.columns = ["order_bucket", "customers"]
        fd_df["pct"] = 100.0 * fd_df["customers"] / len(nu) if len(nu) else 0.0
        fig_fq = px.bar(
            fd_df, x="order_bucket", y="customers",
            text=[f"{int(r.customers):,}\n({r.pct:.1f}%)" for r in fd_df.itertuples()],
            color_discrete_sequence=[AMBER],
            title=f"Night Order Frequency Distribution ({len(nu):,} Night Buyers)",
            labels={"order_bucket": "Post-Launch Night Orders", "customers": "Unique Customers"},
        )
        fig_fq.update_traces(textposition="outside")
        fig_fq.update_yaxes(range=[0, fd_df["customers"].max() * 1.22 if len(fd_df) and fd_df["customers"].max() > 0 else 10])
        st.plotly_chart(_style_fig(fig_fq, 355), use_container_width=True)

    with c_r:
        xt_df = pd.DataFrame([
            {"Period": "Pre-Launch (Wks 1–8)", "User Type": "Night Buyers", "Avg Day Orders": float(nu["day_pre_orders"].mean()) if len(nu) else 0},
            {"Period": "Pre-Launch (Wks 1–8)", "User Type": "Other Users", "Avg Day Orders": float(non_nu["day_pre_orders"].mean()) if len(non_nu) else 0},
            {"Period": "Post-Launch (Wks 9–16)", "User Type": "Night Buyers", "Avg Day Orders": float(nu["day_post_orders"].mean()) if len(nu) else 0},
            {"Period": "Post-Launch (Wks 9–16)", "User Type": "Other Users", "Avg Day Orders": float(non_nu["day_post_orders"].mean()) if len(non_nu) else 0},
        ])
        fig_xt = px.bar(
            xt_df, x="Period", y="Avg Day Orders", color="User Type", barmode="group", text_auto=".3f",
            color_discrete_map={"Night Buyers": AMBER, "Other Users": BLUE},
            title="Bonus A: Cross-Time Day Orders (Night Buyers vs Others)",
        )
        fig_xt.update_traces(textposition="outside")
        fig_xt.update_yaxes(range=[0, 4.4])
        st.plotly_chart(_style_fig(fig_xt, 355), use_container_width=True)

    st.caption(
        f"Overall cross-time test (N = 42,000): pre-launch diff = {ct['pre_diff']:+.3f} (p = {ct['pre_p_value']:.3f}); "
        f"post-launch diff = {ct['post_diff']:+.3f} (p = {ct['post_p_value']:.3f}); diff-in-diff = {ct['did_diff']:+.3f} (p = {ct['did_p_value']:.3f}) — "
        "night orders appear purely additive with no statistically significant daytime cannibalization or spillover."
    )

    st.markdown('<div class="section-title">Weekly Night Cohort Retention (Full Post-Launch Baseline, %)</div>', unsafe_allow_html=True)
    coh = data["cohort_df"].copy().astype(float)
    coh_masked = coh.where(coh > 0)
    coh_masked.index = [f"Week {i}" for i in coh.index]
    coh_masked.columns = [f"W+{c}" for c in coh.columns]
    text_mat = coh_masked.map(lambda v: f"{v:.0f}%" if pd.notna(v) else "")
    fig_coh = go.Figure(data=go.Heatmap(
        z=coh_masked.values,
        x=list(coh_masked.columns),
        y=list(coh_masked.index),
        text=text_mat.values,
        texttemplate="%{text}",
        colorscale="Teal",
        zmin=0,
        zmax=100,
        hovertemplate="Cohort: %{y}<br>Offset: %{x}<br>Retained: %{z:.1f}%<extra></extra>",
        colorbar=dict(title="Retention %"),
    ))
    fig_coh.update_layout(
        title="Night Buyer Retention Heatmap by First Night-Order Week (W+0 = 100%)",
        yaxis=dict(autorange="reversed"),
        xaxis=dict(side="top"),
    )
    st.plotly_chart(_style_fig(fig_coh, 360), use_container_width=True)
    st.caption(
        "Retention trend: across every launch cohort (W9–W15), ~31.1–34.0% of night buyers return the very next week (W+1), "
        "and retention holds steady at **27.3–33.2% through W+7** — classic evidence of a stable, recurring core cohort rather than a one-time novelty drop."
    )

    st.markdown('<div class="section-title">Bonus B: Four-Week Night Demand Forecast (Full Baseline, Wks 17–20)</div>', unsafe_allow_html=True)
    fdf = data["forecast_df"].copy()
    hist = fdf[fdf["series_type"] == "actual"]
    fcast = fdf[fdf["series_type"] == "forecast"]
    fig_fc = go.Figure()
    fig_fc.add_trace(go.Scatter(x=hist["date_ist"], y=hist["actual_orders"], mode="lines+markers", name="Actual Night Orders", line=dict(color=NAVY, width=2)))
    fig_fc.add_trace(go.Scatter(x=fcast["date_ist"], y=fcast["ci95_high"], mode="lines", line=dict(width=0), showlegend=False))
    fig_fc.add_trace(go.Scatter(x=fcast["date_ist"], y=fcast["ci95_low"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(13,148,136,0.14)", name="95% Interval"))
    fig_fc.add_trace(go.Scatter(x=fcast["date_ist"], y=fcast["ci80_high"], mode="lines", line=dict(width=0), showlegend=False))
    fig_fc.add_trace(go.Scatter(x=fcast["date_ist"], y=fcast["ci80_low"], mode="lines", line=dict(width=0), fill="tonexty", fillcolor="rgba(13,148,136,0.28)", name="80% Interval"))
    fig_fc.add_trace(go.Scatter(x=fcast["date_ist"], y=fcast["forecast_orders"], mode="lines+markers", name=f"Forecast ({fc['selected_model']})", line=dict(color=TEAL, width=2.4)))
    fig_fc.add_trace(go.Scatter(x=fcast["date_ist"], y=fcast["ctrl_forecast_orders"], mode="lines", name="Control-Only Scaled (No Promo)", line=dict(color=AMBER, width=2, dash="dash")))
    fig_fc.update_layout(title="Daily Night Demand: Historical (28 Sep–22 Nov) vs Forecast (23 Nov–20 Dec 2026)", xaxis_title="Date (IST)", yaxis_title="Delivered Night Orders / Day")
    st.plotly_chart(_style_fig(fig_fc, 385), use_container_width=True)
    bt_best = fc["backtest_metrics"][fc["selected_model"]]
    st.caption(
        f"14-day holdout backtest (Wks 15–16) — {fc['selected_model']}: "
        f"RMSE = {bt_best['rmse']:.2f}, MAE = {bt_best['mae']:.2f}, MAPE = {bt_best['mape_pct']:.2f}%. "
        f"95% interval for Wks 17–20 total: {int(fc['next_4w_forecast_ci95'][0]):,}–{int(fc['next_4w_forecast_ci95'][1]):,} orders."
    )


# ===========================================================================
# PAGE 6: DATA QUALITY
# ===========================================================================
elif page == "6. Data Quality":
    cl = data["clean_json"]
    recon_check = (
        cl["raw_rows"]
        - cl["total_duplicate_order_id_rows_removed"]
        - cl["test_rows_removed_after_dedup"]
        - cl["clean_refund_rows_unique"]
        - cl["clean_cancelled_orders_all_16w"]
    )
    assert recon_check == cl["clean_delivered_orders_all_16w"], "Row reconciliation mismatch!"

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(_kpi_card("Raw Order Rows", f"{cl['raw_rows']:,}", "Preserved untouched in raw source", scope="Full 16 Weeks"), unsafe_allow_html=True)
    c2.markdown(_kpi_card("Duplicates Removed", f"{cl['total_duplicate_order_id_rows_removed']:,}", f"{cl['exact_full_row_duplicates']:,} exact + {cl['hidden_cross_format_duplicates']:,} hidden", tone="neg", scope="Step 5 Dedup"), unsafe_allow_html=True)
    c3.markdown(_kpi_card("Raw UTC Rows", f"{cl['raw_utc_rows']:,}", f"{cl['post_launch_delivered_utc_misclassified']:,} post-launch would flip night/day", scope="Step 3 IST Fix"), unsafe_allow_html=True)
    c4.markdown(_kpi_card("Clean Delivered (16 wks)", f"{cl['clean_delivered_orders_all_16w']:,}", f"Post-launch (Wks 9–16): {cl['post_launch_delivered_orders']:,}", tone="pos", scope="Reconciled ✅"), unsafe_allow_html=True)

    c_l, c_r = st.columns([1.25, 0.95])
    with c_l:
        wf_dq = go.Figure(go.Waterfall(
            x=["Raw Rows", "Duplicate\norder_ids", "QA / Test\nOrders", "Refund Rows\n(linked 1:1)", "Cancelled\nOrders", "Clean\nDelivered"],
            measure=["absolute", "relative", "relative", "relative", "relative", "total"],
            y=[cl["raw_rows"], -cl["total_duplicate_order_id_rows_removed"], -cl["test_rows_removed_after_dedup"],
               -cl["clean_refund_rows_unique"], -cl["clean_cancelled_orders_all_16w"], 0],
            text=[f"{cl['raw_rows']:,}", f"−{cl['total_duplicate_order_id_rows_removed']:,}", f"−{cl['test_rows_removed_after_dedup']:,}",
                  f"−{cl['clean_refund_rows_unique']:,}", f"−{cl['clean_cancelled_orders_all_16w']:,}", f"{cl['clean_delivered_orders_all_16w']:,}"],
            textposition="outside",
            decreasing=dict(marker=dict(color=CORAL)),
            totals=dict(marker=dict(color=TEAL)),
        ))
        wf_dq.update_yaxes(range=[0, 395000])
        wf_dq.update_layout(title="Raw-to-Clean Order Reconciliation Waterfall")
        st.plotly_chart(_style_fig(wf_dq, 375), use_container_width=True)

    with c_r:
        recon_df = pd.DataFrame([
            {"Stage": "Raw orders.csv rows", "Delta": f"{cl['raw_rows']:,}", "Running Total": f"{cl['raw_rows']:,}"},
            {"Stage": "− Duplicate order_ids (1,133 exact + 2,569 hidden)", "Delta": f"−{cl['total_duplicate_order_id_rows_removed']:,}", "Running Total": f"{cl['raw_rows']-cl['total_duplicate_order_id_rows_removed']:,}"},
            {"Stage": "− QA / test orders (C_TEST_QA, ₹1 GMV)", "Delta": f"−{cl['test_rows_removed_after_dedup']:,}", "Running Total": f"{cl['clean_all_statuses_rows']:,}"},
            {"Stage": "− Refund '-R' rows (linked 1-to-1 to DELIVERED)", "Delta": f"−{cl['clean_refund_rows_unique']:,}", "Running Total": f"{cl['clean_all_statuses_rows']-cl['clean_refund_rows_unique']:,}"},
            {"Stage": "− Cancelled orders (kept in clean_orders)", "Delta": f"−{cl['clean_cancelled_orders_all_16w']:,}", "Running Total": f"{cl['clean_delivered_orders_all_16w']:,}"},
            {"Stage": "Clean delivered orders (16 weeks)", "Delta": "=", "Running Total": f"{cl['clean_delivered_orders_all_16w']:,}"},
            {"Stage": "  ↳ Pre-launch (Wks 1–8, day only)", "Delta": "subset", "Running Total": f"{cl['clean_delivered_orders_all_16w']-cl['post_launch_delivered_orders']:,}"},
            {"Stage": "  ↳ Post-launch (Wks 9–16, night + day)", "Delta": "subset", "Running Total": f"{cl['post_launch_delivered_orders']:,}"},
        ])
        st.markdown('<div class="section-title">Exact Row Reconciliation Check</div>', unsafe_allow_html=True)
        st.dataframe(recon_df, use_container_width=True, hide_index=True)

    ca = data["city_audit"].sort_values("raw_rows", ascending=False)
    fig_ca = px.bar(
        ca, x="raw_rows", y="raw_city", color="was_renamed", orientation="h",
        color_discrete_map={True: AMBER, False: TEAL},
        title=f"City Standardization: {cl['city_spellings_raw']} Raw Spellings → 4 Canonical Cities ({cl['city_rows_renamed']:,} rows renamed)",
        labels={"raw_rows": "Raw Rows", "raw_city": "Raw Spelling", "was_renamed": "Standardized?"},
    )
    st.plotly_chart(_style_fig(fig_ca, 345), use_container_width=True)

    st.markdown(
        f"""
        <div class="callout callout-amber">
          <strong>Three Silent Traps Caught &amp; Fixed:</strong><br>
          1. <strong>Hidden Cross-Format Duplicates:</strong> Naive <code>df.drop_duplicates()</code> only catches {cl['exact_full_row_duplicates']:,} rows and misses
             <strong>{cl['hidden_cross_format_duplicates']:,}</strong> duplicates that differ in city spelling or <code>app</code>(IST) vs <code>legacy_pos</code>(UTC) format.<br>
          2. <strong>UTC → IST Boundary Shift:</strong> Failing to convert <code>legacy_pos</code> UTC timestamps flips <strong>{cl['post_launch_delivered_utc_misclassified']:,}</strong> post-launch delivered orders across 00:00–04:00 IST.<br>
          3. <strong>+6h Refund Timestamp Lag:</strong> All {cl['clean_refund_rows_unique']:,} negative <code>-R</code> refund rows are stamped exactly +6.0 h after their parent order; attributing by refund timestamp flips <strong>{cl['refund_night_day_mismatch_if_ref_ts_used']:,}</strong> refunds between night and day!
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
    st.markdown('<div class="section-title">Bonus C: Ask the Data (Verified Analytical Query Layer)</div>', unsafe_allow_html=True)
    col_q1, col_q2 = st.columns([2.1, 1.1])
    with col_q2:
        preset = st.selectbox("Quick questions", ["— Choose a prompt —"] + SUGGESTED_QUESTIONS)
    with col_q1:
        user_q = st.text_input(
            "Ask a question about Zippto Night Owl",
            value="" if preset.startswith("—") else preset,
            placeholder="e.g. Which city loses the most money at night?",
        )

    if user_q.strip():
        headline, detail, method = answer_question(user_q)
        st.markdown(
            f'<div class="callout">{headline}<br><span style="color:#334155;">{detail}</span><br><small style="color:#64748B;">{method}</small></div>',
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-title">Official 12 Business Questions &amp; SQL-Verified Answers</div>', unsafe_allow_html=True)
    ans_df = data["answer_df"].copy()
    ans_df_disp = ans_df[["question_id", "question", "answer"]].rename(
        columns={"question_id": "ID", "question": "Business Question", "answer": "Verified Answer"}
    )
    ans_df_disp["Verified Answer"] = ans_df_disp["Verified Answer"].str.replace("₹-", "−₹", regex=False)
    st.dataframe(ans_df_disp, use_container_width=True, hide_index=True)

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

    st.markdown('<div class="section-title">Final CFO Recommendation — Concise Action Plan</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="callout">
          <strong>Decision: MODIFY Midnight Delivery</strong> (stop subsidizing, optimize footprint, do not shut down outright).<br><br>
          <strong>1. End Free Delivery Immediately (Days 1–7):</strong> Pooled +14.85% lift collapsed to −0.03% by Week 16 (p = 0.994) while waiving ₹3.94 L in delivery fees (−₹2.63 L net variable CM). Restoring the ₹25 fee lifts variable CM from ₹37.26 → <strong>₹61.99/order</strong>.<br>
          <strong>2. Keep Bengaluru &amp; Mumbai at 4 Night Stores (Days 8–30):</strong> At 45.0 and 40.1 orders/store-night, both clear the 37.1 break-even at ₹25 fee — projected <strong>+₹58,400 per 8 weeks (+₹3.80 L annualized)</strong>.<br>
          <strong>3. Pilot 2-Hub Consolidation in Gurugram &amp; Hyderabad (Days 8–30):</strong> Currently losing <strong>−₹5.29 L per 8 weeks</strong>; halving store-night fixed cost flips them profitable at 80–100% demand retention (+₹19,869 to +₹1.39 L / 8 wks combined). Set a 70% retention kill-switch.<br>
          <strong>4. Target Night Refunds &amp; Window (Days 31–90):</strong> Investigate why night refund rate (2.72%) exceeds day (1.81%) by 50%, and evaluate whether 00:00–02:00 IST (71.8% of night demand) offers a leaner operating window.
        </div>
        """,
        unsafe_allow_html=True,
    )
