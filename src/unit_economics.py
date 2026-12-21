"""Unit economics, breakeven analysis, and CFO strategic scenario modelling."""

from __future__ import annotations

import json
import sqlite3
from typing import Dict

import numpy as np
import pandas as pd

from src.config import (
    DASHBOARD_AGG_DIR,
    DB_PATH,
    DELIVERED_ORDERS_PATH,
    OUTPUTS_DIR,
    load_cost_sheet,
)


def run_unit_economics() -> Dict:
    """Compute detailed contribution margin breakdowns and CFO decision scenarios."""
    cs = load_cost_sheet()
    gm = float(cs["gross_margin_on_goods"])
    pkg = float(cs["packaging_cost_per_order"])
    nsc_per_store_night = float(cs["night_store_cost_per_store_per_night_inr"])

    deliv = pd.read_parquet(DELIVERED_ORDERS_PATH)
    spine = pd.read_parquet(DASHBOARD_AGG_DIR / "store_night_spine.parquet")
    post = deliv[deliv["since_launch"] == 1].copy()
    post_night = post[post["is_night"] == 1].copy()
    post_day = post[post["is_night"] == 0].copy()

    # Fixed store cost by dimension (always from spine so 0-order nights are included!)
    total_night_store_cost = float(spine["night_store_cost"].sum())
    city_store_cost = spine.groupby("city_clean", as_index=False)["night_store_cost"].sum()
    week_store_cost = spine.groupby("week", as_index=False)["night_store_cost"].sum()
    store_cost_map = spine.groupby(["city_clean", "store_id"], as_index=False)["night_store_cost"].sum()

    # 1. Night vs Day summary
    def _agg_slice(df: pd.DataFrame, fixed_cost: float, label: str) -> Dict:
        n = len(df)
        gmv = float(df["gmv"].sum())
        disc = float(df["discount"].sum())
        fee = float(df["delivery_fee"].sum())
        net_rev = float(df["net_revenue"].sum())
        rider = float(df["rider_cost_per_order"].sum())
        packaging = float(n * pkg)
        refund_gmv = float(df["refund_gmv"].sum())
        cm_var = net_rev - rider - packaging
        cm = cm_var - fixed_cost
        cm_ref_margin = cm - gm * refund_gmv
        cm_ref_full = cm - refund_gmv
        return {
            "segment": label,
            "orders": int(n),
            "gmv": round(gmv, 2),
            "discount": round(disc, 2),
            "delivery_fee": round(fee, 2),
            "net_revenue": round(net_rev, 2),
            "rider_cost": round(rider, 2),
            "packaging_cost": round(packaging, 2),
            "night_store_cost": round(fixed_cost, 2),
            "refund_gmv": round(refund_gmv, 2),
            "cm_variable": round(cm_var, 2),
            "cm_variable_per_order": round(cm_var / n, 2) if n else 0.0,
            "contribution_margin": round(cm, 2),
            "cm_per_order": round(cm / n, 2) if n else 0.0,
            "cm_per_order_refund_margin_adj": round(cm_ref_margin / n, 2) if n else 0.0,
            "cm_per_order_full_refund_adj": round(cm_ref_full / n, 2) if n else 0.0,
            "aov": round(gmv / n, 2) if n else 0.0,
            "discount_per_order": round(disc / n, 2) if n else 0.0,
            "delivery_fee_per_order": round(fee / n, 2) if n else 0.0,
            "net_rev_per_order": round(net_rev / n, 2) if n else 0.0,
            "rider_per_order": round(rider / n, 2) if n else 0.0,
            "fixed_cost_per_order": round(fixed_cost / n, 2) if n else 0.0,
        }

    night_vs_day = [
        _agg_slice(post_night, total_night_store_cost, "Night (00:00-04:00 IST)"),
        _agg_slice(post_day, 0.0, "Day (Other hours)"),
    ]

    # 2. By city (Night)
    city_night = (
        post_night.groupby("city_clean", as_index=False)
        .agg(
            orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            discount=("discount", "sum"),
            delivery_fee=("delivery_fee", "sum"),
            net_revenue=("net_revenue", "sum"),
            rider_cost=("rider_cost_per_order", "sum"),
            packaging_cost=("packaging_cost", "sum"),
            refund_gmv=("refund_gmv", "sum"),
            cm_variable=("cm_before_store", "sum"),
            on_time_pct=("on_time", lambda s: 100.0 * s.mean()),
        )
        .merge(city_store_cost, on="city_clean", how="right")
    )
    city_night["contribution_margin"] = city_night["cm_variable"] - city_night["night_store_cost"]
    city_night["cm_per_order"] = city_night["contribution_margin"] / city_night["orders"]
    city_night["cm_var_per_order"] = city_night["cm_variable"] / city_night["orders"]
    city_night["fixed_per_order"] = city_night["night_store_cost"] / city_night["orders"]
    city_night["orders_per_store_night"] = city_night["orders"] / (4 * 56)
    city_night["breakeven_orders_per_store_night_current_mix"] = (
        nsc_per_store_night / city_night["cm_var_per_order"]
    )
    city_night["aov"] = city_night["gmv"] / city_night["orders"]
    city_night["refund_rate_pct"] = 100.0 * city_night["refund_gmv"] / city_night["gmv"]
    city_night = city_night.sort_values("cm_per_order", ascending=True)

    # Also compute control-arm-only unit economics by city (assuming 50% store share OR full ₹25 fee)
    ctrl_night = post_night[post_night["experiment_group"] == "control"]
    fd_night = post_night[post_night["experiment_group"] == "free_delivery"]

    ctrl_city = ctrl_night.groupby("city_clean").agg(
        ctrl_orders=("order_id", "count"),
        ctrl_cm_var_per_order=("cm_before_store", "mean"),
    )
    fd_city = fd_night.groupby("city_clean").agg(
        fd_orders=("order_id", "count"),
        fd_cm_var_per_order=("cm_before_store", "mean"),
    )
    city_night = city_night.merge(ctrl_city, on="city_clean").merge(fd_city, on="city_clean")
    city_night["breakeven_at_25_fee"] = nsc_per_store_night / city_night["ctrl_cm_var_per_order"]
    city_night["breakeven_at_free_delivery"] = nsc_per_store_night / city_night["fd_cm_var_per_order"]
    city_night["implied_cm_per_order_if_25_fee_same_vol"] = (
        city_night["ctrl_cm_var_per_order"] - city_night["fixed_per_order"]
    )
    city_night["implied_total_cm_if_25_fee_same_vol"] = (
        city_night["implied_cm_per_order_if_25_fee_same_vol"] * city_night["orders"]
    )
    # Using ONLY control volume × 2 (exact counterfactual: what if free_delivery never happened?)
    city_night["est_cm_per_order_ctrl_x2_vol"] = (
        city_night["ctrl_cm_var_per_order"]
        - city_night["night_store_cost"] / (city_night["ctrl_orders"] * 2.0)
    )
    city_night["est_total_cm_ctrl_x2_vol"] = (
        city_night["ctrl_cm_var_per_order"] * (city_night["ctrl_orders"] * 2.0)
        - city_night["night_store_cost"]
    )

    # 3. By store (Night)
    store_night = (
        post_night.groupby(["city_clean", "store_id"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            net_revenue=("net_revenue", "sum"),
            rider_cost=("rider_cost_per_order", "sum"),
            packaging_cost=("packaging_cost", "sum"),
            cm_variable=("cm_before_store", "sum"),
        )
        .merge(store_cost_map, on=["city_clean", "store_id"], how="right")
    )
    store_night["contribution_margin"] = store_night["cm_variable"] - store_night["night_store_cost"]
    store_night["cm_per_order"] = store_night["contribution_margin"] / store_night["orders"]
    store_night["orders_per_night"] = store_night["orders"] / 56.0
    store_night = store_night.sort_values("cm_per_order", ascending=False)

    # 4. By hour (all post-launch hours, with night fixed cost allocated proportionally across night hours)
    total_night_orders = len(post_night)
    hourly = post.groupby(["hour_ist", "hour_band", "is_night"], as_index=False).agg(
        orders=("order_id", "count"),
        gmv=("gmv", "sum"),
        discount=("discount", "sum"),
        delivery_fee=("delivery_fee", "sum"),
        net_revenue=("net_revenue", "sum"),
        rider_cost=("rider_cost_per_order", "sum"),
        packaging_cost=("packaging_cost", "sum"),
        cm_variable=("cm_before_store", "sum"),
        on_time_pct=("on_time", lambda s: 100.0 * s.mean()),
        refund_gmv=("refund_gmv", "sum"),
    )
    hourly["night_store_cost_alloc"] = np.where(
        hourly["is_night"] == 1,
        total_night_store_cost * (hourly["orders"] / total_night_orders),
        0.0,
    )
    hourly["contribution_margin"] = hourly["cm_variable"] - hourly["night_store_cost_alloc"]
    hourly["cm_per_order"] = hourly["contribution_margin"] / hourly["orders"]
    hourly["cm_var_per_order"] = hourly["cm_variable"] / hourly["orders"]
    hourly["aov"] = hourly["gmv"] / hourly["orders"]
    hourly["refund_rate_pct"] = 100.0 * hourly["refund_gmv"] / hourly["gmv"]

    # 5. By week (Night)
    weekly_night = (
        post_night.groupby("week", as_index=False)
        .agg(
            orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            discount=("discount", "sum"),
            delivery_fee=("delivery_fee", "sum"),
            net_revenue=("net_revenue", "sum"),
            rider_cost=("rider_cost_per_order", "sum"),
            packaging_cost=("packaging_cost", "sum"),
            cm_variable=("cm_before_store", "sum"),
            refund_gmv=("refund_gmv", "sum"),
        )
        .merge(week_store_cost, on="week", how="right")
    )
    weekly_night["contribution_margin"] = weekly_night["cm_variable"] - weekly_night["night_store_cost"]
    weekly_night["cm_per_order"] = weekly_night["contribution_margin"] / weekly_night["orders"]
    weekly_night["orders_per_store_night"] = weekly_night["orders"] / (16 * 7)

    # 6. By experiment arm (Night) — allocate fixed store cost proportionally to assigned users (20,902 vs 21,098)
    exp_users = deliv[["customer_id", "experiment_group"]].drop_duplicates()["experiment_group"].value_counts()
    # Read from SQLite experiment_assignment for exact 42,000 denominator
    conn = sqlite3.connect(DB_PATH)
    exp_full = pd.read_sql_query(
        "SELECT experiment_group, COUNT(*) AS n FROM experiment_assignment GROUP BY experiment_group", conn
    ).set_index("experiment_group")["n"]
    conn.close()
    total_assigned = float(exp_full.sum())

    exp_night_rows = []
    for grp in ["control", "free_delivery"]:
        sub = post_night[post_night["experiment_group"] == grp]
        share = float(exp_full[grp]) / total_assigned
        alloc_fixed = total_night_store_cost * share
        row = _agg_slice(sub, alloc_fixed, grp)
        row["assigned_users"] = int(exp_full[grp])
        row["share_of_fixed_cost"] = round(share, 5)
        row["cm_var_per_assigned_user"] = round(row["cm_variable"] / int(exp_full[grp]), 2)
        row["cm_per_assigned_user"] = round(row["contribution_margin"] / int(exp_full[grp]), 2)
        exp_night_rows.append(row)

    # 7. Strategic CFO scenarios (8-week basis & annualized)
    actual_8w_cm = float(night_vs_day[0]["contribution_margin"])
    # Scenario A: Keep all 16 stores, end free delivery (₹25 fee), conservative control x2 volume (no promo lift)
    scen_a_cm = float(city_night["est_total_cm_ctrl_x2_vol"].sum())
    scen_a_orders = float((city_night["ctrl_orders"] * 2.0).sum())
    # Scenario B: End free delivery + keep ONLY profitable cities (Bengaluru + Mumbai, 8 stores), stop Gurugram & Hyderabad
    bm = city_night[city_night["city_clean"].isin(["Bengaluru", "Mumbai"])]
    scen_b_cm = float(bm["est_total_cm_ctrl_x2_vol"].sum())
    scen_b_orders = float((bm["ctrl_orders"] * 2.0).sum())
    # Scenario C: End free delivery + BLR/MUM 4 stores each + consolidate GUR/HYD from 4 -> 2 night hubs (assuming 100% demand retained — optimistic upper bound!)
    gh = city_night[city_night["city_clean"].isin(["Gurugram", "Hyderabad"])]
    scen_c_gh_cm = float((gh["ctrl_cm_var_per_order"] * (gh["ctrl_orders"] * 2.0) - gh["night_store_cost"] * 0.5).sum())
    scen_c_cm = scen_b_cm + scen_c_gh_cm
    scen_c_orders = scen_a_orders
    # Scenario D: End free delivery + BLR/MUM 4 stores each + GUR/HYD 2 hubs at 80% demand retention (realistic hub consolidation!)
    scen_d_gh_cm = float((gh["ctrl_cm_var_per_order"] * (gh["ctrl_orders"] * 2.0 * 0.80) - gh["night_store_cost"] * 0.5).sum())
    scen_d_cm = scen_b_cm + scen_d_gh_cm
    scen_d_orders = scen_b_orders + float((gh["ctrl_orders"] * 2.0 * 0.80).sum())
    # Scenario E: Stop midnight delivery completely
    scen_e_cm = 0.0

    # Breakeven math
    overall_ctrl_cm_var = float(ctrl_night["cm_before_store"].mean())
    overall_fd_cm_var = float(fd_night["cm_before_store"].mean())
    overall_mix_cm_var = float(post_night["cm_before_store"].mean())

    scenarios = [
        {
            "scenario": "Status quo (Actual Weeks 9-16: 16 stores, 50% free delivery)",
            "orders_8w": int(total_night_orders),
            "cm_8w_inr": round(actual_8w_cm, 2),
            "cm_per_order_inr": round(actual_8w_cm / total_night_orders, 2),
            "annualized_cm_inr": round(actual_8w_cm * 52 / 8, 2),
        },
        {
            "scenario": "A. End free delivery (₹25 fee), all 16 stores (ctrl × 2 vol)",
            "orders_8w": int(round(scen_a_orders)),
            "cm_8w_inr": round(scen_a_cm, 2),
            "cm_per_order_inr": round(scen_a_cm / scen_a_orders, 2),
            "annualized_cm_inr": round(scen_a_cm * 52 / 8, 2),
        },
        {
            "scenario": "B. End free delivery + Bengaluru & Mumbai only (8 stores)",
            "orders_8w": int(round(scen_b_orders)),
            "cm_8w_inr": round(scen_b_cm, 2),
            "cm_per_order_inr": round(scen_b_cm / scen_b_orders, 2),
            "annualized_cm_inr": round(scen_b_cm * 52 / 8, 2),
        },
        {
            "scenario": "C. End free delivery + GUR/HYD 2 hubs (100% vol retained)*",
            "orders_8w": int(round(scen_c_orders)),
            "cm_8w_inr": round(scen_c_cm, 2),
            "cm_per_order_inr": round(scen_c_cm / scen_c_orders, 2),
            "annualized_cm_inr": round(scen_c_cm * 52 / 8, 2),
        },
        {
            "scenario": "D. End free delivery + GUR/HYD 2 hubs (80% vol retained)*",
            "orders_8w": int(round(scen_d_orders)),
            "cm_8w_inr": round(scen_d_cm, 2),
            "cm_per_order_inr": round(scen_d_cm / scen_d_orders, 2),
            "annualized_cm_inr": round(scen_d_cm * 52 / 8, 2),
        },
        {
            "scenario": "E. Stop midnight delivery completely",
            "orders_8w": 0,
            "cm_8w_inr": 0.0,
            "cm_per_order_inr": 0.0,
            "annualized_cm_inr": 0.0,
        },
    ]

    summary = {
        "cost_sheet": cs,
        "breakeven": {
            "store_night_fixed_cost_inr": nsc_per_store_night,
            "var_cm_control_25fee_inr": round(overall_ctrl_cm_var, 2),
            "var_cm_free_delivery_inr": round(overall_fd_cm_var, 2),
            "var_cm_current_mix_inr": round(overall_mix_cm_var, 2),
            "orders_per_store_night_breakeven_25fee": round(nsc_per_store_night / overall_ctrl_cm_var, 2),
            "orders_per_store_night_breakeven_free_del": round(nsc_per_store_night / overall_fd_cm_var, 2),
            "orders_per_store_night_breakeven_current_mix": round(nsc_per_store_night / overall_mix_cm_var, 2),
            "actual_avg_orders_per_store_night": round(total_night_orders / len(spine), 2),
        },
        "night_vs_day": night_vs_day,
        "by_city_night": city_night.round(4).to_dict(orient="records"),
        "by_store_night": store_night.round(4).to_dict(orient="records"),
        "by_hour": hourly.round(4).to_dict(orient="records"),
        "by_week_night": weekly_night.round(4).to_dict(orient="records"),
        "by_experiment_night": exp_night_rows,
        "cfo_scenarios": scenarios,
    }

    with open(OUTPUTS_DIR / "unit_economics_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    city_night.to_csv(OUTPUTS_DIR / "unit_economics_city_night.csv", index=False)
    store_night.to_csv(OUTPUTS_DIR / "unit_economics_store_night.csv", index=False)
    hourly.to_csv(OUTPUTS_DIR / "unit_economics_hourly.csv", index=False)
    weekly_night.to_csv(OUTPUTS_DIR / "unit_economics_weekly_night.csv", index=False)

    return summary


if __name__ == "__main__":
    ue = run_unit_economics()
    print("BREAKEVEN:", json.dumps(ue["breakeven"], indent=2))
    print("\nCFO SCENARIOS:")
    for s in ue["cfo_scenarios"]:
        print(f"  {s['scenario']}: {s['orders_8w']:,} orders | 8w CM: ₹{s['cm_8w_inr']:,.0f} | ₹{s['cm_per_order_inr']:,.2f}/ord | Ann: ₹{s['annualized_cm_inr']:,.0f}")
