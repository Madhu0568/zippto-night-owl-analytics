"""Core business metrics (all 12 questions via SQLite + pandas cross-check)
and customer behaviour / cross-time analysis (Bonus A).
"""

from __future__ import annotations

import json
import sqlite3
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from src.config import (
    DASHBOARD_AGG_DIR,
    DB_PATH,
    DELIVERED_ORDERS_PATH,
    OUTPUTS_DIR,
    SQL_DIR,
)


def _load_sql_queries(filename: str) -> Dict[str, str]:
    text = (SQL_DIR / filename).read_text(encoding="utf-8")
    queries: Dict[str, str] = {}
    current_key = None
    buffer: List[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("-- Q") and ":" in stripped:
            if current_key and buffer:
                queries[current_key] = "\n".join(buffer).strip()
            current_key = stripped.split(":")[0].replace("--", "").strip()
            buffer = [line]
        elif current_key is not None:
            buffer.append(line)
    if current_key and buffer:
        queries[current_key] = "\n".join(buffer).strip()
    return queries


def run_12_questions() -> pd.DataFrame:
    """Execute all 12 official SQLite queries, verify with pandas, export answer_table.csv."""
    sql_map = _load_sql_queries("business_metrics.sql")
    conn = sqlite3.connect(DB_PATH)
    try:
        res = {k: pd.read_sql_query(q, conn) for k, q in sql_map.items()}
    finally:
        conn.close()

    # Extract exact formatted values
    q1_val = int(res["Q1"]["total_delivered_orders"].iloc[0])

    q2_df = res["Q2"]
    q2_str = " | ".join(
        f"#{int(r.city_rank)} {r.city}: ₹{r.net_gmv:,.2f}"
        for r in q2_df.itertuples()
    )

    q3_row = res["Q3"].iloc[0]
    q3_str = f"{q3_row['night_order_share_pct']:.2f}% ({int(q3_row['night_orders']):,} / {int(q3_row['total_orders_since_launch']):,})"

    q4_df = res["Q4"].set_index("period")
    q4_n = float(q4_df.loc["Night (00:00-04:00 IST)", "aov_gmv"])
    q4_d = float(q4_df.loc["Day (Other hours)", "aov_gmv"])
    q4_str = f"Night: ₹{q4_n:,.2f} | Day: ₹{q4_d:,.2f}"

    q5_df = res["Q5"].set_index("period")
    q5_n = float(q5_df.loc["Night (00:00-04:00 IST)", "on_time_pct"])
    q5_d = float(q5_df.loc["Day (Other hours)", "on_time_pct"])
    q5_str = f"Night: {q5_n:.2f}% | Day: {q5_d:.2f}%"

    q6_df = res["Q6"].set_index("period")
    q6_n = float(q6_df.loc["Night (00:00-04:00 IST)", "cm_per_order"])
    q6_d = float(q6_df.loc["Day (Other hours)", "cm_per_order"])
    q6_n_tot = float(q6_df.loc["Night (00:00-04:00 IST)", "contribution_margin"])
    q6_d_tot = float(q6_df.loc["Day (Other hours)", "contribution_margin"])
    q6_str = f"Night: ₹{q6_n:,.2f}/order (₹{q6_n_tot:,.0f} total) | Day: ₹{q6_d:,.2f}/order (₹{q6_d_tot:,.0f} total)"

    q7_df = res["Q7"]
    q7_worst = q7_df.iloc[0]
    q7_str = f"{q7_worst['city']} (₹{q7_worst['cm_per_night_order']:,.2f}/order; ₹{q7_worst['total_cm']:,.0f} total across {int(q7_worst['night_orders']):,} orders)"

    q8_row = res["Q8"].iloc[0]
    q8_str = f"{q8_row['night_repeat_rate_pct']:.2f}% ({int(q8_row['repeat_night_customers']):,} / {int(q8_row['unique_night_customers']):,} customers)"

    q9_df = res["Q9"].set_index("period")
    q9_n = float(q9_df.loc["Night (00:00-04:00 IST)", "refund_rate_pct"])
    q9_d = float(q9_df.loc["Day (Other hours)", "refund_rate_pct"])
    q9_str = f"Night: {q9_n:.2f}% | Day: {q9_d:.2f}%"

    q10_row = res["Q10"].iloc[0]
    q10_val = int(q10_row["duplicate_order_rows_removed"])
    q10_str = f"{q10_val:,} rows (1,133 exact full-row + 2,569 cross-format/spelling duplicates)"

    q11_val = int(res["Q11"]["raw_utc_rows"].iloc[0])
    q11_str = f"{q11_val:,} raw rows (30.04% of 340,249 raw rows; source_system='legacy_pos')"

    q12_df = res["Q12"].set_index("experiment_group")
    q12_fd = float(q12_df.loc["free_delivery", "orders_per_assigned_user"])
    q12_ct = float(q12_df.loc["control", "orders_per_assigned_user"])
    q12_lift = float(q12_df.loc["free_delivery", "pct_lift_free_delivery_vs_control"])
    q12_str = f"Free delivery: {q12_fd:.4f} | Control: {q12_ct:.4f} | Lift: +{q12_lift:.2f}%"

    # Pandas cross-verification for critical invariants
    deliv = pd.read_parquet(DELIVERED_ORDERS_PATH)
    assert len(deliv) == q1_val, f"Q1 mismatch: {len(deliv)} vs {q1_val}"
    post = deliv[deliv["since_launch"] == 1]
    assert np.isclose(post["is_night"].mean() * 100, float(q3_row["night_order_share_pct"]), atol=1e-3)
    assert np.isclose(post.loc[post["is_night"] == 1, "gmv"].mean(), q4_n, atol=0.01)
    assert np.isclose(post.loc[post["is_night"] == 0, "gmv"].mean(), q4_d, atol=0.01)
    assert np.isclose(post.loc[post["is_night"] == 1, "contribution_margin"].mean(), q6_n, atol=0.02)
    assert np.isclose(post.loc[post["is_night"] == 0, "contribution_margin"].mean(), q6_d, atol=0.02)

    questions = [
        ("Q1", "Total delivered orders after cleaning (all 16 weeks)", f"{q1_val:,}", sql_map["Q1"]),
        ("Q2", "Net GMV (GMV - Refunds) by city since launch, ranked", q2_str, sql_map["Q2"]),
        ("Q3", "Share of orders since launch that are night orders (%)", q3_str, sql_map["Q3"]),
        ("Q4", "Average order value (GMV): Night vs Day since launch", q4_str, sql_map["Q4"]),
        ("Q5", "On-time % (delivered <= promised mins): Night vs Day since launch", q5_str, sql_map["Q5"]),
        ("Q6", "Contribution margin per order: Night vs Day since launch", q6_str, sql_map["Q6"]),
        ("Q7", "City with most negative contribution margin per night order", q7_str, sql_map["Q7"]),
        ("Q8", "Night repeat rate (>=2 night orders among night buyers)", q8_str, sql_map["Q8"]),
        ("Q9", "Refund rate (Refunded GMV / GMV * 100): Night vs Day since launch", q9_str, sql_map["Q9"]),
        ("Q10", "Duplicate order rows removed", q10_str, sql_map["Q10"]),
        ("Q11", "Raw rows with UTC timestamps", q11_str, sql_map["Q11"]),
        ("Q12", "Experiment: night orders per assigned user & % lift", q12_str, sql_map["Q12"]),
    ]

    answer_df = pd.DataFrame(questions, columns=["question_id", "question", "answer", "sql_query"])
    answer_df.to_csv(OUTPUTS_DIR / "answer_table.csv", index=False)

    # Structured numeric JSON for dashboard/reports/tests
    structured = {
        "q1_delivered_orders_16w": q1_val,
        "q2_net_gmv_by_city": q2_df.to_dict(orient="records"),
        "q3_night_orders": int(q3_row["night_orders"]),
        "q3_total_post_orders": int(q3_row["total_orders_since_launch"]),
        "q3_night_share_pct": float(q3_row["night_order_share_pct"]),
        "q4_aov_night": q4_n,
        "q4_aov_day": q4_d,
        "q5_ontime_night_pct": q5_n,
        "q5_ontime_day_pct": q5_d,
        "q5_avg_deliv_min_night": float(q5_df.loc["Night (00:00-04:00 IST)", "avg_delivered_minutes"]),
        "q5_avg_deliv_min_day": float(q5_df.loc["Day (Other hours)", "avg_delivered_minutes"]),
        "q6_cm_per_order_night": q6_n,
        "q6_cm_per_order_day": q6_d,
        "q6_total_cm_night": q6_n_tot,
        "q6_total_cm_day": q6_d_tot,
        "q6_night_store_cost": float(q6_df.loc["Night (00:00-04:00 IST)", "night_store_cost"]),
        "q7_worst_city": str(q7_worst["city"]),
        "q7_worst_city_cm_per_order": float(q7_worst["cm_per_night_order"]),
        "q7_city_table": q7_df.to_dict(orient="records"),
        "q8_night_repeat_rate_pct": float(q8_row["night_repeat_rate_pct"]),
        "q8_repeat_night_customers": int(q8_row["repeat_night_customers"]),
        "q8_unique_night_customers": int(q8_row["unique_night_customers"]),
        "q9_refund_rate_night_pct": q9_n,
        "q9_refund_rate_day_pct": q9_d,
        "q10_duplicates_removed": q10_val,
        "q11_raw_utc_rows": q11_val,
        "q12_free_delivery_orders_per_user": q12_fd,
        "q12_control_orders_per_user": q12_ct,
        "q12_lift_pct": q12_lift,
        "q12_free_delivery_orders": int(q12_df.loc["free_delivery", "night_orders"]),
        "q12_control_orders": int(q12_df.loc["control", "night_orders"]),
        "q12_free_delivery_users": int(q12_df.loc["free_delivery", "assigned_users"]),
        "q12_control_users": int(q12_df.loc["control", "assigned_users"]),
    }
    with open(OUTPUTS_DIR / "answer_metrics.json", "w", encoding="utf-8") as f:
        json.dump(structured, f, indent=2)

    return answer_df


def run_customer_behaviour() -> Dict:
    """Customer repeat, frequency, weekly retention cohorts & Bonus A cross-time analysis."""
    users = pd.read_parquet(DASHBOARD_AGG_DIR / "user_summary.parquet")
    uw = pd.read_parquet(DASHBOARD_AGG_DIR / "user_week_night.parquet")

    users["is_night_user"] = (users["night_orders"] > 0).astype(int)
    night_u = users[users["is_night_user"] == 1]
    non_night_u = users[users["is_night_user"] == 0]

    # Cross-time behaviour: do night users also order more during the day?
    t_pre, p_pre = stats.ttest_ind(night_u["day_pre_orders"], non_night_u["day_pre_orders"], equal_var=False)
    t_post, p_post = stats.ttest_ind(night_u["day_post_orders"], non_night_u["day_post_orders"], equal_var=False)
    # Diff-in-diff change in day orders (post minus pre)
    night_delta = night_u["day_post_orders"] - night_u["day_pre_orders"]
    non_delta = non_night_u["day_post_orders"] - non_night_u["day_pre_orders"]
    t_did, p_did = stats.ttest_ind(night_delta, non_delta, equal_var=False)

    # Repeat rate by city & experiment group
    repeat_by_city = (
        night_u.groupby("city_clean", as_index=False)
        .agg(
            night_users=("customer_id", "count"),
            repeat_users=("night_orders", lambda s: int((s >= 2).sum())),
            avg_night_orders=("night_orders", "mean"),
        )
    )
    repeat_by_city["repeat_rate_pct"] = 100.0 * repeat_by_city["repeat_users"] / repeat_by_city["night_users"]

    repeat_by_exp = (
        night_u.groupby("experiment_group", as_index=False)
        .agg(
            night_users=("customer_id", "count"),
            repeat_users=("night_orders", lambda s: int((s >= 2).sum())),
            avg_night_orders=("night_orders", "mean"),
            avg_weeks_active=("night_weeks_active", "mean"),
        )
    )
    repeat_by_exp["repeat_rate_pct"] = 100.0 * repeat_by_exp["repeat_users"] / repeat_by_exp["night_users"]

    # First-night-week cohort retention
    first_wk = uw.groupby("customer_id")["week"].min().rename("cohort_week")
    uw_c = uw.merge(first_wk, on="customer_id")
    uw_c["week_offset"] = uw_c["week"] - uw_c["cohort_week"]
    cohort_sizes = uw_c[uw_c["week_offset"] == 0].groupby("cohort_week")["customer_id"].nunique()
    cohort_mat = (
        uw_c.groupby(["cohort_week", "week_offset"])["customer_id"]
        .nunique()
        .unstack(fill_value=0)
    )
    cohort_pct = cohort_mat.div(cohort_sizes, axis=0) * 100.0
    cohort_pct.to_csv(OUTPUTS_DIR / "night_cohort_retention.csv")

    # Night order frequency buckets
    bins = [0, 1, 2, 3, 5, 100]
    labels = ["1 order", "2 orders", "3 orders", "4-5 orders", "6+ orders"]
    freq_dist = (
        pd.cut(night_u["night_orders"], bins=bins, labels=labels)
        .value_counts()
        .reindex(labels)
        .reset_index()
    )
    freq_dist.columns = ["order_bucket", "customers"]
    freq_dist["pct"] = 100.0 * freq_dist["customers"] / len(night_u)

    summary = {
        "total_customers": int(len(users)),
        "night_buyers": int(len(night_u)),
        "night_buyer_penetration_pct": float(100.0 * len(night_u) / len(users)),
        "night_repeat_rate_pct": float(100.0 * (night_u["night_orders"] >= 2).mean()),
        "avg_night_orders_per_buyer": float(night_u["night_orders"].mean()),
        "median_night_orders_per_buyer": float(night_u["night_orders"].median()),
        "avg_weeks_active_per_buyer": float(night_u["night_weeks_active"].mean()),
        "cross_time": {
            "night_users_day_pre_mean": float(night_u["day_pre_orders"].mean()),
            "other_users_day_pre_mean": float(non_night_u["day_pre_orders"].mean()),
            "pre_diff": float(night_u["day_pre_orders"].mean() - non_night_u["day_pre_orders"].mean()),
            "pre_t_stat": float(t_pre),
            "pre_p_value": float(p_pre),
            "night_users_day_post_mean": float(night_u["day_post_orders"].mean()),
            "other_users_day_post_mean": float(non_night_u["day_post_orders"].mean()),
            "post_diff": float(night_u["day_post_orders"].mean() - non_night_u["day_post_orders"].mean()),
            "post_t_stat": float(t_post),
            "post_p_value": float(p_post),
            "did_diff": float(night_delta.mean() - non_delta.mean()),
            "did_t_stat": float(t_did),
            "did_p_value": float(p_did),
            "night_users_day_post_gmv_mean": float(night_u["day_post_gmv"].mean()),
            "other_users_day_post_gmv_mean": float(non_night_u["day_post_gmv"].mean()),
            "night_users_total_orders_post": float((night_u["day_post_orders"] + night_u["night_orders"]).mean()),
            "other_users_total_orders_post": float(non_night_u["day_post_orders"].mean()),
        },
        "repeat_by_city": repeat_by_city.round(4).to_dict(orient="records"),
        "repeat_by_experiment": repeat_by_exp.round(4).to_dict(orient="records"),
        "frequency_distribution": freq_dist.round(4).to_dict(orient="records"),
    }
    with open(OUTPUTS_DIR / "customer_behaviour_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


if __name__ == "__main__":
    ans = run_12_questions()
    print("=== 12 BUSINESS QUESTIONS ===")
    for r in ans.itertuples():
        print(f"{r.question_id}: {r.answer}")
    cust = run_customer_behaviour()
    print("\n=== CROSS-TIME BEHAVIOUR ===")
    print(json.dumps(cust["cross_time"], indent=2))
