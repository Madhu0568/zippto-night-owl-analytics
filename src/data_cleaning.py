"""Auditable data cleaning pipeline and SQLite analytical database builder.

Reads raw Zippto Night Owl CSV/JSON files without modifying them, fixes all
data quality issues, logs every transformation to outputs/cleaning_log.csv,
exports cleaned parquet datasets, compact dashboard aggregates (for lightweight
cloud deployment), and builds data/processed/zippto.db for reproducible SQL.
"""

from __future__ import annotations

import json
import sqlite3
from typing import Dict, List

import numpy as np
import pandas as pd

from src.config import (
    CITY_NORMALIZATION_MAP,
    CLEAN_ORDERS_PATH,
    DASHBOARD_AGG_DIR,
    DB_PATH,
    DELIVERED_ORDERS_PATH,
    LAUNCH_IST,
    NIGHT_HOURS,
    OUTPUTS_DIR,
    STUDY_START_IST,
    assign_hour_band,
    ensure_dirs,
    get_raw_data_dir,
    load_cost_sheet,
)


def _record_step(
    log: List[Dict],
    step_order: int,
    issue: str,
    rows_before: int,
    rows_affected: int,
    rows_after: int,
    action: str,
    notes: str,
) -> None:
    log.append(
        {
            "step_order": step_order,
            "issue": issue,
            "rows_before": int(rows_before),
            "rows_affected": int(rows_affected),
            "rows_after": int(rows_after),
            "action": action,
            "notes": notes,
        }
    )


def run_cleaning_pipeline() -> Dict:
    """Execute end-to-end data cleaning and persist artifacts."""
    ensure_dirs()
    raw_dir = get_raw_data_dir()
    cost_sheet = load_cost_sheet()

    # Load raw tables (never modify originals)
    orders_raw = pd.read_csv(raw_dir / "orders.csv", low_memory=False)
    customers = pd.read_csv(raw_dir / "customers.csv")
    experiment = pd.read_csv(raw_dir / "experiment_assignment.csv")
    stores = pd.read_csv(raw_dir / "stores.csv")
    riders = pd.read_csv(raw_dir / "riders.csv")
    rider_costs = pd.read_csv(raw_dir / "cost_rider_by_hour.csv")

    log: List[Dict] = []
    n_raw = len(orders_raw)

    df = orders_raw.copy()
    df["raw_city"] = df["city"].astype(str)
    df["raw_created_at"] = df["created_at"].astype(str)

    # Snapshot diagnostics before cleaning
    n_exact_full_dups = int(df.duplicated().sum())
    n_utc_raw = int((df["source_system"] == "legacy_pos").sum())
    n_utc_z_raw = int(df["raw_created_at"].str.endswith("Z").sum())
    n_ist_raw = int((df["source_system"] == "app").sum())
    n_null_promo = int(df["promo_code"].isna().sum())
    n_null_deliv_min = int(df["delivered_minutes"].isna().sum())
    n_test_raw = int(df["is_test"].sum())
    n_unknown_cust_raw = int((~df["customer_id"].isin(customers["customer_id"])).sum())
    n_refund_raw = int((df["status"] == "REFUNDED").sum())
    n_cancelled_raw = int((df["status"] == "CANCELLED").sum())

    _record_step(
        log,
        1,
        "Raw ingestion",
        n_raw,
        0,
        n_raw,
        "Loaded orders.csv unmodified",
        f"15 columns; {n_refund_raw:,} REFUNDED, {n_cancelled_raw:,} CANCELLED, {n_raw - n_refund_raw - n_cancelled_raw:,} DELIVERED raw rows.",
    )

    # Step 2: Standardize city spellings
    df["city_clean"] = df["raw_city"].str.strip().str.lower().map(CITY_NORMALIZATION_MAP)
    unmapped_cities = int(df["city_clean"].isna().sum())
    if unmapped_cities > 0:
        bad = df.loc[df["city_clean"].isna(), "raw_city"].unique().tolist()
        raise ValueError(f"Unmapped city values discovered: {bad}")

    n_city_changed = int((df["raw_city"] != df["city_clean"]).sum())
    raw_city_spellings = df["raw_city"].nunique()
    city_mapping_counts = (
        df.groupby(["city_clean", "raw_city"]).size().reset_index(name="raw_rows")
    )
    city_mapping_counts["was_renamed"] = (
        city_mapping_counts["city_clean"] != city_mapping_counts["raw_city"]
    )
    _record_step(
        log,
        2,
        "Inconsistent city spellings",
        len(df),
        n_city_changed,
        len(df),
        "Trimmed whitespace, lowercased, mapped 13 raw variants to 4 canonical cities",
        f"{raw_city_spellings} unique raw spellings -> 4 canonical cities (Bengaluru, Mumbai, Gurugram, Hyderabad).",
    )

    # Step 3: Mixed UTC and IST timestamps -> convert all to IST (naive Asia/Kolkata)
    is_utc = df["source_system"] == "legacy_pos"
    if not (is_utc == df["raw_created_at"].str.endswith("Z")).all():
        raise ValueError("Mismatch between source_system=='legacy_pos' and trailing 'Z' UTC marker.")

    ts_ist = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    ts_ist.loc[is_utc] = (
        pd.to_datetime(df.loc[is_utc, "raw_created_at"], utc=True)
        .dt.tz_convert("Asia/Kolkata")
        .dt.tz_localize(None)
    )
    ts_ist.loc[~is_utc] = pd.to_datetime(df.loc[~is_utc, "raw_created_at"])
    df["created_at_ist"] = ts_ist
    df["is_utc_raw"] = is_utc.astype(int)

    # Quantify timezone misclassification if UTC timestamps were treated as IST
    naive_hour_utc_rows = pd.to_datetime(
        df.loc[is_utc, "raw_created_at"].str.replace("T", " ").str.replace("Z", "")
    ).dt.hour
    ist_hour_utc_rows = df.loc[is_utc, "created_at_ist"].dt.hour
    raw_tz_misclass = int(naive_hour_utc_rows.isin(NIGHT_HOURS).ne(ist_hour_utc_rows.isin(NIGHT_HOURS)).sum())

    _record_step(
        log,
        3,
        "Mixed UTC and IST timestamps",
        len(df),
        n_utc_raw,
        len(df),
        "Converted legacy_pos UTC timestamps (+05:30) to Asia/Kolkata IST",
        f"{n_utc_raw:,} UTC rows ('legacy_pos', trailing 'Z') + {n_ist_raw:,} IST rows ('app'); {raw_tz_misclass:,} raw UTC rows would switch night/day flag without conversion.",
    )

    # Step 4: Normalize types & missing values
    df["promo_code_clean"] = df["promo_code"].fillna("NONE").astype(str)
    df["is_test"] = df["is_test"].astype(bool)
    df["promised_minutes"] = df["promised_minutes"].astype(int)
    df["date_ist"] = df["created_at_ist"].dt.strftime("%Y-%m-%d")
    df["hour_ist"] = df["created_at_ist"].dt.hour.astype(int)
    df["is_night"] = df["hour_ist"].isin(NIGHT_HOURS).astype(int)
    df["since_launch"] = (df["created_at_ist"] >= LAUNCH_IST).astype(int)
    df["week"] = (((df["created_at_ist"] - STUDY_START_IST).dt.days // 7) + 1).astype(int)
    df["hour_band"] = df["hour_ist"].map(assign_hour_band)
    df["day_of_week"] = df["created_at_ist"].dt.day_name()
    df["base_order_id"] = df["order_id"].str.replace(r"-R$", "", regex=True)

    _record_step(
        log,
        4,
        "Missing values and data types",
        len(df),
        n_null_promo + n_null_deliv_min,
        len(df),
        "Filled promo_code nulls with 'NONE'; kept delivered_minutes nulls on non-delivered rows; enforced IST datetime/int/bool",
        f"{n_null_promo:,} null promo_code (valid no-promo orders); {n_null_deliv_min:,} null delivered_minutes (exclusively CANCELLED/REFUNDED; 0 nulls on DELIVERED).",
    )

    # Step 5: Deduplicate on canonical order_id AFTER normalizing city & IST
    # Verify all duplicate groups are identical on all analytical fields
    dup_mask_all = df.duplicated(subset=["order_id"], keep=False)
    check_cols = [
        "customer_id", "store_id", "rider_id", "city_clean", "created_at_ist",
        "status", "gmv", "discount", "delivery_fee", "promo_code_clean",
        "promised_minutes", "delivered_minutes", "is_test",
    ]
    diff_after_norm = (
        df.loc[dup_mask_all].groupby("order_id")[check_cols].nunique(dropna=False) > 1
    ).sum().to_dict()
    if any(v > 0 for v in diff_after_norm.values()):
        raise ValueError(f"Conflicting duplicate order_ids remain after normalization: {diff_after_norm}")

    rows_before_dedup = len(df)
    dup_order_id_rows = df[df.duplicated(subset=["order_id"], keep="first")].copy()
    n_dups_removed = len(dup_order_id_rows)
    n_hidden_dups = n_dups_removed - n_exact_full_dups
    dup_by_status = dup_order_id_rows["status"].value_counts().to_dict()
    n_test_dups = int(dup_order_id_rows["is_test"].sum())

    # Deterministic tie-breaker: prefer canonical 'app' (IST) row and canonical city spelling
    df["_prefer_app"] = (df["source_system"] == "app").astype(int)
    df["_prefer_city"] = (df["raw_city"] == df["city_clean"]).astype(int)
    df = (
        df.sort_values(
            ["order_id", "_prefer_app", "_prefer_city", "raw_created_at"],
            ascending=[True, False, False, True],
        )
        .drop_duplicates(subset=["order_id"], keep="first")
        .drop(columns=["_prefer_app", "_prefer_city"])
        .reset_index(drop=True)
    )

    _record_step(
        log,
        5,
        "Duplicate order rows (exact + cross-system)",
        rows_before_dedup,
        n_dups_removed,
        len(df),
        "Deduplicated on canonical order_id AFTER normalizing city spellings and UTC->IST timestamps",
        f"{n_exact_full_dups:,} exact full-row duplicates + {n_hidden_dups:,} cross-spelling/timezone duplicates = {n_dups_removed:,} removed "
        f"(DELIVERED: {dup_by_status.get('DELIVERED',0):,}, REFUNDED: {dup_by_status.get('REFUNDED',0):,}, CANCELLED: {dup_by_status.get('CANCELLED',0):,}; incl. {n_test_dups} test dupes). "
        f"0 field conflicts after normalization.",
    )

    # Step 6: Remove QA / test orders
    rows_before_test = len(df)
    test_mask = df["is_test"] | (df["customer_id"] == "C_TEST_QA") | df["order_id"].str.startswith("T")
    n_test_removed = int(test_mask.sum())
    test_by_status = df.loc[test_mask, "status"].value_counts().to_dict()
    df = df.loc[~test_mask].reset_index(drop=True)

    _record_step(
        log,
        6,
        "Test / QA orders",
        rows_before_test,
        n_test_removed,
        len(df),
        "Removed rows where is_test == True (identical to customer_id == 'C_TEST_QA' and ₹1.00 GMV)",
        f"Removed {n_test_removed:,} deduplicated test rows (DELIVERED: {test_by_status.get('DELIVERED',0):,}, CANCELLED: {test_by_status.get('CANCELLED',0):,}, REFUNDED: {test_by_status.get('REFUNDED',0):,}). "
        f"Raw test rows before dedup: {n_test_raw:,} (all matched unknown customer_id count: {n_unknown_cust_raw:,}).",
    )

    # Step 7: Separate negative REFUNDED transactions and link to parent DELIVERED orders
    refunds = df[df["status"] == "REFUNDED"].copy()
    cancelled = df[df["status"] == "CANCELLED"].copy()
    delivered = df[df["status"] == "DELIVERED"].copy()

    # Validate 1-to-1 refund linking
    unmatched_refunds = int((~refunds["base_order_id"].isin(delivered["order_id"])).sum())
    if unmatched_refunds > 0:
        raise ValueError(f"{unmatched_refunds} refund rows could not be linked to a DELIVERED order!")
    if refunds["base_order_id"].duplicated().any():
        raise ValueError("Multiple refund rows found for the same base_order_id!")

    refund_lookup = refunds[["base_order_id", "order_id", "gmv", "created_at_ist", "is_night"]].rename(
        columns={
            "base_order_id": "order_id",
            "order_id": "refund_order_id",
            "gmv": "refund_gmv_neg",
            "created_at_ist": "refund_created_at_ist",
            "is_night": "refund_row_is_night",
        }
    )

    delivered = delivered.merge(refund_lookup, on="order_id", how="left")
    delivered["refund_gmv"] = -delivered["refund_gmv_neg"].fillna(0.0)
    delivered["is_refunded"] = delivered["refund_order_id"].notna().astype(int)
    delivered["refund_lag_hours"] = (
        (delivered["refund_created_at_ist"] - delivered["created_at_ist"]).dt.total_seconds() / 3600.0
    )
    n_refund_band_mismatch = int(
        (
            delivered["is_refunded"].eq(1)
            & (delivered["is_night"] != delivered["refund_row_is_night"])
        ).sum()
    )

    # Also validate refund amounts never exceed parent GMV
    over_refund = int((delivered["refund_gmv"] > delivered["gmv"] + 1e-4).sum())
    if over_refund > 0:
        raise ValueError(f"{over_refund} orders have refund_gmv > order gmv!")

    _record_step(
        log,
        7,
        "Refund rows (negative GMV, +6h lag)",
        len(df),
        len(refunds),
        len(delivered),
        "Linked negative '-R' REFUNDED rows 1-to-1 to parent DELIVERED order_id; separated CANCELLED rows into clean_orders",
        f"10,005 unique refunds (100% matched DELIVERED; 0 over-refunds). Refund rows are stamped +6.0h after order: "
        f"{n_refund_band_mismatch:,} refunds would flip night/day if attributed by refund timestamp! "
        f"{len(cancelled):,} CANCELLED orders retained in clean_orders for cancellation-rate diagnostics.",
    )

    # Enrich delivered orders with cost, store, and experiment attributes
    delivered = delivered.merge(
        rider_costs.rename(columns={"hour": "hour_ist"}), on="hour_ist", how="left"
    )
    delivered = delivered.merge(
        stores[["store_id", "night_enabled"]], on="store_id", how="left"
    )
    delivered = delivered.merge(
        experiment[["customer_id", "experiment_group", "assigned_at"]], on="customer_id", how="left"
    )
    delivered = delivered.merge(
        customers[["customer_id", "signup_date"]], on="customer_id", how="left"
    )
    delivered["night_enabled"] = delivered["night_enabled"].astype(int)
    delivered["on_time"] = (delivered["delivered_minutes"] <= delivered["promised_minutes"]).astype(int)
    delivered["net_gmv"] = delivered["gmv"] - delivered["refund_gmv"]

    # Exact formula from cost_sheet.json:
    # Net revenue = 22% of (GMV - discount) + delivery fee
    gm_rate = float(cost_sheet["gross_margin_on_goods"])
    pkg_cost = float(cost_sheet["packaging_cost_per_order"])
    store_night_cost = float(cost_sheet["night_store_cost_per_store_per_night_inr"])

    delivered["net_revenue"] = (
        gm_rate * (delivered["gmv"] - delivered["discount"]) + delivered["delivery_fee"]
    )
    delivered["packaging_cost"] = pkg_cost
    delivered["cm_before_store"] = (
        delivered["net_revenue"] - delivered["rider_cost_per_order"] - delivered["packaging_cost"]
    )

    # Verify dimension city consistency
    dim_check = delivered.merge(stores[["store_id", "city"]], on="store_id", suffixes=("", "_store"))
    dim_check = dim_check.merge(riders[["rider_id", "city"]], on="rider_id", suffixes=("", "_rider"))
    dim_check = dim_check.merge(customers[["customer_id", "city"]], on="customer_id", suffixes=("", "_cust"))
    assert (dim_check["city_clean"] == dim_check["city_store"]).all(), "Store city mismatch"
    assert (dim_check["city_clean"] == dim_check["city_rider"]).all(), "Rider city mismatch"
    assert (dim_check["city_clean"] == dim_check["city_cust"]).all(), "Customer city mismatch"

    # Build explicit store-night spine (all night-enabled stores x all 56 post-launch dates)
    post_dates = sorted(
        delivered.loc[delivered["since_launch"] == 1, "date_ist"].unique().tolist()
    )
    night_stores = stores.loc[stores["night_enabled"], ["store_id", "city"]].copy()
    store_night_spine = (
        night_stores.assign(_k=1)
        .merge(pd.DataFrame({"date_ist": post_dates, "_k": 1}), on="_k")
        .drop(columns=["_k"])
        .rename(columns={"city": "city_clean"})
    )
    store_night_spine["night_store_cost"] = store_night_cost
    night_sn_orders = (
        delivered[(delivered["since_launch"] == 1) & (delivered["is_night"] == 1)]
        .groupby(["store_id", "date_ist"])
        .size()
        .reset_index(name="night_orders")
    )
    store_night_spine = store_night_spine.merge(
        night_sn_orders, on=["store_id", "date_ist"], how="left"
    )
    store_night_spine["night_orders"] = store_night_spine["night_orders"].fillna(0).astype(int)
    store_night_spine["allocated_cost_per_order"] = np.where(
        store_night_spine["night_orders"] > 0,
        store_night_spine["night_store_cost"] / store_night_spine["night_orders"],
        np.nan,
    )
    store_night_spine["week"] = (
        ((pd.to_datetime(store_night_spine["date_ist"]) - STUDY_START_IST).dt.days // 7) + 1
    ).astype(int)

    # Map per-order allocated night store cost back to delivered orders
    delivered = delivered.merge(
        store_night_spine[["store_id", "date_ist", "allocated_cost_per_order"]].rename(
            columns={"allocated_cost_per_order": "night_store_cost_alloc"}
        ),
        on=["store_id", "date_ist"],
        how="left",
    )
    delivered["night_store_cost_alloc"] = np.where(
        (delivered["since_launch"] == 1) & (delivered["is_night"] == 1),
        delivered["night_store_cost_alloc"].fillna(0.0),
        0.0,
    )
    delivered["contribution_margin"] = (
        delivered["cm_before_store"] - delivered["night_store_cost_alloc"]
    )
    # Refund-adjusted sensitivity columns
    delivered["contribution_margin_refund_margin_adj"] = (
        delivered["contribution_margin"] - gm_rate * delivered["refund_gmv"]
    )
    delivered["contribution_margin_full_refund_adj"] = (
        delivered["contribution_margin"] - delivered["refund_gmv"]
    )

    _record_step(
        log,
        8,
        "Delivered analytical table built",
        len(delivered),
        0,
        len(delivered),
        "Joined cost_sheet, rider_cost_by_hour, stores, experiment_assignment, and store_night_spine",
        f"Weeks 1-8 pre-launch: {(delivered['since_launch']==0).sum():,}; Weeks 9-16 post-launch: {(delivered['since_launch']==1).sum():,} "
        f"(Night: {((delivered['since_launch']==1)&(delivered['is_night']==1)).sum():,}, Day: {((delivered['since_launch']==1)&(delivered['is_night']==0)).sum():,}). "
        f"Store-night spine: {len(store_night_spine)} store-nights ({(store_night_spine['night_orders']==0).sum()} with 0 orders). "
        f"0 city mismatches across store/rider/customer dimensions.",
    )

    # Save cleaning log & city spelling audit
    cleaning_log_df = pd.DataFrame(log)
    cleaning_log_df.to_csv(OUTPUTS_DIR / "cleaning_log.csv", index=False)
    city_mapping_counts.sort_values(["city_clean", "raw_rows"], ascending=[True, False]).to_csv(
        OUTPUTS_DIR / "city_spelling_audit.csv", index=False
    )

    # Save cleaned parquet files
    df.to_parquet(CLEAN_ORDERS_PATH, index=False)
    delivered.to_parquet(DELIVERED_ORDERS_PATH, index=False)
    store_night_spine.to_parquet(DASHBOARD_AGG_DIR / "store_night_spine.parquet", index=False)

    # Build SQLite database with exact raw + cleaned + dimension tables for SQL auditing
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(DB_PATH)
    try:
        # Store raw orders compactly for reproducible audit queries (Q10, Q11)
        orders_raw.to_sql("raw_orders", conn, if_exists="replace", index=False)
        df_sql = df.copy()
        df_sql["created_at_ist"] = df_sql["created_at_ist"].dt.strftime("%Y-%m-%d %H:%M:%S")
        df_sql.to_sql("clean_orders", conn, if_exists="replace", index=False)

        deliv_sql = delivered.copy()
        deliv_sql["created_at_ist"] = deliv_sql["created_at_ist"].dt.strftime("%Y-%m-%d %H:%M:%S")
        deliv_sql["refund_created_at_ist"] = deliv_sql["refund_created_at_ist"].dt.strftime("%Y-%m-%d %H:%M:%S")
        deliv_sql.to_sql("delivered_orders", conn, if_exists="replace", index=False)

        customers.to_sql("customers", conn, if_exists="replace", index=False)
        experiment.to_sql("experiment_assignment", conn, if_exists="replace", index=False)
        stores_sql = stores.copy()
        stores_sql["night_enabled"] = stores_sql["night_enabled"].astype(int)
        stores_sql.to_sql("stores", conn, if_exists="replace", index=False)
        riders.to_sql("riders", conn, if_exists="replace", index=False)
        rider_costs.to_sql("cost_rider_by_hour", conn, if_exists="replace", index=False)
        store_night_spine.to_sql("store_night_spine", conn, if_exists="replace", index=False)

        # Helpful indexes
        conn.execute("CREATE INDEX idx_deliv_post_night ON delivered_orders(since_launch, is_night)")
        conn.execute("CREATE INDEX idx_deliv_city ON delivered_orders(city_clean)")
        conn.execute("CREATE INDEX idx_deliv_cust ON delivered_orders(customer_id)")
        conn.execute("CREATE INDEX idx_deliv_store_date ON delivered_orders(store_id, date_ist)")
        conn.execute("CREATE INDEX idx_deliv_exp ON delivered_orders(experiment_group)")
        conn.execute("CREATE INDEX idx_clean_status ON clean_orders(status)")
        conn.execute("CREATE INDEX idx_raw_source ON raw_orders(source_system)")
        conn.commit()
    finally:
        conn.close()

    # Build compact aggregated parquet cubes for fast, lightweight Streamlit Cloud deployment!
    _export_dashboard_aggregates(delivered, cancelled, store_night_spine, experiment, customers, city_mapping_counts, cleaning_log_df)

    # Save audit summary JSON
    summary = {
        "raw_rows": n_raw,
        "exact_full_row_duplicates": n_exact_full_dups,
        "hidden_cross_format_duplicates": n_hidden_dups,
        "total_duplicate_order_id_rows_removed": n_dups_removed,
        "test_rows_raw": n_test_raw,
        "test_rows_removed_after_dedup": n_test_removed,
        "raw_utc_rows": n_utc_raw,
        "raw_utc_rows_ending_z": n_utc_z_raw,
        "raw_ist_rows": n_ist_raw,
        "raw_tz_misclassified_night_day": raw_tz_misclass,
        "city_spellings_raw": int(raw_city_spellings),
        "city_rows_renamed": n_city_changed,
        "clean_all_statuses_rows": len(df),
        "clean_delivered_orders_all_16w": len(delivered),
        "clean_cancelled_orders_all_16w": len(cancelled),
        "clean_refund_rows_unique": len(refunds),
        "refund_night_day_mismatch_if_ref_ts_used": n_refund_band_mismatch,
        "post_launch_delivered_orders": int((delivered["since_launch"] == 1).sum()),
        "post_launch_night_orders": int(((delivered["since_launch"] == 1) & (delivered["is_night"] == 1)).sum()),
        "post_launch_day_orders": int(((delivered["since_launch"] == 1) & (delivered["is_night"] == 0)).sum()),
        "store_nights_total": int(len(store_night_spine)),
        "store_nights_zero_orders": int((store_night_spine["night_orders"] == 0).sum()),
        "min_orders_per_store_night": int(store_night_spine["night_orders"].min()),
        "max_orders_per_store_night": int(store_night_spine["night_orders"].max()),
        "cost_sheet": cost_sheet,
    }
    # Quantify post-launch delivered UTC misclassification specifically
    post_utc_deliv = delivered[(delivered["since_launch"] == 1) & (delivered["is_utc_raw"] == 1)]
    raw_u_hr = pd.to_datetime(
        post_utc_deliv["raw_created_at"].str.replace("T", " ").str.replace("Z", "")
    ).dt.hour
    summary["post_launch_delivered_utc_misclassified"] = int(
        raw_u_hr.isin(NIGHT_HOURS).ne(post_utc_deliv["is_night"].eq(1)).sum()
    )
    summary["post_launch_delivered_utc_false_night"] = int(
        (raw_u_hr.isin(NIGHT_HOURS) & post_utc_deliv["is_night"].eq(0)).sum()
    )
    summary["post_launch_delivered_utc_missed_night"] = int(
        (~raw_u_hr.isin(NIGHT_HOURS) & post_utc_deliv["is_night"].eq(1)).sum()
    )
    with open(OUTPUTS_DIR / "cleaning_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary


def _export_dashboard_aggregates(
    delivered: pd.DataFrame,
    cancelled: pd.DataFrame,
    store_night_spine: pd.DataFrame,
    experiment: pd.DataFrame,
    customers: pd.DataFrame,
    city_mapping_counts: pd.DataFrame,
    cleaning_log_df: pd.DataFrame,
) -> None:
    """Export compact pre-aggregated parquet tables so Streamlit Cloud needs zero raw files."""
    # 1. Fact cube by week x city x hour x hour_band x is_night x since_launch x experiment_group x store_id
    group_cols = [
        "week", "since_launch", "city_clean", "store_id", "night_enabled",
        "hour_ist", "hour_band", "is_night", "experiment_group",
    ]
    cube = (
        delivered.groupby(group_cols, as_index=False)
        .agg(
            orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            discount=("discount", "sum"),
            delivery_fee=("delivery_fee", "sum"),
            refund_gmv=("refund_gmv", "sum"),
            refund_count=("is_refunded", "sum"),
            net_gmv=("net_gmv", "sum"),
            net_revenue=("net_revenue", "sum"),
            rider_cost=("rider_cost_per_order", "sum"),
            packaging_cost=("packaging_cost", "sum"),
            night_store_cost=("night_store_cost_alloc", "sum"),
            cm_before_store=("cm_before_store", "sum"),
            contribution_margin=("contribution_margin", "sum"),
            cm_refund_margin_adj=("contribution_margin_refund_margin_adj", "sum"),
            cm_full_refund_adj=("contribution_margin_full_refund_adj", "sum"),
            on_time_orders=("on_time", "sum"),
            delivered_minutes_sum=("delivered_minutes", "sum"),
            promised_minutes_sum=("promised_minutes", "sum"),
        )
    )
    cube.to_parquet(DASHBOARD_AGG_DIR / "order_cube.parquet", index=False)

    # 2. Daily night & day orders (for trend and forecasting)
    daily_cube = (
        delivered.groupby(["date_ist", "week", "since_launch", "city_clean", "is_night", "experiment_group"], as_index=False)
        .agg(
            orders=("order_id", "count"),
            gmv=("gmv", "sum"),
            refund_gmv=("refund_gmv", "sum"),
            net_revenue=("net_revenue", "sum"),
            rider_cost=("rider_cost_per_order", "sum"),
            packaging_cost=("packaging_cost", "sum"),
            night_store_cost=("night_store_cost_alloc", "sum"),
            contribution_margin=("contribution_margin", "sum"),
            on_time_orders=("on_time", "sum"),
        )
    )
    daily_cube.to_parquet(DASHBOARD_AGG_DIR / "daily_cube.parquet", index=False)

    # 3. Cancelled counts cube
    canc_cube = (
        cancelled.groupby(["week", "since_launch", "city_clean", "is_night"], as_index=False)
        .agg(cancelled_orders=("order_id", "count"))
    )
    canc_cube.to_parquet(DASHBOARD_AGG_DIR / "cancelled_cube.parquet", index=False)

    # 4. User-level summary table (compact: 42k rows)
    post = delivered[delivered["since_launch"] == 1]
    pre = delivered[delivered["since_launch"] == 0]
    u_night = (
        post[post["is_night"] == 1]
        .groupby("customer_id", as_index=False)
        .agg(
            night_orders=("order_id", "count"),
            night_gmv=("gmv", "sum"),
            night_discount=("discount", "sum"),
            night_delivery_fee=("delivery_fee", "sum"),
            night_net_rev=("net_revenue", "sum"),
            night_cm_before_store=("cm_before_store", "sum"),
            night_cm=("contribution_margin", "sum"),
            night_refund_gmv=("refund_gmv", "sum"),
            night_weeks_active=("week", "nunique"),
        )
    )
    u_day_post = (
        post[post["is_night"] == 0]
        .groupby("customer_id", as_index=False)
        .agg(
            day_post_orders=("order_id", "count"),
            day_post_gmv=("gmv", "sum"),
            day_post_cm=("contribution_margin", "sum"),
        )
    )
    u_day_pre = (
        pre.groupby("customer_id", as_index=False)
        .agg(
            day_pre_orders=("order_id", "count"),
            day_pre_gmv=("gmv", "sum"),
        )
    )
    users = (
        customers[["customer_id", "city", "signup_date"]]
        .rename(columns={"city": "city_clean"})
        .merge(experiment[["customer_id", "experiment_group"]], on="customer_id", how="left")
        .merge(u_night, on="customer_id", how="left")
        .merge(u_day_post, on="customer_id", how="left")
        .merge(u_day_pre, on="customer_id", how="left")
    )
    num_cols = [c for c in users.columns if c not in ("customer_id", "city_clean", "signup_date", "experiment_group")]
    users[num_cols] = users[num_cols].fillna(0)
    for int_col in ["night_orders", "night_weeks_active", "day_post_orders", "day_pre_orders"]:
        users[int_col] = users[int_col].astype(int)
    users.to_parquet(DASHBOARD_AGG_DIR / "user_summary.parquet", index=False)

    # 5. User-week night orders (for retention cohorts & novelty analysis)
    uw = (
        post[post["is_night"] == 1]
        .groupby(["customer_id", "week", "city_clean", "experiment_group"], as_index=False)
        .agg(night_orders=("order_id", "count"), night_gmv=("gmv", "sum"), night_cm_before_store=("cm_before_store", "sum"))
    )
    uw.to_parquet(DASHBOARD_AGG_DIR / "user_week_night.parquet", index=False)

    # 6. Promo summary post-launch
    promo = (
        post.groupby(["is_night", "city_clean", "experiment_group", "promo_code_clean"], as_index=False)
        .agg(orders=("order_id", "count"), gmv=("gmv", "sum"), discount=("discount", "sum"), delivery_fee=("delivery_fee", "sum"))
    )
    promo.to_parquet(DASHBOARD_AGG_DIR / "promo_summary.parquet", index=False)

    # 7. Store & audit copies
    city_mapping_counts.to_parquet(DASHBOARD_AGG_DIR / "city_spelling_audit.parquet", index=False)
    cleaning_log_df.to_parquet(DASHBOARD_AGG_DIR / "cleaning_log.parquet", index=False)


if __name__ == "__main__":
    result = run_cleaning_pipeline()
    print(json.dumps({k: v for k, v in result.items() if k != "cost_sheet"}, indent=2))
