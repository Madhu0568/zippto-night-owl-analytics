"""Automated validation tests for Zippto Night Owl analytics pipeline."""

from __future__ import annotations

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.config import (
    DASHBOARD_AGG_DIR,
    DB_PATH,
    DELIVERED_ORDERS_PATH,
    OUTPUTS_DIR,
    load_cost_sheet,
)


@pytest.fixture(scope="module")
def delivered():
    return pd.read_parquet(DELIVERED_ORDERS_PATH)


@pytest.fixture(scope="module")
def cube():
    return pd.read_parquet(DASHBOARD_AGG_DIR / "order_cube.parquet")


@pytest.fixture(scope="module")
def spine():
    return pd.read_parquet(DASHBOARD_AGG_DIR / "store_night_spine.parquet")


@pytest.fixture(scope="module")
def metrics():
    with open(OUTPUTS_DIR / "answer_metrics.json", "r", encoding="utf-8") as f:
        return json.load(f)


def test_no_duplicate_delivered_order_ids(delivered):
    assert delivered["order_id"].is_unique
    assert len(delivered) == 316981


def test_city_standardization(delivered):
    expected = {"Bengaluru", "Gurugram", "Hyderabad", "Mumbai"}
    assert set(delivered["city_clean"].unique()) == expected


def test_no_test_orders_remain(delivered):
    assert (delivered["is_test"] == False).all()
    assert not delivered["customer_id"].eq("C_TEST_QA").any()
    assert (delivered["gmv"] > 50).all()


def test_night_classification_ist_boundaries(delivered):
    night = delivered[delivered["is_night"] == 1]
    day = delivered[delivered["is_night"] == 0]
    assert set(night["hour_ist"].unique()) == {0, 1, 2, 3}
    assert set(day["hour_ist"].unique()).isdisjoint({0, 1, 2, 3})
    # Zero night orders before launch (2026-09-28 00:00 IST)
    assert (delivered[delivered["since_launch"] == 0]["is_night"] == 0).all()


def test_refunds_linked_without_double_counting(delivered):
    assert (delivered["refund_gmv"] >= 0).all()
    assert (delivered["refund_gmv"] <= delivered["gmv"] + 1e-4).all()
    assert int(delivered["is_refunded"].sum()) == 10005


def test_cost_sheet_formula_exact(delivered):
    cs = load_cost_sheet()
    gm = float(cs["gross_margin_on_goods"])
    pkg = float(cs["packaging_cost_per_order"])
    recalc_rev = gm * (delivered["gmv"] - delivered["discount"]) + delivered["delivery_fee"]
    assert np.allclose(delivered["net_revenue"], recalc_rev, atol=1e-4)
    recalc_cm = recalc_rev - delivered["rider_cost_per_order"] - pkg - delivered["night_store_cost_alloc"]
    assert np.allclose(delivered["contribution_margin"], recalc_cm, atol=1e-4)


def test_store_night_spine_complete(spine, delivered):
    # 16 night-enabled stores x 56 post-launch dates = 896 store-nights
    assert len(spine) == 16 * 56
    assert np.isclose(spine["night_store_cost"].sum(), 16 * 56 * 2300.0)
    post_night_alloc = delivered[(delivered["since_launch"] == 1) & (delivered["is_night"] == 1)]["night_store_cost_alloc"].sum()
    # Every store-night has >=10 orders, so allocated sum matches total fixed cost exactly
    assert np.isclose(post_night_alloc, spine["night_store_cost"].sum(), atol=1e-2)


def test_dashboard_cube_matches_delivered_totals(cube, delivered, metrics):
    assert int(cube["orders"].sum()) == len(delivered)
    post_cube = cube[cube["since_launch"] == 1]
    assert np.isclose(post_cube["gmv"].sum(), delivered[delivered["since_launch"] == 1]["gmv"].sum(), atol=0.01)
    assert np.isclose(post_cube["refund_gmv"].sum(), delivered[delivered["since_launch"] == 1]["refund_gmv"].sum(), atol=0.01)
    night_cube = post_cube[post_cube["is_night"] == 1]
    assert np.isclose(night_cube["contribution_margin"].sum(), metrics["q6_total_cm_night"], atol=1.0)
    day_cube = post_cube[post_cube["is_night"] == 0]
    assert np.isclose(day_cube["contribution_margin"].sum(), metrics["q6_total_cm_day"], atol=1.0)


def test_sqlite_matches_answer_metrics(metrics):
    conn = sqlite3.connect(DB_PATH)
    try:
        q1 = conn.execute("SELECT COUNT(*) FROM delivered_orders").fetchone()[0]
        q10 = conn.execute("SELECT COUNT(*) - COUNT(DISTINCT order_id) FROM raw_orders").fetchone()[0]
        q11 = conn.execute("SELECT COUNT(*) FROM raw_orders WHERE source_system='legacy_pos'").fetchone()[0]
    finally:
        conn.close()
    assert q1 == metrics["q1_delivered_orders_16w"] == 316981
    assert q10 == metrics["q10_duplicates_removed"] == 3702
    assert q11 == metrics["q11_raw_utc_rows"] == 102224


def test_experiment_denominators_and_novelty():
    with open(OUTPUTS_DIR / "experiment_summary.json", "r", encoding="utf-8") as f:
        exp = json.load(f)
    bal = exp["randomization_balance"]
    assert bal["n_free_delivery"] + bal["n_control"] == 42000
    assert bal["srm_pass"] is True
    assert exp["novelty_trend"]["week9_lift_pct"] > exp["novelty_trend"]["week16_lift_pct"]
