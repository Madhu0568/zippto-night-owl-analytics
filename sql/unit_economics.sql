-- =============================================================================
-- Zippto Night Owl Analytics: Unit Economics & Breakeven SQL Queries (SQLite)
-- =============================================================================

-- UE1: Store-night spine (ALL 16 night-enabled stores x 56 post-launch dates)
SELECT
    city_clean,
    store_id,
    COUNT(*) AS store_nights,
    SUM(CASE WHEN night_orders = 0 THEN 1 ELSE 0 END) AS zero_order_store_nights,
    MIN(night_orders) AS min_orders,
    ROUND(AVG(night_orders), 2) AS avg_orders_per_night,
    MAX(night_orders) AS max_orders,
    SUM(night_store_cost) AS total_fixed_store_cost
FROM store_night_spine
GROUP BY city_clean, store_id
ORDER BY city_clean, store_id;

-- UE2: Store-level night P&L since launch
WITH store_cost AS (
    SELECT store_id, city_clean, SUM(night_store_cost) AS fixed_store_cost
    FROM store_night_spine
    GROUP BY store_id, city_clean
)
SELECT
    sc.city_clean,
    sc.store_id,
    COUNT(d.order_id) AS night_orders,
    ROUND(SUM(d.gmv), 2) AS gmv,
    ROUND(SUM(d.net_revenue), 2) AS net_revenue,
    ROUND(SUM(d.rider_cost_per_order), 2) AS rider_cost,
    ROUND(SUM(d.packaging_cost), 2) AS packaging_cost,
    ROUND(sc.fixed_store_cost, 2) AS night_store_cost,
    ROUND(SUM(d.cm_before_store) - sc.fixed_store_cost, 2) AS contribution_margin,
    ROUND((SUM(d.cm_before_store) - sc.fixed_store_cost) / NULLIF(COUNT(d.order_id), 0), 2) AS cm_per_order
FROM store_cost sc
LEFT JOIN delivered_orders d
    ON sc.store_id = d.store_id AND d.since_launch = 1 AND d.is_night = 1
GROUP BY sc.city_clean, sc.store_id, sc.fixed_store_cost
ORDER BY cm_per_order DESC;

-- UE3: Hourly unit economics since launch (with store-night cost spread proportionally over night hours)
WITH night_fixed AS (
    SELECT SUM(night_store_cost) AS total_night_store_cost FROM store_night_spine
),
night_vol AS (
    SELECT COUNT(*) AS total_night_orders FROM delivered_orders WHERE since_launch = 1 AND is_night = 1
)
SELECT
    d.hour_ist,
    d.hour_band,
    d.is_night,
    COUNT(*) AS orders,
    ROUND(AVG(d.gmv), 2) AS aov,
    ROUND(AVG(d.rider_cost_per_order), 2) AS rider_cost_per_order,
    ROUND(AVG(d.cm_before_store), 2) AS variable_cm_per_order,
    ROUND(SUM(d.cm_before_store) - CASE WHEN d.is_night = 1 THEN nf.total_night_store_cost * (1.0 * COUNT(*) / nv.total_night_orders) ELSE 0.0 END, 2) AS total_cm,
    ROUND((SUM(d.cm_before_store) - CASE WHEN d.is_night = 1 THEN nf.total_night_store_cost * (1.0 * COUNT(*) / nv.total_night_orders) ELSE 0.0 END) / COUNT(*), 2) AS cm_per_order
FROM delivered_orders d
CROSS JOIN night_fixed nf
CROSS JOIN night_vol nv
WHERE d.since_launch = 1
GROUP BY d.hour_ist, d.hour_band, d.is_night
ORDER BY d.hour_ist;

-- UE4: Weekly night contribution margin trend (Weeks 9-16)
WITH wk_fixed AS (
    SELECT week, SUM(night_store_cost) AS night_store_cost
    FROM store_night_spine
    GROUP BY week
)
SELECT
    wf.week,
    COUNT(d.order_id) AS night_orders,
    ROUND(SUM(d.gmv), 2) AS gmv,
    ROUND(SUM(d.net_revenue), 2) AS net_revenue,
    ROUND(SUM(d.rider_cost_per_order), 2) AS rider_cost,
    ROUND(SUM(d.packaging_cost), 2) AS packaging_cost,
    ROUND(wf.night_store_cost, 2) AS night_store_cost,
    ROUND(SUM(d.cm_before_store) - wf.night_store_cost, 2) AS contribution_margin,
    ROUND((SUM(d.cm_before_store) - wf.night_store_cost) / NULLIF(COUNT(d.order_id), 0), 2) AS cm_per_order
FROM wk_fixed wf
LEFT JOIN delivered_orders d
    ON wf.week = d.week AND d.since_launch = 1 AND d.is_night = 1
GROUP BY wf.week, wf.night_store_cost
ORDER BY wf.week;
