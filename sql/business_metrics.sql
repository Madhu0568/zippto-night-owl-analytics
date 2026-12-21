-- =============================================================================
-- Zippto Night Owl Analytics: Official SQLite Queries for All 12 Questions
-- Definitions (from questions.md):
--   Night        = 00:00 inclusive to 04:00 exclusive IST (hour_ist IN (0,1,2,3))
--   Since launch = created_at_ist >= '2026-09-28 00:00:00' (Weeks 9-16)
--   Net revenue  = 0.22 * (gmv - discount) + delivery_fee  [cost_sheet.json]
--   Packaging    = INR 7.00 per order
--   Night store  = INR 2,300 per night-enabled store per night since launch
--                  (computed via CROSS JOIN spine incl. 0-order store-nights)
-- =============================================================================

-- Q1: Total delivered orders after cleaning (all 16 weeks)
SELECT COUNT(*) AS total_delivered_orders
FROM delivered_orders;

-- Q2: Net GMV (GMV minus refunds) by city since launch, ranked high to low
SELECT
    city_clean AS city,
    COUNT(*) AS delivered_orders,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(SUM(refund_gmv), 2) AS refunded_gmv,
    ROUND(SUM(gmv) - SUM(refund_gmv), 2) AS net_gmv,
    RANK() OVER (ORDER BY SUM(gmv) - SUM(refund_gmv) DESC) AS city_rank
FROM delivered_orders
WHERE since_launch = 1
GROUP BY city_clean
ORDER BY net_gmv DESC;

-- Q3: Share of orders since launch that are night orders (%)
SELECT
    SUM(CASE WHEN is_night = 1 THEN 1 ELSE 0 END) AS night_orders,
    COUNT(*) AS total_orders_since_launch,
    ROUND(100.0 * SUM(CASE WHEN is_night = 1 THEN 1 ELSE 0 END) / COUNT(*), 4) AS night_order_share_pct
FROM delivered_orders
WHERE since_launch = 1;

-- Q4: Average order value (GMV) of night vs day orders since launch
SELECT
    CASE WHEN is_night = 1 THEN 'Night (00:00-04:00 IST)' ELSE 'Day (Other hours)' END AS period,
    COUNT(*) AS orders,
    ROUND(AVG(gmv), 2) AS aov_gmv
FROM delivered_orders
WHERE since_launch = 1
GROUP BY is_night
ORDER BY is_night DESC;

-- Q5: On-time % (delivered_minutes <= promised_minutes) for night vs day since launch
SELECT
    CASE WHEN is_night = 1 THEN 'Night (00:00-04:00 IST)' ELSE 'Day (Other hours)' END AS period,
    COUNT(*) AS orders,
    SUM(CASE WHEN delivered_minutes <= promised_minutes THEN 1 ELSE 0 END) AS on_time_orders,
    ROUND(100.0 * AVG(CASE WHEN delivered_minutes <= promised_minutes THEN 1.0 ELSE 0.0 END), 2) AS on_time_pct,
    ROUND(AVG(delivered_minutes), 2) AS avg_delivered_minutes
FROM delivered_orders
WHERE since_launch = 1
GROUP BY is_night
ORDER BY is_night DESC;

-- Q6: Contribution margin per order (Night vs Day) since launch
-- Explicitly includes ALL night-enabled store-nights via CROSS JOIN spine (even 0-order nights)
WITH post_dates AS (
    SELECT DISTINCT date_ist FROM delivered_orders WHERE since_launch = 1
),
store_night_cost AS (
    SELECT COUNT(*) * 2300.0 AS total_night_store_cost
    FROM stores s
    CROSS JOIN post_dates d
    WHERE s.night_enabled = 1
),
agg AS (
    SELECT
        is_night,
        COUNT(*) AS orders,
        SUM(gmv) AS gmv,
        SUM(discount) AS discount,
        SUM(delivery_fee) AS delivery_fee,
        SUM(0.22 * (gmv - discount) + delivery_fee) AS net_revenue,
        SUM(rider_cost_per_order) AS rider_cost,
        COUNT(*) * 7.0 AS packaging_cost
    FROM delivered_orders
    WHERE since_launch = 1
    GROUP BY is_night
)
SELECT
    CASE WHEN a.is_night = 1 THEN 'Night (00:00-04:00 IST)' ELSE 'Day (Other hours)' END AS period,
    a.orders,
    ROUND(a.net_revenue, 2) AS net_revenue,
    ROUND(a.rider_cost, 2) AS rider_cost,
    ROUND(a.packaging_cost, 2) AS packaging_cost,
    ROUND(CASE WHEN a.is_night = 1 THEN s.total_night_store_cost ELSE 0.0 END, 2) AS night_store_cost,
    ROUND(a.net_revenue - a.rider_cost - a.packaging_cost
          - CASE WHEN a.is_night = 1 THEN s.total_night_store_cost ELSE 0.0 END, 2) AS contribution_margin,
    ROUND((a.net_revenue - a.rider_cost - a.packaging_cost
          - CASE WHEN a.is_night = 1 THEN s.total_night_store_cost ELSE 0.0 END) / a.orders, 2) AS cm_per_order
FROM agg a
CROSS JOIN store_night_cost s
ORDER BY a.is_night DESC;

-- Q7: City with the most negative contribution margin per night order since launch
WITH post_dates AS (
    SELECT DISTINCT date_ist FROM delivered_orders WHERE since_launch = 1
),
city_store_cost AS (
    SELECT s.city AS city_clean, COUNT(*) * 2300.0 AS night_store_cost
    FROM stores s
    CROSS JOIN post_dates d
    WHERE s.night_enabled = 1
    GROUP BY s.city
),
city_orders AS (
    SELECT
        city_clean,
        COUNT(*) AS night_orders,
        SUM(0.22 * (gmv - discount) + delivery_fee) AS net_revenue,
        SUM(rider_cost_per_order) AS rider_cost,
        COUNT(*) * 7.0 AS packaging_cost
    FROM delivered_orders
    WHERE since_launch = 1 AND is_night = 1
    GROUP BY city_clean
)
SELECT
    c.city_clean AS city,
    o.night_orders,
    ROUND(o.net_revenue, 2) AS net_revenue,
    ROUND(o.rider_cost, 2) AS rider_cost,
    ROUND(o.packaging_cost, 2) AS packaging_cost,
    ROUND(c.night_store_cost, 2) AS night_store_cost,
    ROUND(o.net_revenue - o.rider_cost - o.packaging_cost - c.night_store_cost, 2) AS total_cm,
    ROUND((o.net_revenue - o.rider_cost - o.packaging_cost - c.night_store_cost) / o.night_orders, 2) AS cm_per_night_order
FROM city_store_cost c
LEFT JOIN city_orders o ON c.city_clean = o.city_clean
ORDER BY cm_per_night_order ASC;

-- Q8: Night repeat rate since launch (% of night customers with >= 2 night orders)
WITH cust_night AS (
    SELECT customer_id, COUNT(*) AS night_orders
    FROM delivered_orders
    WHERE since_launch = 1 AND is_night = 1
    GROUP BY customer_id
)
SELECT
    COUNT(*) AS unique_night_customers,
    SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) AS repeat_night_customers,
    ROUND(100.0 * SUM(CASE WHEN night_orders >= 2 THEN 1 ELSE 0 END) / COUNT(*), 2) AS night_repeat_rate_pct
FROM cust_night;

-- Q9: Refund rate (refunded GMV / GMV * 100) for night vs day orders since launch
SELECT
    CASE WHEN is_night = 1 THEN 'Night (00:00-04:00 IST)' ELSE 'Day (Other hours)' END AS period,
    COUNT(*) AS orders,
    ROUND(SUM(gmv), 2) AS gross_gmv,
    ROUND(SUM(refund_gmv), 2) AS refunded_gmv,
    ROUND(100.0 * SUM(refund_gmv) / SUM(gmv), 2) AS refund_rate_pct
FROM delivered_orders
WHERE since_launch = 1
GROUP BY is_night
ORDER BY is_night DESC;

-- Q10: Duplicate order rows removed (canonical order_id dedup after city + IST normalization)
SELECT
    COUNT(*) AS raw_rows,
    COUNT(DISTINCT order_id) AS unique_order_ids,
    COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_order_rows_removed
FROM raw_orders;

-- Q11: Raw rows with timestamps stamped in UTC
SELECT COUNT(*) AS raw_utc_rows
FROM raw_orders
WHERE source_system = 'legacy_pos' AND created_at LIKE '%Z';

-- Q12: Experiment night orders per assigned user (free_delivery vs control) & % lift
WITH assigned AS (
    SELECT experiment_group, COUNT(*) AS assigned_users
    FROM experiment_assignment
    GROUP BY experiment_group
),
night_orders AS (
    SELECT e.experiment_group, SUM(COALESCE(n.cnt, 0)) AS night_orders
    FROM experiment_assignment e
    LEFT JOIN (
        SELECT customer_id, COUNT(*) AS cnt
        FROM delivered_orders
        WHERE since_launch = 1 AND is_night = 1
        GROUP BY customer_id
    ) n ON e.customer_id = n.customer_id
    GROUP BY e.experiment_group
),
rates AS (
    SELECT
        a.experiment_group,
        a.assigned_users,
        n.night_orders,
        1.0 * n.night_orders / a.assigned_users AS orders_per_assigned_user
    FROM assigned a
    JOIN night_orders n ON a.experiment_group = n.experiment_group
)
SELECT
    experiment_group,
    assigned_users,
    night_orders,
    ROUND(orders_per_assigned_user, 4) AS orders_per_assigned_user,
    ROUND(100.0 * (
        (SELECT orders_per_assigned_user FROM rates WHERE experiment_group = 'free_delivery') /
        (SELECT orders_per_assigned_user FROM rates WHERE experiment_group = 'control') - 1.0
    ), 2) AS pct_lift_free_delivery_vs_control
FROM rates
ORDER BY experiment_group DESC;
