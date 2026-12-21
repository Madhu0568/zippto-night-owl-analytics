-- =============================================================================
-- Zippto Night Owl Analytics: User-Level Experiment Queries (SQLite)
-- Unit of randomization: customer_id (42,000 users assigned 2026-09-28)
-- =============================================================================

-- EXP1: Randomization balance across city and pre-launch activity (Weeks 1-8)
WITH pre AS (
    SELECT
        customer_id,
        COUNT(*) AS pre_orders,
        SUM(gmv) AS pre_gmv
    FROM delivered_orders
    WHERE since_launch = 0
    GROUP BY customer_id
)
SELECT
    e.experiment_group,
    COUNT(*) AS assigned_users,
    ROUND(AVG(COALESCE(p.pre_orders, 0)), 4) AS mean_pre_orders,
    ROUND(AVG(COALESCE(p.pre_gmv, 0.0)), 2) AS mean_pre_gmv,
    ROUND(100.0 * AVG(CASE WHEN COALESCE(p.pre_orders, 0) > 0 THEN 1.0 ELSE 0.0 END), 2) AS pct_active_pre_launch
FROM experiment_assignment e
LEFT JOIN pre p ON e.customer_id = p.customer_id
GROUP BY e.experiment_group;

-- EXP2: Primary ITT user-level outcomes (conversion, orders/user, revenue & variable CM per user)
WITH user_night AS (
    SELECT
        customer_id,
        COUNT(*) AS night_orders,
        SUM(gmv) AS night_gmv,
        SUM(delivery_fee) AS night_delivery_fee,
        SUM(net_revenue) AS night_net_revenue,
        SUM(cm_before_store) AS night_cm_before_store
    FROM delivered_orders
    WHERE since_launch = 1 AND is_night = 1
    GROUP BY customer_id
)
SELECT
    e.experiment_group,
    COUNT(*) AS assigned_users,
    SUM(CASE WHEN COALESCE(u.night_orders, 0) > 0 THEN 1 ELSE 0 END) AS night_buyers,
    ROUND(100.0 * AVG(CASE WHEN COALESCE(u.night_orders, 0) > 0 THEN 1.0 ELSE 0.0 END), 3) AS conversion_pct,
    SUM(COALESCE(u.night_orders, 0)) AS total_night_orders,
    ROUND(AVG(COALESCE(u.night_orders, 0)), 4) AS night_orders_per_user,
    ROUND(AVG(COALESCE(u.night_gmv, 0.0)), 2) AS night_gmv_per_user,
    ROUND(AVG(COALESCE(u.night_cm_before_store, 0.0)), 2) AS var_cm_per_user,
    ROUND(SUM(COALESCE(u.night_gmv, 0.0)) / NULLIF(SUM(COALESCE(u.night_orders, 0)), 0), 2) AS aov_per_order,
    ROUND(SUM(COALESCE(u.night_cm_before_store, 0.0)) / NULLIF(SUM(COALESCE(u.night_orders, 0)), 0), 2) AS var_cm_per_order
FROM experiment_assignment e
LEFT JOIN user_night u ON e.customer_id = u.customer_id
GROUP BY e.experiment_group;

-- EXP3: Weekly novelty effect check (Weeks 9-16)
WITH assigned AS (
    SELECT experiment_group, COUNT(*) AS assigned_users
    FROM experiment_assignment
    GROUP BY experiment_group
),
wk AS (
    SELECT
        d.week,
        d.experiment_group,
        COUNT(*) AS night_orders,
        COUNT(DISTINCT d.customer_id) AS active_night_users
    FROM delivered_orders d
    WHERE d.since_launch = 1 AND d.is_night = 1
    GROUP BY d.week, d.experiment_group
)
SELECT
    w.week,
    w.experiment_group,
    w.night_orders,
    w.active_night_users,
    ROUND(1.0 * w.night_orders / a.assigned_users, 4) AS orders_per_assigned_user,
    ROUND(100.0 * w.active_night_users / a.assigned_users, 3) AS weekly_conversion_pct
FROM wk w
JOIN assigned a ON w.experiment_group = a.experiment_group
ORDER BY w.week, w.experiment_group;
