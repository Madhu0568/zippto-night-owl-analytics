-- =============================================================================
-- Zippto Night Owl Analytics: Data Quality & Audit SQL Queries (SQLite)
-- Source tables: raw_orders, clean_orders, delivered_orders, stores, customers
-- =============================================================================

-- DQ1: Raw vs cleaned row counts by status
SELECT
    'raw_orders' AS stage,
    status,
    COUNT(*) AS row_count,
    COUNT(DISTINCT order_id) AS unique_order_ids
FROM raw_orders
GROUP BY status
UNION ALL
SELECT
    'clean_orders' AS stage,
    status,
    COUNT(*) AS row_count,
    COUNT(DISTINCT order_id) AS unique_order_ids
FROM clean_orders
GROUP BY status
ORDER BY stage, status;

-- DQ2: Raw UTC vs IST timestamp counts (Answers Q11)
SELECT
    source_system,
    COUNT(*) AS raw_rows,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM raw_orders), 2) AS pct_of_raw,
    SUM(CASE WHEN created_at LIKE '%Z' THEN 1 ELSE 0 END) AS trailing_z_rows
FROM raw_orders
GROUP BY source_system;

-- DQ3: Duplicate order rows (Answers Q10)
SELECT
    COUNT(*) AS total_raw_rows,
    COUNT(DISTINCT order_id) AS unique_order_ids,
    COUNT(*) - COUNT(DISTINCT order_id) AS duplicate_order_id_rows_removed
FROM raw_orders;

-- DQ4: Duplicate breakdown by status and test flag
WITH ranked AS (
    SELECT
        order_id,
        status,
        is_test,
        ROW_NUMBER() OVER (
            PARTITION BY order_id
            ORDER BY CASE WHEN source_system = 'app' THEN 0 ELSE 1 END, created_at
        ) AS rn
    FROM raw_orders
)
SELECT
    status,
    is_test,
    COUNT(*) AS duplicate_rows_removed
FROM ranked
WHERE rn > 1
GROUP BY status, is_test
ORDER BY status, is_test;

-- DQ5: Raw city spelling variants mapped to canonical cities
SELECT
    city AS raw_city,
    TRIM(LOWER(city)) AS normalized_key,
    CASE TRIM(LOWER(city))
        WHEN 'bengaluru' THEN 'Bengaluru'
        WHEN 'bangalore' THEN 'Bengaluru'
        WHEN 'blr' THEN 'Bengaluru'
        WHEN 'mumbai' THEN 'Mumbai'
        WHEN 'bombay' THEN 'Mumbai'
        WHEN 'gurugram' THEN 'Gurugram'
        WHEN 'gurgaon' THEN 'Gurugram'
        WHEN 'hyderabad' THEN 'Hyderabad'
        WHEN 'hyd' THEN 'Hyderabad'
    END AS city_clean,
    COUNT(*) AS raw_rows
FROM raw_orders
GROUP BY city
ORDER BY city_clean, raw_rows DESC;

-- DQ6: Test / QA orders audit
SELECT
    status,
    is_test,
    COUNT(*) AS raw_rows,
    COUNT(DISTINCT order_id) AS unique_orders,
    MIN(gmv) AS min_gmv,
    MAX(gmv) AS max_gmv
FROM raw_orders
WHERE is_test = 1 OR customer_id = 'C_TEST_QA' OR order_id LIKE 'T%'
GROUP BY status, is_test;

-- DQ7: Refund linking & +6h lag misclassification audit
SELECT
    COUNT(*) AS total_refund_rows,
    SUM(CASE WHEN d.order_id IS NOT NULL THEN 1 ELSE 0 END) AS matched_to_delivered,
    SUM(CASE WHEN r.is_night != d.is_night THEN 1 ELSE 0 END) AS would_flip_night_day_if_refund_ts_used,
    ROUND(AVG((julianday(r.created_at_ist) - julianday(d.created_at_ist)) * 24.0), 2) AS avg_refund_lag_hours
FROM clean_orders r
LEFT JOIN delivered_orders d
    ON REPLACE(r.order_id, '-R', '') = d.order_id
WHERE r.status = 'REFUNDED';

-- DQ8: Referential integrity check on cleaned delivered orders
SELECT
    SUM(CASE WHEN c.customer_id IS NULL THEN 1 ELSE 0 END) AS orphan_customers,
    SUM(CASE WHEN s.store_id IS NULL THEN 1 ELSE 0 END) AS orphan_stores,
    SUM(CASE WHEN r.rider_id IS NULL THEN 1 ELSE 0 END) AS orphan_riders,
    SUM(CASE WHEN d.city_clean != s.city THEN 1 ELSE 0 END) AS store_city_mismatch,
    SUM(CASE WHEN d.city_clean != c.city THEN 1 ELSE 0 END) AS customer_city_mismatch,
    SUM(CASE WHEN d.city_clean != r.city THEN 1 ELSE 0 END) AS rider_city_mismatch
FROM delivered_orders d
LEFT JOIN customers c ON d.customer_id = c.customer_id
LEFT JOIN stores s ON d.store_id = s.store_id
LEFT JOIN riders r ON d.rider_id = r.rider_id;
