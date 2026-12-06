-- =====================================================================
-- 01_exploration.sql
-- Exploratory SQL on the LendingClub data. Each block starting with
-- "-- name:" is run by src/build_and_explore.py, and its result is saved
-- to results/exploration/<name>.csv.
--
-- The queries go from simple to advanced, and each new concept is
-- explained the first time it appears.
-- =====================================================================


-- name: q01_row_counts
-- CONCEPT: SELECT + aggregate functions.
--   COUNT(*) counts rows; COUNT(col) counts non-missing values of col.
--   A query with only aggregates returns one summary row.
SELECT
    (SELECT COUNT(*) FROM loans_raw)                    AS raw_rows,
    (SELECT COUNT(*) FROM loans_base)                   AS rows_with_valid_id,
    (SELECT COUNT(*) FROM loans_base WHERE dup_rank > 1) AS duplicate_ids,
    (SELECT COUNT(*) FROM loans_model)                  AS modeling_rows;


-- name: q02_status_counts
-- CONCEPT: GROUP BY. Splits rows into groups (one per loan_status) and
--   computes the aggregate for each group, like dplyr group_by() + summarise().
--   ORDER BY sorts the result; DESC = largest first.
SELECT
    loan_status,
    COUNT(*) AS n_loans
FROM loans_base
GROUP BY loan_status
ORDER BY n_loans DESC;


-- name: q03_status_by_year_and_term
-- CONCEPT: CASE WHEN inside an aggregate, and HAVING.
--   SUM(CASE WHEN cond THEN 1 ELSE 0 END) counts rows meeting a condition.
--   AVG(CASE ...) gives the share of rows meeting it.
--   WHERE filters rows BEFORE grouping; HAVING filters groups AFTER grouping.
-- WHY: shows which issue years still have many unfinished ('Current') loans.
--   That is why the model uses 36-month loans from 2012-2015 only.
SELECT
    YEAR(issue_date)                                                     AS issue_year,
    term_months,
    COUNT(*)                                                             AS n_loans,
    ROUND(AVG(CASE WHEN loan_status = 'Current' THEN 1.0 ELSE 0 END), 3) AS share_current,
    ROUND(AVG(CASE WHEN loan_status IN ('Fully Paid', 'Charged Off', 'Default') THEN 1.0 ELSE 0 END), 3)
                                                                         AS share_finished
FROM loans_base
WHERE dup_rank = 1
GROUP BY issue_year, term_months
HAVING COUNT(*) >= 1000
ORDER BY issue_year, term_months;


-- name: q04_default_rate_overall
-- The headline number: share of finished loans in the sample that defaulted.
SELECT
    COUNT(*)                     AS n_loans,
    SUM(default_flag)            AS n_defaults,
    ROUND(AVG(default_flag), 4)  AS default_rate
FROM loans_model;


-- name: q05_default_by_year
SELECT
    issue_year,
    COUNT(*)                    AS n_loans,
    ROUND(AVG(default_flag), 4) AS default_rate
FROM loans_model
GROUP BY issue_year
ORDER BY issue_year;


-- name: q06_default_by_grade
SELECT
    grade,
    COUNT(*)                    AS n_loans,
    ROUND(AVG(int_rate), 2)     AS avg_int_rate,
    ROUND(AVG(default_flag), 4) AS default_rate
FROM loans_model
GROUP BY grade
ORDER BY grade;


-- name: q07_default_by_fico_band
SELECT fico_band, COUNT(*) AS n_loans, ROUND(AVG(default_flag), 4) AS default_rate
FROM loans_model
GROUP BY fico_band
ORDER BY fico_band;


-- name: q08_default_by_income_band
SELECT income_band, COUNT(*) AS n_loans, ROUND(AVG(default_flag), 4) AS default_rate
FROM loans_model
GROUP BY income_band
ORDER BY income_band;


-- name: q09_default_by_dti_band
SELECT dti_band, COUNT(*) AS n_loans, ROUND(AVG(default_flag), 4) AS default_rate
FROM loans_model
GROUP BY dti_band
ORDER BY dti_band;


-- name: q10_default_by_purpose
-- HAVING keeps only purposes with enough loans to trust the rate.
SELECT purpose, COUNT(*) AS n_loans, ROUND(AVG(default_flag), 4) AS default_rate
FROM loans_model
GROUP BY purpose
HAVING COUNT(*) >= 1000
ORDER BY default_rate DESC;


-- name: q11_missing_values
-- Share of missing values for the key fields in the modeling sample.
SELECT
    ROUND(AVG(CASE WHEN annual_inc IS NULL           THEN 1.0 ELSE 0 END), 4) AS annual_inc_missing,
    ROUND(AVG(CASE WHEN dti IS NULL                  THEN 1.0 ELSE 0 END), 4) AS dti_missing,
    ROUND(AVG(CASE WHEN emp_length_yrs IS NULL       THEN 1.0 ELSE 0 END), 4) AS emp_length_missing,
    ROUND(AVG(CASE WHEN revol_util IS NULL           THEN 1.0 ELSE 0 END), 4) AS revol_util_missing,
    ROUND(AVG(CASE WHEN mort_acc IS NULL             THEN 1.0 ELSE 0 END), 4) AS mort_acc_missing,
    ROUND(AVG(CASE WHEN pub_rec_bankruptcies IS NULL THEN 1.0 ELSE 0 END), 4) AS pub_rec_bankruptcies_missing,
    ROUND(AVG(CASE WHEN credit_hist_months IS NULL   THEN 1.0 ELSE 0 END), 4) AS credit_hist_missing
FROM loans_model;


-- name: q12_distributions
-- Percentiles of key numeric fields. quantile_cont(x, p) = p-th percentile.
SELECT 'annual_inc' AS variable,
       quantile_cont(annual_inc, 0.01) AS p01, quantile_cont(annual_inc, 0.25) AS p25,
       quantile_cont(annual_inc, 0.50) AS p50, quantile_cont(annual_inc, 0.75) AS p75,
       quantile_cont(annual_inc, 0.99) AS p99
FROM loans_model
UNION ALL   -- CONCEPT: UNION ALL stacks the rows of two queries with the same columns
SELECT 'dti', quantile_cont(dti, 0.01), quantile_cont(dti, 0.25), quantile_cont(dti, 0.50),
       quantile_cont(dti, 0.75), quantile_cont(dti, 0.99)
FROM loans_model
UNION ALL
SELECT 'loan_amnt', quantile_cont(loan_amnt, 0.01), quantile_cont(loan_amnt, 0.25), quantile_cont(loan_amnt, 0.50),
       quantile_cont(loan_amnt, 0.75), quantile_cont(loan_amnt, 0.99)
FROM loans_model
UNION ALL
SELECT 'fico_mid', quantile_cont(fico_mid, 0.01), quantile_cont(fico_mid, 0.25), quantile_cont(fico_mid, 0.50),
       quantile_cont(fico_mid, 0.75), quantile_cont(fico_mid, 0.99)
FROM loans_model
UNION ALL
SELECT 'int_rate', quantile_cont(int_rate, 0.01), quantile_cont(int_rate, 0.25), quantile_cont(int_rate, 0.50),
       quantile_cont(int_rate, 0.75), quantile_cont(int_rate, 0.99)
FROM loans_model;


-- name: q13_cte_and_join_grade_vs_overall
-- CONCEPT: CTEs (WITH) and JOIN.
--   A CTE names an intermediate result so the query reads top to bottom.
--   JOIN combines two tables on matching keys:
--     INNER JOIN keeps only rows that match on both sides;
--     LEFT JOIN keeps every row from the left table (non-matches get NULL).
--   CROSS JOIN pairs every row with every row; with a 1-row table it just
--   attaches that row's values to every row.
-- Question answered: how much riskier is each grade than the average loan?
WITH grade_rates AS (
    SELECT grade, COUNT(*) AS n_loans, AVG(default_flag) AS grade_default_rate
    FROM loans_model
    GROUP BY grade
),
overall AS (
    SELECT AVG(default_flag) AS overall_default_rate
    FROM loans_model
)
SELECT
    g.grade,
    g.n_loans,
    ROUND(g.grade_default_rate, 4)                          AS grade_default_rate,
    ROUND(o.overall_default_rate, 4)                        AS overall_default_rate,
    ROUND(g.grade_default_rate / o.overall_default_rate, 2) AS relative_risk
FROM grade_rates g
CROSS JOIN overall o
ORDER BY g.grade;


-- name: q14_window_monthly_default_trend
-- CONCEPT: window functions. Unlike GROUP BY, a window function keeps
--   every row and adds a computed column.
--     AVG(x) OVER (ORDER BY month ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)
--   = a 3-month moving average.
WITH monthly AS (
    SELECT issue_date, COUNT(*) AS n_loans, AVG(default_flag) AS default_rate
    FROM loans_model
    GROUP BY issue_date
)
SELECT
    issue_date,
    n_loans,
    ROUND(default_rate, 4) AS default_rate,
    ROUND(AVG(default_rate) OVER (ORDER BY issue_date
                                  ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 4) AS default_rate_3mo_avg
FROM monthly
ORDER BY issue_date;


-- name: q15_window_rank_purposes_per_year
-- CONCEPT: ROW_NUMBER() OVER (PARTITION BY ... ORDER BY ...).
--   PARTITION BY restarts the numbering for each group (each year);
--   ORDER BY decides who is #1. Used for "top N per group" questions.
-- Question: the 3 riskiest loan purposes in each year (min. 500 loans).
WITH purpose_year AS (
    SELECT issue_year, purpose, COUNT(*) AS n_loans, AVG(default_flag) AS default_rate
    FROM loans_model
    GROUP BY issue_year, purpose
    HAVING COUNT(*) >= 500
),
ranked AS (
    SELECT *,
           ROW_NUMBER() OVER (PARTITION BY issue_year ORDER BY default_rate DESC) AS risk_rank
    FROM purpose_year
)
SELECT issue_year, risk_rank, purpose, n_loans, ROUND(default_rate, 4) AS default_rate
FROM ranked
WHERE risk_rank <= 3
ORDER BY issue_year, risk_rank;


-- name: q16_window_avg_over_partition
-- CONCEPT: AVG(...) OVER (PARTITION BY ...) attaches a group average to
--   every row without collapsing rows. Here: each loan's interest rate vs.
--   the average rate in its sub-grade (shown for a few loans).
SELECT
    loan_id,
    sub_grade,
    int_rate,
    ROUND(AVG(int_rate) OVER (PARTITION BY sub_grade), 2)            AS subgrade_avg_rate,
    ROUND(int_rate - AVG(int_rate) OVER (PARTITION BY sub_grade), 2) AS diff_from_subgrade_avg
FROM loans_model
ORDER BY loan_id
LIMIT 20;
