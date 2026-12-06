-- =====================================================================
-- 02_build_modeling_table.sql
-- Turns the raw LendingClub file (loans_raw) into a clean modeling table.
--
-- Run order: this file runs BEFORE 01_exploration.sql, because the
-- exploration queries use the cleaned table `loans_base` it creates.
--
-- Each block starting with "-- name:" is run as its own statement by
-- src/build_and_explore.py.
-- =====================================================================


-- name: create_loans_base
-- ---------------------------------------------------------------------
-- TABLE loans_base: every loan, with types fixed. No rows are filtered on
-- outcome here.
--
-- Concepts used:
--   * CTE (WITH ... AS): a named temporary result you can query like a table.
--   * CASE WHEN: SQL's if/else.
--   * TRY_CAST: convert a type, returning NULL instead of an error if it fails.
--   * ROW_NUMBER() OVER (PARTITION BY ...): numbers rows within each group;
--     used here to detect duplicate loan ids (keep dup_rank = 1).
--
-- Columns deliberately NOT carried into features (data leakage: they are
-- only known AFTER the loan was issued):
--   total_pymnt, total_pymnt_inv, total_rec_prncp, total_rec_int,
--   total_rec_late_fee, recoveries, collection_recovery_fee,
--   last_pymnt_d, last_pymnt_amnt, next_pymnt_d, last_credit_pull_d,
--   last_fico_range_high, last_fico_range_low, out_prncp, out_prncp_inv,
--   hardship_*, settlement_*, debt_settlement_flag, pymnt_plan.
-- Three of them are kept with a "leak_" prefix ONLY for the leakage demo
-- in src/model.py; they are never used in the real models.
-- ---------------------------------------------------------------------
CREATE OR REPLACE TABLE loans_base AS
WITH parsed AS (
    SELECT
        TRY_CAST(id AS BIGINT) AS loan_id,

        -- 'Dec-2015' is text; add a day so it parses as 2015-12-01
        CAST(try_strptime('01-' || CAST(issue_d AS VARCHAR), '%d-%b-%Y') AS DATE)          AS issue_date,
        CAST(try_strptime('01-' || CAST(earliest_cr_line AS VARCHAR), '%d-%b-%Y') AS DATE) AS earliest_cr_date,

        -- ' 36 months' -> 36
        TRY_CAST(regexp_extract(CAST(term AS VARCHAR), '([0-9]+)', 1) AS INTEGER) AS term_months,
        TRIM(CAST(loan_status AS VARCHAR))      AS loan_status,
        CAST(application_type AS VARCHAR)       AS application_type,

        -- loan terms set by LendingClub's own pricing
        TRY_CAST(loan_amnt AS DOUBLE)                                           AS loan_amnt,
        TRY_CAST(REPLACE(CAST(int_rate AS VARCHAR), '%', '') AS DOUBLE)         AS int_rate,
        TRY_CAST(installment AS DOUBLE)                                         AS installment,
        CAST(grade AS VARCHAR)                                                  AS grade,
        CAST(sub_grade AS VARCHAR)                                              AS sub_grade,

        -- borrower info known at application
        CASE
            WHEN emp_length IS NULL OR CAST(emp_length AS VARCHAR) = 'n/a' THEN NULL
            WHEN CAST(emp_length AS VARCHAR) LIKE '<%' THEN 0          -- '< 1 year'
            ELSE TRY_CAST(regexp_extract(CAST(emp_length AS VARCHAR), '([0-9]+)', 1) AS INTEGER)  -- '10+ years' -> 10
        END                                                                     AS emp_length_yrs,
        CAST(home_ownership AS VARCHAR)                                         AS home_ownership,
        CASE WHEN TRY_CAST(annual_inc AS DOUBLE) > 0
             THEN TRY_CAST(annual_inc AS DOUBLE) END                            AS annual_inc,
        CAST(verification_status AS VARCHAR)                                    AS verification_status,
        CAST(purpose AS VARCHAR)                                                AS purpose,
        CAST(addr_state AS VARCHAR)                                             AS addr_state,
        -- dti outside 0-100 is a data error (e.g. 999) -> treat as missing
        CASE WHEN TRY_CAST(dti AS DOUBLE) BETWEEN 0 AND 100
             THEN TRY_CAST(dti AS DOUBLE) END                                   AS dti,

        -- credit bureau info at application
        (TRY_CAST(fico_range_low AS DOUBLE) + TRY_CAST(fico_range_high AS DOUBLE)) / 2.0 AS fico_mid,
        TRY_CAST(delinq_2yrs AS DOUBLE)                                         AS delinq_2yrs,
        TRY_CAST(inq_last_6mths AS DOUBLE)                                      AS inq_last_6mths,
        TRY_CAST(open_acc AS DOUBLE)                                            AS open_acc,
        TRY_CAST(pub_rec AS DOUBLE)                                             AS pub_rec,
        TRY_CAST(revol_bal AS DOUBLE)                                           AS revol_bal,
        CASE WHEN TRY_CAST(REPLACE(CAST(revol_util AS VARCHAR), '%', '') AS DOUBLE) BETWEEN 0 AND 150
             THEN TRY_CAST(REPLACE(CAST(revol_util AS VARCHAR), '%', '') AS DOUBLE) END AS revol_util,
        TRY_CAST(total_acc AS DOUBLE)                                           AS total_acc,
        TRY_CAST(mort_acc AS DOUBLE)                                            AS mort_acc,
        TRY_CAST(pub_rec_bankruptcies AS DOUBLE)                                AS pub_rec_bankruptcies,

        -- LEAKAGE columns, kept only for the leakage demo
        TRY_CAST(total_pymnt AS DOUBLE)                                         AS leak_total_pymnt,
        TRY_CAST(recoveries AS DOUBLE)                                          AS leak_recoveries,
        TRY_CAST(last_fico_range_high AS DOUBLE)                                AS leak_last_fico_high
    FROM loans_raw
)
SELECT
    *,
    ROW_NUMBER() OVER (PARTITION BY loan_id ORDER BY issue_date) AS dup_rank
FROM parsed
WHERE loan_id IS NOT NULL;   -- drops the junk summary rows at the end of the file


-- name: create_loans_model
-- ---------------------------------------------------------------------
-- TABLE loans_model: one row per finished 36-month loan issued 2012-2015,
-- with the target, cleaned fields, bins, ratios, missing flags,
-- a JOIN feature and window-function features.
--
-- Sample choice:
--   * 36-month loans issued 2012-2015 had time to finish before the data
--     ends (late 2018), so almost all have a final outcome.
--   * Keep only finished loans (Fully Paid / Charged Off / Default).
--     'Current' and 'Late' loans have no outcome yet; calling them "good"
--     would understate default (they are censored, not good).
--   * Individual applications only (joint applications report income/DTI
--     differently).
-- ---------------------------------------------------------------------
CREATE OR REPLACE TABLE loans_model AS
WITH cohort AS (
    -- Window features are computed over ALL loans issued in the same month
    -- (before filtering on outcome), so they never use outcome information.
    SELECT
        b.*,
        -- loan size relative to the average loan of the same sub-grade issued that month
        b.loan_amnt / AVG(b.loan_amnt) OVER (PARTITION BY b.sub_grade, b.issue_date)  AS loan_amnt_vs_subgrade_cohort,
        -- where the applicant's FICO ranks among everyone issued that month (0 = lowest, 1 = highest)
        CASE WHEN b.fico_mid IS NOT NULL
             THEN PERCENT_RANK() OVER (PARTITION BY b.issue_date ORDER BY b.fico_mid) END AS fico_pct_rank_in_month
    FROM loans_base b
    WHERE b.dup_rank = 1
),
state_month AS (
    -- Aggregate table: median income of all applicants per state per month
    SELECT addr_state, issue_date, MEDIAN(annual_inc) AS state_month_median_inc
    FROM loans_base
    WHERE dup_rank = 1
    GROUP BY addr_state, issue_date
),
sample AS (
    SELECT *
    FROM cohort
    WHERE term_months = 36
      AND issue_date BETWEEN DATE '2012-01-01' AND DATE '2015-12-31'
      AND (application_type IS NULL OR application_type = 'Individual')
      AND loan_status IN ('Fully Paid', 'Charged Off', 'Default',
                          'Does not meet the credit policy. Status:Fully Paid',
                          'Does not meet the credit policy. Status:Charged Off')
)
SELECT
    s.loan_id,
    s.issue_date,
    YEAR(s.issue_date) AS issue_year,

    -- TARGET: 1 = defaulted (charged off), 0 = paid in full
    CASE WHEN s.loan_status IN ('Charged Off', 'Default',
                                'Does not meet the credit policy. Status:Charged Off')
         THEN 1 ELSE 0 END AS default_flag,

    -- cleaned fields
    s.loan_amnt, s.int_rate, s.installment, s.grade, s.sub_grade,
    (ascii(s.grade) - 65) * 5 + TRY_CAST(right(s.sub_grade, 1) AS INTEGER) AS sub_grade_num,  -- A1=1 ... G5=35
    s.emp_length_yrs, s.home_ownership, s.annual_inc, s.verification_status,
    s.purpose, s.addr_state, s.dti, s.fico_mid,
    date_diff('month', s.earliest_cr_date, s.issue_date) AS credit_hist_months,
    s.delinq_2yrs, s.inq_last_6mths, s.open_acc, s.pub_rec, s.revol_bal,
    s.revol_util, s.total_acc, s.mort_acc, s.pub_rec_bankruptcies,

    -- ratios
    s.loan_amnt   / s.annual_inc          AS loan_to_income,
    s.installment / (s.annual_inc / 12.0) AS installment_to_income,   -- payment as share of monthly income
    s.revol_bal   / s.annual_inc          AS revol_bal_to_income,

    -- bins (used for exploration and for reading results)
    CASE WHEN s.fico_mid IS NULL THEN 'missing'
         WHEN s.fico_mid < 680 THEN '1: <680'
         WHEN s.fico_mid < 700 THEN '2: 680-699'
         WHEN s.fico_mid < 720 THEN '3: 700-719'
         WHEN s.fico_mid < 750 THEN '4: 720-749'
         ELSE '5: 750+' END AS fico_band,
    CASE WHEN s.annual_inc IS NULL THEN 'missing'
         WHEN s.annual_inc < 40000  THEN '1: <40k'
         WHEN s.annual_inc < 60000  THEN '2: 40-60k'
         WHEN s.annual_inc < 90000  THEN '3: 60-90k'
         WHEN s.annual_inc < 150000 THEN '4: 90-150k'
         ELSE '5: 150k+' END AS income_band,
    CASE WHEN s.dti IS NULL THEN 'missing'
         WHEN s.dti < 10 THEN '1: <10'
         WHEN s.dti < 20 THEN '2: 10-20'
         WHEN s.dti < 30 THEN '3: 20-30'
         ELSE '4: 30+' END AS dti_band,

    -- missing-value flags (missingness itself can carry information)
    CASE WHEN s.dti IS NULL                  THEN 1 ELSE 0 END AS dti_missing,
    CASE WHEN s.revol_util IS NULL           THEN 1 ELSE 0 END AS revol_util_missing,
    CASE WHEN s.emp_length_yrs IS NULL       THEN 1 ELSE 0 END AS emp_length_missing,
    CASE WHEN s.mort_acc IS NULL             THEN 1 ELSE 0 END AS mort_acc_missing,
    CASE WHEN s.pub_rec_bankruptcies IS NULL THEN 1 ELSE 0 END AS pub_rec_bankruptcies_missing,

    -- JOIN feature: income relative to the state's median that month
    s.annual_inc / sm.state_month_median_inc AS inc_vs_state_median,

    -- window-function features (computed in the cohort CTE above)
    s.loan_amnt_vs_subgrade_cohort,
    s.fico_pct_rank_in_month,

    -- leakage columns (demo only)
    s.leak_total_pymnt, s.leak_recoveries, s.leak_last_fico_high
FROM sample s
LEFT JOIN state_month sm
       ON s.addr_state = sm.addr_state
      AND s.issue_date = sm.issue_date;
