# Credit Default Prediction with SQL + Python (LendingClub)

Predicting which consumer loans will default, using only information a lender has **at the time of the application**. Feature engineering is done in SQL (DuckDB). Modeling is done in Python (scikit-learn).

## Question

Can we rank 36-month personal loans by default risk well enough to improve an approval policy? And how does that trade declining good borrowers against approving bad ones?

## Data

- **Source:** LendingClub accepted loans 2007–2018Q4 ([Kaggle: wordsforthewise/lending-club](https://www.kaggle.com/datasets/wordsforthewise/lending-club)), file `accepted_2007_to_2018Q4.csv`, ~2.26M loans × 151 columns.
- **Sample:** 36-month loans issued 2012–2015 to individual applicants, keeping only loans with a final outcome.
  - Loans still `Current` when the data ends have no outcome yet. They are censored, so they are dropped rather than labeled "good." Query `q03` shows the share of unfinished loans by issue year, which is why the sample stops in 2015.
- **Target:** `default_flag = 1` if the loan was Charged Off or in Default, `0` if Fully Paid.

## Method

1. **SQL feature engineering** (`sql/02_build_modeling_table.sql`)
   - Type cleaning: text dates → DATE, `'36 months'` → 36, `'10+ years'` → 10, invalid DTI → NULL.
   - Ratios: loan-to-income, monthly payment-to-income, revolving balance-to-income; credit history length in months.
   - Bins: FICO, income and DTI bands.
   - Missing-value flags.
   - A **JOIN** feature: income relative to the median applicant income in the same state and month.
   - **Window-function** features: loan size vs. the same sub-grade's monthly average (`AVG OVER PARTITION BY`), FICO percentile among the same month's applicants (`PERCENT_RANK`), and duplicate detection (`ROW_NUMBER`).
2. **Leakage control.** Every column recorded after the loan was issued is excluded: `total_pymnt`, `recoveries`, `last_pymnt_d`, `last_fico_range_*`, `out_prncp`, `hardship_*`, `settlement_*`, and others (the full list is in the SQL file). A demo model that includes three of them is reported to show how leakage inflates AUC.
3. **Time-based split.** Train on loans issued 2012–2014, test on 2015. This mimics deploying a model on future applicants. A random split would let the model learn from loans issued after the ones it is scored on.
4. **Models**
   - Logistic regression baseline, with standardized inputs and grade dummies. Coefficients are reported as odds ratios with 95% CIs (`results/logit_odds_ratios.csv`).
   - Gradient boosting (`HistGradientBoostingClassifier`, early stopping).
   - Class imbalance: an unweighted model and a `class_weight="balanced"` model are compared on AUC *and* calibration.
   - A gradient boosting model **without** LendingClub's own grade and interest rate, to measure how much signal is already priced in.
5. **Evaluation** on held-out 2015 loans: ROC AUC, precision-recall AUC, Brier score, calibration curve, a confusion matrix for the policy "decline the riskiest 20%," and an approval-rate vs. default-rate trade-off curve.
6. **Interpretation:** permutation importance (drop in test AUC) for gradient boosting, and odds ratios for logistic regression.

## Results

<!-- RESULTS_START -->
Test set: 282,787 loans issued in 2015 (model trained on 2012-2014).

| Model (test set: loans issued in 2015) | ROC AUC | PR AUC | Brier score |
|---|---|---|---|
| Logistic regression (baseline) | 0.685 | 0.258 | 0.1203 |
| Gradient boosting | 0.696 | 0.273 | 0.1192 |
| Gradient boosting, class-weighted | 0.696 | 0.273 | 0.2141 |
| Gradient boosting without LendingClub grade/rate | 0.672 | 0.250 | 0.1210 |
| *Leakage demo (post-loan columns included, invalid)* | *0.998* | *0.993* | *0.0069* |

Random-guess PR AUC = test default rate = 0.149.

Declining the riskiest 20% of applicants with the gradient boosting model lowers the default rate among approved loans from 14.9% to 11.4%, catching 38.5% of defaults while declining 16.8% of good borrowers.

Full one-page summary with charts: [results/RESULTS_SUMMARY.md](results/RESULTS_SUMMARY.md)
<!-- RESULTS_END -->

## Repo structure

```
sql/01_exploration.sql            exploratory queries (GROUP BY, CASE, CTEs, JOINs, window functions)
sql/02_build_modeling_table.sql   cleaning + feature engineering -> table loans_model
src/build_and_explore.py          loads CSV into DuckDB, runs both SQL files, saves results/exploration/*.csv
src/model.py                      split, models, evaluation, charts -> results/, figures/
src/make_summary.py               writes results/RESULTS_SUMMARY.md and the results section above
run_all.py                        runs everything
docs/interview_qa.md              likely interview questions and answers
```

## How to run

```bash
pip install -r requirements.txt
# download accepted_2007_to_2018Q4.csv(.gz) from Kaggle into data/raw/
python run_all.py
```

The first run imports the CSV into `data/lending.duckdb` (a few minutes). Later runs reuse it.

## Limitations

- Only *approved* loans are observed, so the model cannot learn about applicants LendingClub rejected (reject-inference / selection bias).
- Defaults are counted as a binary outcome. A lender cares about loss: probability of default × loss given default × exposure.
- 2012–2015 was a benign credit environment. Performance in a downturn is untested.
