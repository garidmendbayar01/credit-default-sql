# Credit default prediction: results summary

**Question.** Using only what a lender knows at application time, how well can we rank 36-month LendingClub loans by default risk, and what does that buy in a credit policy?

**Data.** 589,249 finished 36-month LendingClub loans issued 2012-2015 (individual applicants). Overall default rate in training years: 13.2%; in the 2015 test year: 14.9%. Default rate rises from 5.5% for grade A to 40.3% for grade G.

**Method.** SQL (DuckDB) builds the modeling table: type cleaning, bins, ratios (loan-to-income, payment-to-income), missing-value flags, a state-month income JOIN and window-function features. Time-based split: train on 2012-2014 (306,462 loans), test on 2015 (282,787 loans). Models: logistic regression baseline and scikit-learn HistGradientBoosting.

## Results

| Model (test set: loans issued in 2015) | ROC AUC | PR AUC | Brier score |
|---|---|---|---|
| Logistic regression (baseline) | 0.685 | 0.258 | 0.1203 |
| Gradient boosting | 0.696 | 0.273 | 0.1192 |
| Gradient boosting, class-weighted | 0.696 | 0.273 | 0.2141 |
| Gradient boosting without LendingClub grade/rate | 0.672 | 0.250 | 0.1210 |
| *Leakage demo (post-loan columns included, invalid)* | *0.998* | *0.993* | *0.0069* |

Random-guess PR AUC = test default rate = 0.149.

**Credit policy (gradient boosting, decline the riskiest 20% of 2015 applicants):** default rate among approved loans falls from 14.9% to 11.4%; 38.5% of defaults are declined, at the cost of declining 16.8% of borrowers who would have repaid.

![Approval trade-off](../figures/approval_tradeoff.png)

**What drives risk.** Top features by permutation importance: sub_grade_num, addr_state, fico_pct_rank_in_month, dti, open_acc. Logistic regression odds ratios (per 1 SD for numeric variables):

| Variable | Odds ratio | 95% CI |
|---|---|---|
| FICO score (+1 SD) | 0.84 | [0.82, 0.85] |
| log annual income (+1 SD) | 0.92 | [0.89, 0.94] |
| Debt-to-income (+1 SD) | 1.12 | [1.11, 1.13] |
| Credit inquiries, last 6 mo (+1 SD) | 1.10 | [1.09, 1.12] |
| Grade D vs. A | 2.79 | [2.65, 2.93] |

![Feature importance](../figures/feature_importance.png)

**Takeaways.**
- Gradient boosting reaches ROC AUC 0.696 vs. 0.685 for logistic regression on unseen 2015 loans.
- Without LendingClub's own grade and interest rate, AUC is 0.672: this shows how much of the signal LendingClub's pricing already captures.
- Class weighting changes AUC very little (0.696) but inflates predicted probabilities (see figures/calibration.png), so the unweighted model plus a chosen cutoff is used instead.
- Including post-loan columns (total payments, recoveries, last FICO) gives AUC 0.998: a leakage artifact, which is why they are excluded.

![Default rate by grade](../figures/default_by_grade.png)
