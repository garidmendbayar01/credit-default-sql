"""Step 4: write the 1-page results summary (results/RESULTS_SUMMARY.md) and the
README results section from the numbers produced by build_and_explore.py and model.py.
Nothing here is typed in by hand: every number is read from the run's output files."""
import json
import re

import pandas as pd

from common import ROOT, RESULTS_DIR


def pct(x, d=1):
    return f"{100 * x:.{d}f}%"


def main():
    m = json.loads((RESULTS_DIR / "metrics.json").read_text())
    d, mods, pol = m["data"], m["models"], m["policy_reject_riskiest_20pct_gbm"]
    grade = pd.read_csv(RESULTS_DIR / "exploration" / "q06_default_by_grade.csv")
    lt = pd.read_csv(RESULTS_DIR / "logit_odds_ratios.csv").set_index("term")

    g, lg = mods["gbm"], mods["logistic_regression"]
    nolc, bal, leak = mods["gbm_no_lc_grade_or_rate"], mods["gbm_class_weighted"], mods["LEAKAGE_DEMO_do_not_use"]
    top = ", ".join(f["feature"] for f in m["top_features_gbm"][:5])
    ga, gg = grade.set_index("grade").loc["A", "default_rate"], grade.set_index("grade").loc["G", "default_rate"]

    def orow(term, label):
        if term not in lt.index:
            return ""
        r = lt.loc[term]
        return f"| {label} | {r.odds_ratio:.2f} | [{r.or_ci_low:.2f}, {r.or_ci_high:.2f}] |\n"

    table = (
        "| Model (test set: loans issued in %d) | ROC AUC | PR AUC | Brier score |\n|---|---|---|---|\n" % d["test_year"]
        + f"| Logistic regression (baseline) | {lg['roc_auc']:.3f} | {lg['pr_auc']:.3f} | {lg['brier']:.4f} |\n"
        + f"| Gradient boosting | {g['roc_auc']:.3f} | {g['pr_auc']:.3f} | {g['brier']:.4f} |\n"
        + f"| Gradient boosting, class-weighted | {bal['roc_auc']:.3f} | {bal['pr_auc']:.3f} | {bal['brier']:.4f} |\n"
        + f"| Gradient boosting without LendingClub grade/rate | {nolc['roc_auc']:.3f} | {nolc['pr_auc']:.3f} | {nolc['brier']:.4f} |\n"
        + f"| *Leakage demo (post-loan columns included, invalid)* | *{leak['roc_auc']:.3f}* | *{leak['pr_auc']:.3f}* | *{leak['brier']:.4f}* |\n"
        + f"\nRandom-guess PR AUC = test default rate = {d['default_rate_test']:.3f}.\n"
    )

    summary = f"""# Credit default prediction: results summary

**Question.** Using only what a lender knows at application time, how well can we rank 36-month LendingClub loans by default risk, and what does that buy in a credit policy?

**Data.** {d['n_total']:,} finished 36-month LendingClub loans issued 2012-2015 (individual applicants). Overall default rate in training years: {pct(d['default_rate_train'])}; in the {d['test_year']} test year: {pct(d['default_rate_test'])}. Default rate rises from {pct(ga)} for grade A to {pct(gg)} for grade G.

**Method.** SQL (DuckDB) builds the modeling table: type cleaning, bins, ratios (loan-to-income, payment-to-income), missing-value flags, a state-month income JOIN and window-function features. Time-based split: train on {d['train_years']} ({d['n_train']:,} loans), test on {d['test_year']} ({d['n_test']:,} loans). Models: logistic regression baseline and scikit-learn HistGradientBoosting.

## Results

{table}
**Credit policy (gradient boosting, decline the riskiest 20% of {d['test_year']} applicants):** default rate among approved loans falls from {pct(pol['default_rate_if_approve_all'])} to {pct(pol['default_rate_approved'])}; {pct(pol['pct_of_defaults_caught'])} of defaults are declined, at the cost of declining {pct(pol['pct_of_good_borrowers_rejected'])} of borrowers who would have repaid.

![Approval trade-off](../figures/approval_tradeoff.png)

**What drives risk.** Top features by permutation importance: {top}. Logistic regression odds ratios (per 1 SD for numeric variables):

| Variable | Odds ratio | 95% CI |
|---|---|---|
{orow('fico_mid', 'FICO score (+1 SD)')}{orow('log_annual_inc', 'log annual income (+1 SD)')}{orow('dti', 'Debt-to-income (+1 SD)')}{orow('inq_last_6mths', 'Credit inquiries, last 6 mo (+1 SD)')}{orow('grade=D', 'Grade D vs. A')}{orow('grade=G', 'Grade G vs. A')}
![Feature importance](../figures/feature_importance.png)

**Takeaways.**
- Gradient boosting reaches ROC AUC {g['roc_auc']:.3f} vs. {lg['roc_auc']:.3f} for logistic regression on unseen {d['test_year']} loans.
- Without LendingClub's own grade and interest rate, AUC is {nolc['roc_auc']:.3f}: this shows how much of the signal LendingClub's pricing already captures.
- Class weighting changes AUC very little ({bal['roc_auc']:.3f}) but inflates predicted probabilities (see figures/calibration.png), so the unweighted model plus a chosen cutoff is used instead.
- Including post-loan columns (total payments, recoveries, last FICO) gives AUC {leak['roc_auc']:.3f}: a leakage artifact, which is why they are excluded.

![Default rate by grade](../figures/default_by_grade.png)
"""
    (RESULTS_DIR / "RESULTS_SUMMARY.md").write_text(summary)

    readme_block = (
        f"Test set: {d['n_test']:,} loans issued in {d['test_year']} (model trained on {d['train_years']}).\n\n"
        + table
        + f"\nDeclining the riskiest 20% of applicants with the gradient boosting model lowers the default rate among "
        f"approved loans from {pct(pol['default_rate_if_approve_all'])} to {pct(pol['default_rate_approved'])}, "
        f"catching {pct(pol['pct_of_defaults_caught'])} of defaults while declining {pct(pol['pct_of_good_borrowers_rejected'])} of good borrowers.\n\n"
        "Full one-page summary with charts: [results/RESULTS_SUMMARY.md](results/RESULTS_SUMMARY.md)\n"
    )
    readme = ROOT / "README.md"
    txt = readme.read_text()
    txt = re.sub(r"<!-- RESULTS_START -->.*<!-- RESULTS_END -->",
                 "<!-- RESULTS_START -->\n" + readme_block.replace("\\", "\\\\") + "<!-- RESULTS_END -->",
                 txt, flags=re.S)
    readme.write_text(txt)
    print("Wrote results/RESULTS_SUMMARY.md and updated the README results section.")


if __name__ == "__main__":
    main()
