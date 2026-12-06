"""Step 3: modeling. Pulls loans_model from DuckDB into pandas, splits by time,
fits a logistic regression baseline and gradient boosting models, evaluates
them on the held-out 2015 loans, and saves metrics, tables and charts."""
import json
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.calibration import calibration_curve
from sklearn.metrics import (roc_auc_score, average_precision_score, brier_score_loss,
                             log_loss, roc_curve, precision_recall_curve, confusion_matrix)

from common import RESULTS_DIR, FIG_DIR, BLUE, ORANGE, AQUA, GRAY, TEXT2, style_axes

SEED = 42
TEST_YEAR = 2015          # train on loans issued 2012-2014, test on 2015
REJECT_SHARE = 0.20       # policy used for the confusion matrix: decline the riskiest 20%

# ---------------------------------------------------------------- features
# All known at application time. Leakage columns (leak_*) are excluded.
NUM = ["loan_amnt", "int_rate", "installment", "sub_grade_num", "annual_inc", "dti", "fico_mid",
       "emp_length_yrs", "credit_hist_months", "delinq_2yrs", "inq_last_6mths", "open_acc",
       "pub_rec", "revol_bal", "revol_util", "total_acc", "mort_acc", "pub_rec_bankruptcies",
       "loan_to_income", "installment_to_income", "revol_bal_to_income",
       "inc_vs_state_median", "loan_amnt_vs_subgrade_cohort", "fico_pct_rank_in_month",
       "dti_missing", "revol_util_missing", "emp_length_missing", "mort_acc_missing",
       "pub_rec_bankruptcies_missing"]
CAT = ["home_ownership", "verification_status", "purpose", "addr_state"]
# Features that come from LendingClub's own risk pricing (grade / interest rate)
LC_PRICING = ["int_rate", "installment", "sub_grade_num", "installment_to_income",
              "loan_amnt_vs_subgrade_cohort"]
LEAK = ["leak_total_pymnt", "leak_recoveries", "leak_last_fico_high"]

# Logistic regression uses a smaller, interpretable set (grade instead of int_rate,
# since the two carry almost the same information).
LOGIT_NUM = ["fico_mid", "annual_inc", "dti", "loan_amnt", "emp_length_yrs", "credit_hist_months",
             "inq_last_6mths", "delinq_2yrs", "revol_util", "mort_acc", "pub_rec_bankruptcies",
             "loan_to_income"]
LOGIT_LOG = ["annual_inc"]                       # log-transform skewed money variable
LOGIT_CAT = ["grade", "home_ownership", "verification_status", "purpose"]


def load_data():
    from common import connect
    con = connect()
    df = con.sql("SELECT * FROM loans_model").df()
    con.close()
    return df


# ---------------------------------------------------------------- helpers
def metrics(y, p):
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "brier": brier_score_loss(y, p), "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6))}


def logit_design(train, test):
    """Build the design matrix for the logistic regression.
    Numeric: log where noted, winsorize at train 1st/99th pct, impute train median, standardize.
    Categorical: dummies, reference = most common train level, rare levels (<0.5%) pooled."""
    Xtr, Xte, info = {}, {}, {}
    for c in LOGIT_NUM:
        a, b = train[c].astype(float), test[c].astype(float)
        if c in LOGIT_LOG:
            a, b = np.log(a), np.log(b)
        lo, hi = a.quantile(0.01), a.quantile(0.99)
        a, b = a.clip(lo, hi), b.clip(lo, hi)
        med = a.median()
        a, b = a.fillna(med), b.fillna(med)
        mu, sd = a.mean(), a.std()
        name = f"log_{c}" if c in LOGIT_LOG else c
        Xtr[name], Xte[name] = (a - mu) / sd, (b - mu) / sd
        info[name] = {"sd": sd, "type": "numeric"}
    for c in LOGIT_CAT:
        a, b = train[c].fillna("missing").astype(str), test[c].fillna("missing").astype(str)
        share = a.value_counts(normalize=True)
        keep = list(share[share >= 0.005].index)
        a = a.where(a.isin(keep), "other_pooled")
        b = b.where(b.isin(keep), "other_pooled")
        ref = a.value_counts().index[0] if c != "grade" else "A"
        for lvl in sorted(a.unique()):
            if lvl == ref:
                continue
            name = f"{c}={lvl}"
            Xtr[name], Xte[name] = (a == lvl).astype(float), (b == lvl).astype(float)
            info[name] = {"type": "dummy", "reference": ref}
    return pd.DataFrame(Xtr), pd.DataFrame(Xte), info


def logit_table(model, X, info):
    """Coefficients, standard errors (from the Fisher information), odds ratios, 95% CIs."""
    p = model.predict_proba(X)[:, 1]
    X1 = np.column_stack([np.ones(len(X)), X.values])
    w = p * (1 - p)
    cov = np.linalg.inv(X1.T @ (X1 * w[:, None]))
    se = np.sqrt(np.diag(cov))
    beta = np.concatenate([model.intercept_, model.coef_[0]])
    names = ["intercept"] + list(X.columns)
    rows = []
    for n, b, s in zip(names, beta, se):
        meta = info.get(n, {})
        rows.append({"term": n, "coef": b, "std_err": s, "z": b / s,
                     "odds_ratio": np.exp(b), "or_ci_low": np.exp(b - 1.96 * s), "or_ci_high": np.exp(b + 1.96 * s),
                     "interpretation": ("odds ratio per 1 SD increase (SD = %.4g)" % meta["sd"]) if meta.get("type") == "numeric"
                     else (f"odds ratio vs. reference '{meta['reference']}'" if meta else "")})
    return pd.DataFrame(rows)


def gbm_design(train, test, cols):
    """Numeric columns as-is (NaN allowed); categoricals as integer codes from train."""
    num = [c for c in cols if c not in CAT]
    cat = [c for c in cols if c in CAT]
    Xtr, Xte = train[num].astype(float).copy(), test[num].astype(float).copy()
    for c in cat:
        levels = {v: i for i, v in enumerate(sorted(train[c].dropna().astype(str).unique()))}
        Xtr[c] = train[c].astype(str).map(levels).astype(float)   # unseen / missing -> NaN
        Xte[c] = test[c].astype(str).map(levels).astype(float)
    mask = np.array([c in CAT for c in Xtr.columns])
    return Xtr, Xte, mask


def fit_gbm(Xtr, ytr, mask, class_weight=None):
    m = HistGradientBoostingClassifier(
        learning_rate=0.05, max_iter=600, max_leaf_nodes=31, min_samples_leaf=200,
        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
        n_iter_no_change=30, scoring="loss", categorical_features=mask,
        class_weight=class_weight, random_state=SEED)
    return m.fit(Xtr, ytr)


def threshold_table(y, p, shares=(0.05, 0.10, 0.15, 0.20, 0.30, 0.40)):
    """Policy: decline the riskiest `share` of applicants. What happens?"""
    y = np.asarray(y)
    rows = []
    for s in shares:
        cutoff = np.quantile(p, 1 - s)
        reject = p >= cutoff
        rows.append({
            "reject_share": s,
            "score_cutoff": cutoff,
            "approval_rate": 1 - reject.mean(),
            "default_rate_approved": y[~reject].mean(),
            "default_rate_rejected": y[reject].mean(),
            "pct_of_defaults_caught": y[reject].sum() / y.sum(),              # recall
            "pct_of_good_borrowers_rejected": reject[y == 0].mean(),          # false positive rate
            "precision_among_rejected": y[reject].mean(),
        })
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- charts
def plot_roc_pr(y, preds, base_rate, path):
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), dpi=150)
    for (name, p), col in zip(preds.items(), [BLUE, ORANGE]):
        fpr, tpr, _ = roc_curve(y, p)
        axes[0].plot(fpr, tpr, color=col, lw=2, label=f"{name} (AUC {roc_auc_score(y, p):.3f})")
        pr, rc, _ = precision_recall_curve(y, p)
        axes[1].plot(rc, pr, color=col, lw=2, label=f"{name} (AP {average_precision_score(y, p):.3f})")
    axes[0].plot([0, 1], [0, 1], color=GRAY, lw=1, ls="--", label="Random")
    axes[1].axhline(base_rate, color=GRAY, lw=1, ls="--", label=f"Random ({base_rate:.3f})")
    axes[0].set(xlabel="False positive rate (good borrowers flagged)", ylabel="True positive rate (defaults caught)",
                title="ROC curve")
    axes[1].set(xlabel="Recall (share of defaults caught)", ylabel="Precision", title="Precision-recall curve")
    for ax in axes:
        style_axes(ax)
        ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_calibration(y, preds, path):
    fig, ax = plt.subplots(figsize=(4.6, 4.2), dpi=150)
    for (name, p), col in zip(preds.items(), [BLUE, ORANGE, AQUA]):
        frac, mean_pred = calibration_curve(y, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, marker="o", ms=4, lw=2, color=col, label=name)
    hi = max(max(p.max() for p in preds.values()), 0.5)
    ax.plot([0, hi], [0, hi], color=GRAY, lw=1, ls="--", label="Perfectly calibrated")
    ax.set(xlabel="Predicted default probability", ylabel="Observed default rate",
           title="Calibration (test set, 10 quantile bins)")
    style_axes(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_tradeoff(y, preds, path):
    """Approval rate vs. default rate among approved loans."""
    y = np.asarray(y)
    approval = np.linspace(0.5, 1.0, 51)
    fig, ax = plt.subplots(figsize=(6, 3.8), dpi=150)
    for (name, p), col in zip(preds.items(), [BLUE, ORANGE]):
        order = np.argsort(p)                      # safest first
        cum_bad = np.cumsum(y[order]) / np.arange(1, len(y) + 1)
        idx = np.clip((approval * len(y)).astype(int) - 1, 0, len(y) - 1)
        ax.plot(approval * 100, cum_bad[idx] * 100, lw=2, color=col, label=name)
    ax.axhline(y.mean() * 100, color=GRAY, lw=1, ls="--", label="Approve everyone")
    ax.set(xlabel="Approval rate (%)", ylabel="Default rate among approved (%)",
           title="Credit policy trade-off on 2015 test loans")
    style_axes(ax)
    ax.legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_importance(imp, path, top=15):
    d = imp.head(top).iloc[::-1]
    fig, ax = plt.subplots(figsize=(6, 4.6), dpi=150)
    ax.barh(d["feature"], d["auc_drop"], color=ORANGE, height=0.6)
    ax.set(xlabel="Drop in test ROC AUC when feature is shuffled",
           title="What drives the gradient boosting model")
    style_axes(ax)
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- main
def run(df):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    out = {}

    # ---- time-based split
    train = df[df["issue_year"] < TEST_YEAR].reset_index(drop=True)
    test = df[df["issue_year"] == TEST_YEAR].reset_index(drop=True)
    ytr, yte = train["default_flag"].values, test["default_flag"].values
    out["data"] = {"n_total": int(len(df)), "n_train": int(len(train)), "n_test": int(len(test)),
                   "train_years": f"{int(train.issue_year.min())}-{int(train.issue_year.max())}",
                   "test_year": TEST_YEAR,
                   "default_rate_train": float(ytr.mean()), "default_rate_test": float(yte.mean())}
    print(f"Train {len(train):,} loans ({out['data']['train_years']}), default rate {ytr.mean():.4f}")
    print(f"Test  {len(test):,} loans ({TEST_YEAR}), default rate {yte.mean():.4f}")

    # ---- baseline: logistic regression
    print("Fitting logistic regression...")
    Ltr, Lte, info = logit_design(train, test)
    logit = LogisticRegression(C=1e6, max_iter=5000).fit(Ltr, ytr)   # C large = essentially unpenalized MLE
    p_logit = logit.predict_proba(Lte)[:, 1]
    logit_table(logit, Ltr, info).to_csv(RESULTS_DIR / "logit_odds_ratios.csv", index=False)

    # ---- gradient boosting: unweighted, class-weighted, and without LendingClub pricing
    cols = NUM + CAT
    Gtr, Gte, mask = gbm_design(train, test, cols)
    print("Fitting gradient boosting (unweighted)...")
    gbm = fit_gbm(Gtr, ytr, mask)
    p_gbm = gbm.predict_proba(Gte)[:, 1]
    print("Fitting gradient boosting (class_weight='balanced')...")
    p_gbm_bal = fit_gbm(Gtr, ytr, mask, class_weight="balanced").predict_proba(Gte)[:, 1]

    cols_np = [c for c in cols if c not in LC_PRICING]
    Ntr, Nte, nmask = gbm_design(train, test, cols_np)
    print("Fitting gradient boosting without LendingClub grade / interest rate...")
    p_gbm_np = fit_gbm(Ntr, ytr, nmask).predict_proba(Nte)[:, 1]

    # ---- leakage demo: what happens if post-outcome columns sneak in
    Ktr, Kte, kmask = gbm_design(train, test, cols + LEAK)
    print("Fitting leakage demo model (includes post-loan columns - NOT a real model)...")
    p_leak = fit_gbm(Ktr, ytr, kmask).predict_proba(Kte)[:, 1]

    # ---- evaluation on held-out 2015 loans
    preds = {"logistic_regression": p_logit, "gbm": p_gbm, "gbm_class_weighted": p_gbm_bal,
             "gbm_no_lc_grade_or_rate": p_gbm_np, "LEAKAGE_DEMO_do_not_use": p_leak}
    comp = pd.DataFrame([{"model": k, **metrics(yte, v)} for k, v in preds.items()])
    comp["note"] = ["baseline", "main model", "imbalance handling via class weights",
                    "drops LendingClub grade / interest-rate features", "includes total_pymnt, recoveries, last FICO"]
    comp.to_csv(RESULTS_DIR / "model_comparison.csv", index=False)
    out["models"] = comp.drop(columns="note").set_index("model").to_dict(orient="index")
    out["gbm_iterations_used"] = int(gbm.n_iter_)

    # ---- threshold / business trade-off
    tt_gbm = threshold_table(yte, p_gbm)
    tt_gbm.to_csv(RESULTS_DIR / "threshold_table_gbm.csv", index=False)
    threshold_table(yte, p_logit).to_csv(RESULTS_DIR / "threshold_table_logit.csv", index=False)
    cutoff = np.quantile(p_gbm, 1 - REJECT_SHARE)
    tn, fp, fn, tp = confusion_matrix(yte, (p_gbm >= cutoff).astype(int)).ravel()
    row = tt_gbm[np.isclose(tt_gbm.reject_share, REJECT_SHARE)].iloc[0]
    out["policy_reject_riskiest_20pct_gbm"] = {
        "score_cutoff": float(cutoff),
        "confusion_matrix": {"true_neg_good_approved": int(tn), "false_pos_good_rejected": int(fp),
                             "false_neg_bad_approved": int(fn), "true_pos_bad_rejected": int(tp)},
        "default_rate_approved": float(row.default_rate_approved),
        "default_rate_if_approve_all": float(yte.mean()),
        "pct_of_defaults_caught": float(row.pct_of_defaults_caught),
        "pct_of_good_borrowers_rejected": float(row.pct_of_good_borrowers_rejected),
    }

    # ---- what drives predictions: permutation importance (sample of test set for speed)
    print("Computing permutation importance...")
    rng = np.random.default_rng(SEED)
    idx = rng.choice(len(Gte), size=min(50_000, len(Gte)), replace=False)
    pi = permutation_importance(gbm, Gte.iloc[idx], yte[idx], scoring="roc_auc",
                                n_repeats=3, random_state=SEED)
    imp = (pd.DataFrame({"feature": Gte.columns, "auc_drop": pi.importances_mean, "auc_drop_sd": pi.importances_std})
           .sort_values("auc_drop", ascending=False))
    imp.to_csv(RESULTS_DIR / "feature_importance_gbm.csv", index=False)
    out["top_features_gbm"] = imp.head(8)[["feature", "auc_drop"]].to_dict(orient="records")

    lt = pd.read_csv(RESULTS_DIR / "logit_odds_ratios.csv")
    out["logit_selected_odds_ratios"] = lt[lt.term.isin(["fico_mid", "log_annual_inc", "dti", "inq_last_6mths",
                                                         "loan_to_income", "grade=B", "grade=D", "grade=G"])
                                           ][["term", "odds_ratio", "or_ci_low", "or_ci_high"]].to_dict(orient="records")

    # ---- charts
    main_preds = {"Logistic regression": p_logit, "Gradient boosting": p_gbm}
    plot_roc_pr(yte, main_preds, yte.mean(), FIG_DIR / "roc_pr.png")
    plot_calibration(yte, {"Logistic regression": p_logit, "Gradient boosting": p_gbm,
                           "GB, class-weighted": p_gbm_bal}, FIG_DIR / "calibration.png")
    plot_tradeoff(yte, main_preds, FIG_DIR / "approval_tradeoff.png")
    plot_importance(imp, FIG_DIR / "feature_importance.png")

    out["runtime_seconds"] = round(time.time() - t0, 1)
    (RESULTS_DIR / "metrics.json").write_text(json.dumps(out, indent=2, default=float))
    return out


def print_report(out):
    print("\n" + "=" * 70 + "\nRESULTS (copy everything between the lines and send it)\n" + "=" * 70)
    print(json.dumps(out, indent=2, default=lambda x: round(float(x), 4)))
    print("=" * 70)


if __name__ == "__main__":
    print_report(run(load_data()))
