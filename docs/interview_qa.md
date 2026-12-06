# Interview questions on this project, with short honest answers

Numbers below come from the run in `results/metrics.json`.

**1. Walk me through the project in 60 seconds.**
I took ~2.26M LendingClub loans and used SQL in DuckDB to build a modeling table of finished 36-month loans from 2012–2015. That involved cleaning types, adding ratios like payment-to-income, missing flags, a state-month income join and window-function features. I trained on 2012–2014 and tested on 2015. On 282,787 held-out 2015 loans, a logistic regression baseline gets ROC AUC 0.685, and gradient boosting gets 0.696. Declining the riskiest 20% of applicants cuts the default rate among approved loans from 14.9% to 11.4%.

**2. What is data leakage, and where was it in this data?**
Leakage means using information that wouldn't exist at decision time. LendingClub's file mixes application data with post-issuance data: total payments, recoveries, last payment date, the borrower's *latest* FICO. A loan that charged off has low total payments and nonzero recoveries, so a model using them just reads the answer. I dropped them all, and I kept a demo model that includes three of them: it scores AUC 0.998, which is far too good to be real. Leakage can also come from the sample itself. That's why I dropped `Current` loans instead of calling them non-defaults, and why the window features are computed over all applicants in a month rather than only the finished loans.

**3. Why a time-based split instead of a random split?**
The model will be used on future applicants. A random split mixes 2015 loans into training, so the model partly learns from conditions it wouldn't have known yet, and the test score comes out optimistic. Training on 2012–2014 and testing on 2015 mimics deployment and also checks for drift.

**4. The classes are imbalanced (~14% defaults). How did you handle that?**
I compared an unweighted model with `class_weight="balanced"`. Weighting barely changed AUC (0.696 vs. 0.696), because AUC only depends on ranking. But weighting pushed every predicted probability up: the Brier score went from 0.119 to 0.214, so the probabilities stopped being calibrated, and a lender needs calibrated probabilities for pricing and expected loss. So I kept the unweighted model and handled the imbalance where it matters: choosing the decision cutoff. Resampling (undersampling or SMOTE) has the same effect as weighting and throws away or invents data. SMOTE in particular makes little sense for tabular credit data.

**5. Why ROC AUC and PR AUC, and not accuracy?**
Accuracy is useless here: predicting "nobody defaults" is right about 85% of the time on the 2015 test set. ROC AUC measures how well the model ranks a random defaulter above a random good borrower, which is the core of a scorecard. PR AUC focuses on the minority class and starts from a baseline equal to the default rate (0.149). My model's PR AUC is 0.273, about 1.8× random, so it shows how much better than random the model is at finding defaulters. I also check calibration (Brier score and a calibration curve), because the probabilities themselves feed pricing.

**6. How did you pick the threshold? What is the business trade-off?**
There are two kinds of errors. Approving a borrower who defaults costs most of the principal. Declining a borrower who would repay costs the interest you'd have earned and the customer. Losses per bad loan are much larger than profit per good loan, so lenders accept declining some good borrowers. I report a table of policies: for each share of applicants declined, it shows the default rate among approved loans, the share of defaults caught, and the share of good borrowers declined. For example, at 20% declined: 11.4% default rate among approved (vs. 14.9% if we approve everyone), 38.5% of defaults caught, and 16.8% of good borrowers declined. In the confusion matrix, that's 16,210 defaults declined and 40,348 good borrowers declined, out of 282,787 loans. In practice the cutoff would come from a profit model or the lender's risk appetite.

**7. Why gradient boosting over logistic regression, and how do you explain its predictions?**
Gradient boosting captures nonlinearities and interactions (e.g., high DTI matters more at low income) without hand-built terms, and it handles missing values natively. Logistic regression is the regulatory-friendly baseline: I report odds ratios, e.g., +1 SD of FICO multiplies the odds of default by 0.84 (95% CI 0.82–0.85), +1 SD of DTI by 1.12, and grade D vs. A by 2.79. The gap between them was 0.685 vs. 0.696 AUC, which is modest, and that's typical for credit data. To explain the boosting model I used permutation importance (how much test AUC drops when a feature is shuffled). The top driver by far was LendingClub's sub-grade (AUC drop 0.065), then state, FICO percentile, DTI and number of open accounts. Two caveats. Correlated features split importance, so FICO looks smaller because its percentile version also carries it. And state ranking high is a fair-lending flag: geography can proxy for protected characteristics, so in a real lender I'd review or drop it. SHAP would add per-applicant explanations, for example for adverse-action notices.

**8. LendingClub's grade and interest rate are already risk scores. Isn't using them cheating?**
They're known at decision time, so it isn't leakage. But it does mean part of my model rides on LendingClub's own model. To measure that, I trained a version without grade and interest rate: AUC goes from 0.696 to 0.672. A lender building its own scorecard would use the version without them, and the gap shows how much LendingClub's pricing already captures.

**Bonus: what are the limitations?**
I only see approved loans (selection bias, which is why reject inference exists). The outcome is binary, not loss in dollars. And 2012–2015 was a benign credit environment, so performance in a recession is untested.

**Bonus SQL: what's the difference between WHERE and HAVING? GROUP BY and a window function?**
WHERE filters rows before grouping. HAVING filters groups after aggregation (e.g., `HAVING COUNT(*) >= 1000`). GROUP BY collapses rows to one per group. A window function like `AVG(x) OVER (PARTITION BY g)` keeps every row and attaches the group's value, which is how I built "loan size vs. same sub-grade's monthly average."
