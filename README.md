# Tata Play Subscriber Retention & Support Copilot

## Overview
Capstone project: a Subscriber Retention & Support Copilot built on synthetic Tata Play data.
Part A cleans the raw data and stores it in SQLite. Parts B, C and D (churn model, segments, support copilot) are added below as they are completed.

## Reproduce
Python 3.12.10. Library versions are in `requirements.txt`.
1. `python -m venv venv`
2. `venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. `python generate_data.py`
5. `python part_a_audit.py`
6. `python part_a_clean_tables.py`
7. `python part_a_clean_recharges.py`
8. `python part_a_sql.py`
9. `python part_b_step1.py`
10. `python part_b_step2.py`
11. `python part_b_step3.py`
12. `python part_b_step4.py`
13. `python part_b_step5.py`
14. `python part_b_step6.py`
15. `python part_c_step1.py`
16. `python part_c_step2.py`

## Part A: Data Foundation

**Task 1.** `generate_data.py` and `mock_llm.py` are committed unmodified. `generate_data.py` prints `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`.

**Task 2: raw audit**

| Table | Rows | Exact duplicates | Distinct key | Other findings |
|---|---|---|---|---|
| subscribers | 2,415 | 15 | 2,400 distinct subscriber_id | 99 blank age, 6 age outside 10-100, 116 blank payment_mode, 22 raw city spellings, 6 raw auto_renew spellings, 516 blank next_cycle_recharge_inr |
| recharges | 13,055 | 60 | 12,995 distinct recharge_id | 366 amount_inr not plain numbers, 6 raw status spellings, 10 rows with unknown subscriber_id |

Missing values per column: subscribers: age 99 (4.10%), payment_mode 116 (4.80%), next_cycle_recharge_inr 516 (21.37%), all other columns 0 (0%). recharges: 0 in every column.

**Tasks 3 and 4: cleaning rules.** No missing value is filled in Part A, because filling belongs inside the Part B pipeline after the train/test split, so no test row can influence a filled value.

| Rule | What it does | Changed |
|---|---|---|
| S1 | remove exact duplicate subscriber rows | 15 rows (2,415 to 2,400) |
| S2 | city: trim spaces, ignore case, map aliases to 7 cities | 892 values |
| S3 | auto_renew to Yes / No | 695 values |
| S4 | age outside 10-100 becomes missing | 6 values |
| R1 | remove exact duplicate recharge rows | 60 rows (13,055 to 12,995) |
| R2 | remove rows whose subscriber does not exist | 10 rows (12,995 to 12,985) |
| R3 | status lower-cased | 5,099 values |
| R4 | text amounts such as INR 498 rebuilt from the subscriber's monthly_recharge_inr | 364 amounts |
| R5 | recharge_date parsed as a date | 0 failures |

Results: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156. auto_renew: No 1,355, Yes 1,045. Missing age 104, missing payment_mode 114. Recharges: 12,985 rows; success 11,442, failed 1,422, pending 121; total successful recharge amount INR 6,457,573. `plans.csv` is copied unchanged.

**Task 5: SQLite** (`data/tataplay.db`, tables subscribers, recharges, plans; queries in `sql/queries.sql`). All queries use successful recharges only.

Q1: revenue by plan

| plan_name | SUM | AVG | distinct subscribers |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Q2: 76 subscribers never had a successful recharge, of whom 68 have tenure_months = 0. An INNER JOIN keeps only subscribers with at least one matching successful recharge, so those 76 would silently disappear from the result without any error.

Q3: subscribers with RANK() = 1 per city: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4. Kolkata first four rows (RANK / DENSE_RANK / ROW_NUMBER): TP00074 6,876 (1/1/1), TP00917 6,876 (1/1/2), TP00143 6,582 (3/2/3), TP01355 6,582 (3/2/4). For "the top spender per city" I would use RANK() = 1, because it returns every subscriber tied for the top amount, while ROW_NUMBER() always returns exactly one row and would arbitrarily drop a tied top spender.

Q4: running total for TP00010: 5 rows (498, 996, 1,494, 1,992, 2,490), ending at 2,490.

## Part B
**Task 1: framing**

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Which subscribers get a retention offer before they cancel in April 2026 |
| Who acts and what do they do differently? | The retention desk calls high-risk subscribers and gives them an offer |
| Exact target column | `churned` |
| Number, category or absent? | A category (0 = stays, 1 = cancels), so this is classification |
| What does a wrong prediction cost? | Missing a churner costs INR 1,200; offering a deal to someone who would have stayed costs INR 300 |

Class balance: 514 of 2,400 subscribers churned (21.42%).

**Task 2: modelling table, split and leakage**

(a) The twelve numeric features are the nine columns from the data plus `n_success_6m`, `n_failed_6m` and `recency_days`, built from the clean recharges as of 2026-03-31. Subscribers with no recharge rows get 0 for both counts. `recency_days` is missing for 76 subscribers (no successful recharge). The four categorical features are city, plan_id, payment_mode and auto_renew.

(b) Split sizes: 1,440 train / 480 validation / 480 test, with 308 / 103 / 103 churners. Train is used to fit the preprocessing and the models. Validation is used to compare models and choose the threshold. The test set is used once, at the very end, for the final honest score.

(c) Leakage experiment (random forest, validation set):

| Features | Accuracy | Churn F1 |
|---|---|---|
| With `closure_request_logged` and `next_cycle_recharge_inr` | 0.983 | 0.961 |
| Without them | 0.823 | 0.514 |

These two columns are recorded while the subscriber is leaving or after the next cycle, so they do not exist at prediction time and the model is reading the answer instead of predicting it. The 0.983 score would fall to about 0.82 in real use, so the leaky model cannot be shipped.

**Task 3: preprocessing (fitted on training rows only)**
The ColumnTransformer gives 31 output columns. The imputer learned a median age of 38.0. The scaler's mean tenure is 22.65 against a full-data mean of 22.46, which differ because the scaler learned only from the 1,440 training rows and not from validation or test rows. After the transform no missing value remains in train, validation or test.

**Task 4: baseline, simple models and overfitting (validation set)**

| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Majority baseline (always stays) | 0.785 | 0 | 0 | 0.000 |
| Logistic regression | 0.833 | 0.646 | 0.495 | 0.560 |

Unrestricted decision tree: train accuracy 1.000, validation accuracy 0.750, validation F1 0.459. Default random forest: train accuracy 1.000, validation accuracy 0.823, validation F1 0.514.

| max_depth | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Train accuracy | 0.815 | 0.832 | 0.839 | 0.844 | 0.863 | 0.883 | 0.908 | 0.924 | 0.944 | 0.957 |
| Validation churn F1 | 0.434 | 0.413 | 0.408 | 0.422 | 0.529 | 0.545 | 0.488 | 0.489 | 0.468 | 0.440 |

Training accuracy keeps rising with depth while validation F1 peaks at depth 6 and then falls, so the gap widens. A greedy tree keeps splitting to fit every training row, including noise, so it memorises instead of learning patterns that carry over to new subscribers.

**Task 5: cross-validated tuning (training rows only, StratifiedKFold 5, scoring F1)**

| Model | Combinations | Model fits | Best parameters | Mean CV F1 | Std |
|---|---|---|---|---|---|
| Logistic regression | 5 | 25 | C = 100 | 0.507 | 0.035 |
| Random forest | 45 | 225 | max_depth = 8, max_features = 5, n_estimators = 100 | 0.439 | 0.061 |

For logistic regression every C of 0.1 or more is within 0.01 of the best. Logistic regression is more consistent across folds (std 0.035 against 0.061), which matters because a model whose score swings between folds will behave less predictably on new subscribers.

**Task 6: cost-based threshold**
Cost = 1,200 x missed churners + 300 x needless offers. Thresholds 0.10 to 0.90 step 0.05 were tried on the validation set.

| Model | Threshold | Validation cost | TN | FP | FN | TP | Precision | Recall | F1 | Test cost |
|---|---|---|---|---|---|---|---|---|---|---|
| Random forest | 0.30 | INR 53,100 | 310 | 67 | 29 | 74 | 0.525 | 0.718 | 0.607 | INR 54,900 |
| Logistic regression | 0.20 | INR 56,400 | 275 | 102 | 17 | 86 | 0.457 | 0.835 | 0.591 | INR 51,000 |

Reference policies on the test set: no action costs INR 123,600 and offering everybody costs INR 113,100.

Selected model: random forest. It has the lowest validation cost (INR 53,100 against 56,400), and the choice was made before looking at the test result. On the test set it costs INR 54,900 (44% of the no-action cost), with recall 0.718 and F1 0.607, so it meets all three bars. Accuracy is a poor guide here because the always-stays baseline already scores 0.785. The retention desk needs to make 141 offers with the forest against 188 with logistic regression, and switching models because logistic regression is slightly cheaper on test would make the test set no longer an honest check.

**Task 7: explain, persist and score**
(a) Top five random forest feature importances: support_calls_90d 0.196 (frequent support calls signal unhappy subscribers), recency_days 0.091 (a long gap since the last successful payment signals risk), tenure_months 0.082 (new subscribers leave more), n_success_6m 0.079, hd_hours_per_week 0.067. Logistic regression coefficients: support_calls_90d +1.07 (more calls, more churn), tenure_months -0.51 (longer tenure, less churn), n_failed_6m +0.21 (more failed payments, more churn).

(b) The selected pipeline is saved as `outputs/churn_model.joblib`. Reloading it with `joblib.load` gives test predictions identical to the original.

(c) `outputs/test_scores.csv` has 480 rows with columns subscriber_id, churn_probability, churned.

(d) No imputer, scaler, encoder or threshold search saw test rows. Order: train (fit preprocessing and models, and the cross-validation) then validation (choose threshold and model) then test (scored once at the end).

## Part C
Part C reads `data/clean/subscribers.csv` (Part A) and `outputs/test_scores.csv` (Part B). Code: `part_c_step1.py` and `part_c_step2.py`.

**Task 1: K-means (tenure_months, hours_watched_per_week, monthly_recharge_inr, standardised, all 2,400 subscribers)**

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 3728.2 | 0.420 |
| 3 | 2813.0 | 0.346 |
| 4 | 2193.9 | 0.340 |
| 5 | 1781.1 | 0.343 |
| 6 | 1502.5 | 0.344 |
| 7 | 1292.8 | 0.364 |
| 8 | 1191.4 | 0.336 |

Inertia falls steadily with no sharp elbow, and the silhouette scores for K = 3, 4 and 5 are almost the same (0.340 to 0.346), so I chose **K = 4** because it gives four groups the business can understand and act on. K = 8 always has lower inertia than K = 2 because adding clusters can only shrink the distance from each point to its nearest centroid, so inertia alone would always pick the largest K. K = 2 has the best silhouette because two broad groups are easy to separate, but two groups are too coarse to act on, so neither measure alone picks K.

**Task 2: profile of the four segments (K = 4)**

| Segment name | Size | Mean tenure (months) | Mean weekly hours | Mean monthly recharge (INR) | Churn rate | Recommended action |
|---|---|---|---|---|---|---|
| Budget Light Viewers | 593 | 23.58 | 7.08 | 301.33 | 22% | Keep low cost: light-touch offers such as a regional language pack |
| Steady Mid-Tier | 543 | 34.16 | 22.24 | 559.73 | 13% | Grow: offer an HD or Premium upgrade |
| Premium Heavy Viewers (**Premium**) | 480 | 34.20 | 33.64 | 942.32 | 11% | Protect: priority support and loyalty perks |
| At-Risk Newcomers (**At-Risk**) | 784 | 6.32 | 14.85 | 513.51 | 33% | Rescue: onboarding call, auto-renew setup and an early retention offer |

The cluster numbers are only labels with no order. The churn label was used only to describe the segments, never to build them.

New subscriber (tenure 4 months, 15 hours per week, INR 520), assigned by hand: scaled with the fitted scaler = [-1.206, -0.323, -0.143]. Euclidean distance to each centroid: Budget Light 1.71, Steady Mid-Tier 2.09, Premium 3.12, At-Risk 0.15. The nearest is the At-Risk Newcomers segment, and `kmeans.predict` agrees. `outputs/segments.csv` has 2,400 rows (subscriber_id, segment_id, segment_name).

**Task 3: collinearity, and a spend model with Ridge and Lasso**

(a) Pairs with absolute correlation above 0.9: hours-HD 0.979, hours-sports 0.947, hours-channels 0.938, HD-sports 0.927, HD-channels 0.921 (sports-channels, 0.891, is below the line).

(b) Target `next_cycle_recharge_inr`, subscribers with `churned = 0` only, 1,508 train and 378 test rows, StandardScaler then the model, alpha chosen by 5-fold GridSearchCV on R2:

| Model | Best alpha | CV R2 | Test R2 | MAE | RMSE |
|---|---|---|---|---|---|
| LinearRegression | - | 0.9941 | 0.993 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.993 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.993 | 20.11 | 24.65 |

(c) Lasso sets exactly zero: `tenure_months`, `hours_watched_per_week` and `channels_watched`. The four viewing columns are almost copies of each other, so once HD hours and sports hours are in the model the other two add nothing, and Lasso keeps one of the correlated group and drops the redundant ones; tenure adds nothing beyond monthly_recharge_inr.

(d) Stability experiment (five random 80% subsamples of the training rows), coefficient on `hours_watched_per_week`: linear regression -5.73, -1.71, -4.84, -7.74, -4.73 (population standard deviation 1.95); Ridge with alpha 30: 13.26, 15.55, 13.58, 13.02, 13.79 (population standard deviation 0.90). The Ridge figure is clearly smaller, so when features are correlated, individual coefficients from plain linear regression should not be trusted even though its predictions are good, while Ridge shares the weight among the correlated columns and stays stable.

**Task 4: revenue at risk**
For the 480 test subscribers (including those who left), `revenue_at_risk_inr = churn_probability x predicted_next_recharge_inr`, using the best Ridge pipeline. The 15 subscribers with the highest revenue at risk are in `outputs/retention_priority.csv`. Their total revenue at risk is INR 8,716.53, and 12 of the 15 actually churned (the base rate is 21%). This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.
## Part D
To be completed.

## Limitations and Next Steps
To be completed.
