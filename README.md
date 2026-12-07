# Tata Play Subscriber Retention & Support Copilot

## Overview
A Subscriber Retention & Support Copilot built on synthetic Tata Play data, in four connected parts. Part A turns the raw exports into a trusted SQLite database. Part B predicts which subscribers will cancel next month, avoiding leakage and choosing the alert threshold by cost. Part C groups subscribers into segments, predicts spend and ranks revenue at risk. Part D builds the language-model side: a ticket classifier, a validated extraction pipeline, a policy question-answering assistant grounded in the policy documents, and a retention-brief writer. All data is synthetic and fictional, and every language-model call goes through the offline `mock_llm.py`.

Versions used: Python 3.12.10; for the library versions see `requirements.txt` (pandas, numpy, scikit-learn, joblib, pydantic, langchain-core, chromadb).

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
17. `python part_d_step1.py`
18. `python part_d_step2.py`
19. `python part_d_step3.py`
20. `python part_d_step4.py`
21. `python copilot.py`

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
Part D reads the database (Part A), the saved model (Part B), the segments and priority list (Part C) and the policy files. Code: `llm_client.py`, `rag.py`, `copilot.py`, `part_d_step1.py` to `part_d_step4.py`.

**Task 1: reliable client (`llm_client.py`)**
`call_llm(messages, temperature=0.0, max_tokens=300)` builds the `Authorization: Bearer ...` and `Content-Type` headers, builds the payload (model `openai/gpt-4o-mini`, messages, temperature, max_tokens), calls `mock_llm.post` by default and returns the text only on status 200. It retries on 429 only, at most 3 times, waiting `BASE_DELAY x 2**n` seconds (BASE_DELAY = 0.05) before retry n, and raises a clear `LLMError` without retrying on 400, 401 and 404. It logs a note when `finish_reason` is `length`. Every function has a docstring.

Live mode (optional, not used for grading): when the environment variable `LLM_MODE=live` is set, the same function calls a real endpoint with `requests.post`, reading the key from the environment variable `OPENROUTER_API_KEY` (kept in a `.env` file that is listed in `.gitignore` and never committed). No live call is made in this project, and the code never contains a key.

| Demonstration (counter reset before each) | Result |
|---|---|
| (a) request with no Authorization header | 401 |
| (a) request to a wrong URL | 404 |
| (b) `max_tokens=3` | `finish_reason` = `length`, text "I am" |
| (c) "What is my name?" alone | "I do not know your name." |
| (c) earlier turn "My name is Asha." plus an assistant reply in the same messages list | "Your name is Asha." |
| (d) 30 simple calls in a loop | 3 rate-limited responses recovered, 33 calls to `post` in total |

**Task 2: prompt design and few-shot classification** (146 readable tickets; the four `...` tickets are dropped; chain = `prompt | function | StrOutputParser()`)

| Prompt | Valid labels | Correct | Recovered rate limits |
|---|---|---|---|
| Weak (`TICKET CLASSIFIER. Classify the ticket.`) | 0 of 146 | 0 | 18 |
| Strong zero-shot (role, task, four allowed labels, only the label, no new labels) | 146 of 146 | 123 (84.25%) | 18 |
| Few-shot (strong prompt plus the 13 examples) | 146 of 146 | 142 (97.26%) | 18 |

`outputs/ticket_classification.csv` has columns ticket_id, true_category, zero_shot, few_shot. The four tickets that few-shot still gets wrong are T0041, T0094, T0110 and T0136. What they have in common is that each mentions two intents: the real request comes first and a second topic is mentioned in passing, for example a cancellation request that blames a freezing picture. I would add a few mixed-intent examples where the correct label is the main action the customer asks for, and tell the model to label the request and not the side topic. Chain-of-thought would make the model write out reasoning for every ticket, which multiplies tokens and cost for a task that is already 97% accurate with a short prompt; it is not needed here because the four errors come from missing examples of mixed tickets, which cheap few-shot examples fix directly.

**Task 3: validated structured extraction** (`TicketRecord`: subscriber_id optional string, category one of billing, signal, plan_change, cancellation, other, urgency integer 1 to 5, wants_refund boolean)

Pydantic demonstration: the string `"3"` for urgency is converted to the integer 3; `urgency=9` raises `ValidationError` on field `urgency` with error type `less_than_equal`; `category="refund"` raises `ValidationError` on field `category` with error type `literal_error`.

| Outcome over the 150 tickets | Count |
|---|---|
| Valid on the first attempt | 118 |
| Valid after one retry | 28 |
| `manual_review` (the four unreadable tickets) | 4 |

There were 32 first-attempt failures: 16 where the reply is not valid JSON (12 wrapped in chatty prose such as "Sure! Here is the extracted record" and 4 for the unreadable tickets) and 16 where the reply is valid JSON that breaks the schema (6 with urgency 7, 10 with a category outside the list). 23 rate-limited responses were recovered. Among the 146 valid records, 31 have `wants_refund` true and 75 have a null `subscriber_id`. On a retry the model is shown its own bad reply and a message starting `VALIDATION ERROR:` with the error text. In production, `manual_review` tickets would go to a human queue with the raw text and the error attached, so a support agent reads the ticket themselves, and the share of manual_review tickets would be tracked as a quality metric for the prompt. Output: `outputs/ticket_extractions.jsonl`.

**Task 4: retrieval-augmented policy assistant**

(a) Chunking (size 400, overlap 60, a chunk starts every 340 characters, a start is used only while start + overlap < len(text)): 13 chunks: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2.

(b) Embedding: Chroma's built-in `ONNXMiniLM_L6_V2` function, which runs the same all-MiniLM-L6-v2 model without PyTorch. In-memory Chroma collection with cosine distance (similarity = 1 - distance), unique chunk ids and metadata `{source, chunk}`. `retrieve(query, k=3)` returns source, similarity and text.

(c) Retrieval on `policy_eval.csv`: the correct file is in the top 3 for 12 of 12 answerable questions and at top 1 for 12 of 12. Top-1 similarity for the answerable questions ranges from top-1 similarity range: 0.334 to 0.637, mean about 0.51; for the four unanswerable questions it is 0.069, -0.047, 0.295, 0.304 The keyword baseline (shared words minus stop words, ties to the first file name) gets 9 of 12 at top 1. Meaning-based search beats keyword matching because embeddings compare meaning, so a question like "top-up money was deducted" still finds the recharge policy, while keyword matching only counts shared words and picks the wrong file when the question is worded differently from the policy. The unanswerable question closest to being mistaken for an answerable one is "QUESTION TEXT" (similarity 0.304), because it shares a topic with a real policy (for example the mobile app with the technical support policy, or a discount with the retention offers policy).

(d) Calibration:lowest answerable top-1 similarity 0.334, highest unanswerable top-1 similarity 0.304, so the rejection threshold (midpoint) is about 0.32. The window between the two ranges is only about 0.03 , so a different embedding build could flip a borderline result, and I would add more unanswerable examples before trusting this threshold. Results over all 16 questions: with the grounded prompt, 12 of 12 answers contain the expected fact and 4 of 4 unanswerable questions get exactly "I don't have enough information to answer that." without calling the model; with the ungrounded prompt (`POLICY ASSISTANT. Answer the question.`, no threshold) every question gets the same confident invented answer ("As of my last update, this is usually processed within 3 working days and the fee is typically INR 500."). Output: `outputs/rag_eval.csv`.
f
(e) Chunk size matters:

| Chunk size / overlap | Chunks | Expected fact in the top-3 chunks | Grounded answers containing the fact |
|---|---|---|---|
| 400 / 60 | 13 | 12 of 12 | 12 of 12 |
| 200 / 30 | 25 | 11 of 12 | 11 of 12 |

A 200-character chunk often cuts a policy sentence in half, so the number or condition that answers the question lands in a different chunk from the words that matched the question, and the top-3 chunks lose the fact.

**Task 5: the Retention Copilot** (`copilot.py`, `build_brief(subscriber_id)`)
For each of the 15 subscribers in `outputs/retention_priority.csv`: tenure and failed recharges are read from SQLite with SQL (a NULL sum becomes 0 with COALESCE), the feature row is built with the same `build_features` function used in Part B, missing values read from SQLite as `None` are converted to NaN before scoring, and the saved model re-scores the subscriber (it agrees with the priority list to 4 decimals). The risk band is High at probability 0.40 or more, Medium at 0.20 or more, otherwise Low. The segment comes from `outputs/segments.csv`. The top 3 policy chunks are retrieved with the query "retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges", and the `RETENTION BRIEF` prompt gets the facts and the context. The reply is parsed with a Pydantic model and retried like in task 3, plus three consistency checks: the returned subscriber_id and risk_band equal those sent, and policy_source is the name of a real policy file. Output: `outputs/retention_briefs.jsonl`.

Result: 15 of 15 briefs are valid and consistent. Per risk band: High 13, Medium 02, Low 0. Per recommended action: auto-renew setup call and 7-day grace extension 4; loyalty discount of 15 percent 4; free add-on pack for 2 months 5; "No retention offer applies" 2. The counts depend on the Part B model; the subscriber TP01015 has a churn probability of about 0.40, right on the High cut-off, so on another library build it can flip. Every brief carries `retention_offers_policy.txt` as its source. The rule, verifiable from the policy text:

| Churn risk band | Condition | Recommended action |
|---|---|---|
| High | 3 or more failed recharges in the last 6 months | Auto-renew setup call and 7-day grace extension |
| High | otherwise, tenure 12 months or more | Loyalty discount of 15 percent on the next three recharges |
| High | otherwise (tenure below 12 months) | Free add-on pack for 2 months |
| Medium or Low | any | No retention offer applies; keep monitoring the account |

## Limitations and Next Steps
**Limitations**
- The data is synthetic and generated by a script with known rules, so the scores say little about real Tata Play performance.
- There is a single time window (October 2025 to March 2026) and a single churn month (April 2026), so seasonality and drift are not tested.
- The language model is a deterministic offline mock that follows fixed rules, so the prompt comparisons show how prompt wording interacts with those rules, not how a real model would behave.
- The retention priority list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.
- The retrieval rejection threshold has a thin margin (only a few hundredths between the lowest answerable and the highest unanswerable similarity), and the evaluation set has only 16 questions.
- The churn probabilities were not calibrated, and the model was chosen on one fixed validation split.

**Next steps**
- Point the client at a real hosted model through the environment-variable switch and re-run the prompt comparison.
- Add more unanswerable and paraphrased questions to the policy evaluation set and re-calibrate the threshold.
- Use a time-based split, calibrate the churn probabilities, and track the share of tickets sent to manual review as a quality metric.
