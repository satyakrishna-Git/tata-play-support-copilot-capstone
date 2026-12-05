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
To be completed.

## Part C
To be completed.

## Part D
To be completed.

## Limitations and Next Steps
To be completed.
