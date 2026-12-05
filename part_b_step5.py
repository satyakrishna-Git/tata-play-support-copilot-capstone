"""Part B task 6: choose the alert threshold by cost on the VALIDATION set, then test ONCE."""
import joblib
import pandas as pd
from part_b_common import load_split
from part_b_cost import best_threshold, report, COST_MISS, COST_OFFER

df, X_train, X_val, X_test, y_train, y_val, y_test = load_split()
models = joblib.load("outputs/tuned_models.joblib")

# 1. validation: find the cheapest threshold for each model
chosen = {}
curve = {}
for name, model in models.items():
    proba_val = model.predict_proba(X_val)[:, 1]
    t, costs = best_threshold(y_val, proba_val)
    chosen[name] = (t, costs[t])
    curve[name] = costs
print("validation cost curve (INR):")
print(pd.DataFrame(curve).to_string())
for name, (t, c) in chosen.items():
    print(f"\n{name}: cheapest threshold = {t}, validation cost = INR {c}")

# 2. pick the model with the lower VALIDATION cost (not the test result)
selected = min(chosen, key=lambda n: chosen[n][1])
print("\nSELECTED MODEL (lowest validation cost):", selected)

# 3. only now touch the test set
n_test_churn = int(y_test.sum())
print("\nno action (miss everyone): cost = INR", COST_MISS * n_test_churn)
print("offer everybody          : cost = INR", COST_OFFER * int((y_test == 0).sum()))
print("\n=== TEST results ===")
for name, model in models.items():
    proba_test = model.predict_proba(X_test)[:, 1]
    print(name, "at threshold", chosen[name][0], report(y_test, proba_test, chosen[name][0]))

# 4. the three bars the selected model must meet on the test set
rep = report(y_test, models[selected].predict_proba(X_test)[:, 1], chosen[selected][0])
print("\nselected model checks:")
print("cost <= 60% of no-action cost:", rep["cost"] <= 0.6 * COST_MISS * n_test_churn)
print("recall >= 0.55               :", rep["recall"] >= 0.55)
print("F1 >= 0.50                   :", rep["F1"] >= 0.50)
