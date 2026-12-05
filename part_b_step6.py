"""Part B task 7: explain, save and score."""
import joblib
import numpy as np
import pandas as pd
from part_b_common import load_split
from part_b_cost import best_threshold

df, X_train, X_val, X_test, y_train, y_val, y_test = load_split()
models = joblib.load("outputs/tuned_models.joblib")


def clean_names(pipe):
    """Feature names from the pipeline, without the num__ / cat__ prefixes."""
    return [n.split("__", 1)[1] for n in pipe.named_steps["pre"].get_feature_names_out()]


# (a) top 5 random forest importances
forest = models["forest"]
imp = pd.Series(forest.named_steps["model"].feature_importances_, index=clean_names(forest))
print("top 5 random forest feature importances:")
print(imp.sort_values(ascending=False).head(5).round(3).to_string())

# (a) logistic regression coefficient signs
logreg = models["logreg"]
coef = pd.Series(logreg.named_steps["model"].coef_[0], index=clean_names(logreg))
print("\nlogistic regression coefficients:")
print(coef[["support_calls_90d", "tenure_months", "n_failed_6m"]].round(2).to_string())

# selected model = the one with the lowest VALIDATION cost (same rule as task 6)
val_cost = {n: best_threshold(y_val, m.predict_proba(X_val)[:, 1])[1] for n, m in models.items()}
val_cost = {n: min(c.values()) for n, c in val_cost.items()}
selected = min(val_cost, key=val_cost.get)
model = models[selected]
print("\nselected model:", selected)

# (b) save, reload, and prove the predictions are identical
joblib.dump(model, "outputs/churn_model.joblib")
reloaded = joblib.load("outputs/churn_model.joblib")
p_original = model.predict_proba(X_test)[:, 1]
p_reloaded = reloaded.predict_proba(X_test)[:, 1]
print("reloaded model gives identical test predictions:", np.array_equal(p_original, p_reloaded))

# (c) test scores file
out = pd.DataFrame({"subscriber_id": X_test["subscriber_id"].values,
                    "churn_probability": p_original,
                    "churned": y_test.values})
out.to_csv("outputs/test_scores.csv", index=False)
print("saved outputs/test_scores.csv rows:", len(out), "columns:", list(out.columns))