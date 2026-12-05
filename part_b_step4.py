"""Part B task 5: tune with cross-validation on the TRAINING rows only."""
import os
import joblib
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, GridSearchCV
from part_b_common import load_split, make_preprocess

df, X_train, X_val, X_test, y_train, y_val, y_test = load_split()
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# logistic regression: tune C
lr_pipe = Pipeline([("pre", make_preprocess()), ("model", LogisticRegression(max_iter=1000))])
lr_grid = {"model__C": [0.01, 0.1, 1, 10, 100]}
lr_search = GridSearchCV(lr_pipe, lr_grid, cv=cv, scoring="f1").fit(X_train, y_train)

# random forest: tune n_estimators, max_depth, max_features
rf_pipe = Pipeline([("pre", make_preprocess()), ("model", RandomForestClassifier(random_state=42))])
rf_grid = {"model__n_estimators": [50, 100, 150],
           "model__max_depth": [3, 4, 5, 6, 8],
           "model__max_features": [3, 4, 5]}
rf_search = GridSearchCV(rf_pipe, rf_grid, cv=cv, scoring="f1").fit(X_train, y_train)

for name, s in [("LOGISTIC REGRESSION", lr_search), ("RANDOM FOREST", rf_search)]:
    n_combos = len(s.cv_results_["params"])
    print(f"\n=== {name} ===")
    print("parameter combinations:", n_combos, "| model fits:", n_combos * 5)
    print("best parameters:", s.best_params_)
    print("best mean CV F1:", round(s.best_score_, 3), "| std:", round(s.cv_results_["std_test_score"][s.best_index_], 3))

print("\nLogistic regression mean CV F1 for every C:")
res = pd.DataFrame(lr_search.cv_results_)[["param_model__C", "mean_test_score", "std_test_score"]]
print(res.round(3).to_string(index=False))

# save the tuned models so the next step does not search again
os.makedirs("outputs", exist_ok=True)
joblib.dump({"logreg": lr_search.best_estimator_, "forest": rf_search.best_estimator_}, "outputs/tuned_models.joblib")
print("\nsaved outputs/tuned_models.joblib")
