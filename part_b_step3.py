"""Part B task 4: baseline, simple models, overfitting."""
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from part_b_common import load_split, make_preprocess

df, X_train, X_val, X_test, y_train, y_val, y_test = load_split()


def scores(model, X, y):
    pred = model.predict(X)
    return (accuracy_score(y, pred), precision_score(y, pred, zero_division=0),
            recall_score(y, pred), f1_score(y, pred))


print("=== validation scores ===")
base = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
a, p, r, f = scores(base, X_val, y_val)
print(f"majority baseline : acc={a:.3f} F1={f:.3f}")

logreg = Pipeline([("pre", make_preprocess()), ("model", LogisticRegression(max_iter=1000))]).fit(X_train, y_train)
a, p, r, f = scores(logreg, X_val, y_val)
print(f"logistic regression: acc={a:.3f} precision={p:.3f} recall={r:.3f} F1={f:.3f}")

for name, model in [("decision tree (no limit)", DecisionTreeClassifier(random_state=42)),
                    ("random forest (default)", RandomForestClassifier(n_estimators=100, random_state=42))]:
    pipe = Pipeline([("pre", make_preprocess()), ("model", model)]).fit(X_train, y_train)
    tr = accuracy_score(y_train, pipe.predict(X_train))
    va = accuracy_score(y_val, pipe.predict(X_val))
    f1 = f1_score(y_val, pipe.predict(X_val))
    print(f"{name}: train accuracy={tr:.3f} validation accuracy={va:.3f} validation F1={f1:.3f}")

print("\n=== decision tree depth sweep ===")
rows = []
for depth in range(1, 11):
    pipe = Pipeline([("pre", make_preprocess()),
                     ("model", DecisionTreeClassifier(max_depth=depth, random_state=42))]).fit(X_train, y_train)
    rows.append([depth,
                 round(accuracy_score(y_train, pipe.predict(X_train)), 3),
                 round(f1_score(y_val, pipe.predict(X_val)), 3)])
print(pd.DataFrame(rows, columns=["max_depth", "train_accuracy", "val_churn_F1"]).to_string(index=False))