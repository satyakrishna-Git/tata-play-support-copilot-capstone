import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from features import build_features, NUMERIC, CATEGORICAL

subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")

# Task 1: class balance
print("churned:", int(subs["churned"].sum()), "of", len(subs), "->", round(subs["churned"].mean() * 100, 2), "%")

# Task 2(a): modelling table
df = build_features(subs, rech)
print("recency_days missing:", df["recency_days"].isna().sum())
print("numeric features:", len(NUMERIC), "| categorical features:", len(CATEGORICAL))

# Task 2(b): split 60 / 20 / 20
y = df["churned"]
X_rest, X_test, y_rest, y_test = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)
print("train/val/test sizes:", len(X_train), len(X_val), len(X_test))
print("churners train/val/test:", int(y_train.sum()), int(y_val.sum()), int(y_test.sum()))


# Task 2(c): leakage experiment (validation set only)
def make_pipe(numeric, categorical):
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), numeric),
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), categorical),
    ])
    return Pipeline([("pre", pre), ("model", RandomForestClassifier(n_estimators=100, random_state=42))])


LEAK_NUM = NUMERIC + ["next_cycle_recharge_inr"]
LEAK_CAT = CATEGORICAL + ["closure_request_logged"]

for label, num, cat in [("WITH leaky columns", LEAK_NUM, LEAK_CAT), ("WITHOUT leaky columns", NUMERIC, CATEGORICAL)]:
    pipe = make_pipe(num, cat).fit(X_train, y_train)
    pred = pipe.predict(X_val)
    print(f"{label}: accuracy={accuracy_score(y_val, pred):.3f}  churn F1={f1_score(y_val, pred):.3f}")