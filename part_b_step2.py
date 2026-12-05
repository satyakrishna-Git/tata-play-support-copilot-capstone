import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from features import build_features, NUMERIC, CATEGORICAL

subs = pd.read_csv("data/clean/subscribers.csv")
rech = pd.read_csv("data/clean/recharges.csv")
df = build_features(subs, rech)
y = df["churned"]

X_rest, X_test, y_rest, y_test = train_test_split(df, y, test_size=0.2, stratify=y, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=0.25, stratify=y_rest, random_state=42)

# Task 3: the preprocessing, fitted on TRAIN rows only
preprocess = ColumnTransformer([
    ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), NUMERIC),
    ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                      ("oh", OneHotEncoder(handle_unknown="ignore"))]), CATEGORICAL),
])
preprocess.fit(X_train)

num_pipe = preprocess.named_transformers_["num"]
age_pos = NUMERIC.index("age")
tenure_pos = NUMERIC.index("tenure_months")

out_train = preprocess.transform(X_train)
out_val = preprocess.transform(X_val)
out_test = preprocess.transform(X_test)
print("output columns:", out_train.shape[1])
print("median age learned by the imputer:", num_pipe.named_steps["imp"].statistics_[age_pos])
print("scaler mean tenure (train only):", round(num_pipe.named_steps["sc"].mean_[tenure_pos], 2))
print("full-data mean tenure:", round(df["tenure_months"].mean(), 2))
for name, arr in [("train", out_train), ("val", out_val), ("test", out_test)]:
    print(name, "missing values left:", int(np.isnan(arr.toarray() if hasattr(arr, "toarray") else arr).sum()))