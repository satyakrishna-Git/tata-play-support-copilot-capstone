"""Part C tasks 3-4: collinearity, Ridge / Lasso spend model, and revenue at risk."""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

subs = pd.read_csv("data/clean/subscribers.csv")

# Task 3(a): correlation between the four viewing columns
VIEW = ["hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched"]
corr = subs[VIEW].corr()
print("=== correlation matrix ===")
print(corr.round(3).to_string())
print("\npairs with absolute correlation above 0.9:")
for i in range(len(VIEW)):
    for j in range(i + 1, len(VIEW)):
        if abs(corr.iloc[i, j]) > 0.9:
            print(f"  {VIEW[i]} - {VIEW[j]}: {corr.iloc[i, j]:.3f}")

# Task 3(b): predict next_cycle_recharge_inr (only subscribers who stayed)
FEATURES = ["monthly_recharge_inr", "tenure_months", "hours_watched_per_week", "hd_hours_per_week",
            "sports_hours_per_week", "channels_watched", "support_calls_90d"]
stayed = subs[subs["churned"] == 0]
X_train, X_test, y_train, y_test = train_test_split(stayed[FEATURES], stayed["next_cycle_recharge_inr"],
                                                    test_size=0.2, random_state=42)
print("\ntrain rows:", len(X_train), "| test rows:", len(X_test))

ALPHAS = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]
fitted = {}
rows = []
for name, model in [("LinearRegression", LinearRegression()),
                    ("Ridge", Ridge()),
                    ("Lasso", Lasso(max_iter=10000))]:
    pipe = Pipeline([("sc", StandardScaler()), ("model", model)])
    if name == "LinearRegression":
        best = pipe.fit(X_train, y_train)
        alpha = "-"
        cv_r2 = GridSearchCV(pipe, {}, cv=5, scoring="r2").fit(X_train, y_train).best_score_
    else:
        search = GridSearchCV(pipe, {"model__alpha": ALPHAS}, cv=5, scoring="r2").fit(X_train, y_train)
        best, alpha, cv_r2 = search.best_estimator_, search.best_params_["model__alpha"], search.best_score_
    pred = best.predict(X_test)
    rows.append([name, alpha, round(cv_r2, 4), round(r2_score(y_test, pred), 4),
                 round(mean_absolute_error(y_test, pred), 2),
                 round(float(np.sqrt(mean_squared_error(y_test, pred))), 2)])
    fitted[name] = best
print("\n=== spend model results ===")
print(pd.DataFrame(rows, columns=["model", "best_alpha", "cv_R2", "test_R2", "test_MAE", "test_RMSE"]).to_string(index=False))

# Task 3(c): which coefficients does Lasso set to exactly zero?
lasso_coef = pd.Series(fitted["Lasso"].named_steps["model"].coef_, index=FEATURES)
print("\nLasso coefficients:")
print(lasso_coef.round(3).to_string())
print("exactly zero:", list(lasso_coef[lasso_coef == 0].index))

# Task 3(d): stability experiment on five random 80% subsamples
lin_coefs, ridge_coefs = [], []
for k in range(5):
    Xs = X_train.sample(frac=0.8, random_state=k)
    ys = y_train.loc[Xs.index]
    lin = Pipeline([("sc", StandardScaler()), ("model", LinearRegression())]).fit(Xs, ys)
    rdg = Pipeline([("sc", StandardScaler()), ("model", Ridge(alpha=30))]).fit(Xs, ys)
    lin_coefs.append(lin.named_steps["model"].coef_[FEATURES.index("hours_watched_per_week")])
    ridge_coefs.append(rdg.named_steps["model"].coef_[FEATURES.index("hours_watched_per_week")])
print("\nhours_watched_per_week coefficient across five subsamples:")
print("  linear:", np.round(lin_coefs, 2))
print("  ridge :", np.round(ridge_coefs, 2))
print("  population std (ddof=0) -> linear:", round(float(np.std(lin_coefs, ddof=0)), 2),
      "| ridge:", round(float(np.std(ridge_coefs, ddof=0)), 2))

# Task 4: revenue at risk for the 480 test subscribers from Part B
scores = pd.read_csv("outputs/test_scores.csv")
seg = pd.read_csv("outputs/segments.csv")
test = scores.merge(subs, on=["subscriber_id"], how="left", suffixes=("", "_sub")).merge(
    seg[["subscriber_id", "segment_name"]], on="subscriber_id", how="left")
ridge_best = fitted["Ridge"]
test["predicted_next_recharge_inr"] = ridge_best.predict(test[FEATURES])
test["revenue_at_risk_inr"] = test["churn_probability"] * test["predicted_next_recharge_inr"]
top = test.sort_values("revenue_at_risk_inr", ascending=False).head(15)
out = top[["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
           "revenue_at_risk_inr", "segment_name", "churned"]].round(4)
out.to_csv("outputs/retention_priority.csv", index=False)
print("\n=== top 15 revenue at risk ===")
print(out.to_string(index=False))
print("\nsum of revenue at risk (top 15): INR", round(out["revenue_at_risk_inr"].sum(), 2))
print("how many of the 15 actually churned:", int(out["churned"].sum()), "(must be at least 9)")
