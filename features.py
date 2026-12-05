"""Shared feature builder. Part B and Part D use the SAME function."""
import pandas as pd

SNAPSHOT = pd.Timestamp("2026-03-31")

NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr",
           "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
           "channels_watched", "support_calls_90d",
           "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]


def build_features(subs, rech):
    """Add n_success_6m, n_failed_6m and recency_days (as of 2026-03-31) to the subscribers table."""
    rech = rech.copy()
    rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
    rech = rech[rech["recharge_date"] <= SNAPSHOT]

    ok = rech[rech["status"] == "success"]
    bad = rech[rech["status"] == "failed"]

    out = subs.copy()
    out["n_success_6m"] = out["subscriber_id"].map(ok.groupby("subscriber_id").size()).fillna(0).astype(int)
    out["n_failed_6m"] = out["subscriber_id"].map(bad.groupby("subscriber_id").size()).fillna(0).astype(int)
    last_ok = ok.groupby("subscriber_id")["recharge_date"].max()
    out["recency_days"] = out["subscriber_id"].map((SNAPSHOT - last_ok).dt.days)
    return out