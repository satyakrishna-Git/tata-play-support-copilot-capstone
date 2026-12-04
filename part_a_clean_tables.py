"""Part A, Tasks 3: clean the raw subscribers table (no imputation)."""

import numpy as np
import pandas as pd
RAW_PATH = "data/raw/subscribers.csv"
CITY_MAP = {
    "Bangalore": "Bengaluru",
    "Bombay": "Mumbai",
    "Madras": "Chennai",
    "Calcutta": "Kolkata",
    "New Delhi": "Delhi",
    "Hyd": "Hyderabad",
}
AUTO_RENEW_MAP = {"y": "Yes", "yes": "Yes", "n": "No", "no": "No"}
def clean_subscribers(df: pd.DataFrame) -> pd.DataFrame:
    """Return a cleaned copy of the raw subscribers table."""
    out = df.drop_duplicates().copy()
    out["city"] = out["city"].str.strip().str.title().replace(CITY_MAP)
    out["auto_renew"] = out["auto_renew"].str.lower().map(AUTO_RENEW_MAP)
    out.loc[(out["age"] < 10) | (out["age"] > 100), "age"] = np.nan
    return out
if __name__ == "__main__":
    raw = pd.read_csv(RAW_PATH)
    subs = clean_subscribers(raw)
    print("rows after de-duplication:", len(subs))
    print(subs["city"].value_counts())
    print(subs["auto_renew"].value_counts(dropna=False))
    print("missing age:", subs["age"].isna().sum())
    print("missing payment_mode:", subs["payment_mode"].isna().sum())
    print("churned:", subs["churned"].sum())
    assert len(subs) == 2400
    assert subs["city"].nunique() == 7
    assert subs["age"].isna().sum() == 104
    assert subs["payment_mode"].isna().sum() == 114
    import os
    os.makedirs("data/clean", exist_ok=True)
    subs.to_csv("data/clean/subscribers.csv", index=False)
    print("saved data/clean/subscribers.csv")