import pandas as pd

subs = pd.read_csv("data/raw/subscribers.csv")
rech = pd.read_csv("data/raw/recharges.csv")


def profile(df, name):
    print("\n=====", name, "shape:", df.shape, "=====")
    out = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_pct": (df.isna().mean() * 100).round(2),
    })
    print(out.to_string())


profile(subs, "subscribers")
profile(rech, "recharges")

print("\n===== subscribers key figures =====")
print("rows:", len(subs))
print("exact duplicate rows:", subs.duplicated().sum())
print("distinct subscriber_id:", subs["subscriber_id"].nunique())
print("blank age:", subs["age"].isna().sum())
print("age outside 10-100:", ((subs["age"] < 10) | (subs["age"] > 100)).sum())
print("blank payment_mode:", subs["payment_mode"].isna().sum())
print("distinct raw city spellings:", subs["city"].nunique())
print("distinct raw auto_renew values:", subs["auto_renew"].nunique())
print("blank next_cycle_recharge_inr:", subs["next_cycle_recharge_inr"].isna().sum())

print("\n===== recharges key figures =====")
print("rows:", len(rech))
print("exact duplicate rows:", rech.duplicated().sum())
print("distinct recharge_id:", rech["recharge_id"].nunique())
bad_amount = pd.to_numeric(rech["amount_inr"], errors="coerce").isna()
print("amount_inr not plain numbers:", bad_amount.sum())
print("distinct raw status spellings:", rech["status"].nunique())
print("rows with unknown subscriber:", (~rech["subscriber_id"].isin(subs["subscriber_id"])).sum())