import shutil
import pandas as pd
rech = pd.read_csv("data/raw/recharges.csv")
subs = pd.read_csv("data/clean/subscribers.csv")
print("rows before:", len(rech))
# Rule 1: remove exact duplicate rows
rech = rech.drop_duplicates()
print("after removing duplicates:", len(rech))
# Rule 2: remove rows whose subscriber does not exist
rech = rech[rech["subscriber_id"].isin(subs["subscriber_id"])]
print("after removing unknown subscribers:", len(rech))
# Rule 3: make status lower case
rech["status"] = rech["status"].str.lower()
# Rule 4: make amount a number. Text like "INR 498" is replaced by the subscriber's monthly_recharge_inr
amount = pd.to_numeric(rech["amount_inr"], errors="coerce")
monthly = rech["subscriber_id"].map(subs.set_index("subscriber_id")["monthly_recharge_inr"])
print("amounts rebuilt:", amount.isna().sum())
rech["amount_inr"] = amount.fillna(monthly).astype(int)
# Rule 5: make recharge_date a real date
rech["recharge_date"] = pd.to_datetime(rech["recharge_date"])
print(rech["status"].value_counts())
print("total successful amount:", rech.loc[rech["status"] == "success", "amount_inr"].sum())
rech.to_csv("data/clean/recharges.csv", index=False)
shutil.copyfile("data/raw/plans.csv", "data/clean/plans.csv")
print("saved recharges.csv and plans.csv")