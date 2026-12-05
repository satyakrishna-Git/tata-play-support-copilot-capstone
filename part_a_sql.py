import re
import sqlite3
import pandas as pd

# 1. Save the three clean tables into a database file
con = sqlite3.connect("data/tataplay.db")
for name in ["subscribers", "recharges", "plans"]:
    df = pd.read_csv(f"data/clean/{name}.csv")
    df.to_sql(name, con, if_exists="replace", index=False)
    print("table", name, "rows:", len(df))

# 2. Read the 4 queries from the sql file
text = open("sql/queries.sql").read()
text = re.sub(r"--.*", "", text)
q1, q2, q3, q4 = [q.strip() for q in text.split(";") if q.strip()]

pd.set_option("display.width", 200)

r1 = pd.read_sql_query(q1, con)
print("\nQ1 revenue by plan")
print(r1.to_string(index=False))

r2 = pd.read_sql_query(q2, con)
print("\nQ2 never recharged:", len(r2), "| with tenure 0:", int((r2["tenure_months"] == 0).sum()))

r3 = pd.read_sql_query(q3, con)
print("\nQ3 rank 1 per city")
print(r3[r3["rnk"] == 1].groupby("city").size().to_string())
print("\nKolkata first four rows")
print(r3[r3["city"] == "Kolkata"].head(4).to_string(index=False))

r4 = pd.read_sql_query(q4, con)
print("\nQ4 running total for TP00010")
print(r4.to_string(index=False))
con.close()
# Confirm one row of Q1 with pandas
rech = pd.read_csv("data/clean/recharges.csv")
subs = pd.read_csv("data/clean/subscribers.csv")
plans = pd.read_csv("data/clean/plans.csv")
m = rech[rech["status"] == "success"].merge(subs, on="subscriber_id").merge(plans, on="plan_id")
p = m[m["plan_name"] == "Premium"]
print("\npandas check Premium:", p["amount_inr"].sum(), round(p["amount_inr"].mean(), 2), p["subscriber_id"].nunique())