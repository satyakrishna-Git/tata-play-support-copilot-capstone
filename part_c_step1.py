"""Part C tasks 1-2: K-means segments, profile them, assign a new subscriber by hand."""
import os
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

subs = pd.read_csv("data/clean/subscribers.csv")
COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]

scaler = StandardScaler().fit(subs[COLS])
X = scaler.transform(subs[COLS])

# Task 1: K = 2 .. 8
rows = []
for k in range(2, 9):
    km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(X)
    rows.append([k, round(km.inertia_, 1), round(silhouette_score(X, km.labels_), 3)])
print("=== inertia and silhouette ===")
print(pd.DataFrame(rows, columns=["K", "inertia", "silhouette"]).to_string(index=False))

# Task 2: final K = 4
K = 4
km = KMeans(n_clusters=K, n_init=10, random_state=42).fit(X)
subs["segment_id"] = km.labels_

profile = subs.groupby("segment_id").agg(
    size=("subscriber_id", "size"),
    mean_tenure=("tenure_months", "mean"),
    mean_weekly_hours=("hours_watched_per_week", "mean"),
    mean_monthly_recharge=("monthly_recharge_inr", "mean"),
    churn_rate=("churned", "mean"),
).round(2)

# business names (cluster numbers are only labels with no order)
premium_id = profile["mean_monthly_recharge"].idxmax()      # highest mean monthly recharge
atrisk_id = profile["churn_rate"].idxmax()                  # highest churn rate
others = [i for i in profile.index if i not in (premium_id, atrisk_id)]
steady_id = max(others, key=lambda i: profile.loc[i, "mean_monthly_recharge"])
budget_id = min(others, key=lambda i: profile.loc[i, "mean_monthly_recharge"])
NAMES = {premium_id: "Premium Heavy Viewers", atrisk_id: "At-Risk Newcomers",
         steady_id: "Steady Mid-Tier", budget_id: "Budget Light Viewers"}
ACTIONS = {
    "Premium Heavy Viewers": "Protect: priority support and loyalty perks",
    "At-Risk Newcomers": "Rescue: onboarding call, auto-renew setup and an early retention offer",
    "Steady Mid-Tier": "Grow: offer an HD or Premium upgrade",
    "Budget Light Viewers": "Keep low cost: light-touch offers such as a regional language pack",
}
profile["segment_name"] = profile.index.map(NAMES)
profile["recommended_action"] = profile["segment_name"].map(ACTIONS)
pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
print("\n=== segment profile (K=4) ===")
print(profile.to_string())

# Task 2: assign a NEW subscriber by hand (tenure 4, 15 hours, INR 520)
new_values = np.array([4, 15, 520])
by_hand = (new_values - scaler.mean_) / scaler.scale_                      # step 1: scale it
dist = np.sqrt(((km.cluster_centers_ - by_hand) ** 2).sum(axis=1))         # step 2: distance to every centroid
nearest = int(dist.argmin())                                               # step 3: nearest centroid
predicted = int(km.predict(by_hand.reshape(1, -1))[0])
print("\nnew subscriber scaled by hand:", by_hand.round(3))
print("distance to each centroid:", {i: round(float(d), 2) for i, d in enumerate(dist)})
print("nearest by hand:", nearest, "->", NAMES[nearest], "| kmeans.predict:", predicted, "| agree:", nearest == predicted)

# save segments.csv
os.makedirs("outputs", exist_ok=True)
subs["segment_name"] = subs["segment_id"].map(NAMES)
subs[["subscriber_id", "segment_id", "segment_name"]].to_csv("outputs/segments.csv", index=False)
print("\nsaved outputs/segments.csv rows:", len(subs))