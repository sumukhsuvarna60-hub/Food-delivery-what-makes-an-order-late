import pandas as pd
import numpy as np
import json
from math import radians, sin, cos, sqrt, atan2

# ── Load Data ──────────────────────────────────────────────────────────────────
train = pd.read_csv("archive/train.csv")
test  = pd.read_csv("archive/test.csv")

train.columns = train.columns.str.strip()
test.columns  = test.columns.str.strip()

# Clean target
train["Time_taken(min)"] = train["Time_taken(min)"].astype(str).str.extract(r'(\d+)').astype(float)

results = {}

# ── Data Quality ───────────────────────────────────────────────────────────────
results["train_shape"] = {"rows": int(train.shape[0]), "cols": int(train.shape[1])}
results["test_shape"]  = {"rows": int(test.shape[0]),  "cols": int(test.shape[1])}

missing_train = {c: int(v) for c, v in train.isnull().sum().items() if v > 0}
missing_test  = {c: int(v) for c, v in test.isnull().sum().items()  if v > 0}
results["missing_train"] = missing_train
results["missing_test"]  = missing_test

# Target stats
ts = train["Time_taken(min)"].describe()
results["target_stats"] = {k: round(float(v), 2) for k, v in ts.items()}

# ── Feature Engineering ────────────────────────────────────────────────────────
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(radians, [lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = sin(dlat/2)**2 + cos(lat1)*cos(lat2)*sin(dlon/2)**2
    return R * 2 * atan2(sqrt(a), sqrt(1-a))

def engineer_features(df):
    df = df.copy()
    df["distance_km"] = df.apply(
        lambda r: haversine(r["Restaurant_latitude"], r["Restaurant_longitude"],
                            r["Delivery_location_latitude"], r["Delivery_location_longitude"]), axis=1)

    def pick_wait(row):
        try:
            t1 = pd.to_datetime(row["Time_Orderd"],       format="%H:%M:%S", errors="coerce")
            t2 = pd.to_datetime(row["Time_Order_picked"], format="%H:%M:%S", errors="coerce")
            if pd.isnull(t1) or pd.isnull(t2): return np.nan
            diff = (t2 - t1).seconds / 60
            return diff if diff >= 0 else np.nan
        except: return np.nan

    df["pickup_wait_min"] = df.apply(pick_wait, axis=1)
    df["order_hour"] = pd.to_datetime(df["Time_Orderd"], format="%H:%M:%S", errors="coerce").dt.hour
    df["order_dow"]  = pd.to_datetime(df["Order_Date"], dayfirst=True, errors="coerce").dt.day_of_week

    for col in ["Weatherconditions","Road_traffic_density","Type_of_order","Type_of_vehicle","Festival","City"]:
        df[col] = df[col].astype(str).str.replace("conditions ", "", regex=False).str.strip()

    for col in ["Delivery_person_Age","Delivery_person_Ratings","multiple_deliveries","Vehicle_condition"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df

train = engineer_features(train)
test  = engineer_features(test)

# ── EDA ────────────────────────────────────────────────────────────────────────
# Avg delivery time by category
results["avg_by_city"]    = train.groupby("City")["Time_taken(min)"].mean().round(2).to_dict()
results["avg_by_traffic"] = train.groupby("Road_traffic_density")["Time_taken(min)"].mean().round(2).to_dict()
results["avg_by_weather"] = train.groupby("Weatherconditions")["Time_taken(min)"].mean().round(2).to_dict()
results["avg_by_vehicle"] = train.groupby("Type_of_vehicle")["Time_taken(min)"].mean().round(2).to_dict()
results["avg_by_order"]   = train.groupby("Type_of_order")["Time_taken(min)"].mean().round(2).to_dict()
results["avg_by_festival"]= train.groupby("Festival")["Time_taken(min)"].mean().round(2).to_dict()

# Distribution histogram buckets
hist_vals = train["Time_taken(min)"].dropna()
counts, edges = np.histogram(hist_vals, bins=15)
results["time_distribution"] = {
    "labels": [f"{int(edges[i])}-{int(edges[i+1])}" for i in range(len(counts))],
    "counts": counts.tolist()
}

# Distance vs time (sampled)
sample = train[["distance_km","Time_taken(min)"]].dropna().sample(500, random_state=42)
results["distance_scatter"] = {
    "x": sample["distance_km"].round(2).tolist(),
    "y": sample["Time_taken(min)"].tolist()
}

# Correlation of numerics with target
num_cols = ["Delivery_person_Age","Delivery_person_Ratings","distance_km",
            "pickup_wait_min","order_hour","Vehicle_condition","multiple_deliveries"]
corr = train[num_cols + ["Time_taken(min)"]].corr()["Time_taken(min)"].drop("Time_taken(min)")
results["correlations"] = {k: round(float(v), 3) for k, v in corr.items()}

# ── Model ──────────────────────────────────────────────────────────────────────
features = ["Delivery_person_Age","Delivery_person_Ratings","distance_km",
            "pickup_wait_min","order_hour","order_dow","Vehicle_condition",
            "multiple_deliveries","Weatherconditions","Road_traffic_density",
            "Type_of_order","Type_of_vehicle","Festival","City"]
target = "Time_taken(min)"

X_train = train[features].copy()
y_train = train[target].copy()
X_test  = test[features].copy()

cat_cols = ["Weatherconditions","Road_traffic_density","Type_of_order","Type_of_vehicle","Festival","City"]
X_train = pd.get_dummies(X_train, columns=cat_cols)
X_test  = pd.get_dummies(X_test,  columns=cat_cols)
X_test  = X_test.reindex(columns=X_train.columns, fill_value=0)

X_train = X_train.fillna(X_train.median(numeric_only=True))
X_test  = X_test.fillna(X_train.median(numeric_only=True))
y_train = y_train.fillna(y_train.median())

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score

model = RandomForestRegressor(n_estimators=200, max_depth=15, random_state=42, n_jobs=-1)
scores = cross_val_score(model, X_train, y_train, cv=5, scoring="neg_mean_absolute_error", n_jobs=-1)
mae_mean = round(float(-scores.mean()), 2)
mae_std  = round(float(scores.std()), 2)
results["model_mae"]     = mae_mean
results["model_mae_std"] = mae_std

model.fit(X_train, y_train)

feat_imp = pd.Series(model.feature_importances_, index=X_train.columns)
top10 = feat_imp.sort_values(ascending=False).head(10)
results["feature_importance"] = {k: round(float(v), 4) for k, v in top10.items()}

# ── Predictions ────────────────────────────────────────────────────────────────
predictions = model.predict(X_test)
submission = pd.DataFrame({"ID": test["ID"], "Time_taken (min)": predictions})
submission.to_csv("archive/submission.csv", index=False)

results["prediction_stats"] = {
    "count": int(len(predictions)),
    "min":   round(float(predictions.min()), 2),
    "max":   round(float(predictions.max()), 2),
    "mean":  round(float(predictions.mean()), 2),
    "std":   round(float(predictions.std()), 2)
}

# ── Save results JSON ──────────────────────────────────────────────────────────
with open("archive/analysis_results.json", "w") as f:
    json.dump(results, f, indent=2)

print("SUCCESS: analysis_results.json and submission.csv saved.")
print(f"Model MAE: {mae_mean} ± {mae_std} minutes")
print(f"Predictions: {len(predictions)} rows | Mean: {predictions.mean():.2f} min")
