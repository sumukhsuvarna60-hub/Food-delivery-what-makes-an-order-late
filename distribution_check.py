import pandas as pd
import numpy as np
import json

train = pd.read_csv("archive/train.csv")
train.columns = train.columns.str.strip()
train["Time_taken(min)"] = train["Time_taken(min)"].astype(str).str.extract(r'(\d+)').astype(float)

num_cols = {
    "Delivery_person_Age": "Delivery Person Age",
    "Delivery_person_Ratings": "Rider Ratings",
    "Vehicle_condition": "Vehicle Condition",
    "multiple_deliveries": "Multiple Deliveries",
    "Time_taken(min)": "Time Taken (min)"
}

cat_cols = {
    "Weatherconditions": "Weather",
    "Road_traffic_density": "Traffic Density",
    "Type_of_order": "Order Type",
    "Type_of_vehicle": "Vehicle Type",
    "Festival": "Festival",
    "City": "City"
}

results = {}

for col, label in num_cols.items():
    s = pd.to_numeric(train[col].astype(str).str.strip(), errors="coerce").dropna()
    # histogram: 10 bins
    counts, edges = np.histogram(s, bins=10)
    # boxplot stats
    q1, med, q3 = float(np.percentile(s,25)), float(np.median(s)), float(np.percentile(s,75))
    iqr = q3 - q1
    lo_fence = q1 - 1.5*iqr
    hi_fence = q3 + 1.5*iqr
    outliers_low  = int((s < lo_fence).sum())
    outliers_high = int((s > hi_fence).sum())
    # skewness
    skew = float(s.skew())
    skew_label = "Right-skewed" if skew > 0.5 else ("Left-skewed" if skew < -0.5 else "Approximately normal")
    results[col] = {
        "label": label,
        "count": int(len(s)),
        "min": round(float(s.min()),2),
        "max": round(float(s.max()),2),
        "mean": round(float(s.mean()),2),
        "median": round(float(s.median()),2),
        "std": round(float(s.std()),2),
        "q1": round(q1,2), "q3": round(q3,2),
        "iqr": round(iqr,2),
        "lo_fence": round(lo_fence,2),
        "hi_fence": round(hi_fence,2),
        "outliers_low": outliers_low,
        "outliers_high": outliers_high,
        "skew": round(skew,3),
        "skew_label": skew_label,
        "hist_counts": counts.tolist(),
        "hist_edges": [round(float(e),2) for e in edges]
    }

# categorical value counts
cat_results = {}
for col, label in cat_cols.items():
    s = train[col].astype(str).str.strip().str.replace("conditions ","",regex=False)
    vc = s.value_counts()
    cat_results[col] = {
        "label": label,
        "values": vc.index.tolist(),
        "counts": vc.values.tolist(),
        "pct": [round(v/len(s)*100,1) for v in vc.values.tolist()]
    }

output = {"numerical": results, "categorical": cat_results}
with open("archive/distribution_data.json","w") as f:
    json.dump(output, f, indent=2)

print("Done.")
for col, d in results.items():
    print(f"\n{col}: mean={d['mean']}, median={d['median']}, std={d['std']}, skew={d['skew']} ({d['skew_label']})")
    print(f"  Q1={d['q1']}, Q3={d['q3']}, IQR={d['iqr']}, outliers_high={d['outliers_high']}, outliers_low={d['outliers_low']}")
    print(f"  hist_edges: {d['hist_edges']}")
    print(f"  hist_counts: {d['hist_counts']}")
