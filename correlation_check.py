import pandas as pd
import numpy as np
import json

train = pd.read_csv("archive/train.csv")
train.columns = train.columns.str.strip()

# Clean
train["Time_taken(min)"] = train["Time_taken(min)"].astype(str).str.extract(r'(\d+)').astype(float)
for col in train.select_dtypes(include="object").columns:
    train[col] = train[col].astype(str).str.strip()
train["Weatherconditions"] = train["Weatherconditions"].str.replace("conditions ", "", regex=False).str.strip()

num_cols = ["Delivery_person_Age","Delivery_person_Ratings","Vehicle_condition",
            "multiple_deliveries","Time_taken(min)"]

for col in num_cols:
    train[col] = pd.to_numeric(train[col].astype(str).str.strip(), errors="coerce")

result = {}

# 1. Full numeric correlation matrix
corr_matrix = train[num_cols].corr().round(3)
result["corr_matrix"] = {
    "cols": num_cols,
    "values": corr_matrix.values.tolist()
}

# 2. Pearson r of every numeric col vs target
target = "Time_taken(min)"
r_vs_target = {}
for col in num_cols:
    if col != target:
        r = train[[col, target]].dropna().corr().iloc[0,1]
        r_vs_target[col] = round(float(r), 4)
result["r_vs_target"] = r_vs_target

# 3. Avg time taken by each categorical column value
cat_cols = ["Weatherconditions","Road_traffic_density","Type_of_order",
            "Type_of_vehicle","Festival","City"]
cat_corr = {}
for col in cat_cols:
    grp = train.groupby(col)[target].agg(["mean","std","count"]).round(2)
    cat_corr[col] = {
        "values": grp.index.tolist(),
        "mean": grp["mean"].tolist(),
        "std":  grp["std"].tolist(),
        "count":grp["count"].astype(int).tolist()
    }
result["cat_vs_target"] = cat_corr

# 4. Cross-numeric scatter sample data (for key pairs)
pairs = [
    ("Delivery_person_Ratings", "Time_taken(min)"),
    ("Delivery_person_Age",     "Time_taken(min)"),
    ("multiple_deliveries",     "Time_taken(min)"),
    ("Vehicle_condition",       "Time_taken(min)"),
]
scatter_data = {}
for c1, c2 in pairs:
    df2 = train[[c1,c2]].dropna().sample(min(600,len(train)), random_state=42)
    scatter_data[f"{c1}_vs_{c2}"] = {
        "x": df2[c1].round(2).tolist(),
        "y": df2[c2].tolist()
    }
result["scatter"] = scatter_data

# 5. Spearman rank correlations (robust to non-linearity)
spear = {}
for col in num_cols:
    if col != target:
        s = train[[col, target]].dropna()
        r_sp = s[col].rank().corr(s[target].rank())
        spear[col] = round(float(r_sp), 4)
result["spearman_vs_target"] = spear

# 6. Cat-cat: Avg time by traffic × city
pivot_traffic_city = train.groupby(["City","Road_traffic_density"])[target].mean().round(2).unstack(fill_value=0)
result["pivot_traffic_city"] = {
    "cities": pivot_traffic_city.index.tolist(),
    "traffic_levels": pivot_traffic_city.columns.tolist(),
    "values": pivot_traffic_city.values.tolist()
}

# 7. Festival × city
pivot_fest_city = train.groupby(["City","Festival"])[target].mean().round(2).unstack(fill_value=0)
result["pivot_festival_city"] = {
    "cities": pivot_fest_city.index.tolist(),
    "festivals": pivot_fest_city.columns.tolist(),
    "values": pivot_fest_city.values.tolist()
}

with open("archive/correlation_data.json","w") as f:
    json.dump(result, f, indent=2)

print("Done.")
print("\n=== Pearson r vs Time_taken ===")
for k,v in r_vs_target.items(): print(f"  {k}: {v}")
print("\n=== Spearman r vs Time_taken ===")
for k,v in spear.items(): print(f"  {k}: {v}")
print("\n=== Correlation Matrix ===")
print(corr_matrix.to_string())
print("\n=== Avg Time by Category ===")
for col, data in cat_corr.items():
    print(f"\n{col}:")
    for v,m in zip(data['values'],data['mean']): print(f"  {v}: {m}")
print("\n=== Pivot Traffic × City ===")
print(pivot_traffic_city.to_string())
print("\n=== Pivot Festival × City ===")
print(pivot_fest_city.to_string())
