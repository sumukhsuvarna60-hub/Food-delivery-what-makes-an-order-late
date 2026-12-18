import pandas as pd
import numpy as np
import json

train = pd.read_csv("archive/train.csv")
test  = pd.read_csv("archive/test.csv")

train.columns = train.columns.str.strip()
test.columns  = test.columns.str.strip()

report = {}

# ── 1. SHAPE ──────────────────────────────────────────────────────────────────
report["train_shape_before"] = {"rows": int(train.shape[0]), "cols": int(train.shape[1])}
report["test_shape_before"]  = {"rows": int(test.shape[0]),  "cols": int(test.shape[1])}

# ── 2. COLUMN NAME ISSUES ─────────────────────────────────────────────────────
raw_cols = pd.read_csv("archive/train.csv", nrows=0).columns.tolist()
stripped = [c.strip() for c in raw_cols]
col_whitespace = {raw: stripped[i] for i, raw in enumerate(raw_cols) if raw != stripped[i]}
report["col_whitespace"] = col_whitespace

# ── 3. MISSING VALUES ─────────────────────────────────────────────────────────
missing_train = {c: int(v) for c, v in train.isnull().sum().items() if v > 0}
missing_test  = {c: int(v) for c, v in test.isnull().sum().items()  if v > 0}
report["missing_train"] = missing_train
report["missing_test"]  = missing_test

# ── 4. DUPLICATES ─────────────────────────────────────────────────────────────
report["train_duplicates"] = int(train.duplicated().sum())
report["test_duplicates"]  = int(test.duplicated().sum())

# ── 5. TARGET COLUMN FORMAT ───────────────────────────────────────────────────
sample_target = train["Time_taken(min)"].head(5).tolist()
report["target_raw_samples"] = sample_target
# Check if it contains the "(min)" prefix text embedded
target_str_check = train["Time_taken(min)"].astype(str).head(10).tolist()
report["target_str_samples"] = target_str_check

# Clean target
train["Time_taken(min)"] = train["Time_taken(min)"].astype(str).str.extract(r'(\d+)').astype(float)
report["target_after_samples"] = train["Time_taken(min)"].head(5).tolist()

# ── 6. WHITESPACE IN STRING COLS ─────────────────────────────────────────────
str_cols = train.select_dtypes(include="object").columns.tolist()
ws_issues = {}
for col in str_cols:
    n_dirty = train[col].astype(str).apply(lambda x: x != x.strip()).sum()
    if n_dirty > 0:
        ws_issues[col] = int(n_dirty)
report["whitespace_issues_train"] = ws_issues

# ── 7. "NaN" strings (not real NaN) ──────────────────────────────────────────
nan_strings = {}
for col in str_cols:
    n = train[col].astype(str).str.strip().isin(["nan","NaN","NULL","null","","N/A","n/a"]).sum()
    if n > 0:
        nan_strings[col] = int(n)
report["nan_strings_train"] = nan_strings

# ── 8. INVALID NUMERIC VALUES ─────────────────────────────────────────────────
num_issues = {}
for col in ["Delivery_person_Age","Delivery_person_Ratings","Vehicle_condition","multiple_deliveries"]:
    n_invalid = pd.to_numeric(train[col], errors="coerce").isnull().sum()
    if n_invalid > 0:
        num_issues[col] = int(n_invalid)
report["numeric_coerce_issues"] = num_issues

# ── 9. OUT OF RANGE ───────────────────────────────────────────────────────────
age_col   = pd.to_numeric(train["Delivery_person_Age"], errors="coerce")
rating_col= pd.to_numeric(train["Delivery_person_Ratings"], errors="coerce")
report["age_range"]    = {"min": float(age_col.min()), "max": float(age_col.max())}
report["rating_range"] = {"min": float(rating_col.min()), "max": float(rating_col.max())}
report["age_outliers_below_18"]  = int((age_col < 18).sum())
report["rating_above_5"]         = int((rating_col > 5).sum())

# ── 10. COORDINATE RANGE CHECK ────────────────────────────────────────────────
for col in ["Restaurant_latitude","Restaurant_longitude","Delivery_location_latitude","Delivery_location_longitude"]:
    vals = pd.to_numeric(train[col], errors="coerce")
    report[f"{col}_range"] = {"min": round(float(vals.min()),4), "max": round(float(vals.max()),4), "nulls": int(vals.isnull().sum())}

# ── 11. CATEGORICAL VALUE CHECKS ─────────────────────────────────────────────
for col in ["Weatherconditions","Road_traffic_density","Type_of_order","Type_of_vehicle","Festival","City"]:
    unique_vals = train[col].astype(str).str.strip().str.replace("conditions ","",regex=False).unique().tolist()
    report[f"unique_{col}"] = sorted([v for v in unique_vals if v not in ["nan","NaN"]])

# ── 12. DATE / TIME FORMAT CHECK ─────────────────────────────────────────────
dates_bad = pd.to_datetime(train["Order_Date"], dayfirst=True, errors="coerce").isnull().sum()
time_ord_bad = pd.to_datetime(train["Time_Orderd"], format="%H:%M:%S", errors="coerce").isnull().sum()
time_pick_bad = pd.to_datetime(train["Time_Order_picked"], format="%H:%M:%S", errors="coerce").isnull().sum()
report["bad_dates"]      = int(dates_bad)
report["bad_time_orderd"]= int(time_ord_bad)
report["bad_time_picked"]= int(time_pick_bad)

# ── 13. FINAL CLEAN SHAPE ────────────────────────────────────────────────────
# After cleaning: drop rows where target is null
before_drop = len(train)
train_clean = train.dropna(subset=["Time_taken(min)"])
after_drop = len(train_clean)
report["rows_dropped_null_target"] = int(before_drop - after_drop)
report["train_shape_after"] = {"rows": int(train_clean.shape[0]), "cols": int(train_clean.shape[1])}

with open("archive/cleaning_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("Cleaning report saved.")
print(json.dumps(report, indent=2))
