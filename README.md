# 🍕 Food Delivery Time Analytics — P36

> **Research Question:** How do traffic, weather, distance and the rider affect delivery time?

<br>

## 📌 Project Overview

An end-to-end data analytics project on a real-world food delivery dataset from India. The project covers the complete data science workflow — from raw data loading and cleaning through statistical testing, correlation analysis, machine learning, and an interactive web dashboard with an AI-powered Q&A assistant.

| Detail | Value |
|--------|-------|
| **Student** | Sumukh Rajendra Suvarna |
| **Roll No.** | 26250204 |
| **Branch** | MCA — 1st Year |
| **College** | St. Aloysius |
| **Date** | 19 / 12 / 2026 |
| **Dataset** | [Food Delivery Dataset (India) — Kaggle](https://www.kaggle.com/datasets/gauravmalik26/food-delivery-dataset) |
| **Licence** | CC0 Public Domain |

<br>

## 🗂️ Repository Structure

```
IBM data/
│
├── 📄 report.html              # Interactive HTML dashboard (open in browser — no server needed)
├── 📄 app.py                   # Streamlit multi-page web app (8 pages + ETA predictor)
├── 📄 analyze.py               # Core analysis script: cleaning → EDA → ML model → JSON output
├── 📄 cleaning_check.py        # Standalone data cleaning audit script
├── 📄 correlation_check.py     # Standalone correlation analysis script
├── 📄 distribution_check.py    # Standalone distribution analysis script
│
├── 📄 requirements.txt         # Python dependencies
├── 📄 README.md                # This file
│
└── 📁 archive/
    ├── train.csv               # Training data  — 45,593 rows × 20 columns
    ├── test.csv                # Test data      — 11,399 rows × 19 columns
    ├── submission.csv          # Model predictions on test set
    ├── analysis_results.json   # Pre-computed EDA + model stats (used by report.html & app.py)
    ├── cleaning_report.json    # Detailed cleaning audit log
    ├── correlation_data.json   # Pearson / Spearman / categorical correlation data
    └── distribution_data.json  # Per-column distribution statistics
```

<br>

## 📊 Dataset

| Property | Value |
|----------|-------|
| Source | Kaggle — gauravmalik26/food-delivery-dataset |
| Coverage | India — Urban, Metropolitan, Semi-Urban cities |
| Period | March – April 2022 |
| Train rows | 45,593 |
| Test rows | 11,399 |
| Columns | 20 (train) / 19 (test, no target) |
| **Target** | `Time_taken(min)` — actual delivery time in minutes |

**One row = one food delivery order** (a single trip from restaurant to customer).

<br>

## 🛠️ Setup & Run

### Prerequisites
- Python 3.9 or later
- pip

### Install dependencies
```bash
pip install -r requirements.txt
```

### Run the analysis (generates JSON data files)
```bash
python analyze.py
```

### Open the static HTML dashboard
```bash
# Simply open in any browser — no server needed
start report.html          # Windows
open report.html           # macOS
xdg-open report.html       # Linux
```

### Run the Streamlit app
```bash
streamlit run app.py
```
Then open **http://localhost:8501** in your browser.

<br>

## 🖥️ Dashboard — `report.html`

A fully self-contained, single-file interactive dashboard. No server or internet required (except for the AI chat feature).

| Section | Contents |
|---------|----------|
| **0 — About Data** | Dataset overview, searchable data table (10 rows), column dictionary |
| **1 — Data Cleaning** | 7 issues found and fixed, before/after comparisons, cleaning log |
| **2 — Distribution** | Histograms + box plots for every numeric column; value-count bars for every categorical |
| **3 — EDA** | Group average charts: traffic, weather, city, festival, vehicle type |
| **4 — Correlation** | Numeric heatmap, top pairs table, scatter plots, categorical group means |
| **5 — Model** | Random Forest feature importances, top-10 bar chart |
| **6 — Predictions** | Test-set prediction summary statistics |
| **8 — Insights** | 8 ranked business insights with numbers and recommendations |
| **9 — AI Analysis** | Live AI chat powered by Groq — ask anything about this project |

<br>

## 🖥️ Streamlit App — `app.py`

Multi-page interactive web app with **global sidebar filters** (City · Traffic · Weather · Festival).

| Page | Contents |
|------|----------|
| 🗂 Data Table | Searchable preview, column dictionary, research questions |
| 📋 Profile | Missing-value chart, column types, describe(), cleaning log |
| 📈 Distribution | Pick any column → histogram + box plot + skew + outlier count + group violin |
| 📐 Statistics | Group summaries, 95% CI, ANOVA / Welch t-test with p-values |
| 🔗 Correlation | Pearson & Spearman bar chart, interactive heatmap, scatter picker |
| 📊 Visualisation | 6 story charts (traffic heatmap, weather bar, festival impact, etc.) |
| 💡 Insights | 8 ranked insights + limitations + manager recommendations + CSV download |
| 🎯 ETA Predictor | 11-input form → rule-based ETA prediction + factor breakdown chart |

<br>

## 🔑 Top 5 Findings

| # | Insight | Number |
|---|---------|--------|
| 1 | **Festival days are drastically longer** | +19.5 min (+75%) — 45.5 vs 26.0 min |
| 2 | **Rider rating is the #1 predictor** | Pearson r = −0.34 · RF importance 21.6% |
| 3 | **Multiple simultaneous deliveries delay time** | r = +0.39 · RF importance 12.8% |
| 4 | **Semi-Urban is 2× slower than Urban** | 49.7 vs 23.0 min avg |
| 5 | **Traffic jam adds ~10 min over low traffic** | 31.2 vs 21.3 min · ANOVA p < 0.001 |

<br>

## 🧹 Data Cleaning Summary

| # | Problem | Fix | Rows Affected |
|---|---------|-----|---------------|
| 1 | Target column stored as `"(min) 24"` text | `str.extract(r'(\d+)')` → float | 45,593 |
| 2 | `"NaN"` strings hiding missing values | Replace with `np.nan` → impute (median / mode) | 7,515 |
| 3 | Leading / trailing whitespace in all string columns | `.str.strip()` on all object columns | 45,593 |
| 4 | `Weatherconditions` had `"conditions "` prefix | `.str.replace("conditions ", "")` | 45,593 |
| 5 | Ratings above 5.0 (data entry errors) | `.clip(upper=5.0)` | 53 |
| 6 | Rider ages below 18 (below legal minimum) | `.clip(lower=18)` | 38 |
| 7 | GPS near-zero coordinate anomalies | Rows retained; haversine distance clipped to 30 km | ~few |

**Result:** 0 rows dropped — all 45,593 training rows preserved.

<br>

## ⚙️ Feature Engineering

| Feature | Description |
|---------|-------------|
| `distance_km` | Haversine great-circle distance (restaurant → delivery GPS) |
| `pickup_wait_min` | Minutes between order placed and rider pickup |
| `order_hour` | Hour of day extracted from `Time_Orderd` |
| `order_dow` | Day of week from `Order_Date` |

<br>

## 🤖 Machine Learning Model

| Property | Value |
|----------|-------|
| Algorithm | Random Forest Regressor |
| Trees | 200 |
| Max depth | 15 |
| Validation | 5-fold cross-validation |
| **MAE** | **3.14 ± minutes** |

**Top feature importances:**

| Feature | Importance |
|---------|-----------|
| Delivery_person_Ratings | 21.6% |
| multiple_deliveries | 12.8% |
| distance_km | 12.3% |
| Road_traffic_density_Low | 11.8% |
| Delivery_person_Age | 9.2% |
| Weatherconditions_Sunny | 7.8% |
| Vehicle_condition | 7.3% |

<br>

## 🧪 Statistical Tests

| Test | Variables | Result |
|------|-----------|--------|
| One-way ANOVA | Traffic density levels vs delivery time | F >> 100, **p < 0.001** ✅ Significant |
| Welch t-test | Festival day vs Normal day | **p < 0.001**, effect = +19.5 min ✅ Significant |
| One-way ANOVA | City type vs delivery time | F >> 100, **p < 0.001** ✅ Significant |
| One-way ANOVA | Order type vs delivery time | p >> 0.05 ❌ **NOT significant** (≤ 0.3 min difference) |

<br>

## 🤖 AI Analysis Chat

Section 9 of the dashboard includes a live AI Q&A assistant powered by **Groq** (free tier).  
To use it:
1. Visit [console.groq.com/keys](https://console.groq.com/keys) → Sign up (free) → Create API Key
2. Paste your key (`gsk_...`) into the key field in the dashboard
3. Ask any question about the dataset, cleaning, model, or insights

The AI is pre-loaded with all project-specific data so answers are accurate and contextual.  
**Keys are never stored** — they only exist in-memory for the browser session.

<br>

## 📦 Dependencies

```
streamlit>=1.35.0
pandas>=2.0.0
numpy>=1.26.0
plotly>=5.20.0
scipy>=1.12.0
scikit-learn       # for analyze.py (Random Forest model)
```

Install all at once:
```bash
pip install -r requirements.txt
```

> **Note:** `scikit-learn` is only needed to re-run `analyze.py`. The dashboard (`report.html`) and Streamlit app (`app.py`) use the pre-computed JSON files and do **not** require sklearn.

<br>

## 📋 Manager Summary

> Festival days cause 75% longer deliveries (+19.5 min). Rider rating is the single strongest controllable factor — higher-rated riders consistently deliver faster. Traffic jams add ~10 minutes over free-flow roads. Order type has virtually no effect. A Random Forest model predicts delivery time within ±3.14 minutes on average.
>
> **Recommendation 1:** Implement a festival-day surge protocol — pre-assign 2× riders on known festival dates.  
> **Recommendation 2:** Route the highest-rated riders (≥ 4.8) first during peak hours — it's the highest-ROI lever available.

<br>

---

<div align="center">
  Made with ❤️ · St. Aloysius College · MCA 2026
</div>
