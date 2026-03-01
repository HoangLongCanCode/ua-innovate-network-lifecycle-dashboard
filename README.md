# Network Lifecycle Intelligence Dashboard
**UA Innovate 2026 · Southern Company**

🔗 **[Live Dashboard](https://ua-innovate-network-lifecycle-dashboard-long-huynh.streamlit.app/)**

---

## What It Does

A 4-tab interactive dashboard that turns Cisco network inventory data into actionable lifecycle decisions — answering all 6 questions from the UA Innovate 2026 brief.

| Tab | Purpose |
|-----|---------|
| 📊 Network Overview | Live risk map, KPIs, device breakdown by affiliate and state |
| 🤖 ML Risk Intelligence | Random Forest risk predictions, budget optimizer, priority ranking |
| 🗺️ Strategic Planning | Overdue devices, EoL timeline, refresh priority map, site clustering, security exposure |
| 📋 Replacement Queue | Device queue, exception tracking, CSV export |

---

## Getting Started

### Requirements
```
streamlit
pandas
numpy
plotly
scikit-learn
joblib
openpyxl
```

Install with:
```bash
pip install -r requirements.txt
```

### Run Locally
```bash
streamlit run dashboard.py
```

Requires `master_devices.csv`, `master_devices_ml.csv`, and the `models/` folder in the same directory.

### Use Your Own Data
Drop any `.xlsx` network inventory file into the **Data Source** uploader in the sidebar. The dashboard will reload automatically on your data.

---

## ML Pipeline

To generate predictions for a new dataset:
```bash
python ml_pipeline.py
```
This trains a Random Forest classifier on devices with known lifecycle dates and predicts risk tiers for all Unknown devices, outputting `master_devices_ml.csv`.

---

## Project Structure

```
dashboard.py          ← Main Streamlit app
ml_pipeline.py        ← ML training + prediction pipeline
master_devices.csv    ← Cleaned base inventory
master_devices_ml.csv ← Inventory with ML predictions
models/
  risk_classifier.joblib
  label_encoders.joblib
  feature_cols.joblib
requirements.txt
```

---

*Built for UA Innovate 2026 · Southern Company Enterprise Network Lifecycle Management*
