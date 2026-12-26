# 🦉 Zippto Night Owl — End-to-End Data Analytics & BI Project

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://zippto-night-owl-analytics-m9pnmx8gabmb9dhorng4ih.streamlit.app/)

**Is midnight-to-4 AM grocery delivery profitable, habit-forming, and improved by free delivery?**

This portfolio-grade analytics project evaluates 16 weeks (340,249 raw rows → **316,981 clean delivered orders**) across Bengaluru, Mumbai, Gurugram, and Hyderabad using Python, SQLite, SciPy/Statsmodels, Plotly, Streamlit, and ReportLab.

---

## Demo

**Live interactive demo:** [Open the Zippto Night Owl Dashboard](https://zippto-night-owl-analytics-m9pnmx8gabmb9dhorng4ih.streamlit.app/)

---

## Live Dashboard & Public Links

- **Live Dashboard:** [zippto-night-owl-analytics-m9pnmx8gabmb9dhorng4ih.streamlit.app](https://zippto-night-owl-analytics-m9pnmx8gabmb9dhorng4ih.streamlit.app/)
- **GitHub Repository:** [github.com/Madhu0568/zippto-night-owl-analytics](https://github.com/Madhu0568/zippto-night-owl-analytics)
- **Full Report (PDF):** [reports/zippto_final_report.pdf](https://raw.githubusercontent.com/Madhu0568/zippto-night-owl-analytics/main/reports/zippto_final_report.pdf)
- **1-Page CFO Memo (PDF):** [reports/cfo_memo.pdf](https://raw.githubusercontent.com/Madhu0568/zippto-night-owl-analytics/main/reports/cfo_memo.pdf)

---

## Executive Verdict: **MODIFY** (Do Not Expand Blindly, Do Not Stop Outright)

| Pillar | Finding | Key Evidence |
|---|---|---|
| **Profitability** | Currently **loss-making** | Night CM is **−₹21.52/order** (−₹6.32 L / 8 wks) vs **+₹97.17/order** day |
| **City Split** | Tier-1 clears breakeven at ₹25 fee | Bengaluru (45.0) & Mumbai (40.1 orders/store-night) beat 37.1 breakeven; Hyderabad (−₹52.14) & Gurugram (−₹50.65) bleed −₹5.29 L |
| **Customer Habit** | Strong repeat & SLA | **85.72%** night repeat rate; **80.31%** on-time delivery (vs 66.58% day) |
| **Free-Delivery Test** | **Novelty collapse** | Pooled +14.85% lift fades to **−0.03% by Week 16** while destroying ₹2.63 L in variable CM |

**Action Plan:** End blanket free delivery immediately → keep Bengaluru & Mumbai (4 stores each) → pilot consolidating Gurugram & Hyderabad from 4 stores to 2 night hubs → audit night refund drivers (2.72% vs 1.81% day).

---

## Project Architecture

```text
zippto-night-owl-analytics/
├── .streamlit/config.toml         # Custom BI theme
├── data/
│   ├── README.md                  # Data dictionary + download instructions
│   └── processed/dashboard/       # Compact Parquet cubes (for cloud deployment)
├── notebooks/
│   └── zippto_analysis.ipynb      # Fully executed end-to-end analysis notebook
├── sql/
│   ├── data_quality.sql           # Duplicate, UTC, test, city & refund audit SQL
│   ├── business_metrics.sql       # Exact SQLite queries for Q1–Q12
│   ├── unit_economics.sql         # Store-night spine, store/hour/week P&L SQL
│   └── experiment_analysis.sql    # User-level randomization, ITT & novelty SQL
├── src/
│   ├── config.py                  # Paths, constants & cost_sheet.json loader
│   ├── data_cleaning.py           # Auditable cleaning pipeline & SQLite builder
│   ├── analysis.py                # Q1–Q12 runner & cross-time behaviour (Bonus A)
│   ├── unit_economics.py          # CM breakdowns, breakeven & CFO scenarios
│   ├── experiment.py              # SRM, z-test, Welch t-test, bootstrap CIs, novelty
│   ├── forecasting.py             # 4-week night demand forecast (Bonus B)
│   ├── ask_data.py                # Safe natural-language query router (Bonus C)
│   ├── generate_reports.py        # Matplotlib figures + 1-page CFO memo + full PDF
│   └── build_notebook.py          # Programmatic notebook builder & executor
├── dashboard/
│   └── app.py                     # 7-page interactive Streamlit + Plotly dashboard
├── reports/
│   ├── figures/                   # High-res charts
│   ├── cfo_memo.pdf               # One-page executive CFO memorandum
│   └── zippto_final_report.pdf    # Full multi-page analytics report
├── outputs/
│   ├── answer_table.csv           # Official 12 questions, answers & SQL
│   ├── cleaning_log.csv           # Auditable transformation log
│   └── *.json / *.csv             # Structured analytical outputs
├── tests/
│   └── test_metrics.py            # Automated pytest verification suite
└── requirements.txt
```

## Key Visuals

![City Unit Economics](reports/figures/fig3_city_unit_economics.png)
![Experiment Novelty Decay](reports/figures/fig5_experiment_novelty.png)
![4-Week Demand Forecast](reports/figures/fig8_forecast_4w.png)

## Reproduce Locally

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download raw dataset into data/raw/
#    https://d2ufls9ug2ki79.cloudfront.net/uploaded/1797833337810-zippto_night_owl_v1.1.zip

# 3. Run full pipeline
python -m src.data_cleaning
python -m src.analysis
python -m src.unit_economics
python -m src.experiment
python -m src.forecasting
python -m src.generate_reports

# 4. Run automated validation tests
pytest tests/test_metrics.py -v

# 5. Launch interactive dashboard
streamlit run dashboard/app.py
```

## Key Documents

- **1-Page CFO Memo (PDF):** [reports/cfo_memo.pdf](reports/cfo_memo.pdf)
- **Full Project Report (PDF):** [reports/zippto_final_report.pdf](reports/zippto_final_report.pdf)
- **Executed Analysis Notebook:** [notebooks/zippto_analysis.ipynb](notebooks/zippto_analysis.ipynb)
- **SQL Query Suite:** [sql/business_metrics.sql](sql/business_metrics.sql) · [sql/data_quality.sql](sql/data_quality.sql) · [sql/unit_economics.sql](sql/unit_economics.sql) · [sql/experiment_analysis.sql](sql/experiment_analysis.sql)
- **Official 12-Question Answer Table:** [outputs/answer_table.csv](outputs/answer_table.csv)
- **Auditable Cleaning Log:** [outputs/cleaning_log.csv](outputs/cleaning_log.csv)

## Deployment Details (Streamlit Community Cloud)

This project is deployed live on **Streamlit Community Cloud** from the public repository:

- **Repository:** `Madhu0568/zippto-night-owl-analytics`
- **Branch:** `main`
- **Entry point:** `dashboard/app.py`
- **Python version:** `3.11` (no secrets or raw 37 MB CSV required)
- **Data source:** compact pre-aggregated Parquet cubes committed in `data/processed/dashboard/` (~3.6 MB total) and generated PDFs in `reports/`
- **Access:** public, no login required — [Open Live Dashboard](https://zippto-night-owl-analytics-m9pnmx8gabmb9dhorng4ih.streamlit.app/)

Any push to `main` on `Madhu0568/zippto-night-owl-analytics` automatically triggers a redeploy.
