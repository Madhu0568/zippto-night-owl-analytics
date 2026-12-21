"""Programmatically build and execute notebooks/zippto_analysis.ipynb."""

from __future__ import annotations

import nbformat as nbf

from src.config import NOTEBOOKS_DIR


def build_and_execute() -> None:
    nb = nbf.v4.new_notebook()
    cells = []

    cells.append(nbf.v4.new_markdown_cell(
        "# Zippto Night Owl — End-to-End Data Analytics & BI Notebook\n\n"
        "Complete reproducible analysis covering:\n"
        "1. Dataset inspection & audited cleaning summary\n"
        "2. Official SQLite queries for all 12 business questions (`sql/business_metrics.sql`)\n"
        "3. Unit economics, store-night spine allocation, breakeven & CFO scenarios\n"
        "4. User-level free-delivery experimentation (randomization, bootstrap CIs, novelty decay)\n"
        "5. Customer repeat, cohort retention & Bonus A cross-time analysis\n"
        "6. Bonus B: 4-week night demand forecast with backtest & prediction intervals"
    ))

    cells.append(nbf.v4.new_code_cell(
        "import json, sqlite3, sys\n"
        "from pathlib import Path\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import matplotlib.pyplot as plt\n\n"
        "ROOT = Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()\n"
        "if str(ROOT) not in sys.path:\n"
        "    sys.path.insert(0, str(ROOT))\n\n"
        "OUT = ROOT / 'outputs'\n"
        "DASH = ROOT / 'data' / 'processed' / 'dashboard'\n"
        "DB = ROOT / 'data' / 'processed' / 'zippto.db'\n"
        "pd.set_option('display.max_columns', 40)\n"
        "pd.set_option('display.max_colwidth', 140)\n"
        "print('Project root:', ROOT)"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 1. Data Quality & Cleaning Audit Log"))
    cells.append(nbf.v4.new_code_cell(
        "cleaning_log = pd.read_csv(OUT / 'cleaning_log.csv')\n"
        "display(cleaning_log[['step_order','issue','rows_before','rows_affected','rows_after','action']])\n\n"
        "city_audit = pd.read_csv(OUT / 'city_spelling_audit.csv')\n"
        "display(city_audit)\n\n"
        "with open(OUT / 'cleaning_summary.json') as f:\n"
        "    cl_sum = json.load(f)\n"
        "print('Exact full-row duplicates:', cl_sum['exact_full_row_duplicates'])\n"
        "print('Hidden cross-format duplicates:', cl_sum['hidden_cross_format_duplicates'])\n"
        "print('Total duplicates removed:', cl_sum['total_duplicate_order_id_rows_removed'])\n"
        "print('Refunds flipped if refund timestamp used:', cl_sum['refund_night_day_mismatch_if_ref_ts_used'])"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 2. All 12 Business Questions (Executed Against SQLite)"))
    cells.append(nbf.v4.new_code_cell(
        "ans_df = pd.read_csv(OUT / 'answer_table.csv')\n"
        "display(ans_df[['question_id', 'question', 'answer']])"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 3. Unit Economics, Breakeven & CFO Scenarios"))
    cells.append(nbf.v4.new_code_cell(
        "with open(OUT / 'unit_economics_summary.json') as f:\n"
        "    ue = json.load(f)\n\n"
        "print('Breakeven metrics:')\n"
        "display(pd.DataFrame([ue['breakeven']]))\n\n"
        "print('City-level night profitability:')\n"
        "city_ue = pd.DataFrame(ue['by_city_night'])\n"
        "display(city_ue[['city_clean','orders','orders_per_store_night','aov','cm_per_order','contribution_margin','est_cm_per_order_ctrl_x2_vol']])\n\n"
        "print('Store-level night profitability (only SBEN01 positive):')\n"
        "display(pd.read_csv(OUT / 'unit_economics_store_night.csv')[['city_clean','store_id','orders','orders_per_night','contribution_margin','cm_per_order']])\n\n"
        "print('CFO Strategic Scenarios:')\n"
        "display(pd.DataFrame(ue['cfo_scenarios']))"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 4. Free-Delivery Experiment (User-Level ITT & Novelty Decay)"))
    cells.append(nbf.v4.new_code_cell(
        "with open(OUT / 'experiment_summary.json') as f:\n"
        "    exp = json.load(f)\n\n"
        "print('SRM pass:', exp['randomization_balance']['srm_pass'], 'p =', exp['randomization_balance']['srm_p_value'])\n"
        "print('Conversion:', exp['conversion'])\n"
        "print('Orders / user:', exp['orders_per_assigned_user'])\n"
        "print('Var CM / user:', exp['var_cm_per_assigned_user'])\n"
        "print('Novelty trend:', exp['novelty_trend'])\n\n"
        "wk = pd.read_csv(OUT / 'experiment_weekly_novelty.csv')\n"
        "display(wk[['week','free_delivery_orders','control_orders','free_delivery_orders_per_user','control_orders_per_user','rel_lift_pct','p_value','significant_5pct']])\n\n"
        "fig, ax = plt.subplots(figsize=(8, 3.6))\n"
        "ax.bar(wk['week'], wk['rel_lift_pct'], color=['#0D9488' if p < 0.05 else '#94A3B8' for p in wk['p_value']])\n"
        "ax.axhline(0, color='#0F172A', lw=1)\n"
        "ax.set_title('Weekly Free-Delivery Lift (%) — Novelty Decay')\n"
        "ax.set_xlabel('Study Week'); ax.set_ylabel('Lift vs Control (%)')\n"
        "plt.show()"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 5. Customer Behaviour, Repeat & Cross-Time Analysis (Bonus A)"))
    cells.append(nbf.v4.new_code_cell(
        "with open(OUT / 'customer_behaviour_summary.json') as f:\n"
        "    cust = json.load(f)\n"
        "print('Night repeat rate (%):', round(cust['night_repeat_rate_pct'], 2))\n"
        "print('Cross-time daytime order comparison:')\n"
        "display(pd.DataFrame([cust['cross_time']]))\n"
        "print('Night cohort retention (%):')\n"
        "display(pd.read_csv(OUT / 'night_cohort_retention.csv', index_col=0).round(1))"
    ))

    cells.append(nbf.v4.new_markdown_cell("## 6. Four-Week Night Demand Forecast (Bonus B)"))
    cells.append(nbf.v4.new_code_cell(
        "with open(OUT / 'forecast_summary.json') as f:\n"
        "    fc = json.load(f)\n"
        "print('Selected model:', fc['selected_model'])\n"
        "display(pd.DataFrame(fc['backtest_metrics']).T)\n"
        "display(pd.DataFrame(fc['weekly_forecast']))\n\n"
        "fdf = pd.read_csv(OUT / 'forecast_4w.csv')\n"
        "hist = fdf[fdf['series_type'] == 'actual']\n"
        "fcast = fdf[fdf['series_type'] == 'forecast']\n"
        "fig, ax = plt.subplots(figsize=(9, 3.6))\n"
        "ax.plot(pd.to_datetime(hist['date_ist']), hist['actual_orders'], label='Actual', color='#0F172A')\n"
        "fd_dt = pd.to_datetime(fcast['date_ist'])\n"
        "ax.fill_between(fd_dt, fcast['ci95_low'], fcast['ci95_high'], color='#0D9488', alpha=0.15, label='95% CI')\n"
        "ax.plot(fd_dt, fcast['forecast_orders'], label='Forecast', color='#0D9488', lw=2)\n"
        "ax.plot(fd_dt, fcast['ctrl_forecast_orders'], '--', label='Control-only scaled', color='#D97706')\n"
        "ax.set_title('4-Week Night Demand Forecast (Weeks 17-20)')\n"
        "ax.legend(); plt.xticks(rotation=25); plt.tight_layout(); plt.show()"
    ))

    nb["cells"] = cells
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }

    out_path = NOTEBOOKS_DIR / "zippto_analysis.ipynb"
    # Verify every code cell runs cleanly in-process (avoids ZMQ socket blocking in restricted environments)
    import io, contextlib, base64
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ns = {"__name__": "__main__", "display": lambda obj: print(obj.to_string() if hasattr(obj, "to_string") else obj)}
    exec_count = 0
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            exec_count += 1
            buf = io.StringIO()
            plt.close("all")
            with contextlib.redirect_stdout(buf):
                exec(compile(cell["source"], f"<cell_{exec_count}>", "exec"), ns)
            cell["execution_count"] = exec_count
            outputs = []
            txt = buf.getvalue()
            if txt.strip():
                outputs.append(nbf.v4.new_output("stream", name="stdout", text=txt))
            for fignum in plt.get_fignums():
                fig = plt.figure(fignum)
                img_buf = io.BytesIO()
                fig.savefig(img_buf, format="png", dpi=130, bbox_inches="tight")
                img_b64 = base64.b64encode(img_buf.getvalue()).decode("ascii")
                outputs.append(nbf.v4.new_output("display_data", data={"image/png": img_b64}))
            plt.close("all")
            cell["outputs"] = outputs
    nbf.write(nb, out_path)
    print(f"Executed ({exec_count} code cells) & saved notebook: {out_path}")


if __name__ == "__main__":
    build_and_execute()
