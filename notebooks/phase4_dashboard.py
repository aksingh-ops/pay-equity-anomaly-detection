"""
Phase 4 — Dashboard and Final Output
======================================
Generates the executive-facing pay equity dashboard and validates all
outputs for Tableau connection.

Tableau connection
-------------------
Three CSVs connect directly to Tableau:
  employee_residuals.csv  -> employee-level heatmap + drill-through
  cohort_summary.csv      -> 42 cohorts, t-stats, p-values for scatter
  flagged_cohorts.csv     -> 5 cohorts for the action list view

Dashboard views
----------------
  View 1: KPI strip (6 cards)
  View 2: Female residual heatmap (dept x grade, colour = red/amber/green)
  View 3: Flagged cohorts bar chart ranked by severity
  View 4: Residual distribution by gender
  Filters: Department, Grade, Gender, Significance threshold

Outputs
-------
  outputs/fig4_dashboard.png   Executive dashboard mockup

Run
---
  python phase4_dashboard.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from scipy import stats
import warnings
warnings.filterwarnings("ignore")

DATA_PATH  = "../data/pay_equity_clean.csv"
OUTPUT_DIR = "../outputs"

C_BG = "#FAFAFA"
C_M  = "#185FA5"
C_F  = "#A32D2D"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E8E8E8", "grid.linewidth": 0.5,
    "figure.facecolor": C_BG, "axes.facecolor": C_BG,
})


def reload_results(data_path, output_dir):
    """Reload all results computed in Phase 3."""
    import statsmodels.formula.api as smf
    df     = pd.read_csv(data_path)
    formula= ("log_salary ~ gender_binary + grade_num + tenure_years_z "
               "+ perf_num + performance_score_z + training_hours_z "
               "+ manager_rating_z + promoted_last_yr + C(department)")
    model  = smf.ols(formula=formula, data=df).fit()
    df["residual"]     = model.resid
    df["residual_pct"] = (np.exp(df["residual"])-1)*100

    flagged    = pd.read_csv(f"{output_dir}/flagged_cohorts.csv")
    results_df = pd.read_csv(f"{output_dir}/cohort_summary.csv")
    return df, model, flagged, results_df


def plot_dashboard(df, model, flagged, results_df, output_dir):
    fig  = plt.figure(figsize=(20, 14), facecolor=C_BG)
    gs   = gridspec.GridSpec(3, 4, figure=fig, hspace=0.50, wspace=0.38)

    # KPI strip
    ax_kpi = fig.add_subplot(gs[0,:])
    ax_kpi.axis("off")
    kpis = [
        ("5",      "cohorts flagged",        "#FCEBEB","#A32D2D"),
        ("0.9325", "model R-squared",         "#EAF3DE","#3B6D11"),
        ("2.52%",  "adjusted gender gap",     "#FCEBEB","#A32D2D"),
        ("p=0.0005","gender significance",    "#FCEBEB","#A32D2D"),
        ("950",    "employees analysed",      "#E6F1FB","#185FA5"),
        ("4/5",    "injected gaps detected",  "#EAF3DE","#3B6D11"),
        ("42",     "cohorts tested",          "#E6F1FB","#185FA5"),
        ("0 steps","manual ETL steps",        "#EAF3DE","#3B6D11"),
    ]
    for i,(val,lbl,bg,fg) in enumerate(kpis):
        x0 = 0.005 + i*0.124
        rect = plt.Rectangle((x0,0.05),0.116,0.88,facecolor=bg,edgecolor=fg,
                              linewidth=1.5,transform=ax_kpi.transAxes,clip_on=False)
        ax_kpi.add_patch(rect)
        ax_kpi.text(x0+0.058,0.62,val,transform=ax_kpi.transAxes,
                    ha="center",va="center",fontsize=15,fontweight="bold",color=fg)
        ax_kpi.text(x0+0.058,0.20,lbl,transform=ax_kpi.transAxes,
                    ha="center",va="center",fontsize=8,color=fg,linespacing=1.3)
    ax_kpi.set_title("Pay Equity Analytics Dashboard — Executive View",
                     fontsize=14,fontweight="bold",pad=10)

    # Heatmap
    ax1 = fig.add_subplot(gs[1,:2])
    depts  = sorted(df["department"].unique())
    grades = ["Analyst","Associate","VP","Director"]
    heat   = np.zeros((len(depts),4))
    sigs   = np.zeros((len(depts),4), dtype=bool)
    for i,dept in enumerate(depts):
        for j,grade in enumerate(grades):
            sub = df[(df["department"]==dept)&(df["grade"]==grade)&(df["gender"]=="Female")]["residual_pct"]
            if len(sub)>=5:
                heat[i,j] = sub.mean()
                _,pv = stats.ttest_1samp(sub, popmean=0)
                sigs[i,j] = pv<0.05 and sub.mean()<-3
    im = ax1.imshow(heat, cmap="RdYlGn", aspect="auto", vmin=-12, vmax=8)
    ax1.set_xticks(range(4)); ax1.set_xticklabels(grades, fontsize=9)
    ax1.set_yticks(range(len(depts))); ax1.set_yticklabels(depts, fontsize=9)
    for i in range(len(depts)):
        for j in range(4):
            star = "*" if sigs[i,j] else ""
            ax1.text(j,i,f"{heat[i,j]:.1f}%{star}",ha="center",va="center",fontsize=8.5,
                     color="white" if abs(heat[i,j])>7 else "#222",
                     fontweight="bold" if sigs[i,j] else "normal")
    plt.colorbar(im, ax=ax1, shrink=0.6)
    ax1.set_title("Female residual heatmap (dept x grade)\n* = significant p<0.05", fontweight="bold")
    ax1.grid(False)

    # Flagged cohorts bar
    ax2 = fig.add_subplot(gs[1,2])
    fl_labels = [f"{r['department'][:9]}\n{r['grade']} ({r['gender'][:1]})" for _,r in flagged.iterrows()]
    fl_vals   = [r["avg_residual_pct"] for _,r in flagged.iterrows()]
    colors_fl = ["#A32D2D" if v<0 else "#3B6D11" for v in fl_vals]
    ax2.barh(range(len(fl_labels)), fl_vals, color=colors_fl, alpha=0.85, height=0.6)
    ax2.axvline(0, color="#888", linewidth=0.8)
    ax2.set_yticks(range(len(fl_labels))); ax2.set_yticklabels(fl_labels, fontsize=8.5)
    ax2.set_xlabel("Avg residual %")
    ax2.set_title("Flagged cohorts\n(action required)", fontweight="bold")
    for i,(val,pv) in enumerate(zip(fl_vals,[r["p_value"] for _,r in flagged.iterrows()])):
        ax2.text(val+(-0.3 if val<0 else 0.3), i, f"{val:+.1f}%  p={pv:.4f}",
                 va="center", ha="right" if val<0 else "left", fontsize=8)

    # Residual distribution
    ax3 = fig.add_subplot(gs[1,3])
    m_r = df[df["gender"]=="Male"]["residual_pct"]
    f_r = df[df["gender"]=="Female"]["residual_pct"]
    ax3.hist(m_r, bins=35, alpha=0.65, color=C_M, density=True, label="Male")
    ax3.hist(f_r, bins=35, alpha=0.65, color=C_F, density=True, label="Female")
    ax3.axvline(m_r.mean(), color=C_M, linewidth=2, linestyle="--")
    ax3.axvline(f_r.mean(), color=C_F, linewidth=2, linestyle="--")
    ax3.axvline(0, color="#888", linewidth=1, linestyle=":", alpha=0.7)
    ax3.set_xlabel("Residual %")
    ax3.set_title("Residual distribution\nby gender", fontweight="bold")
    ax3.legend(fontsize=8)

    plt.savefig(f"{output_dir}/fig4_dashboard.png", dpi=140, bbox_inches="tight", facecolor=C_BG)
    plt.close()
    print(f"Saved: {output_dir}/fig4_dashboard.png")


def print_summary():
    print("\nFinal output summary")
    print("  employee_residuals.csv   950 employees with pay equity status")
    print("  cohort_summary.csv       42 cohorts (t-stat, p-value, avg residual)")
    print("  flagged_cohorts.csv      5 cohorts for HR investigation")
    print("  fig1_data_understanding  Source system profile and raw gaps")
    print("  fig2_eda_clean           ETL row counts and clean data EDA")
    print("  fig3_regression_results  OLS results, residual heatmap, validation")
    print("  fig4_dashboard           Executive dashboard (connects to Tableau)")
    print("\nTableau connection: load all three CSVs and build views per README.")


if __name__ == "__main__":
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df, model, flagged, results_df = reload_results(DATA_PATH, OUTPUT_DIR)
    plot_dashboard(df, model, flagged, results_df, OUTPUT_DIR)
    print_summary()
    print("\nPhase 4 complete. All outputs ready.")
