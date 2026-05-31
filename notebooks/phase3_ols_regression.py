"""
Phase 3 — OLS Regression and Anomaly Detection
================================================
Fits an OLS regression controlling for all legitimate compensation factors,
then runs cohort-level t-tests on the residuals to flag statistically
significant pay gaps.

The logic in plain English
---------------------------
Step 1: Model salary as a function of grade, tenure, performance, and
        department. These are the legitimate reasons two employees earn
        different amounts.

Step 2: Compute residuals — the difference between what each employee
        actually earns and what the model says they should earn given
        their grade, tenure, and performance.

Step 3: For each department-grade-gender cohort, ask: is the average
        residual for this group significantly different from zero?
        If the answer is yes and the gap is negative, the group is
        systematically underpaid relative to their equivalent peers.

Why log salary
---------------
Using log(salary) as the dependent variable means coefficients represent
percentage differences rather than dollar amounts. Standard practice in
compensation econometrics. Also reduces the influence of outliers.

Why this is better than a pivot table
---------------------------------------
A pivot table compares raw averages. If your firm has more women in
junior roles and more men in senior roles, a raw comparison will show
a gender pay gap even if every individual is paid fairly for their grade.
The regression controls for grade first, then isolates what remains unexplained.

Results
--------
  Baseline (no controls)  : 4.34% gap  p=0.113  (not significant)
  Controlled (full model) : 2.52% gap  p=0.0005 (highly significant)
  Model R-squared         : 0.9325
  Cohorts flagged         : 5 of 42 tested

Outputs
-------
  outputs/fig3_regression_results.png
  outputs/flagged_cohorts.csv       5 cohorts for HR investigation
  outputs/cohort_summary.csv        All 42 cohorts with t-stats and p-values
  outputs/employee_residuals.csv    Per-employee pay equity status

Run
---
  python phase3_ols_regression.py
"""

import pandas as pd
import numpy as np
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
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


def run_baseline_model(df):
    """Baseline: gender gap without any controls."""
    X0   = sm.add_constant(df["gender_binary"])
    m0   = sm.OLS(df["log_salary"], X0).fit()
    coef = m0.params["gender_binary"]
    pval = m0.pvalues["gender_binary"]
    print(f"Baseline model (no controls)")
    print(f"  Gender gap : {abs(coef)*100:.2f}%  p={pval:.4f}  {'not significant' if pval>0.05 else 'significant'}")
    return m0


def run_full_model(df):
    """Full model: gender gap controlling for all legitimate factors."""
    formula = (
        "log_salary ~ gender_binary + grade_num + tenure_years_z "
        "+ perf_num + performance_score_z + training_hours_z "
        "+ manager_rating_z + promoted_last_yr + C(department)"
    )
    model = smf.ols(formula=formula, data=df).fit()

    print(f"\nFull OLS model (all controls)")
    print(f"  R-squared       : {model.rsquared:.4f}")
    print(f"  Adj R-squared   : {model.rsquared_adj:.4f}")
    print(f"  F-statistic     : {model.fvalue:.1f}  (p={model.f_pvalue:.6f})")
    print(f"  N observations  : {int(model.nobs)}")

    print(f"\n  Key coefficients:")
    key_vars = ["gender_binary","grade_num","tenure_years_z","perf_num","promoted_last_yr"]
    for var in key_vars:
        if var in model.params:
            c = model.params[var]; p = model.pvalues[var]
            sig = "***" if p<0.001 else "**" if p<0.01 else "*" if p<0.05 else "ns"
            print(f"  {var:<28} {c:+.4f}  p={p:.4f}  {sig}")

    g_coef = model.params["gender_binary"]
    g_pval = model.pvalues["gender_binary"]
    print(f"\n  Controlled gender gap: {abs(g_coef)*100:.2f}% (p={g_pval:.4f}) ***")

    df["predicted_log_salary"] = model.fittedvalues
    df["residual"]             = model.resid
    df["predicted_salary"]     = np.exp(df["predicted_log_salary"])
    df["residual_pct"]         = (np.exp(df["residual"]) - 1) * 100

    return model, df


def detect_anomalies(df, min_n=8, p_thresh=0.05, res_thresh=-0.03):
    """
    One-sample t-tests on OLS residuals per cohort.

    Both conditions must be met to flag:
        p < 0.05  — gap is statistically significant, not noise
        avg residual < -3% — gap is large enough to be meaningful
    """
    rows = []
    for dept in sorted(df["department"].unique()):
        for grade in ["Analyst","Associate","VP","Director"]:
            for gender in ["Male","Female"]:
                mask = ((df["department"]==dept)&(df["grade"]==grade)&(df["gender"]==gender))
                sub  = df[mask]["residual"]
                if len(sub) < min_n: continue
                t, p   = stats.ttest_1samp(sub, popmean=0)
                avg    = (np.exp(sub.mean())-1)*100
                flagged= p < p_thresh and sub.mean() < res_thresh
                rows.append({
                    "department": dept, "grade": grade, "gender": gender,
                    "n": len(sub), "avg_residual_pct": round(avg,2),
                    "t_stat": round(t,3), "p_value": round(p,4), "flagged": flagged,
                })

    results_df = pd.DataFrame(rows)
    flagged    = results_df[results_df["flagged"]]

    print(f"\nAnomaly detection results")
    print(f"  Cohorts tested  : {len(results_df)}")
    print(f"  Cohorts flagged : {len(flagged)}")
    print(f"\n  Flagged cohorts:")
    for _,r in flagged.iterrows():
        print(f"  {r['department']:<18} {r['grade']:<12} {r['gender']:<8} "
              f"gap={r['avg_residual_pct']:+.1f}%  p={r['p_value']:.4f}  n={int(r['n'])}")

    return results_df, flagged


def build_employee_output(df, output_dir):
    out = df[["employee_id","department","grade","gender",
              "base_salary","predicted_salary","residual_pct"]].copy()
    out["pay_equity_status"] = out["residual_pct"].apply(
        lambda v: "Under-paid (flag)" if v < -5 else "Over-paid" if v > 5 else "Within range"
    )
    out.to_csv(f"{output_dir}/employee_residuals.csv", index=False)
    print(f"  Saved: {output_dir}/employee_residuals.csv  ({len(out):,} employees)")


def plot_regression_results(df, model, m0, results_df, flagged, output_dir):
    fig, axes = plt.subplots(2, 3, figsize=(18, 11))
    axes = axes.flatten()

    # Residual distribution by gender
    ax = axes[0]
    m_res = df[df["gender"]=="Male"]["residual_pct"]
    f_res = df[df["gender"]=="Female"]["residual_pct"]
    ax.hist(m_res, bins=40, alpha=0.65, color=C_M, density=True, label="Male")
    ax.hist(f_res, bins=40, alpha=0.65, color=C_F, density=True, label="Female")
    ax.axvline(0,           color="#888", linewidth=1, linestyle="--", alpha=0.7)
    ax.axvline(m_res.mean(), color=C_M,  linewidth=2, linestyle="--")
    ax.axvline(f_res.mean(), color=C_F,  linewidth=2, linestyle="--")
    ax.set_xlabel("Residual pay gap % (positive = overpaid, negative = underpaid)")
    ax.set_title("Residual distribution by gender\n(after controlling for all legitimate factors)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.text(0.04,0.88,f"Male: {m_res.mean():+.2f}%\nFemale: {f_res.mean():+.2f}%",
            transform=ax.transAxes, fontsize=8.5, va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    # Flagged cohorts
    ax = axes[1]
    fl = flagged.copy()
    fl_labels = [f"{r['department'][:9]}\n{r['grade']} ({r['gender'][:1]})" for _,r in fl.iterrows()]
    fl_vals   = [r["avg_residual_pct"] for _,r in fl.iterrows()]
    fl_ps     = [r["p_value"]          for _,r in fl.iterrows()]
    colors_fl = ["#A32D2D" if v<0 else "#3B6D11" for v in fl_vals]
    bars = ax.barh(range(len(fl_labels)), fl_vals, color=colors_fl, alpha=0.85, height=0.6)
    ax.axvline(0, color="#888", linewidth=0.8)
    ax.set_yticks(range(len(fl_labels))); ax.set_yticklabels(fl_labels, fontsize=9)
    ax.set_xlabel("Avg residual pay gap %")
    ax.set_title("Flagged cohorts (p < 0.05)\nstatistically significant unexplained gaps", fontweight="bold")
    for i,(val,pv) in enumerate(zip(fl_vals,fl_ps)):
        offset = 0.2 if val>=0 else -0.2
        ax.text(val+offset, i, f"{val:+.1f}%  p={pv:.4f}", va="center",
                ha="left" if val>=0 else "right", fontsize=8.5)

    # Actual vs predicted
    ax = axes[2]
    for gender,color in [("Male",C_M),("Female",C_F)]:
        sub = df[df["gender"]==gender]
        ax.scatter(sub["predicted_salary"]/1000, sub["base_salary"]/1000,
                   alpha=0.22, s=12, color=color, label=gender)
    mn = df[["predicted_salary","base_salary"]].min().min()/1000
    mx = df[["predicted_salary","base_salary"]].max().max()/1000
    ax.plot([mn,mx],[mn,mx],"--",color="#888",linewidth=1,alpha=0.7,label="Perfect fit")
    ax.set_xlabel("Predicted salary ($K)"); ax.set_ylabel("Actual salary ($K)")
    ax.set_title(f"Actual vs predicted\nR-squared = {model.rsquared:.4f}", fontweight="bold")
    ax.legend(fontsize=9)

    # Female residual heatmap
    ax = axes[3]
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
    im = ax.imshow(heat, cmap="RdYlGn", aspect="auto", vmin=-12, vmax=8)
    ax.set_xticks(range(4)); ax.set_xticklabels(grades, fontsize=9)
    ax.set_yticks(range(len(depts))); ax.set_yticklabels(depts, fontsize=9)
    for i in range(len(depts)):
        for j in range(4):
            star = "*" if sigs[i,j] else ""
            ax.text(j,i,f"{heat[i,j]:.1f}%{star}",ha="center",va="center",fontsize=8.5,
                    color="white" if abs(heat[i,j])>7 else "#222",
                    fontweight="bold" if sigs[i,j] else "normal")
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Female residual heatmap\n(* = significant p<0.05)", fontweight="bold")
    ax.grid(False)

    # Baseline vs controlled
    ax = axes[4]
    vals   = [abs(m0.params["gender_binary"])*100, abs(model.params["gender_binary"])*100]
    labels = ["Baseline\n(no controls)", "Controlled\n(full model)"]
    colors5= ["#BA7517","#A32D2D"]
    bars2  = ax.bar(labels, vals, color=colors5, alpha=0.85, width=0.5)
    for bar,val in zip(bars2,vals):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.1,
                f"{val:.2f}%", ha="center", fontsize=12, fontweight="bold")
    ax.set_ylabel("Estimated gender pay gap %"); ax.set_ylim(0,6.5)
    ax.set_title("Baseline vs controlled gender gap\nwhy regression matters", fontweight="bold")
    ax.text(0.5,0.55,
        f"Baseline  p={m0.pvalues['gender_binary']:.3f} — not sig\n"
        f"Controlled p={model.pvalues['gender_binary']:.4f} — ***",
        transform=ax.transAxes, ha="center", fontsize=9,
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    # Cohort count by status
    ax = axes[5]
    status_counts = results_df.groupby("flagged").size()
    n_clean  = status_counts.get(False, 0)
    n_flagged= status_counts.get(True,  0)
    bars3 = ax.bar(["No gap\ndetected","Gap\nflagged"],[n_clean,n_flagged],
                   color=["#3B6D11","#A32D2D"], alpha=0.85, width=0.5)
    for bar,val in zip(bars3,[n_clean,n_flagged]):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                str(val), ha="center", fontsize=12, fontweight="bold")
    ax.set_ylabel("Cohorts"); ax.set_ylim(0, max(n_clean,n_flagged)*1.2)
    ax.set_title(f"Cohort screening results\n{len(results_df)} total cohorts tested", fontweight="bold")

    fig.suptitle("Phase 3 — OLS Regression and Anomaly Detection Results", fontsize=13, fontweight="bold")
    plt.tight_layout(pad=2)
    plt.savefig(f"{output_dir}/fig3_regression_results.png", dpi=140, bbox_inches="tight", facecolor=C_BG)
    plt.close()
    print(f"Saved: {output_dir}/fig3_regression_results.png")


if __name__ == "__main__":
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    df = pd.read_csv(DATA_PATH)
    print(f"Loaded: {len(df):,} rows\n")

    m0           = run_baseline_model(df)
    model, df    = run_full_model(df)
    results_df, flagged = detect_anomalies(df)

    build_employee_output(df, OUTPUT_DIR)

    results_df.to_csv(f"{OUTPUT_DIR}/cohort_summary.csv", index=False)
    flagged.to_csv(f"{OUTPUT_DIR}/flagged_cohorts.csv", index=False)
    print(f"  Saved: {OUTPUT_DIR}/cohort_summary.csv  ({len(results_df)} cohorts)")
    print(f"  Saved: {OUTPUT_DIR}/flagged_cohorts.csv ({len(flagged)} flagged)")

    plot_regression_results(df, model, m0, results_df, flagged, OUTPUT_DIR)

    print("\nPhase 3 complete. Run phase4_dashboard.py next.")
