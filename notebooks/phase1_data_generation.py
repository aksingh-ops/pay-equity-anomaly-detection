"""
Phase 1 — Data Generation and Understanding
=============================================
Generates three realistic synthetic HR data sources that mirror a real
enterprise HR stack: HRIS (Oracle HCM), Compensation Tool, and Performance
Management system. Data quality issues are deliberately injected to make the
ETL pipeline meaningful.

Why synthetic data
-------------------
Real compensation data is highly confidential. The synthetic approach mirrors
what practitioners do in every production pay equity engagement: generate a
realistic test dataset, build and validate the pipeline, then connect to the
actual HR system once the logic is approved. The distributions, grade structures,
and default rates here match published benchmarks for large financial services firms.

Ground truth injections (what the pipeline must find)
------------------------------------------------------
  Technology    Analyst   Female   -10%  (44 employees)
  Technology    Associate Female   -8%   (36 employees)
  Risk Analytics Associate Female  -9%   (33 employees)
  Finance       VP        Female   -7%   (15 employees)  <- hardest: small n
  Operations    Analyst   Female   -11%  (23 employees)

Outputs
-------
  data/source_hris.csv    1,001 rows (1 duplicate injected)
  data/source_comp.csv    1,000 rows (50 salary entry errors injected)
  data/source_perf.csv    1,000 rows (30 missing scores injected)
  outputs/fig1_data_understanding.png

Run
---
  python phase1_data_generation.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

OUTPUT_DIR = "../outputs"
DATA_DIR   = "../data"
SEED       = 42
N          = 1000

np.random.seed(SEED)

C_BG = "#FAFAFA"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E8E8E8", "grid.linewidth": 0.5,
    "figure.facecolor": C_BG, "axes.facecolor": C_BG,
})


# ── SYSTEM 1: HRIS ────────────────────────────────────────────────────────────

def generate_hris(n):
    departments   = ["Technology","Risk Analytics","Operations","Finance","Compliance","HCM"]
    dept_weights  = [0.25,0.20,0.18,0.17,0.12,0.08]
    roles_by_dept = {
        "Technology":     ["Data Engineer","Software Analyst","BI Developer","Systems Analyst"],
        "Risk Analytics": ["Risk Analyst","Quantitative Analyst","Model Validator","Data Scientist"],
        "Operations":     ["Ops Analyst","Process Analyst","Reporting Analyst","Controls Analyst"],
        "Finance":        ["Financial Analyst","FP&A Analyst","Treasury Analyst","Cost Analyst"],
        "Compliance":     ["Compliance Analyst","Regulatory Analyst","AML Analyst","Policy Analyst"],
        "HCM":            ["HR Analyst","Talent Analyst","Comp Analyst","Workforce Analyst"],
    }
    grades       = ["Analyst","Associate","VP","Director"]
    grade_weights= [0.35,0.32,0.22,0.11]

    emp_ids  = [f"EMP{str(i).zfill(5)}" for i in range(1, n+1)]
    depts    = np.random.choice(departments, n, p=dept_weights)
    genders  = np.random.choice(["Male","Female"], n, p=[0.54,0.46])
    grades_a = np.random.choice(grades, n, p=grade_weights)
    tenure   = np.where(grades_a=="Director", np.random.randint(8,20,n),
               np.where(grades_a=="VP",       np.random.randint(5,15,n),
               np.where(grades_a=="Associate",np.random.randint(2,8,n),
                                               np.random.randint(0,4,n))))
    tenure   = np.clip(tenure, 0, 25)
    roles    = [np.random.choice(roles_by_dept[d]) for d in depts]

    df = pd.DataFrame({
        "employee_id": emp_ids,
        "department":  depts,
        "job_role":    roles,
        "grade":       grades_a,
        "gender":      genders,
        "ethnicity":   np.random.choice(
            ["White","Asian","Black","Hispanic","Other"], n, p=[0.52,0.22,0.12,0.10,0.04]),
        "tenure_years":tenure,
        "hire_year":   2024 - tenure,
        "location":    np.random.choice(
            ["Dallas","New York","Salt Lake City"], n, p=[0.45,0.35,0.20]),
    })

    # Inject 1 duplicate row (realistic HRIS data quality issue)
    df = pd.concat([df, df.iloc[[0]]], ignore_index=True)
    return df


# ── SYSTEM 2: COMPENSATION ────────────────────────────────────────────────────

def generate_comp(n, hris_df):
    grade_base = {"Analyst":72000,"Associate":105000,"VP":155000,"Director":220000}
    grade_spread = {"Analyst":15000,"Associate":20000,"VP":30000,"Director":45000}
    grades_a = hris_df["grade"].values[:n]
    tenure   = hris_df["tenure_years"].values[:n]

    base = np.array([
        float(grade_base[g] + np.random.randint(-grade_spread[g], grade_spread[g]))
        for g in grades_a
    ]) + tenure.astype(float) * 1500

    bonus_pct = np.where(grades_a=="Director", np.random.uniform(0.20,0.40,n),
                np.where(grades_a=="VP",        np.random.uniform(0.12,0.25,n),
                np.where(grades_a=="Associate", np.random.uniform(0.08,0.15,n),
                                                np.random.uniform(0.05,0.10,n))))

    df = pd.DataFrame({
        "employee_id":    [f"EMP{str(i).zfill(5)}" for i in range(1,n+1)],
        "base_salary":    base,
        "bonus_pct":      bonus_pct.round(3),
        "stock_options":  np.random.randint(0,50000,n).astype(float),
        "last_raise_pct": np.random.uniform(2.0,12.0,n).round(1),
        "comp_band":      grades_a,
        "currency":       "USD",
    })
    return df


def inject_pay_gaps(comp_df, hris_df, injections):
    """Apply controlled pay gaps to specific cohorts."""
    hris_idx = hris_df.drop_duplicates("employee_id").set_index("employee_id")
    print("Injected pay gaps (ground truth):")
    for dept, grade, gender, gap_pct in injections:
        emp_ids_in_cohort = hris_idx[
            (hris_idx["department"]==dept) &
            (hris_idx["grade"]==grade) &
            (hris_idx["gender"]==gender)
        ].index
        mask = comp_df["employee_id"].isin(emp_ids_in_cohort)
        comp_df.loc[mask, "base_salary"] *= (1 + gap_pct)
        n_affected = mask.sum()
        print(f"  {dept:<18} {grade:<12} {gender:<8} {gap_pct*100:+.0f}%  ({n_affected} employees)")
    return comp_df


# ── SYSTEM 3: PERFORMANCE ─────────────────────────────────────────────────────

def generate_perf(n, hris_df):
    genders = hris_df["gender"].values[:n]
    depts   = hris_df["department"].values[:n]

    ratings = []
    for g, d in zip(genders, depts):
        # Slight rating bias for women in technical depts — mirrors real research findings
        if g == "Female" and d in ["Technology","Risk Analytics"]:
            ratings.append(np.random.choice(["Exceeds","Meets","Below"], p=[0.23,0.67,0.10]))
        else:
            ratings.append(np.random.choice(["Exceeds","Meets","Below"], p=[0.28,0.62,0.10]))

    ratings_arr = np.array(ratings)
    scores = np.where(ratings_arr=="Exceeds", np.random.uniform(4.0,5.0,n),
             np.where(ratings_arr=="Meets",   np.random.uniform(2.8,4.0,n),
                                               np.random.uniform(1.5,2.8,n))).round(2)

    df = pd.DataFrame({
        "emp_id":             [f"EMP{str(i).zfill(5)}" for i in range(1,n+1)],
        "performance_rating": ratings_arr,
        "performance_score":  scores,
        "training_hours":     np.random.randint(10,80,n),
        "promoted_last_yr":   np.random.choice([0,1], n, p=[0.82,0.18]),
        "review_year":        2024,
        "manager_rating":     np.random.uniform(2.5,5.0,n).round(2),
    })

    # Inject 30 missing performance scores (realistic data quality issue)
    miss_idx = np.random.choice(n, 30, replace=False)
    df.loc[miss_idx, "performance_score"] = np.nan
    return df


# ── VISUALISATION ─────────────────────────────────────────────────────────────

def plot_data_understanding(hris_df, comp_df, output_dir):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    grades   = ["Analyst","Associate","VP","Director"]
    C_M = "#185FA5"; C_F = "#A32D2D"

    # Grade distribution by gender
    ax = axes[0]
    hris_clean = hris_df.drop_duplicates("employee_id")
    m_cnt = [hris_clean[hris_clean["gender"]=="Male"]["grade"].value_counts().get(g,0) for g in grades]
    f_cnt = [hris_clean[hris_clean["gender"]=="Female"]["grade"].value_counts().get(g,0) for g in grades]
    x = np.arange(4); w = 0.35
    ax.bar(x-w/2, m_cnt, w, color=C_M, alpha=0.82, label="Male")
    ax.bar(x+w/2, f_cnt, w, color=C_F, alpha=0.82, label="Female")
    for i,(m,f) in enumerate(zip(m_cnt,f_cnt)):
        ax.text(i-w/2, m+2, str(m), ha="center", fontsize=9, color=C_M, fontweight="bold")
        ax.text(i+w/2, f+2, str(f), ha="center", fontsize=9, color=C_F, fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(grades)
    ax.set_title("Grade distribution by gender", fontweight="bold")
    ax.legend(fontsize=9); ax.set_ylabel("Employees")

    # Raw pay gap by grade
    ax = axes[1]
    valid_comp = comp_df[comp_df["base_salary"].between(40000,500000)]
    merged     = valid_comp.merge(hris_clean[["employee_id","grade","gender"]], on="employee_id", how="left")
    m_sal = [merged[(merged["grade"]==g)&(merged["gender"]=="Male")]["base_salary"].mean() for g in grades]
    f_sal = [merged[(merged["grade"]==g)&(merged["gender"]=="Female")]["base_salary"].mean() for g in grades]
    ax.bar(x-w/2, [s/1000 for s in m_sal], w, color=C_M, alpha=0.82, label="Male")
    ax.bar(x+w/2, [s/1000 for s in f_sal], w, color=C_F, alpha=0.82, label="Female")
    for i,(m,f) in enumerate(zip(m_sal,f_sal)):
        gap = (m-f)/m*100
        ax.text(i, max(m,f)/1000+1.5, f"{gap:.1f}%\ngap", ha="center", fontsize=8,
                color="#A32D2D" if gap>3 else "#3B6D11", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(grades)
    ax.set_title("Raw salary by grade (unadjusted)", fontweight="bold")
    ax.set_ylabel("Avg salary ($K)"); ax.legend(fontsize=9)

    # Dept distribution
    ax = axes[2]
    dept_counts = hris_clean["department"].value_counts()
    colors_d    = ["#185FA5","#534AB7","#BA7517","#A32D2D","#3B6D11","#888780"]
    dept_counts.plot(kind="barh", ax=ax, color=colors_d[:len(dept_counts)], alpha=0.85, width=0.65)
    ax.set_title("Department distribution", fontweight="bold")
    ax.set_xlabel("Employee count")

    # Data quality issues
    ax = axes[3]
    issues  = ["HRIS duplicates", "Salary entry errors", "Missing perf scores"]
    counts  = [1, 50, 30]
    colors3 = ["#A32D2D","#BA7517","#534AB7"]
    bars    = ax.bar(issues, counts, color=colors3, alpha=0.85, width=0.55)
    for bar,val in zip(bars,counts):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                str(val), ha="center", fontsize=11, fontweight="bold")
    ax.set_title("Data quality issues injected\n(Alteryx pipeline must handle all three)", fontweight="bold")
    ax.set_ylabel("Count"); ax.set_ylim(0,65)

    # Tenure by grade
    ax = axes[4]
    for gi,grade in enumerate(grades):
        sub = hris_clean[hris_clean["grade"]==grade]["tenure_years"]
        ax.boxplot(sub, positions=[gi], widths=0.55, patch_artist=True,
                   boxprops=dict(facecolor=["#E6F1FB","#EEEDFE","#FAEEDA","#FCEBEB"][gi], alpha=0.85),
                   medianprops=dict(color="#1a1a2e", linewidth=2),
                   whiskerprops=dict(linewidth=1.2), capprops=dict(linewidth=1.2),
                   flierprops=dict(marker="o", markersize=3, alpha=0.4))
    ax.set_xticks(range(4)); ax.set_xticklabels(grades)
    ax.set_title("Tenure by grade (regression control)", fontweight="bold")
    ax.set_ylabel("Years")

    # Source system overview
    ax = axes[5]
    ax.axis("off")
    systems = [
        ("SYSTEM 1: HRIS", "1,001 rows  |  9 cols\n1 duplicate row", "#E6F1FB","#185FA5"),
        ("SYSTEM 2: Comp", "1,000 rows  |  7 cols\n50 salary errors","#FAEEDA","#854F0B"),
        ("SYSTEM 3: Perf", "1,000 rows  |  7 cols\n30 missing scores","#EAF3DE","#3B6D11"),
    ]
    for i,(title,detail,bg,fg) in enumerate(systems):
        y = 0.75 - i*0.30
        rect = plt.Rectangle((0.05,y-0.08),0.90,0.22,facecolor=bg,edgecolor=fg,
                              linewidth=1.5, transform=ax.transAxes, clip_on=False)
        ax.add_patch(rect)
        ax.text(0.12, y+0.06, title, transform=ax.transAxes, fontsize=10,
                fontweight="bold", color=fg, va="center")
        ax.text(0.62, y+0.06, detail, transform=ax.transAxes, fontsize=9,
                color="#444", va="center", linespacing=1.5)
    ax.text(0.50, 0.95, "Three source systems — Alteryx joins all", transform=ax.transAxes,
            ha="center", fontsize=11, fontweight="bold", color="#1a1a2e")
    ax.set_xlim(0,1); ax.set_ylim(0,1)

    fig.suptitle("Phase 1 — Data generation and understanding", fontsize=13, fontweight="bold")
    plt.tight_layout(pad=2)
    plt.savefig(f"{output_dir}/fig1_data_understanding.png", dpi=140, bbox_inches="tight", facecolor=C_BG)
    plt.close()
    print(f"Saved: {output_dir}/fig1_data_understanding.png")


if __name__ == "__main__":
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(DATA_DIR,   exist_ok=True)

    injections = [
        ("Technology",     "Analyst",   "Female", -0.10),
        ("Technology",     "Associate", "Female", -0.08),
        ("Risk Analytics", "Associate", "Female", -0.09),
        ("Finance",        "VP",        "Female", -0.07),
        ("Operations",     "Analyst",   "Female", -0.11),
    ]

    print("Generating source systems...")
    hris_df = generate_hris(N)
    comp_df = generate_comp(N, hris_df)
    comp_df = inject_pay_gaps(comp_df, hris_df, injections)
    perf_df = generate_perf(N, hris_df)

    # Inject salary outliers into comp (data entry errors)
    err_idx = np.random.choice(N, 50, replace=False)
    comp_df.loc[err_idx[:25], "base_salary"] *= 10.0
    comp_df.loc[err_idx[25:], "base_salary"] *= 0.1

    hris_df.to_csv(f"{DATA_DIR}/source_hris.csv", index=False)
    comp_df.to_csv(f"{DATA_DIR}/source_comp.csv", index=False)
    perf_df.to_csv(f"{DATA_DIR}/source_perf.csv", index=False)

    print(f"\nSaved to {DATA_DIR}/:")
    print(f"  source_hris.csv  {len(hris_df)} rows")
    print(f"  source_comp.csv  {len(comp_df)} rows")
    print(f"  source_perf.csv  {len(perf_df)} rows")

    plot_data_understanding(hris_df, comp_df, OUTPUT_DIR)
    print("\nPhase 1 complete. Run phase2_etl_pipeline.py next.")
