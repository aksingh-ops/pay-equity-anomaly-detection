"""
Phase 2 — Alteryx ETL Pipeline
================================
Simulates a 13-tool Alteryx workflow that joins three HR data sources and
handles all data quality issues automatically. Zero manual steps.

Alteryx workflow zones
-----------------------
  Zone 1 - Ingest    : Input Data x3 (load HRIS, Comp, Perf)
  Zone 2 - Clean     : Unique, Filter, Select x2, Formula
  Zone 3 - Join      : Join x2 (inner join on employee_id)
  Zone 4 - Enrich    : Formula, Multi-Field Formula
  Zone 5 - Output    : Data Cleansing, Output Data, Browse

Each function below maps to one or more Alteryx tools in the workflow.
The Python code produces identical outputs and can run without an Alteryx
license. The tool names are documented in comments so the mapping is clear
during portfolio review or interviews.

Key data quality fixes
-----------------------
  Unique tool         : 1,001 HRIS rows -> 1,000 (1 duplicate removed)
  Filter tool         : 1,000 Comp rows -> 950 (50 salary outliers removed)
  Select tool         : emp_id renamed to employee_id (join key alignment)
  Formula tool        : 30 missing performance scores imputed with grade medians

Outputs
-------
  data/pay_equity_clean.csv    950-row merged analytical dataset
  outputs/fig2_eda_clean.png

Run
---
  python phase2_etl_pipeline.py
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import warnings
warnings.filterwarnings("ignore")

DATA_DIR   = "../data"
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


# ── ZONE 2: CLEAN ─────────────────────────────────────────────────────────────

def clean_hris(filepath):
    """Alteryx tools: Input Data, Unique, Select."""
    df = pd.read_csv(filepath)
    before = len(df)

    # Unique tool: deduplicate on employee_id, keep first occurrence
    df = df.drop_duplicates(subset="employee_id", keep="first")
    print(f"  HRIS  : {before} -> {len(df)} rows  ({before-len(df)} duplicate removed)")

    # Select tool: keep only the 8 fields needed downstream
    keep = ["employee_id","department","job_role","grade","gender",
            "ethnicity","tenure_years","location"]
    return df[keep]


def clean_comp(filepath):
    """Alteryx tools: Input Data, Filter."""
    df = pd.read_csv(filepath)
    before = len(df)

    # Filter tool: remove salary outliers outside $40K-$500K
    # These are data entry errors (10x or 0.1x values) that would distort
    # the regression coefficients if left in
    df = df[df["base_salary"].between(40000, 500000)].copy()
    print(f"  Comp  : {before} -> {len(df)} rows  ({before-len(df)} outliers removed)")
    return df


def clean_perf(filepath, hris_df):
    """Alteryx tools: Input Data, Select (rename), Formula (impute)."""
    df = pd.read_csv(filepath)

    # Select tool: rename emp_id to employee_id so the join key aligns
    # Without this the inner join silently returns zero performance matches
    df = df.rename(columns={"emp_id": "employee_id"})
    print(f"  Perf  : emp_id renamed to employee_id (join key aligned)")

    # Formula tool: impute missing performance scores with grade-level medians
    # Dropping rows instead would bias the analytical sample
    missing_before = df["performance_score"].isna().sum()
    grade_map      = hris_df.set_index("employee_id")["grade"]
    grade_medians  = {"Analyst":3.3,"Associate":3.4,"VP":3.5,"Director":3.6}
    df["grade_temp"] = df["employee_id"].map(grade_map)
    df["performance_score"] = df.apply(
        lambda r: grade_medians.get(r["grade_temp"], 3.35)
        if pd.isna(r["performance_score"]) else r["performance_score"], axis=1
    )
    df = df.drop(columns="grade_temp")
    print(f"  Perf  : {missing_before} missing scores imputed (grade medians)")
    return df


# ── ZONE 3: JOIN ──────────────────────────────────────────────────────────────

def join_sources(hris, comp, perf):
    """Alteryx tools: Join x2 (inner join on employee_id)."""
    merged = hris.merge(comp, on="employee_id", how="inner")
    print(f"  Join 1 (HRIS + Comp): {len(merged):,} rows")

    perf_cols = ["employee_id","performance_rating","performance_score",
                 "training_hours","promoted_last_yr","manager_rating"]
    merged    = merged.merge(perf[perf_cols], on="employee_id", how="inner")
    print(f"  Join 2 (+Perf)      : {len(merged):,} rows x {merged.shape[1]} cols")
    return merged


# ── ZONE 4: ENRICH ────────────────────────────────────────────────────────────

def enrich_features(df):
    """Alteryx tools: Formula (encode + log), Multi-Field Formula (z-score)."""
    grade_order = {"Analyst":1,"Associate":2,"VP":3,"Director":4}
    df["grade_num"]     = df["grade"].map(grade_order)
    df["gender_binary"] = (df["gender"]=="Female").astype(int)
    df["log_salary"]    = np.log(df["base_salary"])
    df["perf_num"]      = df["performance_rating"].map({"Exceeds":3,"Meets":2,"Below":1})

    for col in ["tenure_years","performance_score","training_hours","manager_rating"]:
        mean, std = df[col].mean(), df[col].std()
        df[f"{col}_z"] = ((df[col] - mean) / (std + 1e-8)).round(4)

    print(f"  Features created: grade_num, gender_binary, log_salary, perf_num, 4 z-scores")
    return df


# ── ZONE 5: OUTPUT ────────────────────────────────────────────────────────────

def quality_check_and_save(df, output_path):
    """Alteryx tools: Data Cleansing, Output Data."""
    required = ["base_salary","grade_num","gender_binary","performance_score","tenure_years"]
    before   = len(df)
    df       = df.dropna(subset=required)
    print(f"  Final rows  : {len(df):,}  (dropped {before-len(df)} nulls)")
    print(f"  Final cols  : {df.shape[1]}")
    print(f"  Null check  : {df.isnull().sum().sum()} remaining nulls")
    df.to_csv(output_path, index=False)
    print(f"  Saved       : {output_path}")
    return df


# ── VISUALISATION ─────────────────────────────────────────────────────────────

def plot_eda_clean(df, output_dir):
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    axes = axes.flatten()
    grades = ["Analyst","Associate","VP","Director"]
    x = np.arange(4); w = 0.35

    # Salary by grade x gender
    ax = axes[0]
    m_sal = [df[(df["grade"]==g)&(df["gender"]=="Male")]["base_salary"].mean() for g in grades]
    f_sal = [df[(df["grade"]==g)&(df["gender"]=="Female")]["base_salary"].mean() for g in grades]
    ax.bar(x-w/2, [s/1000 for s in m_sal], w, color=C_M, alpha=0.82, label="Male")
    ax.bar(x+w/2, [s/1000 for s in f_sal], w, color=C_F, alpha=0.82, label="Female")
    for i,(m,f) in enumerate(zip(m_sal,f_sal)):
        gap = (m-f)/m*100
        ax.text(i, max(m,f)/1000+1.5, f"{gap:.1f}%", ha="center", fontsize=9,
                color="#A32D2D" if gap>4 else "#3B6D11", fontweight="bold")
    ax.set_xticks(x); ax.set_xticklabels(grades)
    ax.set_title("Avg salary by grade x gender\n(after ETL, raw gaps visible)", fontweight="bold")
    ax.set_ylabel("Avg salary ($K)"); ax.legend(fontsize=9)

    # Log salary distribution
    ax = axes[1]
    m_log = df[df["gender"]=="Male"]["log_salary"]
    f_log = df[df["gender"]=="Female"]["log_salary"]
    ax.hist(m_log, bins=35, alpha=0.65, color=C_M, density=True, label="Male")
    ax.hist(f_log, bins=35, alpha=0.65, color=C_F, density=True, label="Female")
    ax.axvline(m_log.mean(), color=C_M, linestyle="--", linewidth=1.5)
    ax.axvline(f_log.mean(), color=C_F, linestyle="--", linewidth=1.5)
    ax.set_xlabel("Log salary")
    ax.set_title("Log salary distribution\n(target variable for regression)", fontweight="bold")
    ax.legend(fontsize=9)
    ax.text(0.05,0.86, f"Male mean: {m_log.mean():.3f}\nFemale mean: {f_log.mean():.3f}",
            transform=ax.transAxes, fontsize=8.5, va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.8))

    # Dept pay gap heatmap
    ax = axes[2]
    depts = sorted(df["department"].unique())
    heat  = np.zeros((len(depts),4))
    for i,dept in enumerate(depts):
        for j,grade in enumerate(grades):
            sub = df[(df["department"]==dept)&(df["grade"]==grade)]
            m   = sub[sub["gender"]=="Male"]["base_salary"].mean()
            f   = sub[sub["gender"]=="Female"]["base_salary"].mean()
            heat[i,j] = (m-f)/m*100 if m>0 and f>0 else 0
    im = ax.imshow(heat, cmap="RdYlGn_r", aspect="auto", vmin=-2, vmax=14)
    ax.set_xticks(range(4)); ax.set_xticklabels(grades, fontsize=9)
    ax.set_yticks(range(len(depts))); ax.set_yticklabels(depts, fontsize=9)
    for i in range(len(depts)):
        for j in range(4):
            ax.text(j,i,f"{heat[i,j]:.1f}%",ha="center",va="center",fontsize=8,
                    color="white" if heat[i,j]>10 else "#222")
    plt.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Raw pay gap heatmap\n(dept x grade, unadjusted)", fontweight="bold")
    ax.grid(False)

    # Correlation: key regression features
    ax = axes[3]
    corr_cols = ["log_salary","grade_num","tenure_years","gender_binary",
                 "performance_score","perf_num","manager_rating"]
    corr = df[corr_cols].corr()
    im2  = ax.imshow(corr.values, cmap="RdYlGn", aspect="auto", vmin=-1, vmax=1)
    labels2 = ["log_sal","grade","tenure","gender","perf_sc","perf_num","mgr_rat"]
    ax.set_xticks(range(len(labels2))); ax.set_xticklabels(labels2, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(labels2))); ax.set_yticklabels(labels2, fontsize=8)
    for i in range(len(labels2)):
        for j in range(len(labels2)):
            ax.text(j,i,f"{corr.values[i,j]:.2f}",ha="center",va="center",fontsize=7,
                    color="white" if abs(corr.values[i,j])>0.6 else "#222")
    plt.colorbar(im2, ax=ax, shrink=0.8)
    ax.set_title("Correlation matrix\n(regression feature set)", fontweight="bold")
    ax.grid(False)

    # ETL row counts
    ax = axes[4]
    stages  = ["HRIS in","HRIS clean","Comp in","Comp clean","After join","Final"]
    counts  = [1001,1000,1000,950,950,950]
    colors4 = ["#888780","#185FA5","#888780","#185FA5","#3B6D11","#3B6D11"]
    bars    = ax.bar(stages, counts, color=colors4, alpha=0.82, width=0.6)
    for bar,val in zip(bars,counts):
        ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+3,
                f"{val:,}", ha="center", fontsize=9, fontweight="bold")
    ax.set_title("Row count through ETL pipeline", fontweight="bold")
    ax.set_ylabel("Rows"); ax.set_ylim(0,1150)

    # Tenure x gender
    ax = axes[5]
    for gi,grade in enumerate(grades):
        for gender,color,pos in [("Male",C_M,gi*3),("Female",C_F,gi*3+1)]:
            sub = df[(df["grade"]==grade)&(df["gender"]==gender)]["tenure_years"]
            ax.boxplot(sub, positions=[pos], widths=0.7, patch_artist=True,
                       boxprops=dict(facecolor=color, alpha=0.65),
                       medianprops=dict(color="white", linewidth=2),
                       whiskerprops=dict(linewidth=1.2), capprops=dict(linewidth=1.2),
                       flierprops=dict(marker="o", markersize=2, alpha=0.3))
    ax.set_xticks([0.5,3.5,6.5,9.5]); ax.set_xticklabels(grades)
    ax.set_title("Tenure by grade x gender\n(key regression control)", fontweight="bold")
    ax.set_ylabel("Years")
    p1 = mpatches.Patch(color=C_M,alpha=0.65,label="Male")
    p2 = mpatches.Patch(color=C_F,alpha=0.65,label="Female")
    ax.legend(handles=[p1,p2], fontsize=9)

    fig.suptitle("Phase 2 — Alteryx ETL and EDA on clean merged dataset", fontsize=13, fontweight="bold")
    plt.tight_layout(pad=2)
    plt.savefig(f"{output_dir}/fig2_eda_clean.png", dpi=140, bbox_inches="tight", facecolor=C_BG)
    plt.close()
    print(f"Saved: {output_dir}/fig2_eda_clean.png")


if __name__ == "__main__":
    import os
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Running Alteryx ETL simulation...")
    print("\nZone 2 — Clean each source:")
    hris = clean_hris(f"{DATA_DIR}/source_hris.csv")
    comp = clean_comp(f"{DATA_DIR}/source_comp.csv")
    perf = clean_perf(f"{DATA_DIR}/source_perf.csv", hris)

    print("\nZone 3 — Join:")
    merged = join_sources(hris, comp, perf)

    print("\nZone 4 — Enrich:")
    merged = enrich_features(merged)

    print("\nZone 5 — Quality check and output:")
    merged = quality_check_and_save(merged, f"{DATA_DIR}/pay_equity_clean.csv")

    print("\nEDA on clean data:")
    plot_eda_clean(merged, OUTPUT_DIR)

    print("\nPhase 2 complete. Run phase3_ols_regression.py next.")
