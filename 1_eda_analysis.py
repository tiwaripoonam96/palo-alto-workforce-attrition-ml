"""
1_eda_analysis.py
-----------------
Exploratory data analysis for Workforce Attrition Patterns and Risk Hotspot Analysis
at Palo Alto Networks.

Prints statistical answers to the four business questions and saves four
presentation-ready charts to the outputs/ folder.

Run from the project root:
    python 1_eda_analysis.py
"""

import importlib.util
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_core_module():
    """Load the shared core from 2_ml_model.py (module names starting with a digit need this)."""
    path = os.path.join(BASE_DIR, "2_ml_model.py")
    spec = importlib.util.spec_from_file_location("attrition_core", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


core = load_core_module()
TARGET = core.TARGET
HIGHLIGHT_COLOR = "#C0392B"
BASELINE_COLOR = "#5D6D7E"
OVERALL_COLOR = "#7D3C98"
sns.set_theme(style="whitegrid", context="talk")


# ---------------------------------------------------------------------------
# Tables and console output
# ---------------------------------------------------------------------------
def safe_rate_table(df, column, ordered=None):
    """Attrition table for a column, or None when the dataset does not contain it."""
    if column not in df.columns:
        return None
    return core.attrition_rate_table(df, column, ordered_categories=ordered)


def rate_lookup(table, column):
    """{category: attrition_rate} for a table, or an empty dict."""
    if table is None or table.empty:
        return {}
    return dict(zip(table[column], table["AttritionRate"]))


def top_entry(table, column):
    """Text such as 'Sales (21.5%)' for the highest-attrition row."""
    if table is None or table.empty:
        return "not available"
    top = table.loc[table["AttritionRate"].idxmax()]
    return f"{top[column]} ({top['AttritionRate']:.1f}%)"


def print_rate_table(title, table, column, overall_rate):
    print(f"\n{title}")
    if table is None:
        print("   Column not available in the dataset - skipped.")
        return
    for _, row in table.iterrows():
        print(
            f"   {str(row[column]):<26} {row['AttritionRate']:6.2f}%   "
            f"({int(row['Exits'])} of {int(row['Employees'])} left)"
        )
    top = table.loc[table["AttritionRate"].idxmax()]
    multiple = top["AttritionRate"] / overall_rate if overall_rate else 0.0
    print(
        f"   >> Highest: {top[column]} at {top['AttritionRate']:.2f}% "
        f"({multiple:.1f}x the company average of {overall_rate:.2f}%)"
    )


def print_answer(text):
    print(f"   ANSWER: {text}")


def print_question_header(number, question):
    print("\n" + "-" * 78)
    print(f"Q{number}. {question}")
    print("-" * 78)


# ---------------------------------------------------------------------------
# Charts
# ---------------------------------------------------------------------------
def save_rate_chart(panels, overall_rate, title, filename):
    """
    Draw one horizontal bar panel per (table, column, panel_title) entry.
    The highest-attrition bar is highlighted and each bar carries a percentage label.
    """
    panels = [panel for panel in panels if panel[0] is not None]
    if not panels:
        print(f"   [skipped] {filename}: required columns are not in the dataset.")
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(8 * len(panels), 6.5), dpi=200)
    axes = np.atleast_1d(axes)
    for ax, (table, column, panel_title) in zip(axes, panels):
        labels = table[column].astype(str)
        rates = table["AttritionRate"]
        colors = [HIGHLIGHT_COLOR if flag else BASELINE_COLOR for flag in rates.eq(rates.max())]
        bars = ax.barh(labels, rates, color=colors)
        ax.invert_yaxis()
        ax.axvline(
            overall_rate,
            color=OVERALL_COLOR,
            linestyle="--",
            linewidth=1.6,
            label=f"Company average {overall_rate:.1f}%",
        )
        ax.bar_label(
            bars,
            labels=[f"{rate:.1f}%" for rate in rates],
            padding=5,
            fontsize=11,
            fontweight="bold",
        )
        ax.set_title(panel_title, fontsize=15, fontweight="bold", pad=12)
        ax.set_xlabel("Attrition rate (%)")
        ax.set_xlim(0, max(rates.max() * 1.25, overall_rate * 1.25, 1.0))
        ax.legend(loc="lower right", frameon=False, fontsize=10)
        sns.despine(ax=ax, left=True)
    fig.suptitle(title, fontsize=19, fontweight="bold", y=1.03)
    fig.tight_layout()
    fig.savefig(os.path.join(core.OUTPUT_DIR, filename), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"   Saved outputs/{filename}")


# ---------------------------------------------------------------------------
# Main analysis
# ---------------------------------------------------------------------------
def main():
    os.makedirs(core.OUTPUT_DIR, exist_ok=True)
    print("=" * 78)
    print("  WORKFORCE ATTRITION | EXPLORATORY DATA ANALYSIS")
    print("=" * 78)
    try:
        raw = core.read_raw_data()
    except FileNotFoundError as error:
        print(f"ERROR: {error}")
        sys.exit(1)

    df, report = core.prepare_data(raw)
    core.print_cleaning_report(report)

    overall_rate = float(df[TARGET].mean() * 100)
    exits = int(df[TARGET].sum())
    print("\nCOMPANY-WIDE BASELINE")
    print(f"   Employees analysed : {len(df):,}")
    print(f"   Employees who left : {exits:,}")
    print(f"   Employees retained : {len(df) - exits:,}")
    print(f"   Overall attrition  : {overall_rate:.2f}%")

    # Q1: department and job role -------------------------------------------
    print_question_header(1, "Which departments and job roles experience the highest attrition?")
    dept = safe_rate_table(df, "Department")
    role = safe_rate_table(df, "JobRole")
    print_rate_table("Attrition by department", dept, "Department", overall_rate)
    print_rate_table("Attrition by job role", role, "JobRole", overall_rate)
    print_answer(
        f"Highest-attrition department is {top_entry(dept, 'Department')}; "
        f"highest-attrition job role is {top_entry(role, 'JobRole')}."
    )
    save_rate_chart(
        [(dept, "Department", "Attrition by Department"), (role, "JobRole", "Attrition by Job Role")],
        overall_rate,
        "Q1 | Where Attrition Concentrates: Departments and Job Roles",
        "q1_dept_role_attrition.png",
    )

    # Q2: age and tenure -----------------------------------------------------
    print_question_header(2, "Is attrition concentrated among specific age groups or tenure bands?")
    age = safe_rate_table(df, "AgeGroup", core.AGE_LABELS)
    tenure = safe_rate_table(df, "TenureBand", core.TENURE_LABELS)
    print_rate_table("Attrition by age group", age, "AgeGroup", overall_rate)
    print_rate_table("Attrition by tenure band (years at company)", tenure, "TenureBand", overall_rate)
    print_answer(
        f"Highest-attrition age group is {top_entry(age, 'AgeGroup')}; "
        f"highest-attrition tenure band is {top_entry(tenure, 'TenureBand')}."
    )
    save_rate_chart(
        [(age, "AgeGroup", "Attrition by Age Group"), (tenure, "TenureBand", "Attrition by Tenure Band")],
        overall_rate,
        "Q2 | Age and Tenure Patterns in Attrition",
        "q2_age_tenure_attrition.png",
    )

    # Q3: workload factors ---------------------------------------------------
    print_question_header(3, "Do workload factors such as overtime and business travel contribute to attrition?")
    overtime = safe_rate_table(df, "OverTime")
    travel = safe_rate_table(df, "BusinessTravel")
    print_rate_table("Attrition by overtime status", overtime, "OverTime", overall_rate)
    print_rate_table("Attrition by business travel frequency", travel, "BusinessTravel", overall_rate)
    overtime_rates = rate_lookup(overtime, "OverTime")
    if "Yes" in overtime_rates and "No" in overtime_rates:
        gap = overtime_rates["Yes"] - overtime_rates["No"]
        verdict = "YES" if gap > 0 else "NO"
        print_answer(
            f"{verdict} - overtime workers leave at {overtime_rates['Yes']:.1f}% versus "
            f"{overtime_rates['No']:.1f}% for everyone else ({gap:+.1f} percentage points)."
        )
    print_answer(f"Highest-attrition travel pattern is {top_entry(travel, 'BusinessTravel')}.")
    save_rate_chart(
        [
            (overtime, "OverTime", "Attrition by Overtime Status"),
            (travel, "BusinessTravel", "Attrition by Business Travel"),
        ],
        overall_rate,
        "Q3 | Workload Factors and Attrition",
        "q3_workload_attrition.png",
    )

    # Q4: early-career vs experienced ----------------------------------------
    print_question_header(4, "Are early-career employees leaving more frequently than experienced ones?")
    stage = safe_rate_table(df, "CareerStage", core.CAREER_STAGES)
    tenure_for_q4 = safe_rate_table(df, "TenureBand", core.TENURE_LABELS)
    print_rate_table("Attrition by career stage", stage, "CareerStage", overall_rate)
    print_rate_table("Attrition by tenure band (for context)", tenure_for_q4, "TenureBand", overall_rate)
    stage_rates = rate_lookup(stage, "CareerStage")
    early = stage_rates.get("Early-Career")
    experienced = stage_rates.get("Experienced")
    if early is not None and experienced is not None:
        verdict = "YES" if early > experienced else "NO"
        print_answer(
            f"{verdict} - early-career employees leave at {early:.1f}% versus {experienced:.1f}% "
            f"for experienced staff ({early - experienced:+.1f} percentage points)."
        )
    else:
        print_answer("Not enough career-stage data to compare early-career and experienced staff.")
    save_rate_chart(
        [
            (stage, "CareerStage", "Attrition by Career Stage"),
            (tenure_for_q4, "TenureBand", "Attrition by Tenure Band"),
        ],
        overall_rate,
        "Q4 | Early-Career vs Experienced Attrition",
        "q4_career_stage_attrition.png",
    )

    print("\n" + "=" * 78)
    print("EDA complete. Charts saved to the outputs/ folder.")
    print("=" * 78)


if __name__ == "__main__":
    main()
