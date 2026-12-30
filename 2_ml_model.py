"""
2_ml_model.py
-------------
Machine learning pipeline for Workforce Attrition Patterns and Risk Hotspot Analysis
at Palo Alto Networks.

This module is also the shared core. 1_eda_analysis.py and app.py import the column
mapping, cleaning, feature engineering and scoring helpers from here, so every part of
the project reads the dataset in exactly the same way.

Run from the project root:
    python 2_ml_model.py
"""

import json
import os
import re
import sys

import matplotlib

matplotlib.use("Agg")
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# ---------------------------------------------------------------------------
# Paths and settings
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "hr_data.csv")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
MODEL_PATH = os.path.join(BASE_DIR, "attrition_model.pkl")
METRICS_PATH = os.path.join(OUTPUT_DIR, "model_metrics.json")

RANDOM_STATE = 42
TEST_SIZE = 0.20
LOW_RISK_THRESHOLD = 0.30
HIGH_RISK_THRESHOLD = 0.60
RISK_TIERS = ["Low Risk", "Medium Risk", "High Risk"]
CAREER_STAGES = ["Early-Career", "Mid-Career", "Experienced"]
AGE_LABELS = ["18-24", "25-34", "35-44", "45-54", "55+"]
TENURE_LABELS = ["0-2 yrs", "3-5 yrs", "6-10 yrs", "11-20 yrs", "20+ yrs"]

TARGET = "Attrition"
CATEGORICAL_COLUMNS = [
    "Department",
    "JobRole",
    "BusinessTravel",
    "OverTime",
    "Gender",
    "MaritalStatus",
    "EducationField",
]
DERIVED_COLUMNS = ["AgeGroup", "TenureBand", "CareerStage"]
KNOWN_COLUMNS = [
    "Age", "BusinessTravel", "DailyRate", "Department", "DistanceFromHome",
    "Education", "EducationField", "EnvironmentSatisfaction", "Gender", "HourlyRate",
    "JobInvolvement", "JobLevel", "JobRole", "JobSatisfaction", "MaritalStatus",
    "MonthlyIncome", "MonthlyRate", "NumCompaniesWorked", "OverTime",
    "PercentSalaryHike", "PerformanceRating", "RelationshipSatisfaction",
    "StockOptionLevel", "TotalWorkingYears", "TrainingTimesLastYear",
    "WorkLifeBalance", "YearsAtCompany", "YearsInCurrentRole",
    "YearsSinceLastPromotion", "YearsWithCurrManager",
]
# Alternative spellings accepted for each project field (matched ignoring case,
# spaces, underscores and punctuation).
COLUMN_ALIASES = {
    "Attrition": [
        "attritionflag", "attritionstatus", "attritionyesno", "isattrition",
        "left", "leftcompany", "hasleft", "employeeleft", "exited", "churn",
    ],
    "Age": ["employeeage"],
    "Department": ["dept", "departmentname", "businessunit"],
    "JobRole": ["role", "jobtitle", "designation", "position"],
    "BusinessTravel": ["traveltype", "travelfrequency", "travel"],
    "OverTime": ["overtimeflag", "worksovertime"],
    "YearsAtCompany": ["tenure", "tenureyears", "yearsincompany"],
    "TotalWorkingYears": ["totalexperience", "totalyearsexperience", "workexperienceyears"],
    "JobLevel": ["careerlevel", "seniority", "senioritylevel"],
}
YES_VALUES = {"yes", "y", "true", "left", "exited", "attrited"}
NO_VALUES = {"no", "n", "false", "stayed", "active", "retained"}


# ---------------------------------------------------------------------------
# Loading, column mapping and cleaning
# ---------------------------------------------------------------------------
def normalize_name(name):
    """Lower-case a column name and strip spaces, underscores and punctuation."""
    return re.sub(r"[^a-z0-9]", "", str(name).strip().lower())


def map_columns(columns):
    """Return {project_field: dataset_column} for every field the project knows about."""
    lookup = {}
    for column in columns:
        lookup.setdefault(normalize_name(column), column)
    mapping, used = {}, set()
    for canonical in [TARGET] + KNOWN_COLUMNS:
        for candidate in [canonical] + COLUMN_ALIASES.get(canonical, []):
            source = lookup.get(normalize_name(candidate))
            if source is not None and source not in used:
                mapping[canonical] = source
                used.add(source)
                break
    if TARGET not in mapping:
        # Last resort for the target: any column whose name mentions attrition or churn.
        for column in columns:
            name = normalize_name(column)
            if ("attrition" in name or "churn" in name) and column not in used:
                mapping[TARGET] = column
                break
    return mapping


def read_raw_data(path=DATA_PATH):
    """Read hr_data.csv. Raises FileNotFoundError with a clear message if it is missing."""
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Dataset not found at '{path}'. Place hr_data.csv in the project root folder."
        )
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="latin-1")


def to_binary(value):
    """Convert Yes/No, True/False, Left/Stayed or 0/1 style values to 1.0, 0.0 or NaN."""
    if pd.isna(value):
        return np.nan
    text = str(value).strip().lower()
    if text in YES_VALUES:
        return 1.0
    if text in NO_VALUES:
        return 0.0
    try:
        return 1.0 if float(text) != 0 else 0.0
    except ValueError:
        return np.nan


def add_derived_columns(df):
    """Add AgeGroup, TenureBand and CareerStage whenever their source columns exist."""
    df = df.copy()
    if "Age" in df.columns:
        df["AgeGroup"] = pd.cut(df["Age"], bins=[0, 24, 34, 44, 54, 200], labels=AGE_LABELS)
    if "YearsAtCompany" in df.columns:
        df["TenureBand"] = pd.cut(
            df["YearsAtCompany"], bins=[-1, 2, 5, 10, 20, 1000], labels=TENURE_LABELS
        )
    if "TotalWorkingYears" in df.columns:
        df["CareerStage"] = pd.cut(
            df["TotalWorkingYears"], bins=[-1, 5, 15, 1000], labels=CAREER_STAGES
        )
    elif "JobLevel" in df.columns:
        df["CareerStage"] = pd.cut(df["JobLevel"], bins=[-1, 1, 3, 100], labels=CAREER_STAGES)
    return df


def prepare_data(raw):
    """
    Clean the raw HR table. Returns (clean_dataframe, report_dict).

    - Strips header whitespace and drops exact duplicate rows.
    - Maps dataset columns to project field names, so any reasonable spelling works.
    - Converts the target to 0/1 and removes rows whose target is missing.
    - Standardises text, fills missing categories with 'Unknown' and missing numbers
      with the column median.
    """
    report = {"rows_loaded": int(len(raw))}
    data = raw.copy()
    data.columns = [str(column).strip() for column in data.columns]
    before = len(data)
    data = data.drop_duplicates()
    report["duplicates_removed"] = int(before - len(data))

    mapping = map_columns(data.columns)
    if TARGET not in mapping:
        raise ValueError(
            "No attrition column found. Expected a column such as 'Attrition' (Yes/No or 1/0). "
            "Columns found: " + ", ".join(map(str, data.columns))
        )
    report["column_mapping"] = mapping
    report["unmapped_columns"] = [c for c in data.columns if c not in mapping.values()]

    df = data[[mapping[canonical] for canonical in mapping]].copy()
    df.columns = list(mapping.keys())

    df[TARGET] = df[TARGET].map(to_binary)
    report["target_missing_removed"] = int(df[TARGET].isna().sum())
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = df[TARGET].astype(int)
    if df.empty or df[TARGET].nunique() < 2:
        raise ValueError("The attrition column needs at least one leaver and one stayer.")

    if "OverTime" in df.columns:
        df["OverTime"] = df["OverTime"].map(
            lambda value: {1.0: "Yes", 0.0: "No"}.get(to_binary(value), np.nan)
        )

    missing_filled = {}
    for column in df.columns:
        if column == TARGET:
            continue
        if column in CATEGORICAL_COLUMNS:
            series = df[column].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
            series = series.replace({"": np.nan, "nan": np.nan, "None": np.nan, "NaN": np.nan})
            if column in ("Department", "JobRole"):
                series = series.str.title()
            missing = int(series.isna().sum())
            df[column] = series.fillna("Unknown")
        else:
            series = pd.to_numeric(df[column], errors="coerce")
            missing = int(series.isna().sum())
            fill_value = series.median() if series.notna().any() else 0.0
            df[column] = series.fillna(fill_value)
        if missing:
            missing_filled[column] = missing
    report["missing_values_filled"] = missing_filled

    df = add_derived_columns(df)
    report["rows_after_cleaning"] = int(len(df))
    return df, report


def print_cleaning_report(report):
    """Print a readable summary of what the cleaning step did."""
    filled = report["missing_values_filled"]
    print("\nDATA QUALITY REPORT")
    print(f"   Rows loaded              : {report['rows_loaded']:,}")
    print(f"   Duplicate rows removed   : {report['duplicates_removed']:,}")
    print(f"   Rows with missing target : {report['target_missing_removed']:,} removed")
    detail = "" if not filled else " -> " + ", ".join(f"{k} ({v})" for k, v in filled.items())
    print(f"   Columns with missing data: {len(filled)}{detail}")
    print(f"   Rows after cleaning      : {report['rows_after_cleaning']:,}")
    if report["unmapped_columns"]:
        print(f"   Columns not used         : {', '.join(map(str, report['unmapped_columns']))}")
    print("   Column mapping (project field <- dataset column):")
    for canonical, source in report["column_mapping"].items():
        print(f"      {canonical:<20} <- {source}")


# ---------------------------------------------------------------------------
# Shared analytics helpers
# ---------------------------------------------------------------------------
def attrition_rate_table(df, column, ordered_categories=None):
    """Headcount, exits and attrition rate (%) for every value of a column."""
    table = (
        df.groupby(column, observed=True)
        .agg(Employees=(TARGET, "size"), Exits=(TARGET, "sum"))
        .reset_index()
    )
    table["Employees"] = table["Employees"].astype(int)
    table["Exits"] = table["Exits"].astype(int)
    table["AttritionRate"] = table["Exits"] / table["Employees"] * 100
    table[column] = table[column].astype(str)
    if ordered_categories:
        order = {value: position for position, value in enumerate(ordered_categories)}
        table = table.sort_values(column, key=lambda s: s.map(order)).reset_index(drop=True)
    else:
        table = table.sort_values("AttritionRate", ascending=False).reset_index(drop=True)
    return table


def get_feature_columns(df):
    """Model inputs: every cleaned project field except the target and derived bands."""
    return [c for c in df.columns if c != TARGET and c not in DERIVED_COLUMNS]


def split_feature_types(df, features):
    """Split feature names into categorical and numeric lists."""
    categorical = [c for c in features if c in CATEGORICAL_COLUMNS]
    numeric = [c for c in features if c not in categorical]
    return categorical, numeric


def feature_defaults(df, features, categorical_columns):
    """Typical value for each feature (median for numbers, mode for categories)."""
    defaults = {}
    for column in features:
        if column in categorical_columns:
            defaults[column] = str(df[column].mode().iloc[0])
        else:
            defaults[column] = float(df[column].median())
    return defaults


def career_stage_profile(df, stage):
    """Typical JobLevel and TotalWorkingYears for a career stage (used by the simulator)."""
    if "CareerStage" not in df.columns:
        return {}
    subset = df[df["CareerStage"].astype(str) == stage]
    if subset.empty:
        return {}
    profile = {}
    for column in ["JobLevel", "TotalWorkingYears"]:
        if column in subset.columns:
            profile[column] = float(subset[column].median())
    return profile


def build_prediction_row(features, defaults, selections):
    """One-row DataFrame in the exact feature order the model was trained on."""
    row = {feature: selections.get(feature, defaults[feature]) for feature in features}
    return pd.DataFrame([row], columns=features)


def risk_tier_for(probability):
    """Map an attrition probability to Low, Medium or High Risk."""
    if probability >= HIGH_RISK_THRESHOLD:
        return "High Risk"
    if probability >= LOW_RISK_THRESHOLD:
        return "Medium Risk"
    return "Low Risk"


# ---------------------------------------------------------------------------
# Model training and evaluation
# ---------------------------------------------------------------------------
def build_preprocessor(categorical_cols, numeric_cols):
    """ColumnTransformer: StandardScaler for numbers, OneHotEncoder for categories."""
    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if categorical_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols)
        )
    return ColumnTransformer(transformers=transformers, remainder="drop")


def candidate_models():
    """The two models compared in the project."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


def train_models(df):
    """
    Train each candidate in a Pipeline on a stratified 80/20 split and evaluate it on the
    20% test set. The best model by ROC-AUC is returned along with its metrics.
    """
    features = get_feature_columns(df)
    categorical_cols, numeric_cols = split_feature_types(df, features)
    X = df[features]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    results, pipelines = {}, {}
    for name, estimator in candidate_models().items():
        pipeline = Pipeline(
            [
                ("prep", build_preprocessor(categorical_cols, numeric_cols)),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)
        probabilities = pipeline.predict_proba(X_test)[:, 1]
        results[name] = {
            "Accuracy": float(accuracy_score(y_test, predictions)),
            "Precision": float(precision_score(y_test, predictions, zero_division=0)),
            "Recall": float(recall_score(y_test, predictions, zero_division=0)),
            "F1-Score": float(f1_score(y_test, predictions, zero_division=0)),
            "ROC-AUC": float(roc_auc_score(y_test, probabilities)),
        }
        pipelines[name] = pipeline

    best_name = max(results, key=lambda name: results[name]["ROC-AUC"])
    metrics = {
        "best_model": best_name,
        "results": results,
        "features": features,
        "categorical_columns": categorical_cols,
        "numeric_columns": numeric_cols,
        "test_size": TEST_SIZE,
        "random_state": RANDOM_STATE,
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
    }
    return {"pipeline": pipelines[best_name], "metrics": metrics}


def clean_feature_name(name):
    """Turn 'cat__Department_Sales' style names into readable labels."""
    return name.replace("num__", "").replace("cat__", "").replace("_", " ")


def get_feature_importance(pipeline, top_n=10):
    """Top attribution scores for the fitted model (impurity importance or |coefficient|)."""
    names = pipeline.named_steps["prep"].get_feature_names_out()
    model = pipeline.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        values = model.feature_importances_
    else:
        values = np.abs(model.coef_).ravel()
    importance = pd.DataFrame(
        {"Feature": [clean_feature_name(n) for n in names], "Importance": values}
    )
    return importance.sort_values("Importance", ascending=False).head(top_n).reset_index(drop=True)


def score_employees(pipeline, df, features):
    """Attach an attrition probability and a Low / Medium / High risk tier to every employee."""
    scored = df.copy()
    scored["AttritionProbability"] = pipeline.predict_proba(df[features])[:, 1]
    scored["RiskTier"] = scored["AttritionProbability"].map(risk_tier_for)
    return scored


def build_hotspot_summary(scored):
    """Risk concentration by Department and JobRole, sorted by share of High-Risk staff."""
    working = scored
    group_cols = [c for c in ["Department", "JobRole"] if c in working.columns]
    if not group_cols:
        working = working.assign(Segment="All Employees")
        group_cols = ["Segment"]
    summary = (
        working.groupby(group_cols, observed=True)
        .agg(
            Headcount=(TARGET, "size"),
            ActualAttritionRate=(TARGET, "mean"),
            AvgPredictedRisk=("AttritionProbability", "mean"),
            HighRiskCount=("RiskTier", lambda tiers: int((tiers == "High Risk").sum())),
        )
        .reset_index()
    )
    summary["HighRiskPct"] = summary["HighRiskCount"] / summary["Headcount"] * 100
    summary["ActualAttritionRate"] = summary["ActualAttritionRate"] * 100
    summary["AvgPredictedRisk"] = summary["AvgPredictedRisk"] * 100
    summary = summary.sort_values(["HighRiskPct", "HighRiskCount"], ascending=False)
    return summary.reset_index(drop=True).round(2)


def save_model_artifacts(pipeline, metrics):
    """Persist the best pipeline (attrition_model.pkl) and its metrics (outputs/model_metrics.json)."""
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    with open(METRICS_PATH, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2)


def load_saved_model():
    """Return (pipeline, metrics) from disk, or (None, None) if missing or unreadable."""
    if not (os.path.exists(MODEL_PATH) and os.path.exists(METRICS_PATH)):
        return None, None
    try:
        pipeline = joblib.load(MODEL_PATH)
        with open(METRICS_PATH, encoding="utf-8") as handle:
            metrics = json.load(handle)
        return pipeline, metrics
    except Exception:  # corrupt file or incompatible scikit-learn version: retrain instead
        return None, None


# ---------------------------------------------------------------------------
# Chart and console output for the command-line run
# ---------------------------------------------------------------------------
def plot_feature_importance(importance, model_name, path):
    ordered = importance.sort_values("Importance")
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=200)
    bars = ax.barh(ordered["Feature"], ordered["Importance"], color="#0F4C81")
    ax.bar_label(bars, fmt="%.3f", padding=4, fontsize=10)
    ax.set_title(
        f"Top 10 Attrition Drivers ({model_name})", fontsize=16, fontweight="bold", pad=14
    )
    ax.set_xlabel("Importance score")
    ax.set_xlim(0, max(ordered["Importance"].max() * 1.18, 0.01))
    for side in ["top", "right"]:
        ax.spines[side].set_visible(False)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def print_model_results(metrics):
    print(
        f"\n{'Model':<22}{'Accuracy':>10}{'Precision':>11}"
        f"{'Recall':>9}{'F1-Score':>10}{'ROC-AUC':>9}"
    )
    for name, scores in metrics["results"].items():
        print(
            f"{name:<22}{scores['Accuracy']:>10.3f}{scores['Precision']:>11.3f}"
            f"{scores['Recall']:>9.3f}{scores['F1-Score']:>10.3f}{scores['ROC-AUC']:>9.3f}"
        )
    print(f"\nBest model (highest ROC-AUC): {metrics['best_model']}")


def main():
    print("=" * 78)
    print("  WORKFORCE ATTRITION | MACHINE LEARNING MODEL")
    print("=" * 78)
    try:
        raw = read_raw_data()
    except FileNotFoundError as error:
        print(f"ERROR: {error}")
        sys.exit(1)

    df, report = prepare_data(raw)
    print_cleaning_report(report)

    trained = train_models(df)
    metrics = trained["metrics"]
    pipeline = trained["pipeline"]
    print_model_results(metrics)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    importance = get_feature_importance(pipeline)
    print("\nTOP 10 ATTRITION DRIVERS")
    for rank, row in importance.iterrows():
        print(f"   {rank + 1:>2}. {row['Feature']:<40} {row['Importance']:.4f}")
    plot_feature_importance(
        importance, metrics["best_model"], os.path.join(OUTPUT_DIR, "feature_importance.png")
    )
    print("   Saved outputs/feature_importance.png")

    scored = score_employees(pipeline, df, metrics["features"])
    hotspots = build_hotspot_summary(scored)
    hotspots.to_csv(os.path.join(OUTPUT_DIR, "risk_hotspots_summary.csv"), index=False)

    tier_counts = scored["RiskTier"].value_counts().reindex(RISK_TIERS, fill_value=0)
    print("\nRISK TIER DISTRIBUTION (all employees)")
    for tier, count in tier_counts.items():
        print(f"   {tier:<12} {count:>6,}  ({count / len(scored) * 100:5.1f}%)")

    print("\nTOP 5 RISK HOTSPOTS")
    print(hotspots.head(5).to_string(index=False))

    save_model_artifacts(pipeline, metrics)
    print("\nSaved: attrition_model.pkl, outputs/model_metrics.json, outputs/risk_hotspots_summary.csv")
    print("Done.")


if __name__ == "__main__":
    main()
