# Workforce Attrition Patterns & Risk Hotspot Analysis at Palo Alto Networks



![Python](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Pipeline-F7931E?logo=scikitlearn&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Live%20App-FF4B4B?logo=streamlit&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-Interactive%20Charts-3F4F75?logo=plotly&logoColor=white)
![Status](https://img.shields.io/badge/Status-Deployable-2E8B57)

An end-to-end people-analytics project that shows **where** employee attrition is concentrated, **which** workload and career factors drive it, and **which** teams carry the highest retention risk. It ends in a live Streamlit dashboard with a what-if predictor that gives HR specific retention actions.

## Project Links & Media
* **Live Interactive Dashboard:** [Launch Streamlit App](https://palo-alto-workforce-attrition-ml-2026.streamlit.app/)
* **Technical Research Paper:** [Read Project Paper (PDF)](https://docs.google.com/document/d/1jqTrLfSkJs7zv8wqFYZhqfGvGDcQFurebvCdnTm433Q/edit?usp=sharing)
* **Project Walkthrough Video:** [Watch Explanation Video](https://drive.google.com/file/d/15HeeTo6IhWofKTj-vZflTgGNCPGabrMq/view?usp=sharing)
* **Internship Experience & Feedback:** [Watch Feedback Video](https://drive.google.com/file/d/1dZ1jPL5P_8IP6xO7YPB4Y4aW4x46wQdc/view?usp=sharing)
---

## Project Overview

Attrition in a high-skill cybersecurity organization causes lost expertise, higher hiring and onboarding costs, project disruption and lower morale. Before predicting attrition or designing retention programmes, HR leadership needs to understand the pattern. This project provides that diagnostic layer and then a predictive layer on top of it.

The pipeline has three parts:

1. **Exploratory analysis** (`1_eda_analysis.py`): data-quality checks, statistical answers to four business questions, and four presentation charts.
2. **Machine learning** (`2_ml_model.py`): a scikit-learn pipeline that compares Logistic Regression and Random Forest, scores every employee, assigns risk tiers and identifies risk hotspots.
3. **Interactive web app** (`app.py`): a four-tab Streamlit dashboard with filters, KPI cards, Plotly charts, model metrics, hotspot tables, a high-risk CSV download and a live predictor.

## Problem Statement

Despite having detailed employee data, the organisation lacks clear answers to four questions:

1. Which departments and job roles experience the highest attrition?
2. Is attrition concentrated among specific age groups or tenure bands?
3. Do workload factors such as overtime and business travel contribute to attrition?
4. Are early-career employees leaving more frequently than experienced ones?

Without this clarity, HR actions remain reactive and generalised rather than targeted and data-driven.

## Folder Structure

```
palo-alto-attrition/
├── 1_eda_analysis.py          # EDA: console answers to Q1-Q4 and four charts
├── 2_ml_model.py              # ML pipeline, evaluation, risk scoring, saved model
├── app.py                     # Streamlit dashboard (4 tabs, auto-training fallback)
├── hr_data.csv                # HR dataset (project root; required)
├── attrition_model.pkl        # Trained best pipeline (generated, tracked for deployment)
├── requirements.txt           # Dependencies for local runs and Streamlit Cloud
├── .gitignore                 # Ignores caches, virtualenvs, OS and temp files
├── README.md
└── outputs/
    ├── q1_dept_role_attrition.png
    ├── q2_age_tenure_attrition.png
    ├── q3_workload_attrition.png
    ├── q4_career_stage_attrition.png
    ├── feature_importance.png
    ├── risk_hotspots_summary.csv
    └── model_metrics.json
```

## Setup & Run

```bash
# 1. Clone the repository
git clone https://github.com/<your-username>/palo-alto-attrition.git
cd palo-alto-attrition

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Run the exploratory analysis (prints Q1-Q4 answers, saves four charts)
python 1_eda_analysis.py

# 5. Train and evaluate the models (saves attrition_model.pkl and risk outputs)
python 2_ml_model.py

# 6. Launch the dashboard
streamlit run app.py
```

The dashboard opens at `http://localhost:8501`.

## Dataset

The scripts read `hr_data.csv` from the project root. Column names are matched flexibly, ignoring capitalisation, spaces, underscores and punctuation, so `YearsAtCompany`, `Years At Company` and `years_at_company` are all recognised. The target column can be Yes/No, True/False, Left/Stayed or 1/0.

Expected fields include `Attrition`, `Age`, `Department`, `JobRole`, `BusinessTravel`, `OverTime`, `YearsAtCompany`, `TotalWorkingYears`, `JobLevel`, `MonthlyIncome`, `JobSatisfaction`, `WorkLifeBalance`, `YearsSinceLastPromotion`, and others. Any field that is missing is skipped without crashing.

Cleaning handles:

- Duplicate rows (removed)
- Rows with a missing target (removed)
- Missing categories (filled with `Unknown`)
- Missing numbers (filled with the column median)
- Inconsistent text such as extra spaces and capitalisation (standardised)

## Key Analytical Findings

`1_eda_analysis.py` answers each question in the console with the exact rates, headcounts and a one-line answer, and saves a chart for each question:

| Question | Analysis | Output |
|---|---|---|
| Q1. Departments and job roles | Attrition rate by department and role, against the company average | `outputs/q1_dept_role_attrition.png` |
| Q2. Age and tenure | Attrition by age group and tenure band | `outputs/q2_age_tenure_attrition.png` |
| Q3. Overtime and business travel | Attrition by overtime status and travel frequency | `outputs/q3_workload_attrition.png` |
| Q4. Early-career vs experienced | Attrition by career stage, with the percentage-point gap | `outputs/q4_career_stage_attrition.png` |

Each chart highlights the highest-attrition group and labels every bar with its percentage. The console output is the authoritative source for the exact figures, and it is reproduced live in the dashboard's **Core Business Questions** tab.

## ML Model & Metrics

- **Preprocessing:** `ColumnTransformer` with `StandardScaler` for numeric features and `OneHotEncoder(handle_unknown='ignore')` for categorical features, wrapped in a `Pipeline`.
- **Split:** stratified 80/20 train-test split with a fixed random seed.
- **Models:** Logistic Regression and Random Forest, both with `class_weight='balanced'` to handle the minority attrition class.
- **Metrics:** Accuracy, Precision, Recall, F1-Score and ROC-AUC on the held-out test set. The model with the highest ROC-AUC is saved as `attrition_model.pkl`.
- **Explainability:** the top 10 attrition drivers are charted in `outputs/feature_importance.png`.
- **Risk tiers:** every employee receives an attrition probability and a tier: Low Risk (below 30%), Medium Risk (30% to 60%) or High Risk (60% and above).
- **Hotspots:** `outputs/risk_hotspots_summary.csv` ranks departments and job roles by the share of their staff in the High-Risk tier.

Full metric values are written to `outputs/model_metrics.json` on every training run and shown in the dashboard's **ML Model & Risk Hotspots** tab.

## Data-Driven HR Recommendations for Palo Alto Networks

The recommendations below follow the four questions. Each one should be checked against the console answers for the current dataset before it is adopted.

1. **Target the hotspots first.** Direct retention budgets and manager check-ins to the departments and job roles that rank highest in `risk_hotspots_summary.csv`, rather than applying a uniform programme.
2. **Review overtime and travel where they show a gap.** If overtime or frequent travel shows a higher attrition rate, cap sustained overtime, rotate on-call duties, move recurring meetings to hybrid formats and set travel ceilings for the affected roles.
3. **Strengthen the first two years.** If early tenure carries the highest attrition, introduce a structured onboarding path with a mentor and 30/60/90-day check-ins, and set clear first-year goals.
4. **Make career progression visible.** Where mid-career or experienced staff show elevated exits, confirm promotion timelines, publish skills roadmaps and offer leadership or specialist tracks.
5. **Use the predictor in stay interviews.** The what-if simulator in the dashboard gives HR a probability and tailored actions for any employee profile. Treat it as a prioritisation aid for conversations, not as a decision about an individual.

## Deployment (Streamlit Community Cloud)

1. Push the repository to GitHub, including `hr_data.csv`, `attrition_model.pkl` and `outputs/`.
2. In [share.streamlit.io](https://share.streamlit.io), choose **New app**, select the repository, set the branch to `main` and the main file to `app.py`, then deploy.
3. If `attrition_model.pkl` is missing or incompatible with the server's library versions, `app.py` retrains the model from `hr_data.csv` on first load and caches it, so the app still starts.

## Tech Stack

Python · pandas · NumPy · scikit-learn · Matplotlib · Seaborn · Plotly · Streamlit · joblib
