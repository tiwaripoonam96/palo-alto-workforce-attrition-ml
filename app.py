"""
app.py
------
Palo Alto Networks | Workforce Attrition Analytics: interactive Streamlit dashboard.

Run locally:
    streamlit run app.py

Smart fallback: if attrition_model.pkl is missing or cannot be loaded (for example on a
fresh Streamlit Cloud deployment), the model is trained from hr_data.csv and cached with
st.cache_resource, so the site never crashes on boot.
"""

import importlib.util
import os

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Palo Alto Networks | Workforce Attrition Analytics",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def load_core_module():
    """Load the shared core from 2_ml_model.py (module names starting with a digit need this)."""
    path = os.path.join(BASE_DIR, "2_ml_model.py")
    spec = importlib.util.spec_from_file_location("attrition_core_app", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


core = load_core_module()
TARGET = core.TARGET
ACCENT = "#0F4C81"
RISK_COLORS = {"Low Risk": "#2E8B57", "Medium Risk": "#F39C12", "High Risk": "#C0392B"}
REPORT_COLUMNS = [
    "Department",
    "JobRole",
    "Age",
    "YearsAtCompany",
    "OverTime",
    "BusinessTravel",
    "CareerStage",
    "AttritionProbabilityPct",
    "RiskTier",
]

APP_CSS = """
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1440px;}
.hero {background: linear-gradient(120deg, #0b1f3a 0%, #0F4C81 60%, #1d6fa5 100%);
  color: #ffffff; padding: 1.6rem 2rem; border-radius: 18px;
  box-shadow: 0 10px 30px rgba(15, 76, 129, 0.25); margin-bottom: 1.2rem;}
.hero-kicker {font-size: 0.78rem; letter-spacing: 0.14em; opacity: 0.8; font-weight: 600;}
.hero h1 {margin: 0.25rem 0 0.2rem 0; font-size: 2.05rem; font-weight: 800; letter-spacing: -0.02em;}
.hero p {margin: 0; opacity: 0.88; font-size: 1rem;}
.kpi {background: #ffffff; color: #0b1f3a; border-radius: 16px; padding: 1.1rem 1.25rem;
  box-shadow: 0 4px 18px rgba(0, 0, 0, 0.08); border-left: 6px solid #0F4C81; margin-bottom: 0.8rem;}
.kpi-label {color: #5b6b7f; font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.06em; font-weight: 700;}
.kpi-value {color: #0b1f3a; font-size: 1.85rem; font-weight: 800; margin-top: 0.2rem; line-height: 1.15;}
.kpi-caption {color: #7a8794; font-size: 0.85rem; margin-top: 0.2rem;}
.callout {background: #f4f8fc; color: #1b2a3a; border-left: 5px solid #0F4C81; padding: 0.9rem 1.1rem;
  border-radius: 10px; margin: 0.4rem 0 1.1rem 0; line-height: 1.5;}
.badge {display: inline-block; padding: 0.35rem 0.95rem; border-radius: 999px; font-weight: 700;
  color: #ffffff; font-size: 0.95rem;}
.sidebar-brand {background: linear-gradient(120deg, #0b1f3a, #0F4C81); color: #ffffff;
  padding: 1rem 1.1rem; border-radius: 14px; margin-bottom: 1rem;}
.brand-name {font-size: 0.82rem; letter-spacing: 0.14em; font-weight: 700; opacity: 0.9;}
.brand-sub {font-size: 1.05rem; font-weight: 700; margin-top: 0.2rem;}
</style>
"""


# ---------------------------------------------------------------------------
# Reusable UI pieces
# ---------------------------------------------------------------------------
def kpi_card(label, value, caption, accent=ACCENT):
    html = (
        f'<div class="kpi" style="border-left-color:{accent}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-caption">{caption}</div>'
        "</div>"
    )
    st.markdown(html, unsafe_allow_html=True)


def callout(text):
    st.markdown(f'<div class="callout">{text}</div>', unsafe_allow_html=True)


def tier_badge(tier):
    color = RISK_COLORS.get(tier, "#7f8c8d")
    return f'<span class="badge" style="background:{color}">{tier}</span>'


# ---------------------------------------------------------------------------
# Data and model (cached)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Preparing the attrition model (first launch only)...")
def get_bundle():
    """Load data, load or train the model, and score every employee once per server process."""
    raw = core.read_raw_data()
    df, _ = core.prepare_data(raw)

    pipeline, metrics = core.load_saved_model()
    if pipeline is None or metrics is None or not set(metrics["features"]).issubset(df.columns):
        trained = core.train_models(df)
        pipeline, metrics = trained["pipeline"], trained["metrics"]
        try:
            core.save_model_artifacts(pipeline, metrics)
        except OSError:
            pass  # read-only filesystem: keep the in-memory model instead

    features = metrics["features"]
    scored = core.score_employees(pipeline, df, features)
    scored["ProbabilityPct"] = scored["AttritionProbability"] * 100
    return {
        "df": df,
        "pipeline": pipeline,
        "metrics": metrics,
        "features": features,
        "defaults": core.feature_defaults(df, features, metrics["categorical_columns"]),
        "importance": core.get_feature_importance(pipeline),
        "scored": scored,
    }


def build_report_table(frame):
    """High-risk employee report used for the sidebar download."""
    report = frame.assign(AttritionProbabilityPct=(frame["AttritionProbability"] * 100).round(1))
    columns = [c for c in REPORT_COLUMNS if c in report.columns]
    return report.sort_values("AttritionProbabilityPct", ascending=False)[columns]


def sidebar_filters(scored):
    """Render sidebar filters. Returns (department_role_view, fully_filtered_view)."""
    with st.sidebar:
        st.markdown(
            '<div class="sidebar-brand"><div class="brand-name">PALO ALTO NETWORKS</div>'
            '<div class="brand-sub">Workforce Attrition Analytics</div></div>',
            unsafe_allow_html=True,
        )
        st.markdown("### Filters")
        departments = sorted(scored["Department"].unique()) if "Department" in scored.columns else []
        roles = sorted(scored["JobRole"].unique()) if "JobRole" in scored.columns else []
        selected_departments = st.multiselect("Department", departments, default=departments)
        selected_roles = st.multiselect("Job Role", roles, default=roles)
        selected_tiers = st.multiselect("Risk Tier", core.RISK_TIERS, default=core.RISK_TIERS)

        base = scored
        if departments:
            base = base[base["Department"].isin(selected_departments)]
        if roles:
            base = base[base["JobRole"].isin(selected_roles)]
        view = base[base["RiskTier"].isin(selected_tiers)]

        st.markdown("### Report")
        high_risk_report = build_report_table(base[base["RiskTier"] == "High Risk"])
        st.caption(
            f"{len(high_risk_report):,} High-Risk employees in the selected departments and roles."
        )
        st.download_button(
            label="Download High-Risk Employee CSV",
            data=high_risk_report.to_csv(index=False).encode("utf-8"),
            file_name="high_risk_employees_report.csv",
            mime="text/csv",
        )
        st.caption("Filters apply to every tab. Risk scores come from the trained pipeline.")
    return base, view


def safe_table(view, column, ordered=None):
    """Attrition table for a column, or None when it is missing or the view is empty."""
    if column not in view.columns or view.empty:
        return None
    return core.attrition_rate_table(view, column, ordered_categories=ordered)


def highest_risk_department(view):
    """Department with the largest share of High-Risk staff in the current view."""
    if "Department" not in view.columns or view.empty:
        return "N/A", 0.0
    grouped = view.groupby("Department", observed=True).agg(
        staff=(TARGET, "size"),
        high=("RiskTier", lambda tiers: int((tiers == "High Risk").sum())),
    )
    grouped["pct"] = grouped["high"] / grouped["staff"] * 100
    top = grouped["pct"].idxmax()
    return str(top), float(grouped.loc[top, "pct"])


# ---------------------------------------------------------------------------
# Tab 1: Executive overview
# ---------------------------------------------------------------------------
def render_overview(view):
    st.markdown("#### Executive Overview & KPIs")
    if view.empty:
        st.warning("No employees match the current filters.")
        return

    total = len(view)
    exits = int(view[TARGET].sum())
    attrition_rate = exits / total * 100
    high_count = int((view["RiskTier"] == "High Risk").sum())
    top_dept, top_pct = highest_risk_department(view)

    c1, c2, c3, c4 = st.columns(4)
    with c1:
        kpi_card("Total Workforce", f"{total:,}", "Employees in the current view")
    with c2:
        kpi_card("Overall Attrition Rate", f"{attrition_rate:.1f}%", f"{exits:,} employees have left", "#C0392B")
    with c3:
        kpi_card("High-Risk Headcount", f"{high_count:,}", f"{high_count / total * 100:.1f}% of workforce", "#F39C12")
    with c4:
        kpi_card("Highest-Risk Department", top_dept, f"{top_pct:.1f}% of staff are High Risk", "#8E44AD")

    counts = view["RiskTier"].value_counts()
    tier_df = pd.DataFrame(
        {"RiskTier": core.RISK_TIERS, "Employees": [int(counts.get(t, 0)) for t in core.RISK_TIERS]}
    )
    status_df = pd.DataFrame({"Status": ["Retained", "Exited"], "Employees": [total - exits, exits]})

    left, right = st.columns(2)
    with left:
        fig = px.pie(
            tier_df,
            names="RiskTier",
            values="Employees",
            hole=0.58,
            color="RiskTier",
            color_discrete_map=RISK_COLORS,
            title="Risk Tier Distribution",
        )
        fig.update_traces(
            hovertemplate="<b>%{label}</b><br>%{value:,} employees (%{percent})<extra></extra>",
            textinfo="percent+label",
        )
        fig.update_layout(template="plotly_white", height=380, showlegend=False, title_x=0.02,
                          margin=dict(l=10, r=10, t=60, b=10))
        st.plotly_chart(fig, width="stretch")
    with right:
        fig = px.pie(
            status_df,
            names="Status",
            values="Employees",
            hole=0.58,
            color="Status",
            color_discrete_map={"Retained": "#2E86C1", "Exited": "#C0392B"},
            title="Retained vs Exited Employees",
        )
        fig.update_traces(
            hovertemplate="<b>%{label}</b><br>%{value:,} employees (%{percent})<extra></extra>",
            textinfo="percent+label",
        )
        fig.update_layout(template="plotly_white", height=380, showlegend=False, title_x=0.02,
                          margin=dict(l=10, r=10, t=60, b=10))
        st.plotly_chart(fig, width="stretch")

    fig = px.histogram(
        view,
        x="ProbabilityPct",
        color="RiskTier",
        nbins=30,
        color_discrete_map=RISK_COLORS,
        category_orders={"RiskTier": core.RISK_TIERS},
        title="Distribution of Predicted Attrition Probability",
        labels={"ProbabilityPct": "Predicted attrition probability (%)", "count": "Employees"},
    )
    fig.update_layout(template="plotly_white", height=380, bargap=0.05, title_x=0.02,
                      margin=dict(l=10, r=10, t=60, b=10))
    st.plotly_chart(fig, width="stretch")


# ---------------------------------------------------------------------------
# Tab 2: Four core business questions
# ---------------------------------------------------------------------------
def plotly_rate_bar(table, column, title, overall_rate):
    data = table.assign(Label=table["AttritionRate"].map(lambda v: f"{v:.1f}%"))
    fig = px.bar(
        data,
        x="AttritionRate",
        y=column,
        orientation="h",
        text="Label",
        color="AttritionRate",
        color_continuous_scale=["#AED6F1", "#E74C3C"],
        hover_data={"Employees": True, "Exits": True, "AttritionRate": ":.2f", "Label": False},
        title=title,
    )
    fig.add_vline(
        x=overall_rate,
        line_dash="dash",
        line_color=ACCENT,
        annotation_text=f"Company avg {overall_rate:.1f}%",
        annotation_position="top",
    )
    fig.update_yaxes(autorange="reversed", title_text="")
    fig.update_xaxes(title_text="Attrition rate (%)", ticksuffix="%")
    fig.update_traces(textposition="outside", cliponaxis=False)
    fig.update_layout(
        template="plotly_white",
        height=430,
        coloraxis_showscale=False,
        margin=dict(l=10, r=40, t=70, b=10),
        title_x=0.02,
    )
    return fig


def describe_top(table, column, overall_rate):
    top = table.loc[table["AttritionRate"].idxmax()]
    multiple = top["AttritionRate"] / overall_rate if overall_rate else 0.0
    return (
        f"<b>{top[column]}</b> has the highest attrition at <b>{top['AttritionRate']:.1f}%</b>, "
        f"about {multiple:.1f}x the company average of {overall_rate:.1f}% "
        f"({int(top['Exits'])} of {int(top['Employees'])} employees left)."
    )


def render_rate_pair(specs, overall_rate):
    """Two side-by-side charts, each followed by a plain-English takeaway."""
    columns = st.columns(len(specs))
    for container, (table, column, title) in zip(columns, specs):
        with container:
            if table is None:
                st.info(f"'{title}' is unavailable because the dataset has no matching column.")
                continue
            st.plotly_chart(plotly_rate_bar(table, column, title, overall_rate), width="stretch")
            callout(describe_top(table, column, overall_rate))


def render_core_questions(view, overall_rate):
    st.markdown("#### Core Business Questions: Deep Dive")
    if view.empty:
        st.warning("No employees match the current filters.")
        return

    st.markdown("##### Q1 · Which departments and job roles experience the highest attrition?")
    render_rate_pair(
        [
            (safe_table(view, "Department"), "Department", "Attrition by Department"),
            (safe_table(view, "JobRole"), "JobRole", "Attrition by Job Role"),
        ],
        overall_rate,
    )

    st.markdown("##### Q2 · Is attrition concentrated in specific age groups or tenure bands?")
    render_rate_pair(
        [
            (safe_table(view, "AgeGroup", core.AGE_LABELS), "AgeGroup", "Attrition by Age Group"),
            (safe_table(view, "TenureBand", core.TENURE_LABELS), "TenureBand", "Attrition by Tenure Band"),
        ],
        overall_rate,
    )

    st.markdown("##### Q3 · Do overtime and business travel contribute to attrition?")
    render_rate_pair(
        [
            (safe_table(view, "OverTime"), "OverTime", "Attrition by Overtime Status"),
            (safe_table(view, "BusinessTravel"), "BusinessTravel", "Attrition by Business Travel"),
        ],
        overall_rate,
    )

    st.markdown("##### Q4 · Are early-career employees leaving more often than experienced staff?")
    stage = safe_table(view, "CareerStage", core.CAREER_STAGES)
    if stage is None:
        st.info("Career stage cannot be derived because the dataset has no tenure or level column.")
        return
    left, right = st.columns([1, 1])
    with left:
        stacked = stage.assign(Retained=stage["Employees"] - stage["Exits"])
        fig = px.bar(
            stacked,
            x="CareerStage",
            y=["Retained", "Exits"],
            barmode="stack",
            color_discrete_map={"Retained": "#AED6F1", "Exits": "#E74C3C"},
            title="Headcount: Retained vs Exited by Career Stage",
            labels={"value": "Employees", "CareerStage": "Career stage", "variable": ""},
        )
        fig.update_layout(template="plotly_white", height=400, title_x=0.02,
                          margin=dict(l=10, r=10, t=60, b=10), legend_title_text="")
        st.plotly_chart(fig, width="stretch")
    with right:
        st.plotly_chart(plotly_rate_bar(stage, "CareerStage", "Attrition Rate by Career Stage", overall_rate),
                        width="stretch")
    rates = dict(zip(stage["CareerStage"], stage["AttritionRate"]))
    early = rates.get("Early-Career")
    experienced = rates.get("Experienced")
    if early is not None and experienced is not None:
        verdict = "Yes" if early > experienced else "No"
        callout(
            f"<b>Answer: {verdict}.</b> Early-career staff leave at <b>{early:.1f}%</b> compared with "
            f"<b>{experienced:.1f}%</b> for experienced staff, a gap of {early - experienced:+.1f} percentage points."
        )
    else:
        callout("There are not enough early-career and experienced employees in this view to compare them.")


# ---------------------------------------------------------------------------
# Tab 3: ML model and risk hotspots
# ---------------------------------------------------------------------------
def render_model(bundle, view):
    st.markdown("#### ML Model & Risk Hotspots")
    metrics = bundle["metrics"]
    results = metrics["results"]
    best = metrics["best_model"]
    best_scores = results[best]

    st.markdown("##### Model performance on the held-out test set")
    st.caption(
        f"Stratified 80/20 split (train {metrics['train_rows']:,} / test {metrics['test_rows']:,}), "
        "class_weight='balanced'. The best model is chosen by ROC-AUC."
    )
    cols = st.columns(5)
    for container, label in zip(cols, ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]):
        with container:
            kpi_card(label, f"{best_scores[label]:.3f}", f"{best} (best model)")

    comparison = pd.DataFrame(results).T.rename_axis("Model").reset_index()
    st.dataframe(comparison.round(3), hide_index=True, width="stretch")

    importance = bundle["importance"].sort_values("Importance")
    fig = px.bar(
        importance,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Reds",
        title=f"Top 10 Attrition Drivers · {best}",
    )
    fig.update_layout(template="plotly_white", height=460, coloraxis_showscale=False,
                      title_x=0.02, yaxis_title="", margin=dict(l=10, r=10, t=60, b=10))
    st.plotly_chart(fig, width="stretch")

    st.markdown("##### Risk hotspots: where High-Risk employees are concentrated")
    if view.empty:
        st.warning("No employees match the current filters.")
        return
    hotspots = core.build_hotspot_summary(view)
    top = hotspots.iloc[0]
    label = " · ".join(str(top[c]) for c in ["Department", "JobRole"] if c in hotspots.columns)
    callout(
        f"Highest concentration of High-Risk staff: <b>{label}</b> with <b>{top['HighRiskPct']:.1f}%</b> "
        f"of headcount in the High-Risk tier ({int(top['HighRiskCount'])} of {int(top['Headcount'])} employees)."
    )
    st.dataframe(
        hotspots,
        hide_index=True,
        width="stretch",
        column_config={
            "HighRiskPct": st.column_config.ProgressColumn("High-Risk share", format="%.1f%%", min_value=0, max_value=100),
            "HighRiskCount": st.column_config.NumberColumn("High-risk staff"),
            "Headcount": st.column_config.NumberColumn("Headcount"),
            "ActualAttritionRate": st.column_config.NumberColumn("Actual attrition", format="%.1f%%"),
            "AvgPredictedRisk": st.column_config.NumberColumn("Avg predicted risk", format="%.1f%%"),
        },
    )


# ---------------------------------------------------------------------------
# Tab 4: Live what-if predictor
# ---------------------------------------------------------------------------
def clamp(value, low, high):
    return int(min(max(round(float(value)), low), high))


def index_of(options, value):
    return options.index(value) if value in options else 0


def build_recommendations(tier, selections, career_level):
    actions = []
    if tier == "High Risk":
        actions.append(
            "<b>Priority:</b> hold a stay interview within two weeks and document the employee's "
            "career and workload concerns."
        )
    elif tier == "Medium Risk":
        actions.append("<b>Watch list:</b> add a quarterly check-in focused on workload, growth and recognition.")
    else:
        actions.append("<b>Maintain:</b> keep the standard engagement cadence; no immediate intervention is needed.")
    if selections.get("OverTime") == "Yes":
        actions.append(
            "<b>Workload:</b> cap sustained overtime, rotate on-call duties and offer time-in-lieu for extra hours."
        )
    if "frequ" in str(selections.get("BusinessTravel", "")).lower():
        actions.append(
            "<b>Travel:</b> move recurring meetings to hybrid formats and set a monthly travel ceiling for this role."
        )
    if selections.get("YearsAtCompany", 99) <= 2:
        actions.append(
            "<b>Early tenure:</b> assign a mentor and run structured 30/60/90-day check-ins with clear first-year goals."
        )
    if career_level == "Mid-Career":
        actions.append(
            "<b>Growth:</b> confirm promotion timing and a skills roadmap, since stalled progression is a common "
            "exit trigger at mid-career."
        )
    if career_level == "Experienced":
        actions.append(
            "<b>Recognition:</b> review compensation and stock-option eligibility and offer a leadership or "
            "specialist career track."
        )
    job_role = selections.get("JobRole")
    if job_role:
        actions.append(
            f"<b>Market check:</b> benchmark {job_role} pay and progression against peers, and review this role "
            "in the hotspot table on the ML tab."
        )
    return actions


def render_predictor(bundle):
    st.markdown("#### Live Employee Attrition Predictor")
    df = bundle["df"]
    defaults = bundle["defaults"]
    features = bundle["features"]
    pipeline = bundle["pipeline"]

    departments = sorted(df["Department"].unique()) if "Department" in df.columns else ["Unknown"]
    roles = sorted(df["JobRole"].unique()) if "JobRole" in df.columns else ["Unknown"]
    travel_options = sorted(df["BusinessTravel"].unique()) if "BusinessTravel" in df.columns else ["Unknown"]
    st.caption(
        "Describe an employee profile and run the trained model. Attributes not shown here are set to "
        "typical values from the workforce."
    )

    with st.form("attrition_predictor_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            department = st.selectbox("Department", departments, index=index_of(departments, defaults.get("Department")))
            age = st.slider("Age", 18, 65, clamp(defaults.get("Age", 35), 18, 65))
        with c2:
            job_role = st.selectbox("Job Role", roles, index=index_of(roles, defaults.get("JobRole")))
            years = st.slider("Years at Company", 0, 40, clamp(defaults.get("YearsAtCompany", 5), 0, 40))
        with c3:
            career_level = st.selectbox("Career Level", core.CAREER_STAGES, index=1)
            overtime = st.radio("Works Overtime", ["No", "Yes"], horizontal=True)
            travel = st.selectbox(
                "Business Travel", travel_options, index=index_of(travel_options, defaults.get("BusinessTravel"))
            )
        submitted = st.form_submit_button("Analyze Attrition Risk")

    if not submitted:
        st.info("Set the employee profile above and click **Analyze Attrition Risk** to see the result.")
        return

    selections = {
        "Department": department,
        "JobRole": job_role,
        "Age": float(age),
        "YearsAtCompany": float(years),
        "OverTime": overtime,
        "BusinessTravel": travel,
    }
    profile = core.career_stage_profile(df, career_level)
    if "JobLevel" in profile:
        selections["JobLevel"] = profile["JobLevel"]
    if "TotalWorkingYears" in profile:
        selections["TotalWorkingYears"] = max(float(years), profile["TotalWorkingYears"])

    row = core.build_prediction_row(features, defaults, selections)
    probability = float(pipeline.predict_proba(row)[0, 1])
    tier = core.risk_tier_for(probability)
    tier_color = RISK_COLORS[tier]

    left, right = st.columns([1.1, 1])
    with left:
        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=probability * 100,
                number={"suffix": "%", "valueformat": ".1f", "font": {"size": 46}},
                title={"text": "Attrition Probability"},
                gauge={
                    "axis": {"range": [0, 100], "ticksuffix": "%"},
                    "bar": {"color": tier_color},
                    "steps": [
                        {"range": [0, core.LOW_RISK_THRESHOLD * 100], "color": "#D5F5E3"},
                        {"range": [core.LOW_RISK_THRESHOLD * 100, core.HIGH_RISK_THRESHOLD * 100], "color": "#FDEBD0"},
                        {"range": [core.HIGH_RISK_THRESHOLD * 100, 100], "color": "#FADBD8"},
                    ],
                },
            )
        )
        gauge.update_layout(template="plotly_white", height=330, margin=dict(l=20, r=20, t=60, b=10))
        st.plotly_chart(gauge, width="stretch")
    with right:
        st.markdown(
            f'<div class="kpi" style="border-left-color:{tier_color}">'
            '<div class="kpi-label">Risk Tier</div>'
            f'<div style="margin-top:0.45rem">{tier_badge(tier)}</div>'
            '<div class="kpi-label" style="margin-top:1rem">Attrition Probability</div>'
            f'<div class="kpi-value">{probability * 100:.1f}%</div>'
            "</div>",
            unsafe_allow_html=True,
        )
        st.progress(min(max(probability, 0.0), 1.0), text=f"Predicted attrition risk: {probability * 100:.1f}%")

    st.markdown("##### Recommended HR Retention Actions")
    for action in build_recommendations(tier, selections, career_level):
        callout(action)


# ---------------------------------------------------------------------------
# Page assembly
# ---------------------------------------------------------------------------
def main():
    st.markdown(APP_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="hero"><div class="hero-kicker">PALO ALTO NETWORKS · PEOPLE ANALYTICS</div>'
        "<h1>Workforce Attrition Analytics</h1>"
        "<p>Where attrition is concentrated, what drives it, and which teams need retention action first.</p>"
        "</div>",
        unsafe_allow_html=True,
    )

    try:
        bundle = get_bundle()
    except (FileNotFoundError, ValueError) as error:
        st.error(f"The workforce dataset could not be loaded. {error}")
        st.stop()

    base, view = sidebar_filters(bundle["scored"])
    overall_rate = float(view[TARGET].mean() * 100) if not view.empty else 0.0

    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "📊 Executive Overview & KPIs",
            "🔍 Core Business Questions",
            "🤖 ML Model & Risk Hotspots",
            "🎯 Live Attrition Predictor",
        ]
    )
    with tab1:
        render_overview(view)
    with tab2:
        render_core_questions(view, overall_rate)
    with tab3:
        render_model(bundle, view)
    with tab4:
        render_predictor(bundle)


main()
