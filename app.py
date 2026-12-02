"""ScholarScope — Predictive Analytics for Student Performance in Exams."""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from train_model import (
    DATA_PATH,
    FEATURE_COLS,
    FEATURE_LABELS,
    MODEL_PATH,
    TIER_LABELS,
    load_or_create_dataset,
    preprocess_data,
    score_to_tier,
    train_and_evaluate,
)

st.set_page_config(
    page_title="ScholarScope | Student Performance Analytics",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Corporate-Academic Light Theme Styling
st.markdown(
    """
    <style>
    .main-header {
        background: linear-gradient(135deg, #1E3A8A 0%, #1E40AF 100%);
        padding: 1.4rem 1.8rem;
        border-radius: 12px;
        color: #FFFFFF;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 12px rgba(30, 58, 138, 0.12);
    }
    .main-header h1 {
        margin: 0;
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #FFFFFF;
    }
    .main-header p {
        margin: 0.3rem 0 0 0;
        font-size: 0.98rem;
        color: #DBEAFE;
    }
    .metric-card {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #1E3A8A;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin-bottom: 0.8rem;
    }
    .metric-label {
        font-size: 0.82rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #475569;
        margin-bottom: 0.25rem;
    }
    .metric-value {
        font-size: 2.1rem;
        font-weight: 800;
        color: #0F172A;
        line-height: 1.1;
    }
    .status-pill {
        display: inline-block;
        padding: 0.45rem 0.95rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.92rem;
        margin-top: 0.35rem;
    }
    .pill-distinction {
        background-color: #DCFCE7;
        color: #166534;
        border: 1px solid #86EFAC;
    }
    .pill-pass {
        background-color: #FEF9C3;
        color: #854D0E;
        border: 1px solid #FDE047;
    }
    .pill-risk {
        background-color: #FEE2E2;
        color: #991B1B;
        border: 1px solid #FCA5A5;
    }
    .insight-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        margin-bottom: 0.6rem;
        color: #1E293B;
        font-size: 0.93rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_model_artifact() -> dict:
    """Load saved Linear Regression model artifact, or train if missing."""
    if not MODEL_PATH.exists() or not DATA_PATH.exists():
        return train_and_evaluate()
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_dataset() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Load raw and preprocessed dataset."""
    raw_df = load_or_create_dataset(DATA_PATH)
    clean_df = preprocess_data(raw_df)
    return raw_df, clean_df


PRESETS = {
    "top": {
        "g1": 17,
        "g2": 18,
        "studytime": 4,
        "failures": 0,
        "absences": 1,
        "internet": "yes",
        "higher": "yes",
    },
    "average": {
        "g1": 11,
        "g2": 12,
        "studytime": 2,
        "failures": 0,
        "absences": 5,
        "internet": "yes",
        "higher": "yes",
    },
    "risk": {
        "g1": 6,
        "g2": 5,
        "studytime": 1,
        "failures": 2,
        "absences": 18,
        "internet": "no",
        "higher": "no",
    },
}

STUDYTIME_OPTIONS = {
    1: "1 — Low (< 2 hrs/week)",
    2: "2 — Moderate (2–5 hrs/week)",
    3: "3 — High (5–10 hrs/week)",
    4: "4 — Very High (> 10 hrs/week)",
}


def init_session_state() -> None:
    """Initialize default widget state for Tab 1."""
    for key, val in PRESETS["average"].items():
        if key not in st.session_state:
            st.session_state[key] = val


def apply_preset(preset_key: str) -> None:
    """Update session state to a quick-test student profile."""
    for key, val in PRESETS[preset_key].items():
        st.session_state[key] = val


def classify_student(score_pct: float) -> tuple[str, str, str]:
    """Return (badge_label, css_class, hex_color) for a percentage score."""
    if score_pct >= 75.0:
        return "🟢 Distinction / High Performer", "pill-distinction", "#16A34A"
    if score_pct >= 40.0:
        return "🟡 Pass / Needs Focus", "pill-pass", "#CA8A04"
    return "🔴 At-Risk of Failing", "pill-risk", "#DC2626"


def build_actionable_insights(
    g1: int,
    g2: int,
    studytime: int,
    failures: int,
    absences: int,
    internet: str,
    higher: str,
    pred_pct: float,
) -> list[str]:
    """Generate personalized, rule-based academic recommendations."""
    insights = []

    if absences >= 12:
        insights.append(
            f"**High Absence Alert ({absences} absences):** Missed classes strongly correlate with lower final scores. "
            "Schedule weekly catch-up sessions and establish an attendance check-in plan."
        )
    elif absences >= 6:
        insights.append(
            f"**Moderate Absences ({absences} absences):** Attendance is slipping slightly. "
            "Review lecture notes for missed sessions to prevent knowledge gaps before finals."
        )

    if studytime <= 1:
        insights.append(
            "**Low Weekly Study Time (< 2 hrs/week):** Increasing structured study time to at least 2–5 hours/week "
            "with spaced repetition can meaningfully improve retention."
        )
    elif studytime == 2 and pred_pct < 75:
        insights.append(
            "**Study Time Opportunity:** Moving from 2–5 hrs/week to 5–10 hrs/week of focused practice "
            "(past papers + active recall) can help push scores into the Distinction tier."
        )

    if g2 < g1:
        insights.append(
            f"**Declining Grade Trajectory (G1: {g1}/20 → G2: {g2}/20):** Recent performance dipped. "
            "Target the specific topics covered during Period 2 for immediate remediation."
        )
    elif g2 > g1:
        insights.append(
            f"**Positive Momentum (G1: {g1}/20 → G2: {g2}/20):** Upward trend detected. "
            "Maintain current study habits through exam week."
        )

    if failures > 0:
        insights.append(
            f"**Prior Academic Setbacks ({failures} past failure{'s' if failures > 1 else ''}):** "
            "Pair the student with peer tutoring or guided office hours to reinforce foundational concepts."
        )

    if internet == "no":
        insights.append(
            "**Limited Home Internet Access:** Provide offline study packets, downloaded practice sets, "
            "or scheduled school library/lab access."
        )

    if higher == "no" and pred_pct < 75:
        insights.append(
            "**Motivation & Goal Setting:** Explore post-secondary or career pathways with an academic advisor "
            "to strengthen long-term engagement."
        )

    if not insights:
        insights.append(
            "**Strong Academic Standing:** All behavioral and prior-grade indicators are healthy. "
            "Focus on timed mock exams and stretch problem sets to sustain top performance."
        )

    return insights


def render_gauge(score_pct: float, accent_color: str) -> go.Figure:
    """Create a clean Plotly Gauge Chart (0-100%)."""
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=round(score_pct, 1),
            number={"suffix": "%", "font": {"size": 34, "color": "#0F172A"}},
            title={"text": "Predicted Final Score", "font": {"size": 15, "color": "#475569"}},
            gauge={
                "axis": {"range": [0, 100], "tickwidth": 1, "tickcolor": "#64748B"},
                "bar": {"color": accent_color, "thickness": 0.28},
                "bgcolor": "#FFFFFF",
                "borderwidth": 1,
                "bordercolor": "#E2E8F0",
                "steps": [
                    {"range": [0, 40], "color": "#FEE2E2"},
                    {"range": [40, 75], "color": "#FEF9C3"},
                    {"range": [75, 100], "color": "#DCFCE7"},
                ],
                "threshold": {
                    "line": {"color": "#1E3A8A", "width": 3},
                    "thickness": 0.75,
                    "value": score_pct,
                },
            },
        )
    )
    fig.update_layout(
        height=270,
        margin=dict(l=20, r=20, t=45, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"family": "Inter, sans-serif"},
    )
    return fig


def main() -> None:
    init_session_state()
    artifact = get_model_artifact()
    raw_df, clean_df = get_dataset()

    model = artifact["model"]
    feature_means = artifact["feature_means"]
    metrics = artifact["metrics"]
    test_results = artifact["test_results"]

    # Sidebar
    with st.sidebar:
        st.markdown("## 🎓 ScholarScope")
        st.caption("*Predictive Analytics for Student Exam Performance*")
        st.divider()

        st.markdown("### ⚡ Quick-Test Presets")
        st.caption("Load a representative student profile with one click:")
        if st.button("Load Top Student", use_container_width=True, type="primary"):
            apply_preset("top")
        if st.button("Load Average Student", use_container_width=True):
            apply_preset("average")
        if st.button("Load At-Risk Student", use_container_width=True):
            apply_preset("risk")

        st.divider()
        st.markdown("### 🧭 Navigation Guide")
        st.markdown(
            "- **Individual Predictor:** Simulate a student's final exam score & drivers.\n"
            "- **Batch Prediction:** Upload a class CSV for bulk scoring & export.\n"
            "- **EDA & Model Performance:** Inspect correlations, accuracy & confusion matrix."
        )
        st.divider()
        st.caption(
            f"Model: Linear Regression (`scikit-learn`)  \n"
            f"Test R²: **{metrics['r2']:.3f}** | RMSE: **{metrics['rmse_pct']:.1f}%**"
        )

    # Top Banner
    st.markdown(
        """
        <div class="main-header">
            <h1>ScholarScope — Student Performance Predictive Analytics</h1>
            <p>Linear Regression forecasting, risk stratification, and actionable academic insights (UCI Student Performance Schema)</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tab1, tab2, tab3 = st.tabs(
        [
            "🎯 Individual Student Predictor",
            "📋 Batch Prediction (Teacher Mode)",
            "📊 EDA & Model Performance",
        ]
    )

    # ------------------------------------------------------------------
    # TAB 1: Individual Student Predictor ("What-If" Simulator)
    # ------------------------------------------------------------------
    with tab1:
        left_col, right_col = st.columns([1.0, 1.25], gap="large")

        with left_col:
            st.subheader("Student Profile Inputs")
            st.caption("Adjust academic and behavioral metrics to simulate the final exam outcome.")

            g1 = st.slider("Prior Grade 1 (G1, 0–20)", min_value=0, max_value=20, key="g1")
            g2 = st.slider("Prior Grade 2 (G2, 0–20)", min_value=0, max_value=20, key="g2")
            studytime = st.select_slider(
                "Weekly Study Time",
                options=[1, 2, 3, 4],
                format_func=lambda x: STUDYTIME_OPTIONS[x],
                key="studytime",
            )
            failures = st.slider("Past Failures", min_value=0, max_value=4, key="failures")
            absences = st.slider("Total Absences", min_value=0, max_value=35, key="absences")

            c1, c2 = st.columns(2)
            with c1:
                internet = st.selectbox("Internet Access", options=["yes", "no"], key="internet")
            with c2:
                higher = st.selectbox("Higher Education Aspiration", options=["yes", "no"], key="higher")

        input_row = pd.DataFrame(
            [
                {
                    "studytime": studytime,
                    "G1": g1,
                    "G2": g2,
                    "absences": absences,
                    "failures": failures,
                    "internet": 1 if internet == "yes" else 0,
                    "higher": 1 if higher == "yes" else 0,
                }
            ]
        )[FEATURE_COLS]

        raw_pred_g3 = float(model.predict(input_row)[0])
        pred_pct = float(np.clip(raw_pred_g3 * 5.0, 0.0, 100.0))
        badge_text, pill_class, accent_color = classify_student(pred_pct)

        with right_col:
            st.subheader("Live Prediction & Insights")
            kpi_col, gauge_col = st.columns([1.0, 1.15], gap="medium")

            with kpi_col:
                st.markdown(
                    f"""
                    <div class="metric-card">
                        <div class="metric-label">Predicted Final Score</div>
                        <div class="metric-value">{pred_pct:.1f}%</div>
                        <div style="color:#64748B; font-size:0.85rem; margin-top:0.25rem;">
                            Equivalent G3: <strong>{pred_pct / 5.0:.1f} / 20</strong>
                        </div>
                        <div class="status-pill {pill_class}">{badge_text}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                st.markdown("**Personalized Actionable Insights**")
                for tip in build_actionable_insights(
                    g1, g2, studytime, failures, absences, internet, higher, pred_pct
                ):
                    st.markdown(f'<div class="insight-box">{tip}</div>', unsafe_allow_html=True)

            with gauge_col:
                st.plotly_chart(render_gauge(pred_pct, accent_color), use_container_width=True)

            # Feature Impact Breakdown (relative to average training student, in percentage points)
            st.markdown("#### Feature Impact Breakdown (vs. Average Student)")
            impacts = []
            for feat, coef in zip(FEATURE_COLS, model.coef_):
                val = float(input_row[feat].iloc[0])
                mean_val = float(feature_means[feat])
                delta_pct = float(coef * (val - mean_val) * 5.0)
                impacts.append(
                    {
                        "Feature": FEATURE_LABELS[feat],
                        "Impact (%)": delta_pct,
                        "Direction": "Positive Push" if delta_pct >= 0 else "Negative Pull",
                    }
                )
            impact_df = pd.DataFrame(impacts).sort_values("Impact (%)", ascending=True)

            fig_impact = px.bar(
                impact_df,
                x="Impact (%)",
                y="Feature",
                orientation="h",
                color="Direction",
                color_discrete_map={"Positive Push": "#16A34A", "Negative Pull": "#DC2626"},
                text=impact_df["Impact (%)"].map(lambda v: f"{v:+.1f}%"),
            )
            fig_impact.update_traces(textposition="outside")
            fig_impact.update_layout(
                height=300,
                margin=dict(l=10, r=30, t=20, b=20),
                xaxis_title="Contribution to Final Score (percentage points)",
                yaxis_title="",
                legend_title="",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#F8FAFC",
            )
            fig_impact.add_vline(x=0, line_width=1.2, line_color="#475569")
            st.plotly_chart(fig_impact, use_container_width=True)

    # ------------------------------------------------------------------
    # TAB 2: Batch Prediction (Teacher Mode)
    # ------------------------------------------------------------------
    with tab2:
        st.subheader("Batch Prediction (Teacher Mode)")
        st.caption(
            "Upload a class roster CSV matching the UCI schema (`studytime`, `G1`, `G2`, `absences`, `failures`, `internet`, `higher`) "
            "to score all students at once."
        )

        sample_df = raw_df[FEATURE_COLS].head(25)
        st.download_button(
            label="📥 Download Sample CSV (25 Students)",
            data=sample_df.to_csv(index=False).encode("utf-8"),
            file_name="sample_students.csv",
            mime="text/csv",
        )

        uploaded_file = st.file_uploader("Upload Student CSV", type=["csv"])

        if uploaded_file is not None:
            batch_raw = pd.read_csv(uploaded_file)
            missing_cols = [c for c in FEATURE_COLS if c not in batch_raw.columns]
            if missing_cols:
                st.error(f"Uploaded CSV is missing required columns: {', '.join(missing_cols)}")
            else:
                batch_clean = preprocess_data(batch_raw)
                preds_g3 = model.predict(batch_clean[FEATURE_COLS])
                preds_pct = np.clip(preds_g3 * 5.0, 0.0, 100.0)

                results_df = batch_raw.copy()
                results_df["Predicted_Score_%"] = np.round(preds_pct, 1)
                results_df["Risk_Status"] = [score_to_tier(v) for v in preds_pct]

                # Summary KPIs
                k1, k2, k3, k4 = st.columns(4)
                k1.metric("Total Students", len(results_df))
                k2.metric("Class Average", f"{results_df['Predicted_Score_%'].mean():.1f}%")
                distinction_cnt = int((results_df["Predicted_Score_%"] >= 75.0).sum())
                risk_cnt = int((results_df["Predicted_Score_%"] < 40.0).sum())
                k3.metric("Distinction (≥75%)", distinction_cnt)
                k4.metric("At-Risk (<40%)", risk_cnt)

                table_col, chart_col = st.columns([1.45, 1.0], gap="large")
                with table_col:
                    st.markdown("#### Predicted Class Roster")
                    st.dataframe(results_df, use_container_width=True, height=380)
                    st.download_button(
                        label="📤 Download Predictions CSV",
                        data=results_df.to_csv(index=False).encode("utf-8"),
                        file_name="scholarscope_predictions.csv",
                        mime="text/csv",
                        type="primary",
                    )

                with chart_col:
                    st.markdown("#### Class Grade-Tier Distribution")
                    tier_counts = (
                        results_df["Risk_Status"]
                        .value_counts()
                        .reindex(TIER_LABELS, fill_value=0)
                        .reset_index()
                    )
                    tier_counts.columns = ["Tier", "Students"]
                    fig_donut = px.pie(
                        tier_counts,
                        names="Tier",
                        values="Students",
                        hole=0.52,
                        color="Tier",
                        color_discrete_map={
                            TIER_LABELS[0]: "#DC2626",
                            TIER_LABELS[1]: "#EAB308",
                            TIER_LABELS[2]: "#16A34A",
                        },
                    )
                    fig_donut.update_traces(textposition="inside", textinfo="percent+label")
                    fig_donut.update_layout(
                        height=380,
                        margin=dict(l=10, r=10, t=20, b=20),
                        showlegend=False,
                        paper_bgcolor="rgba(0,0,0,0)",
                    )
                    st.plotly_chart(fig_donut, use_container_width=True)
        else:
            st.info("Upload a CSV file above (or download the sample CSV first) to run batch predictions.")

    # ------------------------------------------------------------------
    # TAB 3: EDA & Model Performance
    # ------------------------------------------------------------------
    with tab3:
        st.subheader("Model Evaluation & Exploratory Data Analysis")

        # Regression + Classification Metrics Row
        m1, m2, m3, m4, m5, m6 = st.columns(6)
        m1.metric("R² Score", f"{metrics['r2']:.3f}")
        m2.metric("MAE", f"{metrics['mae_pct']:.2f}%")
        m3.metric("RMSE", f"{metrics['rmse_pct']:.2f}%")
        m4.metric("Tier Accuracy", f"{metrics['accuracy'] * 100:.1f}%")
        m5.metric("Weighted Precision", f"{metrics['precision'] * 100:.1f}%")
        m6.metric("Weighted F1", f"{metrics['f1'] * 100:.1f}%")

        st.divider()

        eda_col1, eda_col2 = st.columns(2, gap="large")

        with eda_col1:
            st.markdown("#### Feature Correlation Heatmap")
            corr_matrix = clean_df[FEATURE_COLS + ["G3"]].corr(numeric_only=True).round(2)
            fig_corr = px.imshow(
                corr_matrix,
                text_auto=True,
                color_continuous_scale="Blues",
                aspect="auto",
                zmin=-1,
                zmax=1,
            )
            fig_corr.update_layout(
                height=420,
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_corr, use_container_width=True)

        with eda_col2:
            st.markdown("#### Actual vs. Predicted Final Score (Test Set)")
            avp_df = pd.DataFrame(
                {
                    "Actual (%)": test_results["actual_pct"],
                    "Predicted (%)": test_results["predicted_pct"],
                }
            )
            fig_avp = px.scatter(
                avp_df,
                x="Actual (%)",
                y="Predicted (%)",
                opacity=0.78,
                color_discrete_sequence=["#1E3A8A"],
            )
            fig_avp.add_trace(
                go.Scatter(
                    x=[0, 100],
                    y=[0, 100],
                    mode="lines",
                    name="Ideal Fit (y = x)",
                    line=dict(color="#DC2626", dash="dash", width=2),
                )
            )
            fig_avp.update_layout(
                height=420,
                xaxis_range=[0, 105],
                yaxis_range=[0, 105],
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#F8FAFC",
            )
            st.plotly_chart(fig_avp, use_container_width=True)

        perf_col1, perf_col2 = st.columns(2, gap="large")

        with perf_col1:
            st.markdown("#### Prior Grade (G2) & Study Time vs. Final Score (%)")
            dist_df = clean_df.copy()
            dist_df["Final Score (%)"] = dist_df["G3"] * 5.0
            dist_df["Study Time"] = dist_df["studytime"].map(STUDYTIME_OPTIONS)
            fig_dist = px.box(
                dist_df,
                x="Study Time",
                y="Final Score (%)",
                color="Study Time",
                points="all",
                color_discrete_sequence=["#93C5FD", "#60A5FA", "#2563EB", "#1E3A8A"],
            )
            fig_dist.update_layout(
                height=400,
                showlegend=False,
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="#F8FAFC",
            )
            st.plotly_chart(fig_dist, use_container_width=True)

        with perf_col2:
            st.markdown("#### Grade-Tier Confusion Matrix")
            cm = np.array(metrics["confusion_matrix"])
            fig_cm = px.imshow(
                cm,
                x=TIER_LABELS,
                y=TIER_LABELS,
                text_auto=True,
                color_continuous_scale="Blues",
                labels=dict(x="Predicted Grade Tier", y="Actual Grade Tier", color="Count"),
            )
            fig_cm.update_layout(
                height=340,
                margin=dict(l=10, r=10, t=20, b=10),
                paper_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig_cm, use_container_width=True)
            st.caption(
                "**Tier Mapping Methodology:** Continuous regression outputs (0–100%) are stratified into three "
                "academic tiers — **Distinction** (≥ 75%), **Pass** (40%–74%), and **At-Risk/Fail** (< 40%) — "
                "to evaluate classification accuracy, precision, recall, and F1-score alongside R², MAE, and RMSE."
            )


if __name__ == "__main__":
    main()
