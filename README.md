# ScholarScope — Predictive Analytics for Student Performance

**ScholarScope** is an interactive Machine Learning web application built with **Python**, **scikit-learn**, **Plotly**, and **Streamlit** for **Project-1: Predictive Analytics for Student Performance in Exams**.

It uses a **Linear Regression** model trained on the UCI Student Performance schema (`studytime`, `G1`, `G2`, `absences`, `failures`, `internet`, `higher` → `G3`) to forecast final exam scores (0–100%), stratify academic risk, and surface actionable recommendations.

---

## Project Structure

```text
scholarscope/
├── data/
│   └── student_data.csv          # UCI-schema dataset (auto-generated 400-row fallback if missing)
├── model/
│   └── linear_model.pkl          # Saved Linear Regression model, feature metadata & evaluation metrics
├── outputs/
│   ├── correlation_heatmap.png   # High-resolution static report chart
│   ├── actual_vs_predicted.png   # High-resolution static report chart
│   └── confusion_matrix.png      # High-resolution static report chart
├── .streamlit/
│   └── config.toml               # Corporate-academic light theme (#1E3A8A primary accent)
├── train_model.py                # Data preprocessing, model training, evaluation & chart export
├── app.py                        # 3-tab Streamlit dashboard
├── requirements.txt              # Python dependencies
└── README.md
```

---

## Quick Start

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Train the model & generate report artifacts**
   ```bash
   python train_model.py
   ```
   - If `data/student_data.csv` is absent, `train_model.py` automatically generates a realistic 400-row synthetic dataset matching the UCI schema.
   - Saves `model/linear_model.pkl` and high-resolution PNG charts in `outputs/`.

3. **Launch the Streamlit dashboard**
   ```bash
   streamlit run app.py
   ```

---

## Dashboard Features

- **Sidebar Quick-Test Presets:** One-click `"Load Top Student"`, `"Load Average Student"`, and `"Load At-Risk Student"` profiles.
- **Tab 1 — Individual Student Predictor ("What-If" Simulator):** Interactive sliders/toggles, live KPI card + Plotly Gauge Chart (0–100%), color-coded Risk Indicator Badge, personalized actionable insights, and a Linear Regression feature impact breakdown.
- **Tab 2 — Batch Prediction (Teacher Mode):** Upload a class CSV (or download the built-in sample CSV), score all students in one click, view class-level KPIs and a Grade-Tier donut chart, and export `scholarscope_predictions.csv`.
- **Tab 3 — EDA & Model Performance:** Interactive correlation heatmap, Actual vs. Predicted scatter plot with ideal-fit line, Study Time vs. Final Score distribution, R²/MAE/RMSE metrics, and Grade-Tier Confusion Matrix (`Distinction ≥ 75%`, `Pass 40%–74%`, `At-Risk/Fail < 40%`).
