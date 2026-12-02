"""Training pipeline for ScholarScope: Predictive Analytics for Student Performance."""

from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "student_data.csv"
MODEL_PATH = BASE_DIR / "model" / "linear_model.pkl"
OUTPUTS_DIR = BASE_DIR / "outputs"

FEATURE_COLS = ["studytime", "G1", "G2", "absences", "failures", "internet", "higher"]
FEATURE_LABELS = {
    "studytime": "Weekly Study Time",
    "G1": "Prior Grade 1 (G1)",
    "G2": "Prior Grade 2 (G2)",
    "absences": "Total Absences",
    "failures": "Past Failures",
    "internet": "Internet Access",
    "higher": "Higher Ed Aspiration",
}
TIER_LABELS = ["At-Risk/Fail (<40%)", "Pass (40%–74%)", "Distinction (≥75%)"]


def generate_synthetic_dataset(n_rows: int = 400, seed: int = 42) -> pd.DataFrame:
    """Generate a realistic 400-row synthetic dataset matching the UCI Student Performance schema."""
    rng = np.random.default_rng(seed)

    studytime = rng.choice([1, 2, 3, 4], size=n_rows, p=[0.24, 0.44, 0.22, 0.10])
    failures = rng.choice([0, 1, 2, 3], size=n_rows, p=[0.74, 0.15, 0.07, 0.04])
    internet = rng.choice(["yes", "no"], size=n_rows, p=[0.82, 0.18])
    higher = rng.choice(["yes", "no"], size=n_rows, p=[0.88, 0.12])

    absences = np.clip(rng.negative_binomial(n=2, p=0.25, size=n_rows), 0, 35)

    # Prior grades influenced by studytime, failures, higher ed aspiration, and absences
    higher_num = (higher == "yes").astype(float)
    internet_num = (internet == "yes").astype(float)

    g1_base = (
        9.5
        + 0.85 * studytime
        - 2.1 * failures
        + 1.3 * higher_num
        + 0.4 * internet_num
        - 0.06 * absences
        + rng.normal(0, 2.2, size=n_rows)
    )
    g1 = np.clip(np.round(g1_base), 0, 20).astype(int)

    g2_base = (
        0.5
        + 0.85 * g1
        + 0.45 * studytime
        - 0.55 * failures
        + 0.4 * higher_num
        - 0.05 * absences
        + rng.normal(0, 1.3, size=n_rows)
    )
    g2 = np.clip(np.round(g2_base), 0, 20).astype(int)

    g3_base = (
        0.35 * g1
        + 0.65 * g2
        + 0.35 * studytime
        - 0.65 * failures
        + 0.55 * higher_num
        + 0.30 * internet_num
        - 0.08 * absences
        + rng.normal(0, 1.15, size=n_rows)
    )
    g3 = np.clip(np.round(g3_base), 0, 20).astype(int)

    return pd.DataFrame(
        {
            "studytime": studytime,
            "G1": g1,
            "G2": g2,
            "absences": absences,
            "failures": failures,
            "internet": internet,
            "higher": higher,
            "G3": g3,
        }
    )


def load_or_create_dataset(path: Path = DATA_PATH) -> pd.DataFrame:
    """Load dataset from CSV, or generate and save a synthetic fallback if missing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        df = pd.read_csv(path)
    else:
        df = generate_synthetic_dataset(n_rows=400, seed=42)
        df.to_csv(path, index=False)
    return df


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean duplicates/missing values and encode binary categoricals."""
    cleaned = df.copy()
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)

    for col in ["studytime", "G1", "G2", "absences", "failures", "G3"]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
            if cleaned[col].isna().any():
                cleaned[col] = cleaned[col].fillna(cleaned[col].median())

    for col in ["internet", "higher"]:
        if col in cleaned.columns:
            if cleaned[col].dtype == object or str(cleaned[col].dtype) == "string":
                mode_val = cleaned[col].mode().iloc[0] if not cleaned[col].mode().empty else "yes"
                cleaned[col] = cleaned[col].fillna(mode_val).astype(str).str.strip().str.lower()
                cleaned[col] = cleaned[col].map({"yes": 1, "no": 0}).fillna(1).astype(int)
            else:
                cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").fillna(1).astype(int)

    return cleaned


def score_to_tier(score_pct: float) -> str:
    """Map a percentage score (0-100) to a grade tier."""
    if score_pct >= 75.0:
        return TIER_LABELS[2]
    if score_pct >= 40.0:
        return TIER_LABELS[1]
    return TIER_LABELS[0]


def save_static_charts(
    df_clean: pd.DataFrame,
    y_test_pct: np.ndarray,
    y_pred_pct: np.ndarray,
    cm: np.ndarray,
) -> None:
    """Save high-resolution static PNG charts for the final PDF report."""
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="notebook")

    # 1. Correlation Heatmap
    fig, ax = plt.subplots(figsize=(9, 7), dpi=300)
    corr = df_clean[FEATURE_COLS + ["G3"]].corr(numeric_only=True)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="Blues",
        center=0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Feature Correlation Heatmap (UCI Student Performance)", fontsize=13, fontweight="bold", pad=14)
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "correlation_heatmap.png", dpi=300)
    plt.close(fig)

    # 2. Actual vs Predicted Scatter Plot
    fig, ax = plt.subplots(figsize=(8, 6), dpi=300)
    ax.scatter(y_test_pct, y_pred_pct, alpha=0.72, color="#1E3A8A", edgecolors="white", linewidth=0.6, s=55)
    min_val = min(0.0, float(np.min(y_test_pct)), float(np.min(y_pred_pct)))
    max_val = max(100.0, float(np.max(y_test_pct)), float(np.max(y_pred_pct)))
    ax.plot([min_val, max_val], [min_val, max_val], linestyle="--", color="#DC2626", linewidth=1.8, label="Ideal Fit (y = x)")
    ax.set_xlim(0, 105)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Actual Final Score (%)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Predicted Final Score (%)", fontsize=11, fontweight="bold")
    ax.set_title("Actual vs. Predicted Final Exam Scores", fontsize=13, fontweight="bold", pad=12)
    ax.legend(frameon=True)
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "actual_vs_predicted.png", dpi=300)
    plt.close(fig)

    # 3. Grade-Tier Confusion Matrix
    fig, ax = plt.subplots(figsize=(7.5, 6), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=TIER_LABELS,
        yticklabels=TIER_LABELS,
        linewidths=0.8,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_xlabel("Predicted Grade Tier", fontsize=11, fontweight="bold")
    ax.set_ylabel("Actual Grade Tier", fontsize=11, fontweight="bold")
    ax.set_title("Grade-Tier Confusion Matrix (Test Set)", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=15, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    fig.savefig(OUTPUTS_DIR / "confusion_matrix.png", dpi=300)
    plt.close(fig)


def train_and_evaluate() -> dict:
    """Run full preprocessing, Linear Regression training, evaluation, and artifact export."""
    raw_df = load_or_create_dataset(DATA_PATH)
    clean_df = preprocess_data(raw_df)

    X = clean_df[FEATURE_COLS]
    y = clean_df["G3"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred_raw = model.predict(X_test)
    y_test_pct = np.clip(y_test.to_numpy(dtype=float) * 5.0, 0.0, 100.0)
    y_pred_pct = np.clip(y_pred_raw * 5.0, 0.0, 100.0)

    r2 = float(r2_score(y_test_pct, y_pred_pct))
    mae_pct = float(mean_absolute_error(y_test_pct, y_pred_pct))
    rmse_pct = float(np.sqrt(mean_squared_error(y_test_pct, y_pred_pct)))

    y_test_tiers = [score_to_tier(val) for val in y_test_pct]
    y_pred_tiers = [score_to_tier(val) for val in y_pred_pct]

    cm = confusion_matrix(y_test_tiers, y_pred_tiers, labels=TIER_LABELS)
    acc = float(accuracy_score(y_test_tiers, y_pred_tiers))
    prec = float(precision_score(y_test_tiers, y_pred_tiers, labels=TIER_LABELS, average="weighted", zero_division=0))
    rec = float(recall_score(y_test_tiers, y_pred_tiers, labels=TIER_LABELS, average="weighted", zero_division=0))
    f1 = float(f1_score(y_test_tiers, y_pred_tiers, labels=TIER_LABELS, average="weighted", zero_division=0))

    save_static_charts(clean_df, y_test_pct, y_pred_pct, cm)

    artifact = {
        "model": model,
        "features": FEATURE_COLS,
        "feature_labels": FEATURE_LABELS,
        "feature_means": X_train.mean().to_dict(),
        "tier_labels": TIER_LABELS,
        "metrics": {
            "r2": r2,
            "mae_pct": mae_pct,
            "rmse_pct": rmse_pct,
            "accuracy": acc,
            "precision": prec,
            "recall": rec,
            "f1": f1,
            "confusion_matrix": cm.tolist(),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
        },
        "test_results": {
            "actual_pct": y_test_pct.tolist(),
            "predicted_pct": y_pred_pct.tolist(),
        },
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, MODEL_PATH)
    return artifact


if __name__ == "__main__":
    result = train_and_evaluate()
    m = result["metrics"]
    print(f"Model trained and saved to {MODEL_PATH}")
    print(f"Dataset rows: {m['train_rows'] + m['test_rows']} (Train: {m['train_rows']}, Test: {m['test_rows']})")
    print(f"R2: {m['r2']:.4f} | MAE: {m['mae_pct']:.2f}% | RMSE: {m['rmse_pct']:.2f}%")
    print(f"Tier Accuracy: {m['accuracy']:.4f} | Precision: {m['precision']:.4f} | Recall: {m['recall']:.4f} | F1: {m['f1']:.4f}")
