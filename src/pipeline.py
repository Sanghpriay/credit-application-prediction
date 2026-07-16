# Credit Application Prediction — Model Training & Evaluation Pipeline
#
# Predicts which existing customers are likely to apply for business credit
# in the near future, so relationship managers can prioritise proactive
# outreach instead of waiting for customers to self-initiate.
#
# Pipeline: median imputation -> IQR outlier clipping -> standardisation ->
# three benchmark classifiers (Logistic Regression, Random Forest, SVM-RBF)
# -> evaluation focused on ROC-AUC (the class imbalance makes accuracy
# misleading — a model that always predicts "no application" would already
# score ~90% accuracy while being useless).
#
# Usage:
#   python src/pipeline.py --data data/sample_data.csv --outdir results
#
# See README.md for the full write-up, methodology notes and results.

import argparse
import json
import time

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    PrecisionRecallDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

RANDOM_STATE = 123


def clip_outliers_iqr(df: pd.DataFrame, ref_df: pd.DataFrame) -> pd.DataFrame:
    """Clip numeric outliers to [Q1 - 1.5*IQR, Q3 + 1.5*IQR], bounds learned on ref_df only."""
    df_clean = df.copy()
    num_cols = ref_df.select_dtypes(include=["number"]).columns
    q1 = ref_df[num_cols].quantile(0.25)
    q3 = ref_df[num_cols].quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    df_clean[num_cols] = df_clean[num_cols].clip(lower=lower, upper=upper, axis=1)
    return df_clean


def prepare_data(data: pd.DataFrame):
    """Stratified train/test split, median imputation and IQR clipping (fit on train only)."""
    X = data.drop(columns=["target", "ID_code"])
    y = data["target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE
    )

    imputer = SimpleImputer(strategy="median")
    X_train_imp = pd.DataFrame(imputer.fit_transform(X_train), columns=X_train.columns)
    X_test_imp = pd.DataFrame(imputer.transform(X_test), columns=X_test.columns)

    X_train_clean = clip_outliers_iqr(X_train_imp, ref_df=X_train_imp)
    X_test_clean = clip_outliers_iqr(X_test_imp, ref_df=X_train_imp)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_clean)
    X_test_scaled = scaler.transform(X_test_clean)

    return X_train_clean, X_test_clean, X_train_scaled, X_test_scaled, y_train, y_test


def build_models():
    """Three benchmark classifiers, each with class_weight='balanced' to handle
    the ~90/10 class imbalance (Krawczyk, 2016)."""
    log_reg = LogisticRegression(class_weight="balanced", max_iter=5000, random_state=RANDOM_STATE)

    rf_clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,  # limits overfitting (Ying, 2019)
        min_samples_leaf=20,
        class_weight="balanced",
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    svm_clf = SVC(C=1.0, kernel="rbf", probability=True, class_weight="balanced", random_state=RANDOM_STATE)

    return {"Logistic Regression": log_reg, "SVM (RBF kernel)": svm_clf, "Random Forest": rf_clf}


def evaluate_models(models, X_train_clean, X_test_clean, X_train_scaled, X_test_scaled, y_train, y_test):
    """Fit each model and score Accuracy, Precision, Recall, F1 and ROC-AUC.
    AUC is the primary metric — it measures ranking quality independent of a
    decision threshold, which is what matters when RMs work down a prioritised
    call list rather than acting on a single yes/no cutoff (Hanley & McNeil, 1982)."""
    rows = []
    fitted = {}

    for name, model in models.items():
        uses_scaled = "Logistic" in name or "SVM" in name
        X_tr = X_train_scaled if uses_scaled else X_train_clean
        X_te = X_test_scaled if uses_scaled else X_test_clean

        t0 = time.time()
        model.fit(X_tr, y_train)
        elapsed = time.time() - t0

        y_pred = model.predict(X_te)
        y_prob = model.predict_proba(X_te)[:, 1]

        rows.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, y_pred),
            "Precision": precision_score(y_test, y_pred),
            "Recall": recall_score(y_test, y_pred),
            "F1-Score": f1_score(y_test, y_pred),
            "AUC": roc_auc_score(y_test, y_prob),
            "Train time (s)": round(elapsed, 1),
        })
        fitted[name] = (model, y_prob)
        print(f"{name:<22} AUC={rows[-1]['AUC']:.4f}  Recall={rows[-1]['Recall']:.4f}  "
              f"Precision={rows[-1]['Precision']:.4f}  ({elapsed:.1f}s)")

    return pd.DataFrame(rows), fitted


def save_charts(comparison_df, best_name, y_test, y_best_prob, outdir):
    # ROC curve
    plt.figure(figsize=(6, 5))
    RocCurveDisplay.from_predictions(y_test, y_best_prob)
    plt.title(f"ROC Curve – {best_name}")
    plt.tight_layout()
    plt.savefig(f"{outdir}/roc_curve.png", dpi=150)
    plt.close()

    # Precision-Recall curve
    plt.figure(figsize=(6, 5))
    PrecisionRecallDisplay.from_predictions(y_test, y_best_prob)
    plt.title(f"Precision–Recall Curve – {best_name}")
    plt.tight_layout()
    plt.savefig(f"{outdir}/precision_recall_curve.png", dpi=150)
    plt.close()

    # Model comparison bar chart
    plt.figure(figsize=(8, 5))
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "AUC"]
    x = np.arange(len(comparison_df))
    width = 0.15
    for i, m in enumerate(metrics):
        plt.bar(x + i * width, comparison_df[m], width, label=m)
    plt.xticks(x + width * 2, comparison_df["Model"], rotation=10)
    plt.ylabel("Score")
    plt.title("Model Performance Comparison")
    plt.legend(loc="lower right", fontsize=8)
    plt.ylim(0, 1.0)
    plt.tight_layout()
    plt.savefig(f"{outdir}/model_comparison.png", dpi=150)
    plt.close()

    # Decile uplift chart
    decile_df = pd.DataFrame({"y_true": y_test.values, "y_prob": y_best_prob})
    decile_df["decile"] = pd.qcut(decile_df["y_prob"], 10, labels=False, duplicates="drop")
    decile_df["decile"] = decile_df["decile"].max() - decile_df["decile"]  # 0 = top decile
    uplift = decile_df.groupby("decile")["y_true"].agg(["sum", "count"])
    uplift["capture_rate"] = uplift["sum"] / uplift["sum"].sum()
    uplift = uplift.sort_index()
    uplift.to_csv(f"{outdir}/decile_uplift.csv")

    plt.figure(figsize=(7, 5))
    plt.bar(uplift.index + 1, uplift["capture_rate"] * 100)
    plt.axhline(10, color="grey", linestyle="--", label="Random selection (10%)")
    plt.xlabel("Decile (1 = highest predicted score)")
    plt.ylabel("% of true applicants captured")
    plt.title(f"Business Uplift by Decile – {best_name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{outdir}/decile_uplift.png", dpi=150)
    plt.close()

    return uplift


def main():
    parser = argparse.ArgumentParser(description="Train and evaluate credit application prediction models.")
    parser.add_argument("--data", default="data/sample_data.csv", help="Path to input CSV")
    parser.add_argument("--outdir", default="results", help="Directory to write charts/metrics to")
    args = parser.parse_args()

    data = pd.read_csv(args.data)
    print(f"Loaded {args.data}: {data.shape[0]:,} rows, {data.shape[1]} columns")
    print("Target distribution:\n", data["target"].value_counts(normalize=True))

    X_train_clean, X_test_clean, X_train_scaled, X_test_scaled, y_train, y_test = prepare_data(data)
    models = build_models()

    print("\nTraining models...")
    comparison_df, fitted = evaluate_models(
        models, X_train_clean, X_test_clean, X_train_scaled, X_test_scaled, y_train, y_test
    )

    best_name = comparison_df.loc[comparison_df["AUC"].idxmax(), "Model"]
    _, y_best_prob = fitted[best_name]
    print(f"\nChosen model for deployment (highest AUC): {best_name}")

    comparison_df.to_csv(f"{args.outdir}/model_comparison.csv", index=False)
    uplift = save_charts(comparison_df, best_name, y_test, y_best_prob, args.outdir)

    top_decile_capture = uplift.loc[0, "capture_rate"]
    summary = {
        "best_model": best_name,
        "metrics": comparison_df.to_dict(orient="records"),
        "top_decile_capture_rate": float(top_decile_capture),
        "top_decile_uplift_x": float(top_decile_capture / 0.10),
    }
    with open(f"{args.outdir}/summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nTop decile captures {top_decile_capture:.1%} of all true applicants "
          f"({top_decile_capture / 0.10:.2f}x uplift vs. random selection)")
    print(f"\nDone. Charts and metrics saved to {args.outdir}/")


if __name__ == "__main__":
    main()
