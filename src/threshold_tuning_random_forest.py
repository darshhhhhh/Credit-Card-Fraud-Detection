import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    precision_recall_curve,
    average_precision_score
)


PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"
REPORTS_DIR = "outputs/reports"
FIGURES_DIR = "outputs/figures"

MODEL_PATH = f"{MODELS_DIR}/random_forest_model.joblib"


def create_directories():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)


def load_data_and_model():
    X_test = pd.read_csv(f"{PROCESSED_DIR}/X_test.csv")
    y_test = pd.read_csv(f"{PROCESSED_DIR}/y_test.csv").squeeze("columns")

    model = joblib.load(MODEL_PATH)

    return X_test, y_test, model


def evaluate_thresholds(y_test, y_proba):
    results = []

    thresholds = np.arange(0.01, 1.00, 0.01)

    for threshold in thresholds:
        y_pred = (y_proba >= threshold).astype(int)

        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)

        cm = confusion_matrix(y_test, y_pred)
        tn, fp, fn, tp = cm.ravel()

        results.append({
            "threshold": round(threshold, 2),
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "true_negatives": tn,
            "false_positives": fp,
            "false_negatives": fn,
            "true_positives": tp
        })

    return pd.DataFrame(results)


def save_threshold_results(results_df):
    path = f"{REPORTS_DIR}/random_forest_threshold_tuning_results.csv"
    results_df.to_csv(path, index=False)

    print(f"\nThreshold tuning results saved at: {path}")


def print_best_thresholds(results_df):
    print("\nTop 10 thresholds by F1-score:")
    print(
        results_df.sort_values(by="f1_score", ascending=False)
        .head(10)
        .to_string(index=False)
    )

    print("\nBest thresholds with recall >= 0.80:")
    recall_filtered = results_df[results_df["recall"] >= 0.80]

    if len(recall_filtered) > 0:
        print(
            recall_filtered.sort_values(by="precision", ascending=False)
            .head(10)
            .to_string(index=False)
        )
    else:
        print("No threshold found with recall >= 0.80.")


def plot_precision_recall_curve(y_test, y_proba):
    precision, recall, thresholds = precision_recall_curve(y_test, y_proba)
    pr_auc = average_precision_score(y_test, y_proba)

    plt.figure(figsize=(8, 5))
    plt.plot(recall, precision)
    plt.title(f"Precision-Recall Curve - Random Forest | PR-AUC: {pr_auc:.4f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/precision_recall_curve_random_forest.png")
    plt.close()

    print(
        "Precision-Recall curve saved at: "
        f"{FIGURES_DIR}/precision_recall_curve_random_forest.png"
    )


def save_best_threshold_report(results_df):
    best_row = results_df.sort_values(by="f1_score", ascending=False).iloc[0]

    report_path = f"{REPORTS_DIR}/random_forest_best_threshold_report.txt"

    with open(report_path, "w") as file:
        file.write("Random Forest Best Threshold Report\n")
        file.write("-----------------------------------\n")
        file.write(f"Best threshold by F1-score: {best_row['threshold']}\n")
        file.write(f"Precision: {best_row['precision']:.4f}\n")
        file.write(f"Recall: {best_row['recall']:.4f}\n")
        file.write(f"F1-score: {best_row['f1_score']:.4f}\n")
        file.write(f"True Negatives: {int(best_row['true_negatives'])}\n")
        file.write(f"False Positives: {int(best_row['false_positives'])}\n")
        file.write(f"False Negatives: {int(best_row['false_negatives'])}\n")
        file.write(f"True Positives: {int(best_row['true_positives'])}\n")

    print(f"Best threshold report saved at: {report_path}")


def main():
    create_directories()

    print("Loading test data and Random Forest model...")
    X_test, y_test, model = load_data_and_model()

    print("Generating fraud probabilities...")
    y_proba = model.predict_proba(X_test)[:, 1]

    print("Evaluating thresholds...")
    results_df = evaluate_thresholds(y_test, y_proba)

    save_threshold_results(results_df)
    print_best_thresholds(results_df)
    plot_precision_recall_curve(y_test, y_proba)
    save_best_threshold_report(results_df)

    print("\nPhase 8 completed successfully.")


if __name__ == "__main__":
    main()