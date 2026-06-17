import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)


PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"
REPORTS_DIR = "outputs/reports"
FIGURES_DIR = "outputs/figures"

MODEL_PATH = f"{MODELS_DIR}/logistic_regression_class_weight.joblib"


def create_directories():
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)


def load_processed_data():
    X_train = pd.read_csv(f"{PROCESSED_DIR}/X_train.csv")
    X_test = pd.read_csv(f"{PROCESSED_DIR}/X_test.csv")

    y_train = pd.read_csv(f"{PROCESSED_DIR}/y_train.csv").squeeze("columns")
    y_test = pd.read_csv(f"{PROCESSED_DIR}/y_test.csv").squeeze("columns")

    return X_train, X_test, y_train, y_test


def train_model(X_train, y_train):
    model = LogisticRegression(
        max_iter=1000,
        random_state=42,
        class_weight="balanced"
    )

    model.fit(X_train, y_train)

    return model


def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    pr_auc = average_precision_score(y_test, y_pred_proba)

    print("\nLogistic Regression with Class Weight Results")
    print("---------------------------------------------")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print(f"PR-AUC    : {pr_auc:.4f}")

    print("\nClassification Report:")
    report = classification_report(y_test, y_pred, zero_division=0)
    print(report)

    return {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "classification_report": report,
        "confusion_matrix": confusion_matrix(y_test, y_pred)
    }


def save_reports(metrics):
    report_path = f"{REPORTS_DIR}/logistic_regression_class_weight_report.txt"

    with open(report_path, "w") as file:
        file.write("Logistic Regression with Class Weight Results\n")
        file.write("---------------------------------------------\n")
        file.write(f"Accuracy  : {metrics['accuracy']:.4f}\n")
        file.write(f"Precision : {metrics['precision']:.4f}\n")
        file.write(f"Recall    : {metrics['recall']:.4f}\n")
        file.write(f"F1-score  : {metrics['f1_score']:.4f}\n")
        file.write(f"ROC-AUC   : {metrics['roc_auc']:.4f}\n")
        file.write(f"PR-AUC    : {metrics['pr_auc']:.4f}\n\n")
        file.write("Classification Report:\n")
        file.write(metrics["classification_report"])

    print(f"\nReport saved at: {report_path}")


def save_confusion_matrix(metrics):
    cm = metrics["confusion_matrix"]

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Genuine", "Fraud"]
    )

    display.plot(values_format="d")
    plt.title("Confusion Matrix - Logistic Regression Class Weight")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/logistic_regression_class_weight_confusion_matrix.png")
    plt.close()

    print(
        "Confusion matrix saved at: "
        f"{FIGURES_DIR}/logistic_regression_class_weight_confusion_matrix.png"
    )


def save_model(model):
    joblib.dump(model, MODEL_PATH)
    print(f"Model saved at: {MODEL_PATH}")


def main():
    create_directories()

    print("Loading processed data...")
    X_train, X_test, y_train, y_test = load_processed_data()

    print("Training data shape:", X_train.shape)
    print("Testing data shape:", X_test.shape)

    print("\nTraining Logistic Regression with class_weight='balanced'...")
    model = train_model(X_train, y_train)

    print("\nEvaluating model...")
    metrics = evaluate_model(model, X_test, y_test)

    save_reports(metrics)
    save_confusion_matrix(metrics)
    save_model(model)

    print("\nPhase 5 completed successfully.")


if __name__ == "__main__":
    main()