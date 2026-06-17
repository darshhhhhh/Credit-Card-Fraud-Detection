import os
import pandas as pd
import matplotlib.pyplot as plt


REPORTS_DIR = "outputs/reports"
FIGURES_DIR = "outputs/figures"


def create_directories():
    os.makedirs(REPORTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)


def create_model_comparison():
    results = [
        {
            "model": "Logistic Regression Baseline",
            "threshold": 0.50,
            "accuracy": 0.9992,
            "precision": 0.8289,
            "recall": 0.6429,
            "f1_score": 0.7241,
            "roc_auc": 0.9572,
            "pr_auc": 0.7388
        },
        {
            "model": "Logistic Regression Class Weight",
            "threshold": 0.50,
            "accuracy": 0.9755,
            "precision": 0.0609,
            "recall": 0.9184,
            "f1_score": 0.1142,
            "roc_auc": 0.9720,
            "pr_auc": 0.7175
        },
        {
            "model": "Random Forest Default",
            "threshold": 0.50,
            "accuracy": 0.9995,
            "precision": 0.9600,
            "recall": 0.7347,
            "f1_score": 0.8324,
            "roc_auc": 0.9529,
            "pr_auc": 0.8597
        },
        {
            "model": "Random Forest Tuned",
            "threshold": 0.30,
            "accuracy": None,
            "precision": 0.9318,
            "recall": 0.8367,
            "f1_score": 0.8817,
            "roc_auc": 0.9529,
            "pr_auc": 0.8597
        }
    ]

    comparison_df = pd.DataFrame(results)

    output_path = f"{REPORTS_DIR}/model_comparison.csv"
    comparison_df.to_csv(output_path, index=False)

    print("Model comparison saved successfully.")
    print(f"Saved at: {output_path}")

    return comparison_df


def plot_model_comparison(comparison_df):
    metrics = ["precision", "recall", "f1_score", "pr_auc"]

    plot_df = comparison_df.set_index("model")[metrics]

    plot_df.plot(kind="bar", figsize=(10, 6))
    plt.title("Model Performance Comparison")
    plt.xlabel("Model")
    plt.ylabel("Score")
    plt.xticks(rotation=25, ha="right")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/model_comparison.png")
    plt.close()

    print(f"Model comparison plot saved at: {FIGURES_DIR}/model_comparison.png")


def main():
    create_directories()

    comparison_df = create_model_comparison()

    print("\nModel Comparison:")
    print(comparison_df)

    plot_model_comparison(comparison_df)

    print("\nPhase 11 completed successfully.")


if __name__ == "__main__":
    main()