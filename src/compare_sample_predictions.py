import pandas as pd

REFERENCE_PATH = "data/processed/sample_transactions_with_actual.csv"
PREDICTIONS_PATH = "outputs/reports/predictions.csv"
OUTPUT_PATH = "outputs/reports/sample_prediction_comparison.csv"


def main():
    reference_df = pd.read_csv(REFERENCE_PATH)
    predictions_df = pd.read_csv(PREDICTIONS_PATH)

    comparison_df = predictions_df.copy()
    comparison_df["actual_class"] = reference_df["actual_class"]

    comparison_df["actual_label"] = comparison_df["actual_class"].map({
        0: "Genuine",
        1: "Fraud"
    })

    comparison_df["correct_prediction"] = (
        comparison_df["prediction"] == comparison_df["actual_class"]
    )

    comparison_df.to_csv(OUTPUT_PATH, index=False)

    print("Sample prediction comparison completed.")
    print(f"Saved at: {OUTPUT_PATH}")

    print("\nActual vs Predicted:")
    print(
        comparison_df[
            ["actual_label", "prediction_label", "fraud_probability", "correct_prediction"]
        ]
    )

    print("\nCorrect predictions:")
    print(comparison_df["correct_prediction"].value_counts())


if __name__ == "__main__":
    main()