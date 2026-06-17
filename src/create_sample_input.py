import pandas as pd


X_TEST_PATH = "data/processed/X_test.csv"
Y_TEST_PATH = "data/processed/y_test.csv"

SAMPLE_INPUT_PATH = "data/processed/sample_transactions.csv"
SAMPLE_REFERENCE_PATH = "data/processed/sample_transactions_with_actual.csv"


def main():
    X_test = pd.read_csv(X_TEST_PATH)
    y_test = pd.read_csv(Y_TEST_PATH).squeeze("columns")

    sample_data = X_test.copy()
    sample_data["actual_class"] = y_test.values

    genuine_samples = sample_data[sample_data["actual_class"] == 0].sample(
        n=5,
        random_state=42
    )

    fraud_samples = sample_data[sample_data["actual_class"] == 1].sample(
        n=5,
        random_state=42
    )

    final_sample = pd.concat([genuine_samples, fraud_samples])
    final_sample = final_sample.sample(frac=1, random_state=42).reset_index(drop=True)

    sample_input = final_sample.drop("actual_class", axis=1)

    sample_input.to_csv(SAMPLE_INPUT_PATH, index=False)
    final_sample.to_csv(SAMPLE_REFERENCE_PATH, index=False)

    print("Sample input file created successfully.")
    print(f"Input saved at: {SAMPLE_INPUT_PATH}")
    print(f"Reference with actual labels saved at: {SAMPLE_REFERENCE_PATH}")
    print("Shape:", sample_input.shape)

    print("\nActual class distribution in sample:")
    print(final_sample["actual_class"].map({0: "Genuine", 1: "Fraud"}).value_counts())


if __name__ == "__main__":
    main()