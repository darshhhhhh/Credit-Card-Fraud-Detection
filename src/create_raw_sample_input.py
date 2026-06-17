import pandas as pd


RAW_DATA_PATH = "data/raw/creditcard.csv"
OUTPUT_INPUT_PATH = "data/processed/raw_sample_transactions.csv"
OUTPUT_REFERENCE_PATH = "data/processed/raw_sample_transactions_with_actual.csv"


def main():
    df = pd.read_csv(RAW_DATA_PATH)

    genuine_samples = df[df["Class"] == 0].sample(
        n=5,
        random_state=42
    )

    fraud_samples = df[df["Class"] == 1].sample(
        n=5,
        random_state=42
    )

    final_sample = pd.concat([genuine_samples, fraud_samples])
    final_sample = final_sample.sample(frac=1, random_state=42).reset_index(drop=True)

    input_data = final_sample.drop("Class", axis=1)

    input_data.to_csv(OUTPUT_INPUT_PATH, index=False)
    final_sample.to_csv(OUTPUT_REFERENCE_PATH, index=False)

    print("Raw sample input created successfully.")
    print(f"Input saved at: {OUTPUT_INPUT_PATH}")
    print(f"Reference saved at: {OUTPUT_REFERENCE_PATH}")

    print("\nActual class distribution:")
    print(final_sample["Class"].map({0: "Genuine", 1: "Fraud"}).value_counts())


if __name__ == "__main__":
    main()