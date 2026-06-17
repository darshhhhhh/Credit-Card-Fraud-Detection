import argparse
import os
import joblib
import pandas as pd


MODEL_PATH = "models/random_forest_model.joblib"
SCALER_PATH = "models/robust_scaler.joblib"
THRESHOLD = 0.30

OUTPUT_DIR = "outputs/reports"


def load_model_and_scaler():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)

    return model, scaler


def load_input_data(input_path):
    data = pd.read_csv(input_path)
    return data


def validate_input_columns(data):
    expected_columns = ["Time"] + [f"V{i}" for i in range(1, 29)] + ["Amount"]

    missing_columns = [col for col in expected_columns if col not in data.columns]
    extra_columns = [col for col in data.columns if col not in expected_columns]

    if missing_columns:
        raise ValueError(f"Missing required columns: {missing_columns}")

    if extra_columns:
        raise ValueError(f"Unexpected extra columns found: {extra_columns}")

    return data[expected_columns]


def preprocess_input(data, scaler):
    processed_data = data.copy()

    columns_to_scale = ["Time", "Amount"]

    processed_data[columns_to_scale] = scaler.transform(
        processed_data[columns_to_scale]
    )

    return processed_data


def predict_transactions(model, processed_data):
    fraud_probabilities = model.predict_proba(processed_data)[:, 1]

    predictions = (fraud_probabilities >= THRESHOLD).astype(int)

    results = processed_data.copy()
    results["fraud_probability"] = fraud_probabilities
    results["prediction"] = predictions
    results["prediction_label"] = results["prediction"].map({
        0: "Genuine",
        1: "Fraud"
    })

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Predict credit card fraud from raw transaction data."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to raw input CSV file."
    )

    parser.add_argument(
        "--output",
        default=f"{OUTPUT_DIR}/raw_predictions.csv",
        help="Path to save prediction results."
    )

    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    print("Loading model and scaler...")
    model, scaler = load_model_and_scaler()

    print("Loading raw input data...")
    raw_data = load_input_data(args.input)

    print("Validating input columns...")
    raw_data = validate_input_columns(raw_data)

    print("Preprocessing raw data...")
    processed_data = preprocess_input(raw_data, scaler)

    print("Making predictions...")
    results = predict_transactions(model, processed_data)

    results.to_csv(args.output, index=False)

    print("\nPrediction completed successfully.")
    print(f"Results saved at: {args.output}")

    print("\nPrediction Summary:")
    print(results["prediction_label"].value_counts())


if __name__ == "__main__":
    main()