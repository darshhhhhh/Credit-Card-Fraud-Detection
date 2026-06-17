import argparse
import joblib
import pandas as pd


MODEL_PATH = "models/random_forest_model.joblib"
THRESHOLD = 0.30


def load_model():
    model = joblib.load(MODEL_PATH)
    return model


def load_input_data(input_path):
    data = pd.read_csv(input_path)
    return data


def predict_transactions(model, data):
    fraud_probabilities = model.predict_proba(data)[:, 1]

    predictions = (fraud_probabilities >= THRESHOLD).astype(int)

    results = data.copy()
    results["fraud_probability"] = fraud_probabilities
    results["prediction"] = predictions
    results["prediction_label"] = results["prediction"].map({
        0: "Genuine",
        1: "Fraud"
    })

    return results


def main():
    parser = argparse.ArgumentParser(
        description="Predict credit card fraud using trained Random Forest model."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Path to input CSV file containing transaction features."
    )

    parser.add_argument(
        "--output",
        default="outputs/reports/predictions.csv",
        help="Path to save prediction results."
    )

    args = parser.parse_args()

    print("Loading model...")
    model = load_model()

    print("Loading input data...")
    data = load_input_data(args.input)

    print("Making predictions...")
    results = predict_transactions(model, data)

    results.to_csv(args.output, index=False)

    print("Prediction completed successfully.")
    print(f"Results saved at: {args.output}")

    print("\nPrediction Summary:")
    print(results["prediction_label"].value_counts())


if __name__ == "__main__":
    main()