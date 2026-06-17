import os
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler


DATA_PATH = "data/raw/creditcard.csv"
PROCESSED_DIR = "data/processed"
MODELS_DIR = "models"

TEST_SIZE = 0.2
RANDOM_STATE = 42


def create_directories():
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)


def load_data():
    df = pd.read_csv(DATA_PATH)
    return df


def split_features_target(df):
    X = df.drop("Class", axis=1)
    y = df["Class"]

    return X, y


def split_train_test(X, y):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y
    )

    return X_train, X_test, y_train, y_test


def scale_features(X_train, X_test):
    columns_to_scale = ["Time", "Amount"]

    scaler = RobustScaler()

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[columns_to_scale] = scaler.fit_transform(
        X_train[columns_to_scale]
    )

    X_test_scaled[columns_to_scale] = scaler.transform(
        X_test[columns_to_scale]
    )

    joblib.dump(scaler, f"{MODELS_DIR}/robust_scaler.joblib")

    return X_train_scaled, X_test_scaled


def save_processed_data(X_train, X_test, y_train, y_test):
    X_train.to_csv(f"{PROCESSED_DIR}/X_train.csv", index=False)
    X_test.to_csv(f"{PROCESSED_DIR}/X_test.csv", index=False)
    y_train.to_csv(f"{PROCESSED_DIR}/y_train.csv", index=False)
    y_test.to_csv(f"{PROCESSED_DIR}/y_test.csv", index=False)


def print_split_summary(y_train, y_test):
    print("\nTraining target distribution:")
    print(y_train.value_counts())
    print(y_train.value_counts(normalize=True) * 100)

    print("\nTesting target distribution:")
    print(y_test.value_counts())
    print(y_test.value_counts(normalize=True) * 100)


def main():
    create_directories()

    print("Loading dataset...")
    df = load_data()

    print("Dataset shape:", df.shape)

    print("\nSplitting features and target...")
    X, y = split_features_target(df)

    print("Feature shape:", X.shape)
    print("Target shape:", y.shape)

    print("\nSplitting into training and testing data...")
    X_train, X_test, y_train, y_test = split_train_test(X, y)

    print("X_train shape:", X_train.shape)
    print("X_test shape:", X_test.shape)
    print("y_train shape:", y_train.shape)
    print("y_test shape:", y_test.shape)

    print_split_summary(y_train, y_test)

    print("\nScaling Time and Amount columns...")
    X_train_scaled, X_test_scaled = scale_features(X_train, X_test)

    print("\nSaving processed data...")
    save_processed_data(X_train_scaled, X_test_scaled, y_train, y_test)

    print("\nData preprocessing completed successfully.")
    print(f"Processed files saved in: {PROCESSED_DIR}")
    print(f"Scaler saved in: {MODELS_DIR}/robust_scaler.joblib")


if __name__ == "__main__":
    main()