import pandas as pd

DATA_PATH = "data/raw/creditcard.csv"


def main():
    df = pd.read_csv(DATA_PATH)

    print("Dataset loaded successfully.")
    print("Shape:", df.shape)

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nFirst 5 rows:")
    print(df.head())

    print("\nMissing values:")
    print(df.isnull().sum())

    print("\nClass distribution:")
    print(df["Class"].value_counts())

    print("\nClass distribution percentage:")
    print(df["Class"].value_counts(normalize=True) * 100)


if __name__ == "__main__":
    main()