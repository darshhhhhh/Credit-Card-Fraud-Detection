import os
import pandas as pd
import matplotlib.pyplot as plt

DATA_PATH = "data/raw/creditcard.csv"
FIGURES_DIR = "outputs/figures"
REPORTS_DIR = "outputs/reports"


def create_directories():
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(REPORTS_DIR, exist_ok=True)


def load_data():
    return pd.read_csv(DATA_PATH)


def analyze_class_distribution(df):
    class_counts = df["Class"].value_counts().sort_index()
    class_percentages = df["Class"].value_counts(normalize=True).sort_index() * 100

    summary = pd.DataFrame({
        "Class": ["Genuine", "Fraud"],
        "Count": class_counts.values,
        "Percentage": class_percentages.values
    })

    print("\nClass Distribution:")
    print(summary)

    summary.to_csv(f"{REPORTS_DIR}/class_distribution.csv", index=False)

    plt.figure(figsize=(6, 4))
    plt.bar(summary["Class"], summary["Count"])
    plt.title("Class Distribution: Genuine vs Fraud")
    plt.xlabel("Transaction Class")
    plt.ylabel("Number of Transactions")
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/class_distribution.png")
    plt.close()


def analyze_amount_distribution(df):
    amount_stats = df.groupby("Class")["Amount"].describe()
    print("\nTransaction Amount Statistics:")
    print(amount_stats)

    amount_stats.to_csv(f"{REPORTS_DIR}/amount_statistics.csv")

    genuine_amounts = df[df["Class"] == 0]["Amount"].sample(
        n=10000,
        random_state=42
    )

    fraud_amounts = df[df["Class"] == 1]["Amount"]

    plt.figure(figsize=(8, 5))
    plt.hist(genuine_amounts, bins=50, alpha=0.7, label="Genuine")
    plt.hist(fraud_amounts, bins=50, alpha=0.7, label="Fraud")
    plt.title("Transaction Amount Distribution")
    plt.xlabel("Transaction Amount")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{FIGURES_DIR}/amount_distribution.png")
    plt.close()


def main():
    create_directories()

    df = load_data()

    print("EDA started...")
    print("Dataset shape:", df.shape)

    analyze_class_distribution(df)
    analyze_amount_distribution(df)

    print("\nEDA completed successfully.")
    print(f"Figures saved in: {FIGURES_DIR}")
    print(f"Reports saved in: {REPORTS_DIR}")


if __name__ == "__main__":
    main()