import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Mall_Customers.csv")
PLOTS_PATH = os.path.join(BASE_DIR, "outputs", "plots")

def run_exploration():
    os.makedirs(PLOTS_PATH, exist_ok=True)
    df = pd.read_csv(DATA_PATH)

    print("\n===== FIRST 5 ROWS =====")
    print(df.head())
    print("\n===== DATASET SHAPE =====")
    print(df.shape)
    print("\n===== COLUMN NAMES =====")
    print(df.columns.tolist())
    print("\n===== MISSING VALUES =====")
    print(df.isnull().sum())
    print("\n===== BASIC STATISTICS =====")
    print(df.describe())

    # Age Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Age"], bins=20, color="steelblue", edgecolor="black")
    plt.title("Age Distribution")
    plt.xlabel("Age")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_PATH, "age_distribution.png"))
    plt.close()

    # Income Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Annual Income (k$)"], bins=20, color="green", edgecolor="black")
    plt.title("Annual Income Distribution")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_PATH, "income_distribution.png"))
    plt.close()

    # Spending Score Distribution
    plt.figure(figsize=(8, 5))
    sns.histplot(df["Spending Score (1-100)"], bins=20, color="orange", edgecolor="black")
    plt.title("Spending Score Distribution")
    plt.xlabel("Spending Score (1-100)")
    plt.ylabel("Count")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_PATH, "spending_distribution.png"))
    plt.close()

    # Income vs Spending Score
    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df, x="Annual Income (k$)", y="Spending Score (1-100)", hue="Gender", palette="Set1")
    plt.title("Income vs Spending Score (by Gender)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_PATH, "income_vs_spending.png"))
    plt.close()

    print(f"\n✅ All EDA plots saved to: {PLOTS_PATH}")
    return df

if __name__ == "__main__":
    run_exploration()