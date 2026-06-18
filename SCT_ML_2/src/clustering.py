import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "data", "Mall_Customers.csv")
PLOTS_PATH = os.path.join(BASE_DIR, "outputs", "plots")

def run_elbow_method(df):
    os.makedirs(PLOTS_PATH, exist_ok=True)
    X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

    inertia = []
    k_range = range(1, 11)
    for k in k_range:
        km = KMeans(n_clusters=k, init="k-means++", random_state=42, n_init=10)
        km.fit(X)
        inertia.append(km.inertia_)

    plt.figure(figsize=(8, 5))
    plt.plot(k_range, inertia, marker="o", color="red", linewidth=2)
    plt.title("Elbow Method — Finding Optimal K")
    plt.xlabel("Number of Clusters (K)")
    plt.ylabel("Inertia (WCSS)")
    plt.xticks(k_range)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_PATH, "elbow_method.png"))
    plt.close()
    print("✅ Elbow method plot saved.")

def run_clustering(df):
    os.makedirs(PLOTS_PATH, exist_ok=True)
    X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

    kmeans = KMeans(n_clusters=5, init="k-means++", random_state=42, n_init=10)
    df = df.copy()
    df["Cluster"] = kmeans.fit_predict(X)

    colors = ["red", "blue", "green", "cyan", "magenta"]
    labels = [
        "Low Income, Low Spend",
        "High Income, Low Spend",
        "Mid Income, Mid Spend",
        "Low Income, High Spend",
        "High Income, High Spend"
    ]

    plt.figure(figsize=(10, 6))
    for i in range(5):
        cluster_data = X[df["Cluster"] == i]
        plt.scatter(
            cluster_data.iloc[:, 0],
            cluster_data.iloc[:, 1],
            c=colors[i],
            label=f"Cluster {i + 1}",
            s=60,
            alpha=0.8
        )

    plt.scatter(
        kmeans.cluster_centers_[:, 0],
        kmeans.cluster_centers_[:, 1],
        s=250,
        marker="X",
        c="black",
        label="Centroids",
        zorder=5
    )

    plt.title("Customer Segments (K-Means, K=5)")
    plt.xlabel("Annual Income (k$)")
    plt.ylabel("Spending Score (1-100)")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOTS_PATH, "customer_segments.png"))
    plt.close()

    print("✅ Clustering complete. customer_segments.png saved.")
    return df, kmeans

if __name__ == "__main__":
    df = pd.read_csv(DATA_PATH)
    run_elbow_method(df)
    df, kmeans = run_clustering(df)