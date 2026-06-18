import pandas as pd
import matplotlib.pyplot as plt
import os


def explore_data(df):

    print("\nDataset Shape:")
    print(df.shape)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nStatistics:")
    print(df.describe())

    os.makedirs(
        "outputs/plots",
        exist_ok=True
    )

    # Living Area vs Price

    plt.figure(figsize=(8, 5))

    plt.scatter(
        df["GrLivArea"],
        df["SalePrice"]
    )

    plt.xlabel("Living Area (sq ft)")
    plt.ylabel("Sale Price")
    plt.title("Sale Price vs Living Area")

    plt.savefig(
        "outputs/plots/price_vs_area.png"
    )

    plt.close()

    # Bedrooms vs Price

    plt.figure(figsize=(8, 5))

    plt.scatter(
        df["BedroomAbvGr"],
        df["SalePrice"]
    )

    plt.xlabel("Bedrooms")
    plt.ylabel("Sale Price")
    plt.title("Sale Price vs Bedrooms")

    plt.savefig(
        "outputs/plots/price_vs_bedrooms.png"
    )

    plt.close()

    # Bathrooms vs Price

    plt.figure(figsize=(8, 5))

    plt.scatter(
        df["FullBath"],
        df["SalePrice"]
    )

    plt.xlabel("Bathrooms")
    plt.ylabel("Sale Price")
    plt.title("Sale Price vs Bathrooms")

    plt.savefig(
        "outputs/plots/price_vs_bathrooms.png"
    )

    plt.close()

    print("\nEDA Complete")