from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

import numpy as np
import matplotlib.pyplot as plt
import os


def evaluate_model(
    model,
    X_test,
    y_test
):

    predictions = model.predict(X_test)

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    mse = mean_squared_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(mse)

    r2 = r2_score(
        y_test,
        predictions
    )

    print("\nModel Evaluation")
    print(f"MAE : {mae:.2f}")
    print(f"MSE : {mse:.2f}")
    print(f"RMSE: {rmse:.2f}")
    print(f"R²  : {r2:.4f}")

    os.makedirs(
        "outputs/plots",
        exist_ok=True
    )

    # Actual vs Predicted

    plt.figure(figsize=(8, 5))

    plt.scatter(
        y_test,
        predictions
    )

    plt.xlabel("Actual House Price")
    plt.ylabel("Predicted House Price")
    plt.title("Actual vs Predicted House Prices")

    plt.savefig(
        "outputs/plots/actual_vs_predicted.png"
    )

    plt.close()

    # Residual Plot

    residuals = y_test - predictions

    plt.figure(figsize=(8, 5))

    plt.scatter(
        predictions,
        residuals
    )

    plt.axhline(
        y=0,
        linestyle="--"
    )

    plt.xlabel("Predicted Price")
    plt.ylabel("Residuals")
    plt.title("Residual Plot")

    plt.savefig(
        "outputs/plots/residual_plot.png"
    )

    plt.close()

    return (
        predictions,
        mae,
        mse,
        rmse,
        r2
    )