import os
import joblib


def save_model(
    model,
    scaler
):

    os.makedirs(
        "models",
        exist_ok=True
    )

    joblib.dump(
        model,
        "models/linear_regression_model.pkl"
    )

    joblib.dump(
        scaler,
        "models/scaler.pkl"
    )

    print(
        "Model Saved Successfully"
    )