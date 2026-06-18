import pandas as pd
import os


def export_predictions(
    predictions,
    filename
):

    os.makedirs(
        "outputs",
        exist_ok=True
    )

    prediction_df = pd.DataFrame(
        predictions,
        columns=["SalePrice"]
    )

    prediction_df.to_csv(
        f"outputs/{filename}",
        index=False
    )

    print(
        f"{filename} Exported"
    )