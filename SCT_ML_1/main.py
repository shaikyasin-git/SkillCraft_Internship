import pandas as pd
import os

from src.explore import explore_data
from src.preprocess import preprocess_data
from src.train import train_model
from src.evaluate import evaluate_model
from src.save_model import save_model
from src.export_predictions import export_predictions

def main():
    os.makedirs(
    "outputs/reports",
    exist_ok=True
)

train_df = pd.read_csv(
    "data/train.csv"
)

explore_data(
    train_df
)

(
    X_train,
    X_test,
    y_train,
    y_test,
    scaler,
    features
) = preprocess_data(
    train_df
)

model = train_model(
    X_train,
    y_train
)

(
    predictions,
    mae,
    mse,
    rmse,
    r2
) = evaluate_model(
    model,
    X_test,
    y_test
)

save_model(
    model,
    scaler
)

export_predictions(
    predictions,
    "validation_predictions.csv"
)

# Final Submission

test_df = pd.read_csv(
    "data/test.csv"
)

X_final = test_df[
    features
]

X_final_scaled = scaler.transform(
    X_final
)

final_predictions = model.predict(
    X_final_scaled
)

submission = pd.DataFrame({
    "Id": test_df["Id"],
    "SalePrice": final_predictions
})

submission.to_csv(
    "outputs/final_submission.csv",
    index=False
)

print(
    "Final Submission Created"
)

# Report Generation

with open(
    "outputs/reports/report.txt",
    "w"
) as file:

    file.write("SKILLCRAFT ML TASK 1 REPORT\n")
    file.write("=" * 50 + "\n\n")

    file.write("PROJECT TITLE:\n")
    file.write(
        "House Price Prediction Using Linear Regression\n\n"
    )

    file.write("OBJECTIVE:\n")
    file.write(
        "To predict house prices using housing characteristics such as "
        "living area, number of bedrooms, and number of bathrooms.\n\n"
    )

    file.write("DATASET:\n")
    file.write(
        "Ames Housing Dataset\n\n"
    )

    file.write("FEATURES USED:\n")
    file.write("1. GrLivArea\n")
    file.write("2. BedroomAbvGr\n")
    file.write("3. FullBath\n\n")

    file.write("MACHINE LEARNING MODEL:\n")
    file.write("Linear Regression\n\n")

    file.write("MODEL PERFORMANCE:\n\n")
    file.write(f"MAE  : {mae:.2f}\n")
    file.write(f"MSE  : {mse:.2f}\n")
    file.write(f"RMSE : {rmse:.2f}\n")
    file.write(f"R²   : {r2:.4f}\n\n")

    file.write("GENERATED OUTPUTS:\n\n")
    file.write(
        "1. Validation Predictions (validation_predictions.csv)\n"
    )
    file.write(
        "2. Final Submission File (final_submission.csv)\n"
    )
    file.write(
        "3. Actual vs Predicted Plot\n"
    )
    file.write(
        "4. Residual Plot\n"
    )
    file.write(
        "5. Living Area vs Price Plot\n"
    )
    file.write(
        "6. Bedrooms vs Price Plot\n"
    )
    file.write(
        "7. Bathrooms vs Price Plot\n"
    )
    file.write(
        "8. Trained Model File (linear_regression_model.pkl)\n"
    )
    file.write(
        "9. Scaler File (scaler.pkl)\n\n"
    )

    file.write("PROJECT WORKFLOW:\n\n")
    file.write("1. Data Exploration\n")
    file.write("2. Data Preprocessing\n")
    file.write("3. Feature Selection\n")
    file.write("4. Feature Scaling\n")
    file.write("5. Model Training\n")
    file.write("6. Model Evaluation\n")
    file.write("7. Prediction Generation\n")
    file.write("8. Model Persistence\n\n")

    file.write("CONCLUSION:\n\n")

    file.write(
        "The Linear Regression model was successfully trained and "
        "evaluated for house price prediction. The project demonstrates "
        "the complete Machine Learning workflow including data exploration, "
        "preprocessing, model training, evaluation, prediction generation, "
        "and model persistence.\n\n"
    )

    file.write(
        "The project satisfies all requirements specified in "
        "SkillCraft Technology Machine Learning Internship Task 1.\n\n"
    )

    file.write("=" * 50 + "\n")
    file.write("END OF REPORT\n")

print(
    "\nProject Completed Successfully"
)


if __name__ == "__main__":
    main()
