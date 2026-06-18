# House Price Prediction Using Linear Regression

## SkillCraft Technology - Machine Learning Internship

### Task 1: House Price Prediction

---

## Project Overview

This project aims to predict house prices using a Linear Regression model based on three important housing features:

* Living Area (GrLivArea)
* Number of Bedrooms (BedroomAbvGr)
* Number of Bathrooms (FullBath)

The project follows a complete Machine Learning workflow including data exploration, preprocessing, model training, evaluation, prediction generation, and model persistence.

---

## Dataset

Dataset Used: Ames Housing Dataset

Files:

* train.csv
* test.csv
* sample_submission.csv
* data_description.txt

Target Variable:

* SalePrice

---

## Project Structure

SCT_ML_1/

data/

* train.csv
* test.csv
* sample_submission.csv
* data_description.txt

models/

* linear_regression_model.pkl
* scaler.pkl
* preprocessor.pkl

outputs/

* predictions.csv
* validation_predictions.csv
* final_submission.csv

outputs/reports/

* report.txt

outputs/plots/

* price_vs_area.png
* price_vs_bedrooms.png
* price_vs_bathrooms.png
* actual_vs_predicted.png
* residual_plot.png

src/

* explore.py
* preprocess.py
* train.py
* evaluate.py
* save_model.py
* export_predictions.py

main.py
requirements.txt
README.md

---

## Machine Learning Workflow

### 1. Data Exploration

* Dataset inspection
* Missing value analysis
* Statistical summary
* Visualization generation

### 2. Data Preprocessing

* Feature selection
* Feature scaling using StandardScaler
* Train-Test Split

### 3. Model Training

* Linear Regression

### 4. Model Evaluation

Metrics used:

* Mean Absolute Error (MAE)
* Mean Squared Error (MSE)
* Root Mean Squared Error (RMSE)
* R² Score

### 5. Model Persistence

* Save trained model
* Save scaler object

### 6. Prediction Generation

* Validation predictions
* Final test predictions

---

## Features Used

1. GrLivArea
2. BedroomAbvGr
3. FullBath

---

## Technologies Used

* Python
* Pandas
* NumPy
* Matplotlib
* Scikit-Learn
* Joblib

---

## How to Run

Install Dependencies:

pip install -r requirements.txt

Run Project:

python main.py

---

## Output Generated

The project generates:

* Trained Linear Regression Model
* Scaler Object
* Validation Prediction File
* Final Submission File
* Evaluation Report
* Actual vs Predicted Plot
* Residual Plot
* House Price Visualization Plots

---

## Results

The Linear Regression model successfully predicts house prices using:

* Living Area
* Bedrooms
* Bathrooms

The project demonstrates the complete Machine Learning pipeline from data preprocessing to model deployment artifacts.

---

## Conclusion

This project successfully fulfills the requirements of SkillCraft Technology Machine Learning Internship Task 1 by implementing a complete house price prediction system using Linear Regression.

---

Author:
Shaik Yasin

SkillCraft Technology
Machine Learning Internship
Task 1
