# SCT_ML_3

# Task 03 - Cat and Dog Image Classification using Support Vector Machine (SVM)

## Objective

The objective of this project is to build a machine learning model capable of classifying images of cats and dogs using Support Vector Machine (SVM).

---

## Dataset

**Dataset Name:** Kaggle Cats and Dogs Dataset (PetImages)

**Dataset Source:** Kaggle

Dataset Categories:

* Cat
* Dog

---

## Technologies Used

* Python
* NumPy
* OpenCV
* Matplotlib
* Scikit-Learn
* Scikit-Image

---

## Feature Extraction

Histogram of Oriented Gradients (HOG)

HOG was used to extract shape and edge-based features from images before training the SVM model.

---

## Machine Learning Model

Support Vector Machine (SVM)

Kernel Used:

* Radial Basis Function (RBF)

---

## Workflow

1. Load images from dataset
2. Convert images to grayscale
3. Resize images
4. Extract HOG features
5. Train SVM classifier
6. Evaluate model performance
7. Generate reports
8. Generate confusion matrix

---

## Project Structure

```text
SCT_ML_3
│
├── dataset/
│   └── PetImages/
│       ├── Cat/
│       └── Dog/
│
├── outputs/
│   ├── accuracy_result.txt
│   ├── model_report.txt
│   └── confusion_matrix.png
│
├── svm_cat_dog.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Generated Outputs

### accuracy_result.txt

Contains:

* Accuracy Score
* Model Information
* Dataset Information

### model_report.txt

Contains:

* Project Objective
* Dataset Details
* Image Preprocessing
* Feature Extraction
* Model Information
* Classification Report
* Conclusion

### confusion_matrix.png

Visual representation of model predictions.

---

## Results

Example Performance:

Accuracy Score: 70.12%

Classification Report:

* Precision
* Recall
* F1-Score

Confusion Matrix generated successfully.

---

## Conclusion

A complete image classification pipeline was developed using Histogram of Oriented Gradients (HOG) feature extraction and Support Vector Machine (SVM) classification.

The model successfully classified cat and dog images and generated performance evaluation reports along with a confusion matrix visualization.

---

## Future Improvements

* Deep Learning using CNNs
* Transfer Learning
* Data Augmentation
* Hyperparameter Optimization
