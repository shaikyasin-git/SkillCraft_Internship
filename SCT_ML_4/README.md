# SCT_ML_4

# Task 04 - Hand Gesture Recognition using Support Vector Machine (SVM)

## Objective

Develop a machine learning model capable of accurately identifying and classifying different hand gestures from image data, enabling gesture-based human-computer interaction systems.

---

## Dataset

**Dataset Name:** LeapGestRecog

**Source:** Kaggle Hand Gesture Recognition Dataset

**Number of Gesture Classes:** 10

The dataset contains images of different hand gestures collected from multiple individuals. Each gesture category is represented by several images under different participant folders.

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

### Histogram of Oriented Gradients (HOG)

HOG is used to extract important shape and edge information from hand gesture images before classification.

Benefits:

* Captures gesture shape effectively
* Reduces image dimensionality
* Improves classification performance

---

## Machine Learning Model

### Support Vector Machine (SVM)

Configuration:

* Kernel: RBF (Radial Basis Function)
* Random State: 42

SVM is used to classify extracted HOG features into their corresponding gesture categories.

---

## Image Preprocessing

The following preprocessing steps were applied:

1. Load images from dataset folders
2. Convert images to grayscale
3. Resize images to fixed dimensions
4. Skip corrupted or unreadable images
5. Extract HOG feature vectors

---

## Workflow

1. Load gesture images
2. Perform image preprocessing
3. Extract HOG features
4. Create feature matrix
5. Split dataset into training and testing sets
6. Train SVM classifier
7. Predict gesture classes
8. Evaluate model performance
9. Generate reports and visualizations

---

## Performance

### Dataset Statistics

* Total Samples: 5000
* Training Samples: 4000
* Testing Samples: 1000
* Number of Classes: 10

### Model Accuracy

Accuracy Score:

100.00%

The trained model achieved perfect classification performance on the testing dataset.

---

## Confusion Matrix

A confusion matrix is generated automatically and stored inside the outputs folder.

Generated File:

* confusion_matrix.png

The confusion matrix shows correct classification for all gesture classes.

---

## Generated Outputs

The project automatically generates:

* accuracy_result.txt
* model_report.txt
* confusion_matrix.png

---

## Project Structure

```text
SCT_ML_4
│
├── datasets
│   └── leapGestRecog
│       ├── 00
│       ├── 01
│       ├── 02
│       ├── 03
│       ├── 04
│       ├── 05
│       ├── 06
│       ├── 07
│       ├── 08
│       └── 09
│
├── outputs
│   ├── accuracy_result.txt
│   ├── model_report.txt
│   └── confusion_matrix.png
│
├── hand_gesture.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## Results

* Successfully implemented hand gesture recognition using HOG and SVM.
* Generated detailed performance reports.
* Generated confusion matrix visualization.
* Achieved 100% classification accuracy on the test dataset.

---

## Conclusion

This project successfully demonstrates the application of Computer Vision and Machine Learning techniques for Hand Gesture Recognition. Using Histogram of Oriented Gradients (HOG) feature extraction and Support Vector Machine (SVM) classification, the model accurately classified all gesture categories and achieved excellent performance.
