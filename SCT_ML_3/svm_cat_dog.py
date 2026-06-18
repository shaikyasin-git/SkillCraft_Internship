import os
import cv2
import numpy as np
import matplotlib.pyplot as plt

from skimage.feature import hog

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# =====================================
# Dataset Paths
# =====================================

CAT_PATH = "dataset/PetImages/Cat"
DOG_PATH = "dataset/PetImages/Dog"

# =====================================
# Parameters
# =====================================

IMG_SIZE = 128
MAX_IMAGES_PER_CLASS = 1500

images = []
labels = []

# =====================================
# Function to Extract HOG Features
# =====================================

def extract_hog_features(image):
    return hog(
        image,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm="L2-Hys"
    )

# =====================================
# Load Cat Images
# =====================================

print("Loading Cat Images...")

for file in os.listdir(CAT_PATH)[:MAX_IMAGES_PER_CLASS]:

    try:
        path = os.path.join(CAT_PATH, file)

        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

        features = extract_hog_features(image)

        images.append(features)
        labels.append(0)

    except:
        pass

# =====================================
# Load Dog Images
# =====================================

print("Loading Dog Images...")

for file in os.listdir(DOG_PATH)[:MAX_IMAGES_PER_CLASS]:

    try:
        path = os.path.join(DOG_PATH, file)

        image = cv2.imread(path, cv2.IMREAD_GRAYSCALE)

        if image is None:
            continue

        image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

        features = extract_hog_features(image)

        images.append(features)
        labels.append(1)

    except:
        pass

# =====================================
# Convert to Arrays
# =====================================

X = np.array(images)
y = np.array(labels)

print("\nDataset Loaded Successfully")
print("Total Samples:", len(X))
print("Feature Size:", X.shape)

# =====================================
# Train Test Split
# =====================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# =====================================
# Train SVM
# =====================================

print("\nTraining HOG + SVM Model...")

model = SVC(
    kernel="rbf",
    C=10,
    gamma="scale",
    random_state=42
)

model.fit(X_train, y_train)

# =====================================
# Prediction
# =====================================

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

report = classification_report(y_test, predictions)

print("\nAccuracy Score:")
print(f"{accuracy:.4f}")

print("\nClassification Report:\n")
print(report)

# =====================================
# Create Outputs Folder
# =====================================

os.makedirs("outputs", exist_ok=True)

# =====================================
# Accuracy Result File
# =====================================

with open("outputs/accuracy_result.txt", "w", encoding="utf-8") as f:

    f.write(f"Accuracy Score: {accuracy:.4f}\n\n")

    f.write("Model: Support Vector Machine (SVM)\n")
    f.write("Feature Extraction: Histogram of Oriented Gradients (HOG)\n")
    f.write("Dataset: Kaggle Cats and Dogs Dataset (PetImages)\n\n")

    f.write("Confusion Matrix Generated Successfully.\n")

# =====================================
# Detailed Project Report
# =====================================

with open("outputs/model_report.txt", "w", encoding="utf-8") as f:

    f.write("=================================================\n")
    f.write("SKILLCRAFT TECHNOLOGY - MACHINE LEARNING TASK 03\n")
    f.write("=================================================\n\n")

    f.write("Project Title:\n")
    f.write("Cat and Dog Image Classification using Support Vector Machine (SVM)\n\n")

    f.write("Objective:\n")
    f.write("Develop an image classification model capable of classifying cat and dog images using Support Vector Machine.\n\n")

    f.write("Dataset:\n")
    f.write("Kaggle Cats and Dogs Dataset (PetImages)\n\n")

    f.write("Dataset Categories:\n")
    f.write("- Cat\n")
    f.write("- Dog\n\n")

    f.write("Image Preprocessing:\n")
    f.write("1. Images loaded from dataset folders.\n")
    f.write("2. Converted to grayscale.\n")
    f.write("3. Resized to fixed dimensions.\n")
    f.write("4. Corrupted images skipped automatically.\n\n")

    f.write("Feature Extraction:\n")
    f.write("Histogram of Oriented Gradients (HOG)\n\n")

    f.write("Classifier:\n")
    f.write("Support Vector Machine (SVM)\n")
    f.write("Kernel: RBF\n\n")

    f.write(f"Total Samples: {len(X)}\n")
    f.write(f"Training Samples: {len(X_train)}\n")
    f.write(f"Testing Samples: {len(X_test)}\n\n")

    f.write(f"Accuracy Score: {accuracy:.4f}\n\n")

    f.write("Classification Report:\n\n")
    f.write(report)

    f.write("\n\nGenerated Output Files:\n")
    f.write("1. accuracy_result.txt\n")
    f.write("2. model_report.txt\n")
    f.write("3. confusion_matrix.png\n\n")

    f.write("Conclusion:\n")
    f.write("The project successfully implemented Cat and Dog image classification using HOG feature extraction and Support Vector Machine classification.\n\n")

    f.write("Future Improvements:\n")
    f.write("- Deep Learning CNN Models\n")
    f.write("- Transfer Learning\n")
    f.write("- Data Augmentation\n")
    f.write("- Hyperparameter Optimization\n")

# =====================================
# Confusion Matrix
# =====================================

cm = confusion_matrix(y_test, predictions)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Cat", "Dog"]
)

disp.plot()

plt.title("Cats vs Dogs Classification (HOG + SVM)")

plt.savefig(
    "outputs/confusion_matrix.png",
    bbox_inches="tight"
)

plt.show()

# =====================================
# Final Output
# =====================================

print("\n====================================")
print("TASK 03 EXECUTION COMPLETED")
print("====================================")

print("\nGenerated Files:")
print("outputs/accuracy_result.txt")
print("outputs/model_report.txt")
print("outputs/confusion_matrix.png")

print("\nAll reports generated successfully.")