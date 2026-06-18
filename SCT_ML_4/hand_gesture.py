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
# Dataset Path
# =====================================
DATASET_PATH = "datasets/leapGestRecog"

# =====================================
# Parameters
# =====================================
IMG_SIZE = 64
MAX_IMAGES_PER_CLASS = 50

images = []
labels = []

# =====================================
# HOG Feature Extraction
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
# Load Dataset
# =====================================
print("Loading Gesture Dataset...")

gesture_names = {}

for person_folder in os.listdir(DATASET_PATH):
    person_path = os.path.join(DATASET_PATH, person_folder)

    # Skip files
    if not os.path.isdir(person_path):
        continue

    # Only process folders 00-09
    if not person_folder.isdigit():
        continue

    print(f"Processing Person Folder: {person_folder}")

    for gesture_folder in os.listdir(person_path):
        gesture_path = os.path.join(person_path, gesture_folder)

        if not os.path.isdir(gesture_path):
            continue

        # Skip unexpected folders
        if "_" not in gesture_folder:
            continue

        gesture_label = gesture_folder.split("_", 1)[1]

        if gesture_label not in gesture_names:
            gesture_names[gesture_label] = len(gesture_names)

        label_id = gesture_names[gesture_label]
        image_count = 0

        for image_file in os.listdir(gesture_path):
            if image_count >= MAX_IMAGES_PER_CLASS:
                break

            try:
                image_path = os.path.join(gesture_path, image_file)
                image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)

                if image is None:
                    continue

                image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))
                features = extract_hog_features(image)

                # Reduce memory consumption
                features = features.astype(np.float32)

                images.append(features)
                labels.append(label_id)

                image_count += 1

            except Exception:
                continue

# =====================================
# Convert to Arrays
# =====================================
X = np.array(images, dtype=np.float32)
y = np.array(labels)

print("\nDataset Loaded Successfully")
print("Total Samples:", len(X))
print("Number of Gesture Classes:", len(gesture_names))

# =====================================
# Train Test Split
# =====================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y
)

# =====================================
# Train SVM
# =====================================
print("\nTraining HOG + SVM Model...")

model = SVC(kernel="rbf", C=10, gamma="scale", random_state=42)
model.fit(X_train, y_train)

# =====================================
# Prediction
# =====================================
predictions = model.predict(X_test)
accuracy = accuracy_score(y_test, predictions)
report = classification_report(y_test, predictions, zero_division=0)

print("\nAccuracy Score:")
print(f"{accuracy:.4f}")

print("\nClassification Report:\n")
print(report)

# =====================================
# Create Outputs Folder
# =====================================
os.makedirs("outputs", exist_ok=True)

# =====================================
# Accuracy Result
# =====================================
with open("outputs/accuracy_result.txt", "w", encoding="utf-8") as f:
    f.write(f"Accuracy Score: {accuracy:.4f}\n\n")
    f.write(f"Accuracy Percentage: {accuracy * 100:.2f}%\n\n")
    f.write("Model: Support Vector Machine (SVM)\n")
    f.write("Feature Extraction: Histogram of Oriented Gradients (HOG)\n")
    f.write("Dataset: LeapGestRecog Dataset\n")

# =====================================
# Detailed Report
# =====================================
with open("outputs/model_report.txt", "w", encoding="utf-8") as f:
    f.write("=================================================\n")
    f.write("SKILLCRAFT TECHNOLOGY - MACHINE LEARNING TASK 04\n")
    f.write("=================================================\n\n")
    f.write("Project Title:\n")
    f.write("Hand Gesture Recognition using Support Vector Machine (SVM)\n\n")
    f.write("Objective:\n")
    f.write("Develop a hand gesture recognition model capable of identifying and classifying different hand gestures from image data.\n\n")
    f.write("Dataset:\n")
    f.write("LeapGestRecog Dataset\n\n")
    f.write("Number of Gesture Classes:\n")
    f.write(f"{len(gesture_names)}\n\n")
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
    f.write(f"Accuracy Score: {accuracy:.4f}\n")
    f.write(f"Accuracy Percentage: {accuracy * 100:.2f}%\n\n")
    f.write("Classification Report:\n\n")
    f.write(report)
    f.write("\nGenerated Output Files:\n")
    f.write("1. accuracy_result.txt\n")
    f.write("2. model_report.txt\n")
    f.write("3. confusion_matrix.png\n\n")
    f.write("Conclusion:\n")
    f.write("Successfully developed a Hand Gesture Recognition system using HOG feature extraction and Support Vector Machine classification.\n")

# =====================================
# Confusion Matrix
# =====================================
cm = confusion_matrix(y_test, predictions)
disp = ConfusionMatrixDisplay(confusion_matrix=cm)

disp.plot()
plt.title("Hand Gesture Recognition Confusion Matrix")
plt.savefig("outputs/confusion_matrix.png", bbox_inches="tight")
plt.show()

# =====================================
# Completion Message
# =====================================
print("\n====================================")
print("TASK 04 EXECUTION COMPLETED")
print("====================================")
print("\nGenerated Files:")
print("outputs/accuracy_result.txt")
print("outputs/model_report.txt")
print("outputs/confusion_matrix.png")
print("\nAll reports generated successfully.")