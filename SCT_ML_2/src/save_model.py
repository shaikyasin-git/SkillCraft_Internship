import joblib
import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_PATH = os.path.join(BASE_DIR, "models")

def save_kmeans_model(kmeans):
    os.makedirs(MODELS_PATH, exist_ok=True)
    model_path = os.path.join(MODELS_PATH, "kmeans_model.pkl")
    joblib.dump(kmeans, model_path)
    print(f"✅ Model saved to: {model_path}")

if __name__ == "__main__":
    print("Please run main.py to train and save the model.")