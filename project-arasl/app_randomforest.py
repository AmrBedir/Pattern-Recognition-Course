import os
import numpy as np
import cv2
import io
import base64
import matplotlib

# Use the 'Agg' backend for Matplotlib to prevent GUI errors when running on a server
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from skimage.feature import hog

app = Flask(__name__)

# --- Configuration & Global Variables ---
model = None
DATA_DIR = "ArASL_Database"
IMG_SIZE = 64
MODEL_METRICS = {}
CLASS_NAMES = []

# Define the path for saving the trained model
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "arasl_randomforest_model.joblib")

print(f"[INIT] Current working directory: {os.getcwd()}")
print(f"[INIT] Model path: {MODEL_PATH}")


# --- Helper Function: HOG Feature Extraction ---
def extract_features(img):
    """
    Extracts Histogram of Oriented Gradients (HOG) features from an image.
    
    Why HOG?
    - It focuses on the structure, shape, and edges of the object (hand).
    - It is invariant to geometric and photometric transformations (lighting changes).
    - Better than raw pixels for Sign Language recognition.
    """
    # Convert to grayscale if the image has 3 channels (RGB/BGR)
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    # Resize image to a fixed size (64x64) to ensure consistent feature vector length
    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))

    # Compute HOG features
    # orientations: Number of direction bins (9 is standard).
    # pixels_per_cell: Size of a cell (8x8).
    # cells_per_block: Number of cells in each block for normalization.
    features = hog(
        resized,
        orientations=9,
        pixels_per_cell=(8, 8),
        cells_per_block=(2, 2),
        block_norm='L2-Hys',
        transform_sqrt=True
    )

    return features


# --- 1. Data Loading & Preprocessing ---
def load_data():
    """
    Iterates through the dataset folders, loads images, applies augmentation,
    and extracts features using HOG.
    """
    global CLASS_NAMES
    print("[STATUS] Loading ArASL dataset and extracting HOG features...")

    data = []
    labels = []

    # Check if dataset directory exists
    if not os.path.exists(DATA_DIR):
        print(f"[ERROR] Folder '{DATA_DIR}' not found.")
        return np.array([]), np.array([])

    # Get sorted list of class names from subdirectories
    CLASS_NAMES = sorted(
        [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
    )

    for label_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(DATA_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue

        files = os.listdir(class_dir)

        for img_file in files:
            try:
                img_path = os.path.join(class_dir, img_file)
                img = cv2.imread(img_path)

                if img is not None:
                    # 1. Process original image
                    features = extract_features(img)
                    data.append(features)
                    labels.append(label_idx)

                    # 2. Data Augmentation: Horizontal Flip
                    # This doubles the dataset and helps the model generalize better
                    img_flipped = cv2.flip(img, 1)
                    features_flipped = extract_features(img_flipped)
                    data.append(features_flipped)
                    labels.append(label_idx)

            except Exception as e:
                print(f"[WARNING] Error processing file {img_file}: {e}")
                continue

    print(f"[SUCCESS] Loaded {len(data)} samples from {len(CLASS_NAMES)} classes.")
    return np.array(data), np.array(labels)


# --- 2. Visualization Helpers ---
def generate_confusion_matrix_plot(y_test, y_pred):
    """
    Generates a Confusion Matrix heatmap and converts it to a Base64 string
    for embedding in the HTML template.
    """
    target_names = [CLASS_NAMES[i] for i in sorted(list(set(y_test)))]
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(16, 14))
    sns.heatmap(cm, annot=False, cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=90)
    plt.tight_layout()

    # Save plot to a bytes buffer
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    # Encode to base64
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    return plot_url


def generate_class_distribution_plot(y):
    """
    Generates a Pie Chart showing the distribution of classes in the dataset.
    """
    unique, counts = np.unique(y, return_counts=True)
    sorted_indices = np.argsort(counts)[::-1]

    all_labels = [CLASS_NAMES[unique[i]] for i in sorted_indices]
    all_counts = counts[sorted_indices]

    plt.figure(figsize=(14, 12))
    plt.pie(all_counts, labels=all_labels, autopct='%1.1f%%', startangle=140)
    plt.title('Class Distribution (All Classes)')
    plt.tight_layout()

    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    return plot_url


# --- 3. Model Persistence (Save/Load) ---
def save_model():
    """
    Saves the trained model, class names, and metrics to a .joblib file.
    """
    global model, CLASS_NAMES, MODEL_METRICS
    if model is None or not CLASS_NAMES:
        print("[WARNING] No model or classes to save.")
        return

    try:
        joblib.dump(
            {
                'model': model,
                'class_names': CLASS_NAMES,
                'metrics': MODEL_METRICS
            },
            MODEL_PATH
        )
        print(f"[SUCCESS] Model saved successfully to {MODEL_PATH}")
    except Exception as e:
        print(f"[ERROR] Error saving model: {e}")


def load_model_from_disk():
    """
    Attempts to load a pre-trained model from the disk.
    Returns True if successful, False otherwise.
    """
    global model, CLASS_NAMES, MODEL_METRICS
    print(f"[LOAD] Looking for model at: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print(f"[INFO] No saved model found at {MODEL_PATH}")
        return False

    try:
        data = joblib.load(MODEL_PATH)
        model = data.get('model', None)
        CLASS_NAMES = data.get('class_names', [])
        MODEL_METRICS = data.get('metrics', {})

        if model is not None and CLASS_NAMES:
            print(f"[SUCCESS] Loaded saved model from {MODEL_PATH}")
            return True
        else:
            print("[ERROR] Loaded model file is incomplete.")
            return False
    except Exception as e:
        print(f"[ERROR] Error loading model from disk: {e}")
        return False


# --- 4. Training Logic ---
def train_initial_model():
    """
    Main training pipeline:
    1. Load Data
    2. Split Data (Train/Test)
    3. Train Random Forest Classifier
    4. Evaluate Metrics
    5. Save Model
    """
    global model, MODEL_METRICS
    X, y = load_data()

    if len(X) == 0:
        print("[ERROR] No images found! Please check ArASL_Database folder.")
        return

    print(f"[STATUS] Training Random Forest on {len(X)} feature vectors...")

    # Split dataset: 80% training, 20% testing
    # Stratify ensures equal distribution of classes in both sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Initialize Random Forest Classifier
    # n_estimators=150: Number of trees in the forest
    # n_jobs=-1: Use all available CPU cores for faster training
    model = RandomForestClassifier(
        n_estimators=150,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Predictions for evaluation
    y_pred = model.predict(X_test)
    
    # Calculate performance metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='weighted', zero_division=0
    )

    # Store metrics for display on the dashboard
    MODEL_METRICS = {
        'accuracy': round(accuracy * 100, 2),
        'precision': round(precision * 100, 2),
        'recall': round(recall * 100, 2),
        'f1_score': round(f1 * 100, 2),
        'cm_image': generate_confusion_matrix_plot(y_test, y_pred),
        'dist_image': generate_class_distribution_plot(y),
        'dataset_size': len(X),
        'num_classes': len(CLASS_NAMES)
    }
    print(f"[SUCCESS] Training Complete. Accuracy: {accuracy * 100:.2f}%")

    save_model()


# --- 5. Flask Routes ---
@app.route('/')
def home():
    """
    Renders the homepage with model metrics.
    """
    return render_template('index.html', metrics=MODEL_METRICS)


@app.route('/predict', methods=['POST'])
def predict():
    """
    API Endpoint for prediction.
    Receives an image -> Extracts HOG features -> Returns Prediction JSON.
    """
    global model
    if model is None:
        return jsonify({'error': 'Model is not loaded.'})

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    try:
        # Decode the image file
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({'error': 'Invalid image file'})

        # Extract features from the uploaded image
        # reshape(1, -1) converts 1D array to 2D array (required by sklearn)
        features = extract_features(img).reshape(1, -1)

        # Get Prediction and Probabilities
        prediction_idx = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        final_label = CLASS_NAMES[prediction_idx]
        final_conf = float(probabilities[prediction_idx] * 100)

        # Get top 3 likely classes
        top3_indices = np.argsort(probabilities)[::-1][:3]
        detailed_results = []
        for idx in top3_indices:
            detailed_results.append({
                'class': CLASS_NAMES[idx],
                'probability': float(probabilities[idx] * 100)
            })

        return jsonify({
            'final_prediction': final_label,
            'confidence': final_conf,
            'detailed_results': detailed_results
        })
    except Exception as e:
        print(f"[ERROR] Prediction Error: {e}")
        return jsonify({'error': str(e)})


# --- Main Application Entry Point ---
if __name__ == "__main__":
    # Attempt to load an existing model
    loaded = load_model_from_disk()

    # If no model found, train a new one
    if not loaded:
        if os.path.exists(DATA_DIR):
            train_initial_model()
        else:
            print(f"[ERROR] No model file found and dataset folder '{DATA_DIR}' not found.")

    # Start Flask Server
    app.run(debug=True, port=5000)