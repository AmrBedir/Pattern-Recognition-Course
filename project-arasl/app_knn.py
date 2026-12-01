import os
import numpy as np
import cv2
import io
import base64
import matplotlib

# Use the 'Agg' backend for Matplotlib to prevent GUI errors on server
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier # Import KNN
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
MODEL_PATH = os.path.join(BASE_DIR, "arasl_knn_model.joblib")

print(f"[INIT] Current working directory: {os.getcwd()}")
print(f"[INIT] Model path: {MODEL_PATH}")


# --- Helper Function: HOG Feature Extraction ---
def extract_features(img):
    """
    Extracts Histogram of Oriented Gradients (HOG) features from an image.
    """
    if len(img.shape) == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img

    resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))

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

    if not os.path.exists(DATA_DIR):
        print(f"[ERROR] Folder '{DATA_DIR}' not found.")
        return np.array([]), np.array([])

    CLASS_NAMES = sorted(
        [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
    )

    for label_idx, class_name in enumerate(CLASS_NAMES):
        class_dir = os.path.join(DATA_DIR, class_name)
        if not os.path.isdir(class_dir):
            continue

        # Limiting samples per class for KNN speed (KNN can be slow with too much data)
        files = os.listdir(class_dir)[:1000]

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
    target_names = [CLASS_NAMES[i] for i in sorted(list(set(y_test)))]
    cm = confusion_matrix(y_test, y_pred)

    plt.figure(figsize=(16, 14))
    sns.heatmap(cm, annot=False, cmap='Blues',
                xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix (KNN)')
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=90)
    plt.tight_layout()

    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    return plot_url


def generate_class_distribution_plot(y):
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


# --- 3. Model Persistence ---
def save_model():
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
    Trains a K-Nearest Neighbors (KNN) model.
    """
    global model, MODEL_METRICS
    X, y = load_data()

    if len(X) == 0:
        print("[ERROR] No images found! Please check ArASL_Database folder.")
        return

    print(f"[STATUS] Training KNN on {len(X)} feature vectors...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # Initialize KNN Classifier
    # n_neighbors=5: Look at the 5 nearest images to decide the class.
    # metric='euclidean': Measure straight-line distance between feature vectors.
    model = KNeighborsClassifier(n_neighbors=5, metric='euclidean', n_jobs=-1)
    
    # KNN is a "lazy learner", fitting basically means storing the data
    model.fit(X_train, y_train)

    # Predictions
    print("[STATUS] Predicting on test set...")
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, y_pred, average='weighted', zero_division=0
    )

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
    return render_template('index3.html', metrics=MODEL_METRICS)


@app.route('/predict', methods=['POST'])
def predict():
    global model
    if model is None:
        return jsonify({'error': 'Model is not loaded.'})

    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'})

    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'})

    try:
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({'error': 'Invalid image file'})

        features = extract_features(img).reshape(1, -1)

        prediction_idx = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]

        final_label = CLASS_NAMES[prediction_idx]
        final_conf = float(probabilities[prediction_idx] * 100)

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


if __name__ == "__main__":
    loaded = load_model_from_disk()

    if not loaded:
        if os.path.exists(DATA_DIR):
            train_initial_model()
        else:
            print(f"[ERROR] No model file found and dataset folder '{DATA_DIR}' not found.")

    app.run(debug=True, port=5000)