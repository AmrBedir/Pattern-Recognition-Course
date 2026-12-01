import os
import numpy as np
import cv2
import io
import base64
import joblib
import matplotlib

# Set backend to 'Agg' to prevent GUI errors on server
matplotlib.use('Agg') 
import matplotlib.pyplot as plt
import seaborn as sns

from flask import Flask, render_template, request, jsonify
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
from skimage.feature import hog # Library for HOG Feature Extraction

app = Flask(__name__)

# --- Configuration ---
DATA_DIR = "ArASL_Database"
MODEL_FILE = "arasl_svm_model.pkl"
IMG_SIZE = 64 
model_data = {} 

# --- Helper: Image Preprocessing (Updated with HOG) ---
def preprocess_image(img_array):
    """
    Standardizes images using HOG (Histogram of Oriented Gradients).
    1. Grayscale
    2. Resize to 64x64
    3. Extract HOG features (Shape descriptors)
    """
    try:
        # 1. Convert to Grayscale
        if len(img_array.shape) == 3:
            gray = cv2.cvtColor(img_array, cv2.COLOR_BGR2GRAY)
        else:
            gray = img_array
            
        # 2. Resize to fixed dimensions
        resized = cv2.resize(gray, (IMG_SIZE, IMG_SIZE))
        
        # 3. Extract HOG Features
        # orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2) are standard values
        features = hog(resized, orientations=9, pixels_per_cell=(8, 8),
                       cells_per_block=(2, 2), block_norm='L2-Hys', visualize=False)
        
        return features

    except Exception as e:
        print(f"Error in preprocessing: {e}")
        return None

# --- 1. Data Loading ---
def load_dataset():
    print("Loading ArASL dataset from folders...")
    
    data = []
    labels = []
    class_names = []
    
    if not os.path.exists(DATA_DIR):
        print(f"Error: Folder '{DATA_DIR}' not found.")
        return None, None, None

    # Get class names from subfolders
    class_names = sorted([d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))])
    
    for label_idx, class_name in enumerate(class_names):
        class_dir = os.path.join(DATA_DIR, class_name)
        
        # Limiting images per class to speed up training (adjust as needed)
        files = os.listdir(class_dir)[:1200] 
        
        for img_file in files:
            try:
                img_path = os.path.join(class_dir, img_file)
                img = cv2.imread(img_path)
                
                if img is not None:
                    processed = preprocess_image(img)
                    if processed is not None:
                        data.append(processed)
                        labels.append(label_idx)
            except Exception:
                continue
                
    print(f"Loaded {len(data)} images from {len(class_names)} classes.")
    return np.array(data), np.array(labels), class_names

# --- 2. Visualization Helpers ---
def generate_confusion_matrix(y_test, y_pred, class_names):
    unique_indices = sorted(list(set(y_test)))
    target_names = [class_names[i] for i in unique_indices]
    
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=False, cmap='Blues', xticklabels=target_names, yticklabels=target_names)
    plt.title('Confusion Matrix (SVM with HOG)')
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

def generate_class_dist(y, class_names):
    unique, counts = np.unique(y, return_counts=True)
    sorted_idx = np.argsort(counts)[::-1]
    
    plt.figure(figsize=(12, 8))
    plt.bar([class_names[i] for i in unique[sorted_idx]], counts[sorted_idx], color='#4A90E2')
    plt.title('Training Data Distribution')
    plt.xticks(rotation=90)
    plt.tight_layout()
    
    img = io.BytesIO()
    plt.savefig(img, format='png')
    img.seek(0)
    plot_url = base64.b64encode(img.getvalue()).decode()
    plt.close()
    return plot_url

# --- 3. Logic: Check Save vs Train ---
def initialize_system():
    global model_data
    
    # 1. Check if model exists
    if os.path.exists(MODEL_FILE):
        print(f"Found saved model '{MODEL_FILE}'. Loading...")
        try:
            model_data = joblib.load(MODEL_FILE)
            print("Model loaded successfully! System is ready.")
            return
        except Exception as e:
            print(f"Error loading model: {e}. Retraining...")

    # 2. If not found or error, Train new model
    print("Starting training process...")
    X, y, class_names = load_dataset()
    
    if X is None or len(X) == 0:
        return

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Train SVM
    # kernel='rbf': Good for non-linear data
    # C=10: Often works better with HOG features (higher penalty for misclassification)
    print("Fitting SVM Model (This takes time)...")
    svm_model = SVC(kernel='rbf', C=10.0, gamma='scale', probability=True, random_state=42)
    svm_model.fit(X_train, y_train)
    
    # Evaluate
    print("Evaluating...")
    y_pred = svm_model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    precision, recall, f1, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted', zero_division=0)
    
    # Generate Charts
    cm_url = generate_confusion_matrix(y_test, y_pred, class_names)
    dist_url = generate_class_dist(y, class_names)
    
    # Save Data Structure
    model_data = {
        'model': svm_model,
        'class_names': class_names,
        'metrics': {
            'accuracy': round(accuracy * 100, 2),
            'precision': round(precision * 100, 2),
            'recall': round(recall * 100, 2),
            'f1_score': round(f1 * 100, 2),
            'cm_image': cm_url,
            'dist_image': dist_url,
            'dataset_size': len(X),
            'num_classes': len(class_names)
        }
    }
    
    # Save to disk
    joblib.dump(model_data, MODEL_FILE)
    print(f"Model saved to '{MODEL_FILE}'")

# --- 4. Routes ---
@app.route('/')
def home():
    if 'metrics' not in model_data:
        return "System is initializing or Dataset is missing..."
    return render_template('index2.html', metrics=model_data['metrics'])

@app.route('/predict', methods=['POST'])
def predict():
    if 'model' not in model_data:
        return jsonify({'error': 'Model not ready'})

    if 'file' not in request.files: return jsonify({'error': 'No file uploaded'})
    file = request.files['file']
    if file.filename == '': return jsonify({'error': 'No selected file'})

    try:
        # Read image
        file_bytes = np.frombuffer(file.read(), np.uint8)
        img = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        
        # Preprocess (HOG Extraction)
        processed = preprocess_image(img)
        if processed is None: return jsonify({'error': 'Processing failed'})
        
        # Reshape for single prediction (1, features)
        features = processed.reshape(1, -1)
        
        # Predict
        model = model_data['model']
        classes = model_data['class_names']
        
        pred_idx = model.predict(features)[0]
        probabilities = model.predict_proba(features)[0]
        
        final_label = classes[pred_idx]
        final_conf = float(probabilities[pred_idx] * 100)
        
        # Get Top 3
        top3_indices = np.argsort(probabilities)[::-1][:3]
        detailed_results = []
        for idx in top3_indices:
            detailed_results.append({
                'class': classes[idx],
                'probability': float(probabilities[idx] * 100)
            })

        return jsonify({
            'final_prediction': final_label,
            'confidence': final_conf,
            'detailed_results': detailed_results
        })

    except Exception as e:
        return jsonify({'error': str(e)})

# --- Route to Force Retraining ---
@app.route('/force_retrain')
def force_retrain():
    if os.path.exists(MODEL_FILE):
        os.remove(MODEL_FILE)
        print("Deleted old model.")
    initialize_system()
    return "Retraining Complete. Go back to Home."

if __name__ == "__main__":
    initialize_system()
    app.run(debug=True, port=5000)