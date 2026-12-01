"""
QURAN RECITER PREDICTION SCRIPT
Load trained model and make predictions on new audio files

Installation:
pip install librosa soundfile numpy joblib

Usage:
1. Load model: python predict_reciter.py
2. Predict single file
3. Predict multiple files
4. Batch prediction on test set
"""

import numpy as np
import librosa
import joblib
from pathlib import Path
from typing import Tuple, List, Dict
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("QURAN RECITER PREDICTION SYSTEM")
print("="*80)
print()


# ============================================
# MODEL LOADER
# ============================================

class ReciterPredictor:
    """Load model and make predictions"""
    
    def __init__(self, model_path: str, encoder_path: str, scaler_path: str):
        """
        Initialize predictor with saved model and preprocessors
        
        Parameters:
        -----------
        model_path : str
            Path to saved model (.pkl file)
        encoder_path : str
            Path to label encoder (.pkl file)
        scaler_path : str
            Path to feature scaler (.pkl file)
        """
        
        print("Loading model and preprocessors...")
        print("-" * 80)
        
        try:
            # Load model
            self.model = joblib.load(model_path)
            print(f"✓ Model loaded: {model_path}")
            
            # Load label encoder
            self.label_encoder = joblib.load(encoder_path)
            print(f"✓ Label encoder loaded: {encoder_path}")
            print(f"  Classes: {list(self.label_encoder.classes_)}")
            
            # Load scaler
            self.scaler = joblib.load(scaler_path)
            print(f"✓ Scaler loaded: {scaler_path}")
            
            self.sample_rate = 16000  # Should match training
            self.n_mfcc = 40
            
            print("\n✓ Predictor ready!")
            print("="*80 + "\n")
            
        except FileNotFoundError as e:
            print(f"\n✗ Error: Could not find file: {e}")
            print("\nMake sure you have:")
            print("1. Trained the model (run train_ml_models.py)")
            print("2. Correct paths to model files")
            raise
        except Exception as e:
            print(f"\n✗ Error loading model: {e}")
            raise
    
    def extract_features(self, audio: np.ndarray) -> np.ndarray:
        """Extract features from audio (same as training)"""
        
        # MFCC features
        mfcc = librosa.feature.mfcc(y=audio, sr=self.sample_rate, n_mfcc=self.n_mfcc)
        mfcc_mean = np.mean(mfcc, axis=1)
        mfcc_std = np.std(mfcc, axis=1)
        
        # Chroma features
        chroma = librosa.feature.chroma_stft(y=audio, sr=self.sample_rate)
        chroma_mean = np.mean(chroma, axis=1)
        
        # Spectral features
        spectral_centroid = np.mean(librosa.feature.spectral_centroid(y=audio, sr=self.sample_rate))
        spectral_rolloff = np.mean(librosa.feature.spectral_rolloff(y=audio, sr=self.sample_rate))
        spectral_bandwidth = np.mean(librosa.feature.spectral_bandwidth(y=audio, sr=self.sample_rate))
        zero_crossing_rate = np.mean(librosa.feature.zero_crossing_rate(audio))
        
        # Concatenate all features
        features = np.concatenate([
            mfcc_mean, 
            mfcc_std, 
            chroma_mean,
            [spectral_centroid, spectral_rolloff, spectral_bandwidth, zero_crossing_rate]
        ])
        
        return features
    
    def predict_audio_file(self, audio_path: str, verbose=True) -> Tuple[str, float, Dict]:
        """
        Predict reciter from audio file
        
        Parameters:
        -----------
        audio_path : str
            Path to audio file
        verbose : bool
            Print prediction details
            
        Returns:
        --------
        reciter : str
            Predicted reciter name
        confidence : float
            Confidence percentage (0-100)
        probabilities : dict
            Probability for each reciter
        """
        
        try:
            # Load audio
            if verbose:
                print(f"\nProcessing: {audio_path}")
                print("-" * 80)
            
            audio, sr = librosa.load(audio_path, sr=self.sample_rate)
            duration = len(audio) / sr
            
            if verbose:
                print(f"Duration: {duration:.2f}s")
            
            # Extract features
            features = self.extract_features(audio)
            
            # Scale features
            features_scaled = self.scaler.transform([features])
            
            # Predict
            prediction = self.model.predict(features_scaled)[0]
            
            # Get probabilities
            if hasattr(self.model, 'predict_proba'):
                probs = self.model.predict_proba(features_scaled)[0]
            else:
                # For models without predict_proba
                probs = np.zeros(len(self.label_encoder.classes_))
                probs[prediction] = 1.0
            
            # Get reciter name
            reciter = self.label_encoder.inverse_transform([prediction])[0]
            confidence = np.max(probs) * 100
            
            # Create probabilities dictionary
            prob_dict = {}
            for i, class_name in enumerate(self.label_encoder.classes_):
                prob_dict[class_name] = probs[i] * 100
            
            if verbose:
                print(f"\n🎯 Prediction: {reciter}")
                print(f"✓ Confidence: {confidence:.2f}%")
                print(f"\nProbabilities for each reciter:")
                for name, prob in sorted(prob_dict.items(), key=lambda x: x[1], reverse=True):
                    bar = '█' * int(prob / 2)  # Visual bar
                    print(f"  {name:.<30} {prob:>6.2f}% {bar}")
                print("-" * 80)
            
            return reciter, confidence, prob_dict
            
        except Exception as e:
            print(f"✗ Error processing {audio_path}: {e}")
            return None, 0, {}
    
    def predict_batch(self, audio_files: List[str]) -> List[Dict]:
        """
        Predict multiple audio files
        
        Parameters:
        -----------
        audio_files : List[str]
            List of audio file paths
            
        Returns:
        --------
        results : List[Dict]
            List of prediction results
        """
        
        print(f"\n{'='*80}")
        print(f"BATCH PREDICTION: {len(audio_files)} files")
        print(f"{'='*80}\n")
        
        results = []
        
        for i, audio_file in enumerate(audio_files, 1):
            print(f"[{i}/{len(audio_files)}] ", end='')
            
            reciter, confidence, probs = self.predict_audio_file(audio_file, verbose=False)
            
            result = {
                'file': audio_file,
                'predicted_reciter': reciter,
                'confidence': confidence,
                'probabilities': probs
            }
            results.append(result)
            
            print(f"{Path(audio_file).name} → {reciter} ({confidence:.2f}%)")
        
        print(f"\n{'='*80}")
        print(f"✓ Batch prediction complete!")
        print(f"{'='*80}\n")
        
        return results
    
    def evaluate_test_set(self, test_dir: str) -> Dict:
        """
        Evaluate model on test set
        
        Parameters:
        -----------
        test_dir : str
            Directory containing test files organized by reciter
            
        Returns:
        --------
        results : dict
            Evaluation results including accuracy
        """
        
        from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        print(f"\n{'='*80}")
        print(f"EVALUATING TEST SET")
        print(f"{'='*80}\n")
        
        test_path = Path(test_dir)
        
        # Get all test files with true labels
        true_labels = []
        pred_labels = []
        file_paths = []
        
        reciter_dirs = sorted([d for d in test_path.iterdir() if d.is_dir()])
        
        print(f"Found {len(reciter_dirs)} reciter directories")
        print("-" * 80)
        
        for reciter_dir in reciter_dirs:
            true_reciter = reciter_dir.name
            audio_files = list(reciter_dir.glob('*.wav'))
            
            print(f"\nTesting {true_reciter}: {len(audio_files)} files")
            
            for audio_file in audio_files:
                reciter, confidence, _ = self.predict_audio_file(str(audio_file), verbose=False)
                
                if reciter is not None:
                    true_labels.append(true_reciter)
                    pred_labels.append(reciter)
                    file_paths.append(str(audio_file))
                    
                    # Show progress
                    if len(pred_labels) % 10 == 0:
                        print(f"  Processed {len(pred_labels)} files...", end='\r')
        
        print(f"\n\n{'='*80}")
        print("TEST SET RESULTS")
        print(f"{'='*80}\n")
        
        # Calculate accuracy
        accuracy = accuracy_score(true_labels, pred_labels)
        print(f"Overall Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
        
        # Classification report
        print(f"\n{'-'*80}")
        print("CLASSIFICATION REPORT")
        print(f"{'-'*80}")
        report = classification_report(true_labels, pred_labels, digits=4)
        print(report)
        
        # Confusion matrix
        print(f"\n{'-'*80}")
        print("CONFUSION MATRIX")
        print(f"{'-'*80}")
        
        cm = confusion_matrix(true_labels, pred_labels, labels=self.label_encoder.classes_)
        
        # Print text version
        print(f"\n{'':>20}", end='')
        for label in self.label_encoder.classes_:
            print(f"{label:>15}", end='')
        print()
        
        for i, true_label in enumerate(self.label_encoder.classes_):
            print(f"{true_label:>20}", end='')
            for j in range(len(self.label_encoder.classes_)):
                print(f"{cm[i][j]:>15}", end='')
            print()
        
        # Plot confusion matrix
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=self.label_encoder.classes_,
                   yticklabels=self.label_encoder.classes_,
                   cbar_kws={'label': 'Count'})
        
        plt.title(f'Test Set Confusion Matrix\nAccuracy: {accuracy:.4f}', 
                 fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        plt.savefig('test_confusion_matrix.png', dpi=300, bbox_inches='tight')
        print(f"\n✓ Confusion matrix saved: test_confusion_matrix.png")
        plt.show()
        
        # Per-class accuracy
        print(f"\n{'-'*80}")
        print("PER-CLASS ACCURACY")
        print(f"{'-'*80}")
        
        for i, reciter in enumerate(self.label_encoder.classes_):
            correct = cm[i][i]
            total = np.sum(cm[i])
            acc = correct / total if total > 0 else 0
            print(f"  {reciter:.<30} {correct}/{total} = {acc:.4f} ({acc*100:.2f}%)")
        
        # Misclassifications
        print(f"\n{'-'*80}")
        print("MISCLASSIFICATIONS")
        print(f"{'-'*80}")
        
        misclassified = []
        for i, (true, pred, file) in enumerate(zip(true_labels, pred_labels, file_paths)):
            if true != pred:
                misclassified.append({
                    'file': Path(file).name,
                    'true': true,
                    'predicted': pred
                })
        
        if misclassified:
            print(f"\nTotal misclassified: {len(misclassified)}/{len(true_labels)}")
            print(f"\nShowing first 10 misclassifications:")
            for i, item in enumerate(misclassified[:10], 1):
                print(f"  {i}. {item['file']}")
                print(f"     True: {item['true']} → Predicted: {item['predicted']}")
        else:
            print("\n✓ No misclassifications! Perfect accuracy!")
        
        print(f"\n{'='*80}\n")
        
        results = {
            'accuracy': accuracy,
            'true_labels': true_labels,
            'pred_labels': pred_labels,
            'confusion_matrix': cm,
            'misclassified': misclassified
        }
        
        return results


# ============================================
# EXAMPLE USAGE FUNCTIONS
# ============================================

def example_single_prediction():
    """Example: Predict single audio file"""
    
    print("\n" + "="*80)
    print("EXAMPLE 1: PREDICT SINGLE AUDIO FILE")
    print("="*80)
    
    # Load predictor
    predictor = ReciterPredictor(
        model_path='training_results/models/best_Random_Forest_model.pkl',
        encoder_path='training_results/models/label_encoder.pkl',
        scaler_path='training_results/models/scaler.pkl'
    )
    
    # Predict
    audio_file = "dataset\\chunks\\Mishary_Alafasy\1\Mishary_Alafasy_chunk_0011.wav"
    reciter, confidence, probs = predictor.predict_audio_file(audio_file)
    
    return predictor


def example_batch_prediction():
    """Example: Predict multiple files"""
    
    print("\n" + "="*80)
    print("EXAMPLE 2: BATCH PREDICTION")
    print("="*80)
    
    # Load predictor
    predictor = ReciterPredictor(
        model_path='training_results/models/best_Random_Forest_model.pkl',
        encoder_path='training_results/models/label_encoder.pkl',
        scaler_path='training_results/models/scaler.pkl'
    )
    
    # List of audio files to predict
    audio_files = [
        'audio1.wav',
        'audio2.wav',
        'audio3.wav'
    ]
    
    # Predict all
    results = predictor.predict_batch(audio_files)
    
    return predictor, results


def example_test_evaluation():
    """Example: Evaluate on test set"""
    
    print("\n" + "="*80)
    print("EXAMPLE 3: EVALUATE TEST SET")
    print("="*80)
    
    # Load predictor
    predictor = ReciterPredictor(
        model_path='training_results/models/best_Random_Forest_model.pkl',
        encoder_path='training_results/models/label_encoder.pkl',
        scaler_path='training_results/models/scaler.pkl'
    )
    
    # Evaluate test set
    results = predictor.evaluate_test_set('quran_reciter_dataset/test')
    
    print(f"\n✓ Test Accuracy: {results['accuracy']:.4f}")
    
    return predictor, results


# ============================================
# INTERACTIVE MODE
# ============================================

def interactive_mode():
    """Interactive prediction mode"""
    
    print("\n" + "="*80)
    print("INTERACTIVE PREDICTION MODE")
    print("="*80)
    
    # Load predictor
    try:
        predictor = ReciterPredictor(
            model_path='training_results/models/best_Random_Forest_model.pkl',
            encoder_path='training_results/models/label_encoder.pkl',
            scaler_path='training_results/models/scaler.pkl'
        )
    except:
        print("\n✗ Could not load model. Make sure you've trained it first!")
        return
    
    while True:
        print("\n" + "-"*80)
        print("OPTIONS:")
        print("  1. Predict single audio file")
        print("  2. Predict multiple files")
        print("  3. Evaluate test set")
        print("  4. Exit")
        print("-"*80)
        
        choice = input("\nEnter choice (1-4): ").strip()
        
        if choice == '1':
            audio_file = input("Enter audio file path: ").strip()
            if Path(audio_file).exists():
                predictor.predict_audio_file(audio_file)
            else:
                print(f"✗ File not found: {audio_file}")
        
        elif choice == '2':
            print("\nEnter audio file paths (one per line, empty line to finish):")
            files = []
            while True:
                file = input().strip()
                if not file:
                    break
                if Path(file).exists():
                    files.append(file)
                else:
                    print(f"  ✗ File not found: {file}")
            
            if files:
                predictor.predict_batch(files)
        
        elif choice == '3':
            test_dir = input("Enter test directory path: ").strip()
            if Path(test_dir).exists():
                predictor.evaluate_test_set(test_dir)
            else:
                print(f"✗ Directory not found: {test_dir}")
        
        elif choice == '4':
            print("\n✓ Goodbye!")
            break
        
        else:
            print("✗ Invalid choice. Please enter 1-4.")


# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    
    # =============================================
    # QUICK START EXAMPLES
    # =============================================
    
    print("Choose an option:")
    print("  1. Predict single audio file")
    print("  2. Evaluate test set")
    print("  3. Interactive mode")
    print()
    
    choice = input("Enter choice (1-3) or press Enter for interactive mode: ").strip()
    
    if choice == '1':
        # Single prediction
        predictor = ReciterPredictor(
            model_path='training_results/models/best_Random_Forest_model.pkl',
            encoder_path='training_results/models/label_encoder.pkl',
            scaler_path='training_results/models/scaler.pkl'
        )
        
        audio_file = input("\nEnter audio file path: ").strip()
        
        if Path(audio_file).exists():
            reciter, confidence, probs = predictor.predict_audio_file(audio_file)
        else:
            print(f"✗ File not found: {audio_file}")
    
    elif choice == '2':
        # Evaluate test set
        predictor = ReciterPredictor(
            model_path='training_results/models/best_Random_Forest_model.pkl',
            encoder_path='training_results/models/label_encoder.pkl',
            scaler_path='training_results/models/scaler.pkl'
        )
        
        test_dir = input("\nEnter test directory path (default: quran_reciter_dataset/test): ").strip()
        if not test_dir:
            test_dir = 'quran_reciter_dataset/test'
        
        if Path(test_dir).exists():
            results = predictor.evaluate_test_set(test_dir)
        else:
            print(f"✗ Directory not found: {test_dir}")
    
    else:
        # Interactive mode (default)
        interactive_mode()
