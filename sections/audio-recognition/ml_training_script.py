"""
ML MODEL TRAINING SCRIPT
Train and evaluate multiple ML models for Quran Reciter Classification

Models included:
- Random Forest
- Support Vector Machine (SVM)
- Gradient Boosting
- K-Nearest Neighbors (KNN)
- Logistic Regression
- Decision Tree
- Naive Bayes
- Multi-Layer Perceptron (MLP)

Installation:
pip install numpy pandas scikit-learn matplotlib seaborn joblib

Usage:
python train_ml_models.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
import time
from typing import Tuple, Dict, List

# Scikit-learn imports
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    accuracy_score, 
    classification_report, 
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score
)

# ML Models
from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    AdaBoostClassifier,
    VotingClassifier
)
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier

import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("QURAN RECITER CLASSIFICATION - ML MODEL TRAINING")
print("="*80)
print()


# ============================================
# DATA LOADER
# ============================================

class DataLoader:
    """Load and prepare data for training"""
    
    def __init__(self, train_path: str, val_path: str, test_path: str = None):
        self.train_path = train_path
        self.val_path = val_path
        self.test_path = test_path
        self.label_encoder = LabelEncoder()
        self.scaler = StandardScaler()
        
    def load_data(self) -> Tuple:
        """Load all datasets"""
        
        print("Loading data...")
        print("-" * 80)
        
        # Load training data
        train_data = np.load(self.train_path)
        X_train = train_data['X']
        y_train = train_data['y']
        print(f"✓ Training set loaded: {X_train.shape}")
        
        # Load validation data
        val_data = np.load(self.val_path)
        X_val = val_data['X']
        y_val = val_data['y']
        print(f"✓ Validation set loaded: {X_val.shape}")
        
        # Load test data if available
        X_test, y_test = None, None
        if self.test_path and Path(self.test_path).exists():
            test_data = np.load(self.test_path)
            X_test = test_data['X']
            y_test = test_data['y']
            print(f"✓ Test set loaded: {X_test.shape}")
        
        return X_train, y_train, X_val, y_val, X_test, y_test
    
    def prepare_data(self, X_train, y_train, X_val, y_val, X_test=None, y_test=None):
        """Encode labels and scale features"""
        
        print("\nPreparing data...")
        print("-" * 80)
        
        # Encode labels
        y_train_encoded = self.label_encoder.fit_transform(y_train)
        y_val_encoded = self.label_encoder.transform(y_val)
        y_test_encoded = None
        if y_test is not None:
            y_test_encoded = self.label_encoder.transform(y_test)
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        X_test_scaled = None
        if X_test is not None:
            X_test_scaled = self.scaler.transform(X_test)
        
        print(f"✓ Number of classes: {len(self.label_encoder.classes_)}")
        print(f"✓ Classes: {list(self.label_encoder.classes_)}")
        print(f"✓ Number of features: {X_train_scaled.shape[1]}")
        print(f"✓ Data normalized and encoded")
        
        return (X_train_scaled, y_train_encoded, 
                X_val_scaled, y_val_encoded, 
                X_test_scaled, y_test_encoded)


# ============================================
# MODEL TRAINER
# ============================================

class ModelTrainer:
    """Train and evaluate ML models"""
    
    def __init__(self, X_train, y_train, X_val, y_val, X_test=None, y_test=None):
        self.X_train = X_train
        self.y_train = y_train
        self.X_val = X_val
        self.y_val = y_val
        self.X_test = X_test
        self.y_test = y_test
        self.models = {}
        self.results = {}
        
    def get_models(self) -> Dict:
        """Get all ML models to train"""
        
        models = {
            'Random Forest': RandomForestClassifier(
                n_estimators=200,
                max_depth=20,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1
            ),
            
            'SVM (RBF)': SVC(
                kernel='rbf',
                C=10.0,
                gamma='scale',
                probability=True,
                random_state=42
            ),
            
            'SVM (Linear)': SVC(
                kernel='linear',
                C=1.0,
                probability=True,
                random_state=42
            ),
            
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=150,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            ),
            
            'KNN': KNeighborsClassifier(
                n_neighbors=5,
                weights='distance',
                metric='euclidean',
                n_jobs=-1
            ),
            
            'Logistic Regression': LogisticRegression(
                C=1.0,
                max_iter=1000,
                random_state=42,
                n_jobs=-1
            ),
            
            'Decision Tree': DecisionTreeClassifier(
                max_depth=15,
                min_samples_split=5,
                random_state=42
            ),
            
            'Naive Bayes': GaussianNB(),
            
            'MLP Neural Network': MLPClassifier(
                hidden_layer_sizes=(256, 128, 64),
                activation='relu',
                solver='adam',
                max_iter=500,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.1
            ),
            
            'AdaBoost': AdaBoostClassifier(
                n_estimators=100,
                learning_rate=1.0,
                random_state=42
            )
        }
        
        return models
    
    def train_model(self, name: str, model, verbose=True) -> Dict:
        """Train a single model"""
        
        if verbose:
            print(f"\nTraining: {name}")
            print("-" * 80)
        
        # Train
        start_time = time.time()
        model.fit(self.X_train, self.y_train)
        train_time = time.time() - start_time
        
        # Predict on train set
        y_train_pred = model.predict(self.X_train)
        train_acc = accuracy_score(self.y_train, y_train_pred)
        
        # Predict on validation set
        y_val_pred = model.predict(self.X_val)
        val_acc = accuracy_score(self.y_val, y_val_pred)
        val_f1 = f1_score(self.y_val, y_val_pred, average='weighted')
        val_precision = precision_score(self.y_val, y_val_pred, average='weighted')
        val_recall = recall_score(self.y_val, y_val_pred, average='weighted')
        
        # Predict on test set if available
        test_acc = None
        test_f1 = None
        if self.X_test is not None:
            y_test_pred = model.predict(self.X_test)
            test_acc = accuracy_score(self.y_test, y_test_pred)
            test_f1 = f1_score(self.y_test, y_test_pred, average='weighted')
        
        results = {
            'model': model,
            'train_acc': train_acc,
            'val_acc': val_acc,
            'val_f1': val_f1,
            'val_precision': val_precision,
            'val_recall': val_recall,
            'test_acc': test_acc,
            'test_f1': test_f1,
            'train_time': train_time,
            'y_val_pred': y_val_pred
        }
        
        if verbose:
            print(f"✓ Training Time: {train_time:.2f}s")
            print(f"✓ Train Accuracy: {train_acc:.4f}")
            print(f"✓ Validation Accuracy: {val_acc:.4f}")
            print(f"✓ Validation F1-Score: {val_f1:.4f}")
            if test_acc is not None:
                print(f"✓ Test Accuracy: {test_acc:.4f}")
        
        return results
    
    def train_all_models(self) -> Dict:
        """Train all models"""
        
        print("\n" + "="*80)
        print("TRAINING ALL MODELS")
        print("="*80)
        
        models = self.get_models()
        
        for name, model in models.items():
            results = self.train_model(name, model, verbose=True)
            self.models[name] = model
            self.results[name] = results
        
        return self.results
    
    def get_best_model(self) -> Tuple[str, any, Dict]:
        """Get the best performing model based on validation accuracy"""
        
        best_name = max(self.results, key=lambda x: self.results[x]['val_acc'])
        best_model = self.models[best_name]
        best_results = self.results[best_name]
        
        return best_name, best_model, best_results


# ============================================
# MODEL EVALUATOR
# ============================================

class ModelEvaluator:
    """Evaluate and visualize model performance"""
    
    @staticmethod
    def print_results_table(results: Dict):
        """Print results in table format"""
        
        print("\n" + "="*80)
        print("MODEL COMPARISON - VALIDATION SET")
        print("="*80)
        
        # Create DataFrame for better visualization
        data = []
        for name, res in results.items():
            data.append({
                'Model': name,
                'Train Acc': f"{res['train_acc']:.4f}",
                'Val Acc': f"{res['val_acc']:.4f}",
                'Val F1': f"{res['val_f1']:.4f}",
                'Time (s)': f"{res['train_time']:.2f}"
            })
        
        df = pd.DataFrame(data)
        df = df.sort_values('Val Acc', ascending=False)
        
        print(df.to_string(index=False))
        print("="*80)
    
    @staticmethod
    def plot_model_comparison(results: Dict, output_dir='./'):
        """Plot model comparison"""
        
        # Prepare data
        model_names = list(results.keys())
        train_accs = [results[m]['train_acc'] for m in model_names]
        val_accs = [results[m]['val_acc'] for m in model_names]
        
        # Sort by validation accuracy
        sorted_indices = np.argsort(val_accs)[::-1]
        model_names = [model_names[i] for i in sorted_indices]
        train_accs = [train_accs[i] for i in sorted_indices]
        val_accs = [val_accs[i] for i in sorted_indices]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(14, 8))
        
        x = np.arange(len(model_names))
        width = 0.35
        
        bars1 = ax.bar(x - width/2, train_accs, width, label='Train Accuracy', 
                       color='skyblue', edgecolor='black')
        bars2 = ax.bar(x + width/2, val_accs, width, label='Validation Accuracy',
                       color='lightcoral', edgecolor='black')
        
        # Add value labels
        def add_labels(bars):
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}',
                       ha='center', va='bottom', fontsize=9, fontweight='bold')
        
        add_labels(bars1)
        add_labels(bars2)
        
        ax.set_xlabel('Model', fontsize=13, fontweight='bold')
        ax.set_ylabel('Accuracy', fontsize=13, fontweight='bold')
        ax.set_title('Model Comparison - Training vs Validation Accuracy', 
                    fontsize=15, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=11)
        ax.legend(fontsize=11)
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/model_comparison.png', dpi=300, bbox_inches='tight')
        print(f"\n✓ Model comparison saved: {output_dir}/model_comparison.png")
        plt.show()
    
    @staticmethod
    def plot_confusion_matrix(y_true, y_pred, class_names, model_name, output_dir='./'):
        """Plot confusion matrix"""
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                   xticklabels=class_names,
                   yticklabels=class_names,
                   cbar_kws={'label': 'Count'})
        
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        plt.ylabel('True Label', fontsize=12, fontweight='bold')
        plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/confusion_matrix_{model_name.replace(" ", "_")}.png', 
                   dpi=300, bbox_inches='tight')
        print(f"✓ Confusion matrix saved: {output_dir}/confusion_matrix_{model_name.replace(' ', '_')}.png")
        plt.show()
    
    @staticmethod
    def print_classification_report(y_true, y_pred, class_names, model_name):
        """Print detailed classification report"""
        
        print(f"\n" + "="*80)
        print(f"DETAILED CLASSIFICATION REPORT - {model_name}")
        print("="*80)
        
        report = classification_report(y_true, y_pred, 
                                      target_names=class_names,
                                      digits=4)
        print(report)
    
    @staticmethod
    def plot_metrics_comparison(results: Dict, output_dir='./'):
        """Plot multiple metrics comparison"""
        
        model_names = list(results.keys())
        val_acc = [results[m]['val_acc'] for m in model_names]
        val_f1 = [results[m]['val_f1'] for m in model_names]
        val_precision = [results[m]['val_precision'] for m in model_names]
        val_recall = [results[m]['val_recall'] for m in model_names]
        
        # Sort by accuracy
        sorted_indices = np.argsort(val_acc)[::-1]
        model_names = [model_names[i] for i in sorted_indices]
        val_acc = [val_acc[i] for i in sorted_indices]
        val_f1 = [val_f1[i] for i in sorted_indices]
        val_precision = [val_precision[i] for i in sorted_indices]
        val_recall = [val_recall[i] for i in sorted_indices]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(14, 8))
        
        x = np.arange(len(model_names))
        width = 0.2
        
        ax.bar(x - 1.5*width, val_acc, width, label='Accuracy', color='#3498db')
        ax.bar(x - 0.5*width, val_f1, width, label='F1-Score', color='#2ecc71')
        ax.bar(x + 0.5*width, val_precision, width, label='Precision', color='#f39c12')
        ax.bar(x + 1.5*width, val_recall, width, label='Recall', color='#e74c3c')
        
        ax.set_xlabel('Model', fontsize=13, fontweight='bold')
        ax.set_ylabel('Score', fontsize=13, fontweight='bold')
        ax.set_title('Model Performance Metrics Comparison', fontsize=15, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(model_names, rotation=45, ha='right', fontsize=10)
        ax.legend(fontsize=11)
        ax.set_ylim([0, 1.1])
        ax.grid(True, alpha=0.3, axis='y', linestyle='--')
        
        plt.tight_layout()
        plt.savefig(f'{output_dir}/metrics_comparison.png', dpi=300, bbox_inches='tight')
        print(f"✓ Metrics comparison saved: {output_dir}/metrics_comparison.png")
        plt.show()


# ============================================
# MODEL SAVER
# ============================================

class ModelSaver:
    """Save trained models and metadata"""
    
    @staticmethod
    def save_model(model, label_encoder, scaler, model_name, output_dir='./models'):
        """Save model with preprocessing objects"""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Save model
        model_file = output_path / f'{model_name.replace(" ", "_")}_model.pkl'
        joblib.dump(model, model_file)
        
        # Save label encoder
        encoder_file = output_path / 'label_encoder.pkl'
        joblib.dump(label_encoder, encoder_file)
        
        # Save scaler
        scaler_file = output_path / 'scaler.pkl'
        joblib.dump(scaler, scaler_file)
        
        print(f"\n✓ Model saved: {model_file}")
        print(f"✓ Label encoder saved: {encoder_file}")
        print(f"✓ Scaler saved: {scaler_file}")
    
    @staticmethod
    def save_all_models(models: Dict, label_encoder, scaler, output_dir='./models'):
        """Save all trained models"""
        
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        for name, model in models.items():
            model_file = output_path / f'{name.replace(" ", "_")}_model.pkl'
            joblib.dump(model, model_file)
        
        # Save label encoder and scaler once
        joblib.dump(label_encoder, output_path / 'label_encoder.pkl')
        joblib.dump(scaler, output_path / 'scaler.pkl')
        
        print(f"\n✓ All {len(models)} models saved to: {output_dir}/")


# ============================================
# MAIN TRAINING PIPELINE
# ============================================

def train_and_evaluate_models(train_path: str,
                              val_path: str,
                              test_path: str = None,
                              output_dir: str = './results',
                              save_models: bool = True):
    """
    Complete training and evaluation pipeline
    
    Parameters:
    -----------
    train_path : str
        Path to training features (.npz file)
    val_path : str
        Path to validation features (.npz file)
    test_path : str
        Path to test features (.npz file, optional)
    output_dir : str
        Directory to save results and models
    save_models : bool
        Whether to save trained models
    """
    
    # Create output directory
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Step 1: Load data
    print("\n" + "="*80)
    print("STEP 1: LOADING DATA")
    print("="*80)
    
    loader = DataLoader(train_path, val_path, test_path)
    X_train, y_train, X_val, y_val, X_test, y_test = loader.load_data()
    X_train_scaled, y_train_enc, X_val_scaled, y_val_enc, X_test_scaled, y_test_enc = \
        loader.prepare_data(X_train, y_train, X_val, y_val, X_test, y_test)
    
    # Step 2: Train models
    print("\n" + "="*80)
    print("STEP 2: TRAINING MODELS")
    print("="*80)
    
    trainer = ModelTrainer(
        X_train_scaled, y_train_enc,
        X_val_scaled, y_val_enc,
        X_test_scaled, y_test_enc
    )
    
    results = trainer.train_all_models()
    
    # Step 3: Evaluate and compare
    print("\n" + "="*80)
    print("STEP 3: EVALUATING MODELS")
    print("="*80)
    
    evaluator = ModelEvaluator()
    evaluator.print_results_table(results)
    evaluator.plot_model_comparison(results, output_dir)
    evaluator.plot_metrics_comparison(results, output_dir)
    
    # Step 4: Get best model
    best_name, best_model, best_results = trainer.get_best_model()
    
    print("\n" + "="*80)
    print("BEST MODEL")
    print("="*80)
    print(f"Model: {best_name}")
    print(f"Validation Accuracy: {best_results['val_acc']:.4f}")
    print(f"Validation F1-Score: {best_results['val_f1']:.4f}")
    if best_results['test_acc'] is not None:
        print(f"Test Accuracy: {best_results['test_acc']:.4f}")
    
    # Step 5: Detailed evaluation of best model
    evaluator.print_classification_report(
        y_val_enc, 
        best_results['y_val_pred'],
        loader.label_encoder.classes_,
        best_name
    )
    
    evaluator.plot_confusion_matrix(
        y_val_enc,
        best_results['y_val_pred'],
        loader.label_encoder.classes_,
        best_name,
        output_dir
    )
    
    # Step 6: Save models
    if save_models:
        print("\n" + "="*80)
        print("STEP 4: SAVING MODELS")
        print("="*80)
        
        saver = ModelSaver()
        
        # Save best model
        saver.save_model(
            best_model,
            loader.label_encoder,
            loader.scaler,
            f'best_{best_name}',
            f'{output_dir}/models'
        )
        
        # Save all models
        saver.save_all_models(
            trainer.models,
            loader.label_encoder,
            loader.scaler,
            f'{output_dir}/models'
        )
    
    # Final summary
    print("\n" + "="*80)
    print("TRAINING COMPLETE!")
    print("="*80)
    print(f"\n✓ Results saved to: {output_dir}/")
    print(f"✓ Best model: {best_name} (Val Acc: {best_results['val_acc']:.4f})")
    if save_models:
        print(f"✓ Models saved to: {output_dir}/models/")
    print("\n" + "="*80)
    
    return trainer, results, best_name


# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    
    # =============================================
    # CONFIGURATION
    # =============================================
    
    # Paths to feature files (generated by previous script)
    TRAIN_FEATURES = 'quran_reciter_dataset\\train_features.npz'
    VAL_FEATURES = 'quran_reciter_dataset\\val_features.npz'
    TEST_FEATURES = 'quran_reciter_dataset\\test_features.npz'
    
    # Output directory for results
    OUTPUT_DIR = 'training_results'
    
    # Whether to save trained models
    SAVE_MODELS = True
    
    # =============================================
    # RUN TRAINING
    # =============================================
    
    try:
        trainer, results, best_model_name = train_and_evaluate_models(
            train_path=TRAIN_FEATURES,
            val_path=VAL_FEATURES,
            test_path=TEST_FEATURES,
            output_dir=OUTPUT_DIR,
            save_models=SAVE_MODELS
        )
        
        print("\n🎉 SUCCESS! Models trained and evaluated successfully!")
        print(f"\n🏆 Best Model: {best_model_name}")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("\nPlease check:")
        print("1. Feature files exist at the specified paths")
        print("2. Feature files were generated correctly")
        print("3. All required libraries are installed")
        import traceback
        traceback.print_exc()
