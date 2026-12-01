"""
TEST MODEL SAVING SCRIPT
Debug and test model saving functionality

Run this to check if joblib is working correctly
"""

import joblib
import numpy as np
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler

print("="*80)
print("TESTING MODEL SAVING FUNCTIONALITY")
print("="*80)

# Test 1: Check if joblib is installed
print("\nTest 1: Checking joblib installation...")
try:
    import joblib
    print(f"✓ joblib version: {joblib.__version__}")
except ImportError:
    print("✗ joblib not installed. Run: pip install joblib")
    exit(1)

# Test 2: Create a simple model
print("\nTest 2: Creating a test model...")
try:
    X_test = np.random.rand(100, 10)
    y_test = np.random.randint(0, 3, 100)
    
    model = RandomForestClassifier(n_estimators=10, random_state=42)
    model.fit(X_test, y_test)
    print("✓ Test model created and trained")
except Exception as e:
    print(f"✗ Error creating model: {e}")
    exit(1)

# Test 3: Create output directory
print("\nTest 3: Creating output directory...")
try:
    output_dir = Path('./test_models')
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"✓ Directory created: {output_dir.absolute()}")
except Exception as e:
    print(f"✗ Error creating directory: {e}")
    exit(1)

# Test 4: Save model
print("\nTest 4: Saving model...")
try:
    model_file = output_dir / 'test_model.pkl'
    joblib.dump(model, model_file)
    
    # Check if file exists
    if model_file.exists():
        file_size = model_file.stat().st_size / 1024
        print(f"✓ Model saved successfully: {model_file.absolute()}")
        print(f"✓ File size: {file_size:.2f} KB")
    else:
        print("✗ Model file not found after saving")
        exit(1)
except Exception as e:
    print(f"✗ Error saving model: {e}")
    import traceback
    traceback.print_exc()
    exit(1)

# Test 5: Load model
print("\nTest 5: Loading model...")
try:
    loaded_model = joblib.load(model_file)
    print("✓ Model loaded successfully")
    
    # Test prediction
    test_pred = loaded_model.predict(X_test[:5])
    print(f"✓ Model prediction works: {test_pred}")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    exit(1)

# Test 6: Save preprocessing objects
print("\nTest 6: Saving preprocessing objects...")
try:
    label_encoder = LabelEncoder()
    label_encoder.fit(['Reciter1', 'Reciter2', 'Reciter3'])
    
    scaler = StandardScaler()
    scaler.fit(X_test)
    
    encoder_file = output_dir / 'label_encoder.pkl'
    scaler_file = output_dir / 'scaler.pkl'
    
    joblib.dump(label_encoder, encoder_file)
    joblib.dump(scaler, scaler_file)
    
    if encoder_file.exists() and scaler_file.exists():
        print(f"✓ Label encoder saved: {encoder_file.absolute()}")
        print(f"✓ Scaler saved: {scaler_file.absolute()}")
    else:
        print("✗ Preprocessing objects not saved")
        exit(1)
except Exception as e:
    print(f"✗ Error saving preprocessing objects: {e}")
    exit(1)

# Test 7: List all saved files
print("\nTest 7: Listing all saved files...")
try:
    saved_files = list(output_dir.glob('*.pkl'))
    print(f"✓ Total files saved: {len(saved_files)}")
    for f in saved_files:
        file_size = f.stat().st_size / 1024
        print(f"  - {f.name} ({file_size:.2f} KB)")
except Exception as e:
    print(f"✗ Error listing files: {e}")

# Test 8: Check write permissions
print("\nTest 8: Checking write permissions...")
try:
    test_file = output_dir / 'test_write.txt'
    test_file.write_text('test')
    
    if test_file.exists():
        print(f"✓ Write permissions OK")
        test_file.unlink()  # Delete test file
    else:
        print("✗ Cannot write to directory")
except Exception as e:
    print(f"✗ Write permission error: {e}")

# Final summary
print("\n" + "="*80)
print("TEST SUMMARY")
print("="*80)
print("\nIf all tests passed, model saving should work!")
print(f"Test files created in: {output_dir.absolute()}")
print("\nYou can safely delete the 'test_models' directory")
print("="*80)

# Cleanup option
print("\nDo you want to delete test files? (y/n): ", end='')
try:
    response = input().strip().lower()
    if response == 'y':
        import shutil
        shutil.rmtree(output_dir)
        print("✓ Test files deleted")
except:
    print("\nTest files kept for inspection")
