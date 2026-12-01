"""
COMPLETE PIPELINE: MP3 to Ready-to-Train Dataset
Creates a complete Quran reciter classification dataset from MP3 files

Installation:
pip install librosa soundfile numpy pandas scikit-learn matplotlib seaborn tqdm

Usage:
1. Place your MP3 files in a folder
2. Update the file paths in the main section
3. Run: python complete_pipeline.py
"""

import os
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Tuple, Dict
from shutil import copy2
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("QURAN RECITER CLASSIFICATION - COMPLETE DATASET PIPELINE")
print("="*80)
print()

# ============================================
# STEP 1: AUDIO CONVERTER (MP3 → WAV 16kHz)
# ============================================

class AudioConverter:
    """Convert MP3 to 16kHz WAV"""
    
    def __init__(self, target_sr=16000):
        self.target_sr = target_sr
        
    def convert_file(self, input_path: str, output_path: str) -> bool:
        """Convert single audio file"""
        try:
            # Load audio at target sample rate, convert to mono
            audio, sr = librosa.load(input_path, sr=self.target_sr, mono=True)
            
            # Normalize audio
            audio = librosa.util.normalize(audio)
            
            # Save as 16-bit WAV
            sf.write(output_path, audio, self.target_sr, subtype='PCM_16')
            
            return True
        except Exception as e:
            print(f"Error converting {input_path}: {e}")
            return False


# ============================================
# STEP 2: AUDIO SPLITTER (Long Audio → Chunks)
# ============================================

class AudioSplitter:
    """Split long audio into chunks"""
    
    def __init__(self, chunk_duration=10, overlap=2, sample_rate=16000):
        self.chunk_duration = chunk_duration
        self.overlap = overlap
        self.sample_rate = sample_rate
        self.hop_duration = chunk_duration - overlap
        
    def split_audio(self, audio_path: str, output_dir: str, reciter_name: str) -> int:
        """Split audio file into chunks"""
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=self.sample_rate)
        
        # Remove silence
        audio, _ = librosa.effects.trim(audio, top_db=20)
        
        # Create output directory
        output_path = Path(output_dir) / reciter_name
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Calculate chunk parameters
        chunk_samples = int(self.chunk_duration * self.sample_rate)
        hop_samples = int(self.hop_duration * self.sample_rate)
        min_samples = int(5 * self.sample_rate)  # Minimum 5 seconds
        
        # Split into chunks
        chunk_count = 0
        start = 0
        
        while start < len(audio):
            end = min(start + chunk_samples, len(audio))
            chunk = audio[start:end]
            
            # Only save if chunk is long enough and not silent
            if len(chunk) >= min_samples and np.max(np.abs(chunk)) > 0.01:
                output_file = output_path / f"{reciter_name}_chunk_{chunk_count:04d}.wav"
                sf.write(output_file, chunk, self.sample_rate)
                chunk_count += 1
            
            start += hop_samples
        
        return chunk_count


# ============================================
# STEP 3: DATASET ORGANIZER (Train/Val/Test)
# ============================================

class DatasetOrganizer:
    """Organize chunks into train/validation/test"""
    
    @staticmethod
    def organize_dataset(chunks_dir: str, output_base: str, 
                        train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
        """Organize chunks into splits"""
        
        chunks_path = Path(chunks_dir)
        base_path = Path(output_base)
        
        # Create split directories
        for split in ['train', 'validation', 'test']:
            (base_path / split).mkdir(parents=True, exist_ok=True)
        
        # Get all reciter directories
        reciter_dirs = [d for d in chunks_path.iterdir() if d.is_dir()]
        
        stats = {}
        
        for reciter_dir in reciter_dirs:
            reciter_name = reciter_dir.name
            
            # Create reciter subdirectories
            for split in ['train', 'validation', 'test']:
                (base_path / split / reciter_name).mkdir(exist_ok=True)
            
            # Get all audio chunks
            audio_files = list(reciter_dir.glob('*.wav'))
            np.random.shuffle(audio_files)
            
            # Split into train/temp
            train_files, temp_files = train_test_split(
                audio_files, train_size=train_ratio, random_state=42
            )
            
            # Split temp into val/test
            val_files, test_files = train_test_split(
                temp_files, 
                train_size=val_ratio/(val_ratio + test_ratio),
                random_state=42
            )
            
            # Copy files
            for f in train_files:
                copy2(f, base_path / 'train' / reciter_name / f.name)
            
            for f in val_files:
                copy2(f, base_path / 'validation' / reciter_name / f.name)
            
            for f in test_files:
                copy2(f, base_path / 'test' / reciter_name / f.name)
            
            stats[reciter_name] = {
                'train': len(train_files),
                'validation': len(val_files),
                'test': len(test_files),
                'total': len(audio_files)
            }
        
        return stats


# ============================================
# STEP 4: FEATURE EXTRACTOR
# ============================================

class FeatureExtractor:
    """Extract audio features for ML"""
    
    def __init__(self, sample_rate=16000, n_mfcc=40):
        self.sample_rate = sample_rate
        self.n_mfcc = n_mfcc
        
    def extract_features(self, audio: np.ndarray) -> np.ndarray:
        """Extract all features"""
        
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
    
    def extract_from_directory(self, data_dir: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
        """Extract features from all audio files in directory"""
        
        data_path = Path(data_dir)
        features_list = []
        labels_list = []
        
        # Get all reciter directories
        reciter_dirs = sorted([d for d in data_path.iterdir() if d.is_dir()])
        reciter_names = [d.name for d in reciter_dirs]
        
        print(f"\nExtracting features from {len(reciter_dirs)} reciters...")
        
        for reciter_dir in reciter_dirs:
            reciter_name = reciter_dir.name
            audio_files = list(reciter_dir.glob('*.wav'))
            
            print(f"  Processing {reciter_name}: {len(audio_files)} files", end=' ')
            
            for audio_file in tqdm(audio_files, desc=f"{reciter_name}", leave=False):
                try:
                    # Load audio
                    audio, sr = librosa.load(audio_file, sr=self.sample_rate)
                    
                    # Extract features
                    features = self.extract_features(audio)
                    
                    features_list.append(features)
                    labels_list.append(reciter_name)
                except Exception as e:
                    print(f"\n  Warning: Could not process {audio_file}: {e}")
            
            print("✓")
        
        X = np.array(features_list)
        y = np.array(labels_list)
        
        print(f"\n✓ Feature extraction complete: {X.shape[0]} samples, {X.shape[1]} features")
        
        return X, y, reciter_names


# ============================================
# STEP 5: COMPLETE PIPELINE
# ============================================

def create_complete_dataset(reciter_files: dict,
                           output_base='quran_dataset',
                           sample_rate=16000,
                           chunk_duration=10,
                           overlap=2,
                           train_ratio=0.7,
                           val_ratio=0.15,
                           test_ratio=0.15,
                           extract_features=True):
    """
    Complete pipeline from MP3 to ready-to-train dataset
    """
    
    print("\n" + "="*80)
    print("STARTING COMPLETE DATASET CREATION PIPELINE")
    print("="*80)
    print(f"Number of reciters: {len(reciter_files)}")
    print(f"Output directory: {output_base}")
    print(f"Sample rate: {sample_rate}Hz")
    print(f"Chunk duration: {chunk_duration}s with {overlap}s overlap")
    print(f"Train/Val/Test split: {train_ratio}/{val_ratio}/{test_ratio}")
    print("="*80 + "\n")
    
    base_path = Path(output_base)
    converted_dir = base_path / 'converted'
    chunks_dir = base_path / 'chunks'
    
    # Step 1: Convert MP3 to WAV
    print("\n" + "="*80)
    print("STEP 1/5: Converting MP3 to WAV (16kHz)")
    print("="*80)
    
    converter = AudioConverter(target_sr=sample_rate)
    converted_dir.mkdir(parents=True, exist_ok=True)
    
    converted_files = {}
    for reciter_name, audio_file in reciter_files.items():
        print(f"\nConverting: {reciter_name}")
        print(f"  Source: {audio_file}")
        
        output_wav = converted_dir / f"{reciter_name}_16khz.wav"
        
        success = converter.convert_file(str(audio_file), str(output_wav))
        
        if success:
            file_size = os.path.getsize(output_wav) / 1024 / 1024
            duration = librosa.get_duration(path=str(output_wav))
            print(f"  ✓ Output: {output_wav}")
            print(f"  ✓ Size: {file_size:.2f}MB | Duration: {duration/60:.2f} minutes")
            converted_files[reciter_name] = str(output_wav)
        else:
            print(f"  ✗ Failed to convert {reciter_name}")
    
    # Step 2: Split into chunks
    print("\n" + "="*80)
    print("STEP 2/5: Splitting audio into chunks")
    print("="*80)
    
    splitter = AudioSplitter(
        chunk_duration=chunk_duration,
        overlap=overlap,
        sample_rate=sample_rate
    )
    
    chunk_stats = {}
    for reciter_name, audio_file in converted_files.items():
        print(f"\nSplitting: {reciter_name}")
        
        count = splitter.split_audio(
            audio_file,
            str(chunks_dir),
            reciter_name
        )
        
        chunk_stats[reciter_name] = count
        print(f"  ✓ Created {count} chunks")
    
    # Step 3: Organize into train/val/test
    print("\n" + "="*80)
    print("STEP 3/5: Organizing into train/validation/test splits")
    print("="*80)
    
    dataset_stats = DatasetOrganizer.organize_dataset(
        str(chunks_dir),
        output_base,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio
    )
    
    print("\nDataset organization:")
    for reciter_name, stats in dataset_stats.items():
        print(f"\n  {reciter_name}:")
        print(f"    Train: {stats['train']} files")
        print(f"    Validation: {stats['validation']} files")
        print(f"    Test: {stats['test']} files")
        print(f"    Total: {stats['total']} files")
    
    # Calculate totals
    total_train = sum(s['train'] for s in dataset_stats.values())
    total_val = sum(s['validation'] for s in dataset_stats.values())
    total_test = sum(s['test'] for s in dataset_stats.values())
    
    print(f"\n  TOTAL ACROSS ALL RECITERS:")
    print(f"    Train: {total_train} files")
    print(f"    Validation: {total_val} files")
    print(f"    Test: {total_test} files")
    print(f"    GRAND TOTAL: {total_train + total_val + total_test} files")
    
    # Step 4: Visualize dataset distribution
    print("\n" + "="*80)
    print("STEP 4/5: Creating visualizations")
    print("="*80)
    
    visualize_dataset(dataset_stats, output_base)
    
    # Step 5: Extract features (optional)
    if extract_features:
        print("\n" + "="*80)
        print("STEP 5/5: Extracting features for ML training")
        print("="*80)
        
        extractor = FeatureExtractor(sample_rate=sample_rate)
        
        # Extract features for train set
        print("\nExtracting training features...")
        X_train, y_train, reciter_names = extractor.extract_from_directory(
            f"{output_base}/train"
        )
        np.savez(f"{output_base}/train_features.npz", X=X_train, y=y_train)
        print(f"✓ Saved to: {output_base}/train_features.npz")
        
        # Extract features for validation set
        print("\nExtracting validation features...")
        X_val, y_val, _ = extractor.extract_from_directory(
            f"{output_base}/validation"
        )
        np.savez(f"{output_base}/val_features.npz", X=X_val, y=y_val)
        print(f"✓ Saved to: {output_base}/val_features.npz")
        
        # Extract features for test set
        print("\nExtracting test features...")
        X_test, y_test, _ = extractor.extract_from_directory(
            f"{output_base}/test"
        )
        np.savez(f"{output_base}/test_features.npz", X=X_test, y=y_test)
        print(f"✓ Saved to: {output_base}/test_features.npz")
    
    # Final summary
    print("\n" + "="*80)
    print("DATASET CREATION COMPLETE!")
    print("="*80)
    print(f"\n✓ Dataset location: {output_base}/")
    print(f"✓ Audio files organized in: train/, validation/, test/")
    if extract_features:
        print(f"✓ Feature files created: train_features.npz, val_features.npz, test_features.npz")
    print(f"✓ Visualization saved: {output_base}/dataset_distribution.png")
    print("\n" + "="*80)
    print("NEXT STEPS:")
    print("="*80)
    print("1. Review the dataset distribution graph")
    if extract_features:
        print("2. Train your model using the feature files (.npz)")
        print("3. Use the trained model for reciter classification")
    else:
        print("2. Extract features if needed")
        print("3. Train your ML model")
    print("="*80 + "\n")
    
    return dataset_stats


def visualize_dataset(stats: dict, output_base: str):
    """Create visualization of dataset distribution"""
    
    reciters = list(stats.keys())
    train_counts = [stats[r]['train'] for r in reciters]
    val_counts = [stats[r]['validation'] for r in reciters]
    test_counts = [stats[r]['test'] for r in reciters]
    
    x = np.arange(len(reciters))
    width = 0.25
    
    fig, ax = plt.subplots(figsize=(14, 7))
    
    bars1 = ax.bar(x - width, train_counts, width, label='Train', color='#3498db', edgecolor='black')
    bars2 = ax.bar(x, val_counts, width, label='Validation', color='#2ecc71', edgecolor='black')
    bars3 = ax.bar(x + width, test_counts, width, label='Test', color='#e74c3c', edgecolor='black')
    
    # Add value labels on bars
    def add_labels(bars):
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{int(height)}',
                   ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    add_labels(bars1)
    add_labels(bars2)
    add_labels(bars3)
    
    ax.set_xlabel('Reciter', fontsize=14, fontweight='bold')
    ax.set_ylabel('Number of Audio Chunks', fontsize=14, fontweight='bold')
    ax.set_title('Quran Reciter Dataset Distribution', fontsize=16, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(reciters, rotation=45, ha='right', fontsize=12)
    ax.legend(fontsize=12, loc='upper right')
    ax.grid(True, alpha=0.3, axis='y', linestyle='--')
    
    plt.tight_layout()
    plt.savefig(f'{output_base}/dataset_distribution.png', dpi=300, bbox_inches='tight')
    print(f"\n✓ Visualization saved: {output_base}/dataset_distribution.png")
    plt.close()


# ============================================
# MAIN EXECUTION
# ============================================

if __name__ == "__main__":
    
    # =============================================
    # CONFIGURATION: UPDATE THESE PATHS
    # =============================================
    
    # Define your 3 reciters and their MP3 file paths
    # IMPORTANT: Update these paths to your actual MP3 files
    reciter_files = {
        'Islam_Sobhi': '016.mp3',
        #'Mishary_Alafasy': 'Mishary Alafasy.mp3',
        #'Maher_AlMuaiqly': 'Maher AlMuaiqly.mp3',
    }
    
    # =============================================
    # OPTIONAL: Advanced Settings
    # =============================================
    
    # Output directory
    OUTPUT_DIR = 'quran_reciter_dataset'
    
    # Audio processing settings
    SAMPLE_RATE = 16000        # 16kHz (standard for speech recognition)
    CHUNK_DURATION = 10        # 10 seconds per chunk
    OVERLAP = 2                # 2 seconds overlap between chunks
    
    # Dataset split ratios
    TRAIN_RATIO = 0.7          # 70% for training
    VAL_RATIO = 0.15           # 15% for validation
    TEST_RATIO = 0.15          # 15% for testing
    
    # Feature extraction (set to False if you only want audio files)
    EXTRACT_FEATURES = True     # Extract ML features automatically
    
    # =============================================
    # RUN THE COMPLETE PIPELINE
    # =============================================
    
    try:
        stats = create_complete_dataset(
            reciter_files=reciter_files,
            output_base=OUTPUT_DIR,
            sample_rate=SAMPLE_RATE,
            chunk_duration=CHUNK_DURATION,
            overlap=OVERLAP,
            train_ratio=TRAIN_RATIO,
            val_ratio=VAL_RATIO,
            test_ratio=TEST_RATIO,
            extract_features=EXTRACT_FEATURES
        )
        
        print("\n🎉 SUCCESS! Your dataset is ready for training!")
        
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("\nPlease check:")
        print("1. All MP3 file paths are correct")
        print("2. Required libraries are installed: pip install librosa soundfile numpy pandas scikit-learn matplotlib seaborn tqdm")
        print("3. You have enough disk space")
        import traceback
        traceback.print_exc()
