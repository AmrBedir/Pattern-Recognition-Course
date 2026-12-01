"""
STANDALONE AUDIO CONVERTER & SPLITTER
Convert MP3 to WAV and split into chunks - all in one script

This script does NOT require other scripts. It's completely standalone!

Installation:
pip install librosa soundfile numpy tqdm

Usage:
python audio_converter_splitter.py

Features:
- Convert MP3/M4A/FLAC to 16kHz WAV
- Split long audio into chunks
- Remove silence automatically
- Organize into train/val/test splits
- Progress bars and detailed logging
"""

import os
import librosa
import soundfile as sf
import numpy as np
from pathlib import Path
from tqdm import tqdm
from shutil import copy2
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("AUDIO CONVERTER & SPLITTER - STANDALONE SCRIPT")
print("="*80)
print()


# ============================================
# 1. AUDIO CONVERTER (MP3 → WAV 16kHz)
# ============================================

class AudioConverter:
    """Convert audio files to 16kHz WAV format"""
    
    def __init__(self, target_sr=16000):
        """
        Parameters:
        -----------
        target_sr : int
            Target sample rate (default: 16000 Hz)
        """
        self.target_sr = target_sr
    
    def convert_file(self, input_path: str, output_path: str, verbose=True) -> bool:
        """
        Convert single audio file to WAV
        
        Parameters:
        -----------
        input_path : str
            Path to input audio (MP3, WAV, M4A, FLAC, etc.)
        output_path : str
            Path to output WAV file
        verbose : bool
            Print conversion details
            
        Returns:
        --------
        bool : True if successful, False otherwise
        """
        try:
            if verbose:
                print(f"Converting: {input_path}")
            
            # Load audio at target sample rate, convert to mono
            audio, sr = librosa.load(input_path, sr=self.target_sr, mono=True)
            
            # Normalize audio
            audio = librosa.util.normalize(audio)
            
            # Save as 16-bit WAV
            sf.write(output_path, audio, self.target_sr, subtype='PCM_16')
            
            if verbose:
                duration = len(audio) / sr
                file_size = os.path.getsize(output_path) / 1024 / 1024
                print(f"  ✓ Duration: {duration:.2f}s | Size: {file_size:.2f}MB")
                print(f"  ✓ Saved: {output_path}\n")
            
            return True
            
        except Exception as e:
            print(f"  ✗ Error: {e}\n")
            return False
    
    def convert_multiple(self, file_dict: dict, output_dir: str):
        """
        Convert multiple audio files
        
        Parameters:
        -----------
        file_dict : dict
            Dictionary of {name: input_path}
        output_dir : str
            Output directory for converted files
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*80}")
        print(f"CONVERTING {len(file_dict)} FILES TO 16kHz WAV")
        print(f"{'='*80}\n")
        
        converted = {}
        
        for name, input_file in file_dict.items():
            output_file = output_path / f"{name}_16khz.wav"
            
            success = self.convert_file(str(input_file), str(output_file))
            
            if success:
                converted[name] = str(output_file)
        
        print(f"{'='*80}")
        print(f"✓ Successfully converted: {len(converted)}/{len(file_dict)} files")
        print(f"{'='*80}\n")
        
        return converted


# ============================================
# 2. AUDIO SPLITTER (Long Audio → Chunks)
# ============================================

class AudioSplitter:
    """Split long audio files into smaller chunks"""
    
    def __init__(self, 
                 chunk_duration=10,
                 overlap=2,
                 sample_rate=16000,
                 min_chunk_duration=5,
                 remove_silence=True):
        """
        Parameters:
        -----------
        chunk_duration : int
            Duration of each chunk in seconds (default: 10)
        overlap : int
            Overlap between chunks in seconds (default: 2)
        sample_rate : int
            Sample rate (default: 16000)
        min_chunk_duration : int
            Minimum chunk duration in seconds (default: 5)
        remove_silence : bool
            Remove silence from audio (default: True)
        """
        self.chunk_duration = chunk_duration
        self.overlap = overlap
        self.sample_rate = sample_rate
        self.min_chunk_duration = min_chunk_duration
        self.remove_silence = remove_silence
        self.hop_duration = chunk_duration - overlap
    
    def split_file(self, audio_path: str, output_dir: str, name: str) -> int:
        """
        Split single audio file into chunks
        
        Parameters:
        -----------
        audio_path : str
            Path to audio file
        output_dir : str
            Directory to save chunks
        name : str
            Name prefix for chunks
            
        Returns:
        --------
        int : Number of chunks created
        """
        print(f"\nSplitting: {name}")
        print("-" * 80)
        
        # Load audio
        audio, sr = librosa.load(audio_path, sr=self.sample_rate)
        original_duration = len(audio) / sr
        
        print(f"Original duration: {original_duration:.2f}s ({original_duration/60:.2f} min)")
        
        # Remove silence
        if self.remove_silence:
            audio, _ = librosa.effects.trim(audio, top_db=20)
            trimmed_duration = len(audio) / sr
            print(f"After silence removal: {trimmed_duration:.2f}s")
        
        # Create output directory
        output_path = Path(output_dir) / name
        output_path.mkdir(parents=True, exist_ok=True)
        
        # Calculate chunk parameters
        chunk_samples = int(self.chunk_duration * self.sample_rate)
        hop_samples = int(self.hop_duration * self.sample_rate)
        min_samples = int(self.min_chunk_duration * self.sample_rate)
        
        # Split into chunks
        chunk_count = 0
        start = 0
        
        with tqdm(total=len(audio), desc="Creating chunks", unit="samples") as pbar:
            while start < len(audio):
                end = min(start + chunk_samples, len(audio))
                chunk = audio[start:end]
                
                # Only save if chunk is long enough and not silent
                if len(chunk) >= min_samples and np.max(np.abs(chunk)) > 0.01:
                    output_file = output_path / f"{name}_chunk_{chunk_count:04d}.wav"
                    sf.write(output_file, chunk, self.sample_rate)
                    chunk_count += 1
                
                start += hop_samples
                pbar.update(hop_samples)
        
        print(f"✓ Created {chunk_count} chunks")
        print(f"✓ Saved to: {output_path}\n")
        
        return chunk_count
    
    def split_multiple(self, file_dict: dict, output_dir: str) -> dict:
        """
        Split multiple audio files
        
        Parameters:
        -----------
        file_dict : dict
            Dictionary of {name: audio_path}
        output_dir : str
            Base output directory
            
        Returns:
        --------
        dict : Statistics {name: chunk_count}
        """
        print(f"\n{'='*80}")
        print(f"SPLITTING {len(file_dict)} FILES INTO CHUNKS")
        print(f"{'='*80}")
        print(f"Chunk duration: {self.chunk_duration}s")
        print(f"Overlap: {self.overlap}s")
        print(f"Remove silence: {self.remove_silence}")
        print(f"{'='*80}")
        
        stats = {}
        
        for name, audio_path in file_dict.items():
            chunk_count = self.split_file(audio_path, output_dir, name)
            stats[name] = chunk_count
        
        # Print summary
        print(f"{'='*80}")
        print("SPLITTING SUMMARY")
        print(f"{'='*80}")
        total_chunks = 0
        for name, count in stats.items():
            print(f"  {name}: {count} chunks")
            total_chunks += count
        print(f"\n  TOTAL CHUNKS: {total_chunks}")
        print(f"{'='*80}\n")
        
        return stats


# ============================================
# 3. DATASET ORGANIZER (Train/Val/Test)
# ============================================

class DatasetOrganizer:
    """Organize chunks into train/validation/test splits"""
    
    @staticmethod
    def organize_splits(chunks_dir: str,
                       output_base: str,
                       train_ratio=0.7,
                       val_ratio=0.15,
                       test_ratio=0.15,
                       shuffle=True):
        """
        Organize chunks into train/val/test splits
        
        Parameters:
        -----------
        chunks_dir : str
            Directory containing chunks organized by name
        output_base : str
            Base directory for organized dataset
        train_ratio : float
            Training set ratio (default: 0.7)
        val_ratio : float
            Validation set ratio (default: 0.15)
        test_ratio : float
            Test set ratio (default: 0.15)
        shuffle : bool
            Shuffle before splitting (default: True)
        """
        chunks_path = Path(chunks_dir)
        base_path = Path(output_base)
        
        print(f"\n{'='*80}")
        print(f"ORGANIZING INTO TRAIN/VALIDATION/TEST SPLITS")
        print(f"{'='*80}")
        print(f"Train: {train_ratio*100:.0f}% | Val: {val_ratio*100:.0f}% | Test: {test_ratio*100:.0f}%")
        print(f"{'='*80}\n")
        
        # Create split directories
        for split in ['train', 'validation', 'test']:
            (base_path / split).mkdir(parents=True, exist_ok=True)
        
        # Get all subdirectories (one per reciter/name)
        name_dirs = sorted([d for d in chunks_path.iterdir() if d.is_dir()])
        
        stats = {}
        total_train = 0
        total_val = 0
        total_test = 0
        
        for name_dir in name_dirs:
            name = name_dir.name
            
            # Create subdirectories in each split
            for split in ['train', 'validation', 'test']:
                (base_path / split / name).mkdir(exist_ok=True)
            
            # Get all audio chunks
            audio_files = list(name_dir.glob('*.wav'))
            
            if shuffle:
                np.random.seed(42)  # For reproducibility
                np.random.shuffle(audio_files)
            
            # Calculate split points
            total = len(audio_files)
            train_end = int(total * train_ratio)
            val_end = train_end + int(total * val_ratio)
            
            train_files = audio_files[:train_end]
            val_files = audio_files[train_end:val_end]
            test_files = audio_files[val_end:]
            
            # Copy files to splits
            print(f"Organizing {name}...")
            
            for f in tqdm(train_files, desc="  Train", leave=False):
                copy2(f, base_path / 'train' / name / f.name)
            
            for f in tqdm(val_files, desc="  Val  ", leave=False):
                copy2(f, base_path / 'validation' / name / f.name)
            
            for f in tqdm(test_files, desc="  Test ", leave=False):
                copy2(f, base_path / 'test' / name / f.name)
            
            stats[name] = {
                'train': len(train_files),
                'validation': len(val_files),
                'test': len(test_files),
                'total': total
            }
            
            total_train += len(train_files)
            total_val += len(val_files)
            total_test += len(test_files)
            
            print(f"  ✓ Train: {len(train_files)} | Val: {len(val_files)} | Test: {len(test_files)}")
        
        # Print summary
        print(f"\n{'='*80}")
        print("ORGANIZATION SUMMARY")
        print(f"{'='*80}")
        print(f"\nPer-class breakdown:")
        for name, s in stats.items():
            print(f"  {name}:")
            print(f"    Train: {s['train']} | Val: {s['validation']} | Test: {s['test']} | Total: {s['total']}")
        
        print(f"\n  TOTALS ACROSS ALL CLASSES:")
        print(f"    Train: {total_train}")
        print(f"    Validation: {total_val}")
        print(f"    Test: {total_test}")
        print(f"    GRAND TOTAL: {total_train + total_val + total_test}")
        print(f"{'='*80}\n")
        
        return stats


# ============================================
# 4. COMPLETE PIPELINE
# ============================================

def process_audio_files(input_files: dict,
                       output_base: str = 'dataset',
                       sample_rate: int = 16000,
                       chunk_duration: int = 10,
                       overlap: int = 2,
                       train_ratio: float = 0.7,
                       val_ratio: float = 0.15,
                       test_ratio: float = 0.15,
                       remove_silence: bool = True):
    """
    Complete pipeline: Convert → Split → Organize
    
    Parameters:
    -----------
    input_files : dict
        Dictionary mapping names to audio file paths
        Example: {'Abdul_Basit': 'audio/basit.mp3', ...}
    output_base : str
        Base directory for output (default: 'dataset')
    sample_rate : int
        Target sample rate in Hz (default: 16000)
    chunk_duration : int
        Chunk duration in seconds (default: 10)
    overlap : int
        Overlap between chunks in seconds (default: 2)
    train_ratio : float
        Training set ratio (default: 0.7)
    val_ratio : float
        Validation set ratio (default: 0.15)
    test_ratio : float
        Test set ratio (default: 0.15)
    remove_silence : bool
        Remove silence from audio (default: True)
    """
    
    base_path = Path(output_base)
    converted_dir = base_path / 'converted'
    chunks_dir = base_path / 'chunks'
    
    print(f"\n{'='*80}")
    print(f"COMPLETE AUDIO PROCESSING PIPELINE")
    print(f"{'='*80}")
    print(f"Input files: {len(input_files)}")
    print(f"Output directory: {output_base}")
    print(f"Sample rate: {sample_rate} Hz")
    print(f"Chunk duration: {chunk_duration}s (overlap: {overlap}s)")
    print(f"Dataset split: {train_ratio}/{val_ratio}/{test_ratio}")
    print(f"Remove silence: {remove_silence}")
    print(f"{'='*80}\n")
    
    # STEP 1: Convert to WAV
    print(f"\n{'#'*80}")
    print(f"STEP 1/3: CONVERTING TO 16kHz WAV")
    print(f"{'#'*80}\n")
    
    converter = AudioConverter(target_sr=sample_rate)
    converted_files = converter.convert_multiple(input_files, str(converted_dir))
    
    if not converted_files:
        print("✗ No files were converted successfully!")
        return None
    
    # STEP 2: Split into chunks
    print(f"\n{'#'*80}")
    print(f"STEP 2/3: SPLITTING INTO CHUNKS")
    print(f"{'#'*80}\n")
    
    splitter = AudioSplitter(
        chunk_duration=chunk_duration,
        overlap=overlap,
        sample_rate=sample_rate,
        remove_silence=remove_silence
    )
    
    chunk_stats = splitter.split_multiple(converted_files, str(chunks_dir))
    
    # STEP 3: Organize into splits
    print(f"\n{'#'*80}")
    print(f"STEP 3/3: ORGANIZING INTO TRAIN/VAL/TEST")
    print(f"{'#'*80}\n")
    
    dataset_stats = DatasetOrganizer.organize_splits(
        str(chunks_dir),
        output_base,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio
    )
    
    # FINAL SUMMARY
    print(f"\n{'='*80}")
    print(f"✓✓✓ PROCESSING COMPLETE! ✓✓✓")
    print(f"{'='*80}")
    print(f"\n📁 Output directory: {Path(output_base).absolute()}")
    print(f"\n📊 Dataset structure:")
    print(f"   {output_base}/")
    print(f"   ├── converted/          (16kHz WAV files)")
    print(f"   ├── chunks/             (Split audio chunks)")
    print(f"   ├── train/              (Training set)")
    print(f"   ├── validation/         (Validation set)")
    print(f"   └── test/               (Test set)")
    print(f"\n✅ Dataset ready for feature extraction and training!")
    print(f"{'='*80}\n")
    
    return dataset_stats


# ============================================
# 5. UTILITY FUNCTIONS
# ============================================

def convert_single_file(input_file: str, output_file: str = None, sample_rate: int = 16000):
    """
    Quick function to convert a single file
    
    Parameters:
    -----------
    input_file : str
        Path to input audio file
    output_file : str
        Path to output WAV file (optional)
    sample_rate : int
        Target sample rate (default: 16000)
    """
    converter = AudioConverter(target_sr=sample_rate)
    
    if output_file is None:
        input_path = Path(input_file)
        output_file = input_path.parent / f"{input_path.stem}_16khz.wav"
    
    success = converter.convert_file(input_file, output_file)
    
    if success:
        print(f"✓ Converted successfully!")
        return output_file
    else:
        print(f"✗ Conversion failed!")
        return None


def split_single_file(input_file: str, 
                     output_dir: str = None,
                     chunk_duration: int = 10,
                     overlap: int = 2):
    """
    Quick function to split a single file
    
    Parameters:
    -----------
    input_file : str
        Path to audio file
    output_dir : str
        Output directory (optional)
    chunk_duration : int
        Chunk duration in seconds
    overlap : int
        Overlap in seconds
    """
    if output_dir is None:
        input_path = Path(input_file)
        output_dir = input_path.parent / f"{input_path.stem}_chunks"
    
    splitter = AudioSplitter(chunk_duration=chunk_duration, overlap=overlap)
    
    name = Path(input_file).stem
    chunk_count = splitter.split_file(input_file, output_dir, name)
    
    print(f"✓ Created {chunk_count} chunks in: {output_dir}")
    return chunk_count


def check_audio_info(file_path: str):
    """Display audio file information"""
    
    print(f"\n{'='*80}")
    print(f"AUDIO FILE INFO")
    print(f"{'='*80}")
    
    try:
        # Load file
        audio, sr = librosa.load(file_path, sr=None)
        duration = len(audio) / sr
        file_size = os.path.getsize(file_path) / 1024 / 1024
        
        # Get info
        channels = 1 if audio.ndim == 1 else audio.shape[0]
        max_amplitude = np.max(np.abs(audio))
        
        print(f"File: {Path(file_path).name}")
        print(f"Format: {Path(file_path).suffix}")
        print(f"Sample Rate: {sr} Hz")
        print(f"Channels: {channels} ({'Mono' if channels == 1 else 'Stereo'})")
        print(f"Duration: {duration:.2f}s ({duration/60:.2f} minutes)")
        print(f"File Size: {file_size:.2f} MB")
        print(f"Max Amplitude: {max_amplitude:.4f}")
        
        # Estimate chunks
        chunk_duration = 10
        overlap = 2
        estimated_chunks = int(duration / (chunk_duration - overlap))
        print(f"\nEstimated chunks (10s, 2s overlap): ~{estimated_chunks}")
        
        print(f"{'='*80}\n")
        
    except Exception as e:
        print(f"✗ Error reading file: {e}\n")


# ============================================
# 6. MAIN EXECUTION EXAMPLES
# ============================================

if __name__ == "__main__":
    
    print("Choose processing mode:")
    print("  1. Process multiple files (full pipeline)")
    print("  2. Convert single file")
    print("  3. Split single file")
    print("  4. Check audio file info")
    print("  5. Custom configuration")
    print()
    
    choice = input("Enter choice (1-5): ").strip()
    
    # =============================================
    # MODE 1: FULL PIPELINE (Recommended)
    # =============================================
    
    if choice == '1':
        print("\n" + "="*80)
        print("FULL PIPELINE MODE")
        print("="*80)
        
        # Define your audio files
        # MODIFY THIS SECTION WITH YOUR FILES
        input_files = {
            #'Abdul_Basit': 'path/to/abdul_basit.mp3',
            'Mishary_Alafasy': "015.mp3",
            #'Mahmoud_Hussary': 'path/to/mahmoud_hussary.mp3',
        }
        
        print("\nCurrent configuration:")
        for name, path in input_files.items():
            exists = "✓" if Path(path).exists() else "✗"
            print(f"  {exists} {name}: {path}")
        
        proceed = input("\nProceed with these files? (y/n): ").strip().lower()
        
        if proceed == 'y':
            # Run complete pipeline
            stats = process_audio_files(
                input_files=input_files,
                output_base='quran_dataset',
                sample_rate=16000,
                chunk_duration=10,
                overlap=2,
                train_ratio=0.7,
                val_ratio=0.15,
                test_ratio=0.15,
                remove_silence=True
            )
        else:
            print("\n✗ Cancelled. Please update the input_files dictionary in the script.")
    
    # =============================================
    # MODE 2: CONVERT SINGLE FILE
    # =============================================
    
    elif choice == '2':
        print("\n" + "="*80)
        print("SINGLE FILE CONVERSION MODE")
        print("="*80)
        
        input_file = input("\nEnter input file path: ").strip()
        
        if Path(input_file).exists():
            output_file = input("Enter output file path (or press Enter for auto): ").strip()
            
            if not output_file:
                output_file = None
            
            result = convert_single_file(input_file, output_file)
        else:
            print(f"✗ File not found: {input_file}")
    
    # =============================================
    # MODE 3: SPLIT SINGLE FILE
    # =============================================
    
    elif choice == '3':
        print("\n" + "="*80)
        print("SINGLE FILE SPLITTING MODE")
        print("="*80)
        
        input_file = input("\nEnter audio file path: ").strip()
        
        if Path(input_file).exists():
            output_dir = input("Enter output directory (or press Enter for auto): ").strip()
            
            if not output_dir:
                output_dir = None
            
            chunk_dur = input("Chunk duration in seconds (default: 10): ").strip()
            chunk_dur = int(chunk_dur) if chunk_dur else 10
            
            overlap = input("Overlap in seconds (default: 2): ").strip()
            overlap = int(overlap) if overlap else 2
            
            result = split_single_file(input_file, output_dir, chunk_dur, overlap)
        else:
            print(f"✗ File not found: {input_file}")
    
    # =============================================
    # MODE 4: CHECK FILE INFO
    # =============================================
    
    elif choice == '4':
        print("\n" + "="*80)
        print("AUDIO FILE INFO MODE")
        print("="*80)
        
        input_file = input("\nEnter audio file path: ").strip()
        
        if Path(input_file).exists():
            check_audio_info(input_file)
        else:
            print(f"✗ File not found: {input_file}")
    
    # =============================================
    # MODE 5: CUSTOM CONFIGURATION
    # =============================================
    
    elif choice == '5':
        print("\n" + "="*80)
        print("CUSTOM CONFIGURATION MODE")
        print("="*80)
        
        print("\nEnter audio files (format: name=path, empty line to finish):")
        print("Example: Abdul_Basit=/path/to/audio.mp3")
        
        input_files = {}
        while True:
            entry = input().strip()
            if not entry:
                break
            
            try:
                name, path = entry.split('=', 1)
                name = name.strip()
                path = path.strip()
                
                if Path(path).exists():
                    input_files[name] = path
                    print(f"  ✓ Added: {name}")
                else:
                    print(f"  ✗ File not found: {path}")
            except:
                print("  ✗ Invalid format. Use: name=path")
        
        if input_files:
            print(f"\n✓ Total files: {len(input_files)}")
            
            # Get custom parameters
            output_dir = input("\nOutput directory (default: dataset): ").strip()
            output_dir = output_dir if output_dir else 'dataset'
            
            chunk_dur = input("Chunk duration in seconds (default: 10): ").strip()
            chunk_dur = int(chunk_dur) if chunk_dur else 10
            
            overlap = input("Overlap in seconds (default: 2): ").strip()
            overlap = int(overlap) if overlap else 2
            
            train_r = input("Train ratio (default: 0.7): ").strip()
            train_r = float(train_r) if train_r else 0.7
            
            val_r = input("Validation ratio (default: 0.15): ").strip()
            val_r = float(val_r) if val_r else 0.15
            
            test_r = input("Test ratio (default: 0.15): ").strip()
            test_r = float(test_r) if test_r else 0.15
            
            # Run pipeline
            stats = process_audio_files(
                input_files=input_files,
                output_base=output_dir,
                chunk_duration=chunk_dur,
                overlap=overlap,
                train_ratio=train_r,
                val_ratio=val_r,
                test_ratio=test_r
            )
        else:
            print("\n✗ No valid files provided.")
    
    else:
        print("\n✗ Invalid choice!")
    
    print("\n" + "="*80)
    print("DONE!")
    print("="*80)