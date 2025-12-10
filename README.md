# Music Genre Classification — Parallel Audio Feature Extraction Pipeline

A high-performance audio processing pipeline for music genre classification using the GTZAN Dataset. This project demonstrates optimized feature extraction with **2.33× speedup** through parallelized processing compared to traditional sequential methods.

**Key Features:** MFCC + Log-Mel Filterbank extraction | Parallel processing with ProcessPoolExecutor | 70% baseline accuracy with Random Forest | Robust handling of corrupted audio files

## Overview

- **Dataset:** GTZAN (10 genres, 1,000 audio clips, ~1.3 GB)
- **Features:** MFCC + Log-Mel Filterbank using `python_speech_features`
- **Performance:** 18.23s parallel processing vs. 42.41s sequential (2.33× speedup)
- **Baseline Model:** Random Forest classifier achieving 70% accuracy
- **Robustness:** Automatic detection and handling of corrupted audio files
- **Architecture:** Fully modular code structure with clean separation of concerns

## Project Structure

```
music_classifier/
├── data/                    # GTZAN dataset (10 genre folders)
│   ├── blues/
│   ├── classical/
│   ├── country/
│   ├── disco/
│   ├── hiphop/
│   ├── jazz/
│   ├── metal/
│   ├── pop/
│   ├── reggae/
│   └── rock/
├── src/
│   ├── config.py           # Configuration parameters
│   ├── features.py         # Feature extraction logic
│   ├── dataset.py          # Data loading and processing
│   ├── train.py            # Training and benchmarking
│   └── __init__.py
├── README.md
└── requirements.txt
```

## Dataset: GTZAN Music Genre Classification

| Property | Value |
|----------|-------|
| Genres | 10 (Blues, Classical, Country, Disco, Hip-Hop, Jazz, Metal, Pop, Reggae, Rock) |
| Samples | 1,000 (100 per genre) |
| Duration | 30 seconds per clip |
| Sample Rate | 22,050 Hz |
| Total Size | ~1.3 GB |

**Note:** The official GTZAN dataset contains a corrupted file (jazz.00054.wav). This pipeline automatically detects and safely skips invalid WAV files without interruption.

## Pipeline Architecture

### 1. Audio Loading & Validation
All WAV files are validated and converted to mono waveforms. Invalid or corrupted files are safely skipped without halting the process.

### 2. Feature Extraction
Using `python_speech_features` library:
- **MFCC (Mel-Frequency Cepstral Coefficients)** - captures spectral characteristics
- **Log-Mel Filterbank** - provides complementary frequency domain information

Both feature sets are aggregated using mean and standard deviation to create fixed-size feature vectors per track.

### 3. Parallel Processing
Two processing modes are available:

**Sequential Mode:**
```python
for wav_path, label in iter_files_and_labels():
    feat = extract_features_from_file(wav_path)
```

**Parallel Mode (Optimized):**
```python
with ProcessPoolExecutor() as executor:
    executor.map(_safe_process_file, file_list)
```

### 4. Model Training
A Random Forest classifier is trained on extracted features for genre prediction.

## Performance Benchmarks

| Mode | Processing Time | Speedup |
|------|-----------------|----------|
| Sequential | 42.41 seconds | — |
| Parallel | 18.23 seconds | **2.33×** |

**Dataset:** 999 audio files (~1.3 GB total)

## Classification Results

| Model | Accuracy | Training Time |
|-------|----------|----------------|
| Random Forest (300 trees) | 70% | 0.32s |

This represents a strong baseline using traditional MFCC and Log-Mel Filterbank features alone.

## Installation

### 1. Clone Repository
```bash
git clone https://github.com/VarshithRed-dy/music_classifier.git
cd music_classifier
```

### 2. Set Up Virtual Environment
```bash
# macOS/Linux
python3 -m venv venv
source venv/bin/activate

# Windows
python -m venv venv
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

**Required packages:** numpy, scipy, scikit-learn, python_speech_features

## Usage

### Run Benchmark (Serial vs Parallel)
```bash
python -m src.train
```

**Expected Output:**
```
Serial: loaded 999 samples in 42.41s
Parallel: loaded 999 samples in 18.23s
Speedup: 2.33x
Accuracy: 0.7000
```

## Core Components

### `features.py`
- Converts stereo audio to mono format
- Extracts MFCC and Log-Mel Filterbank features
- Aggregates features using mean and standard deviation
- Uses `nfft=1024` to avoid frame size warnings

### `dataset.py`
- Walks through genre folders to build file lists
- Implements both sequential and parallel data loaders
- Gracefully handles and skips corrupted WAV files

### `train.py`
- Benchmarks sequential vs. parallel processing performance
- Trains Random Forest classifier on extracted features
- Reports speedup metrics and classification accuracy

### `config.py`
- Centralized configuration for model and pipeline parameters

## Feature Extraction Example

```python
from python_speech_features import mfcc, logfbank
import numpy as np

# Extract features from audio signal
mfcc_feat = mfcc(sig, rate, nfft=1024)
fbank_feat = logfbank(sig, rate, nfft=1024)

# Aggregate features using mean and standard deviation
feature_vector = np.concatenate([
    mfcc_feat.mean(axis=0), mfcc_feat.std(axis=0),
    fbank_feat.mean(axis=0), fbank_feat.std(axis=0)
])
```

## Future Enhancements

- [ ] Replace Random Forest with CNN/CRNN or lightweight Transformer
- [ ] Use full spectrograms instead of aggregated feature statistics
- [ ] Implement feature caching (.npy files) to avoid recomputation
- [ ] Evaluate performance using k-fold cross-validation
- [ ] Add CLI interface with configurable options (`--parallel`, `--serial`, `--workers N`)
- [ ] Integrate data augmentation techniques
- [ ] Add support for additional datasets (FMA, Million Song Dataset)

## Known Issues & Limitations

The GTZAN dataset is known to have several data quality issues:
- **Duplicate files** across genres
- **Mislabeled examples** in certain categories
- **Corrupted audio** file (jazz.00054.wav)

**Mitigation:** This pipeline automatically detects and skips corrupted files while maintaining dataset stability at 999 samples. For production use, consider cleaner datasets or manual curation.

## Contributing

Contributions are welcome! Please feel free to submit pull requests or open issues for bugs and feature suggestions.

## License

This project is provided as-is for educational and research purposes.

## References

- **GTZAN Dataset:** [Music Genre Classification Dataset](http://marsyas.info/downloads/datasets.html)
- **python_speech_features:** [GitHub Repository](https://github.com/jameslyons/python_speech_features)
- **scikit-learn:** [Machine Learning Library](https://scikit-learn.org/)

---

**Author:** Varshith Reddy  
**Project:** Music Genre Classification with Parallel Audio Feature Extraction  
**Last Updated:** December 2025