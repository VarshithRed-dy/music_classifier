# Music Genre Classification – Parallel Audio Pipeline (GTZAN)

This project implements an end-to-end audio pipeline for music genre classification on the **GTZAN Genre Dataset** using [`python_speech_features`](https://github.com/jameslyons/python_speech_features).

The focus is on:
- Extracting **MFCC** and **log-mel filterbank** features from `.wav` files
- Building a simple **Random Forest** classifier
- **Optimizing the audio pipeline** by parallelizing feature extraction with `ProcessPoolExecutor`

---

## Dataset

This project expects the **GTZAN Genre Dataset** (10 genres × 100 clips each, ~30s per clip).

> **Note:** The dataset itself is **not included** in this repo.  
> Please download GTZAN yourself and place it like:

```text
music_classifier/
  data/
    blues/
      *.wav
    classical/
      *.wav
    country/
      *.wav
    disco/
      *.wav
    hiphop/
      *.wav
    jazz/
      *.wav
    metal/
      *.wav
    pop/
      *.wav
    reggae/
      *.wav
    rock/
      *.wav
