# src/dataset.py
from pathlib import Path
from typing import Iterator, Tuple, List

import numpy as np

from .config import DATA_DIR, GENRES
from .features import extract_features_from_file


def iter_files_and_labels() -> Iterator[Tuple[Path, str]]:
    """
    Yields (wav_path, label) for all .wav files in the GTZAN folder structure.
    Assumes: data/<genre>/*.wav
    """
    if GENRES:
        genre_dirs: List[Path] = [DATA_DIR / g for g in GENRES]
    else:
        genre_dirs = [p for p in DATA_DIR.iterdir() if p.is_dir()]

    for genre_dir in genre_dirs:
        if not genre_dir.exists():
            continue
        label = genre_dir.name
        for wav_path in genre_dir.glob("*.wav"):
            yield wav_path, label


# -------------------- SERIAL VERSION --------------------

def load_dataset_serial() -> Tuple[np.ndarray, np.ndarray]:
    """
    Serial version: plain for-loop over all files.
    Skips files that cannot be read or processed.
    """
    X, y = [], []
    skipped = []

    for wav_path, label in iter_files_and_labels():
        try:
            feat = extract_features_from_file(wav_path)
        except Exception as e:
            # Log and skip bad/corrupted files
            print(f"[SERIAL] Skipping {wav_path} due to error: {e}")
            skipped.append(wav_path)
            continue

        if feat is None:
            # Just in case you ever return None from feature extraction
            print(f"[SERIAL] Skipping {wav_path} because features are None")
            skipped.append(wav_path)
            continue

        X.append(feat)
        y.append(label)

    print(f"[SERIAL] Loaded {len(X)} samples, skipped {len(skipped)} files.")
    return np.array(X), np.array(y)


# -------------------- PARALLEL VERSION --------------------

from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from typing import Any


def _safe_process_file(args: Tuple[Path, str]) -> Tuple[Any, Any]:
    """
    Helper for ProcessPoolExecutor: returns (features, label) or (None, None) if fails.
    """
    path, label = args
    try:
        feat = extract_features_from_file(path)
        return feat, label
    except Exception as e:
        # We can't print from each process too much (gets messy) but this is okay for debugging
        print(f"[PARALLEL] Skipping {path} due to error: {e}")
        return None, None


def build_file_list() -> list[Tuple[Path, str]]:
    return list(iter_files_and_labels())


def load_dataset_parallel(num_workers: int | None = None) -> Tuple[np.ndarray, np.ndarray]:
    """
    Parallel version: uses ProcessPoolExecutor.map(_safe_process_file, file_list).
    Skips files that cannot be read or processed.
    """
    file_list = build_file_list()
    if num_workers is None:
        num_workers = multiprocessing.cpu_count()

    X, y = [], []
    skipped = 0

    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        for feat, label in executor.map(_safe_process_file, file_list):
            if feat is None or label is None:
                skipped += 1
                continue
            X.append(feat)
            y.append(label)

    print(f"[PARALLEL] Loaded {len(X)} samples, skipped {skipped} files.")
    return np.array(X), np.array(y)
