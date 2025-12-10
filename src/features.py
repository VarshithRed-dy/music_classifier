# src/features.py
from pathlib import Path
from typing import Tuple

import numpy as np
import scipy.io.wavfile as wav
from python_speech_features import mfcc, logfbank

NFFT = 1024   # makes frame length (551) < NFFT → removes warnings


def load_wav_mono(path: Path) -> Tuple[int, np.ndarray]:
    """Read a WAV file and ensure mono."""
    rate, sig = wav.read(str(path))

    # Convert stereo → mono if needed
    if sig.ndim == 2:
        sig = sig.mean(axis=1)

    return rate, sig


def extract_features_from_signal(rate: int, sig: np.ndarray) -> np.ndarray:
    """
    Use python_speech_features to compute MFCC + logfbank,
    then aggregate over time (mean + std).
    """

    # Use explicit nfft to avoid 'frame length > FFT size' warnings
    mfcc_feat = mfcc(
        sig,
        rate,
        nfft=NFFT,      # <---- key change
    )

    fbank_feat = logfbank(
        sig,
        rate,
        nfft=NFFT,      # <---- key change
    )

    mfcc_mean = mfcc_feat.mean(axis=0)
    mfcc_std  = mfcc_feat.std(axis=0)
    fbank_mean = fbank_feat.mean(axis=0)
    fbank_std  = fbank_feat.std(axis=0)

    return np.concatenate([mfcc_mean, mfcc_std, fbank_mean, fbank_std])


def extract_features_from_file(path: Path) -> np.ndarray:
    rate, sig = load_wav_mono(path)
    return extract_features_from_signal(rate, sig)
