import time

import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

from .dataset import load_dataset_serial, load_dataset_parallel
from .config import ROOT_DIR


def train_and_eval(X: np.ndarray, y: np.ndarray, run_name: str = "") -> None:
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=42,
        n_jobs=-1,   # use all cores in the classifier itself
    )

    t0 = time.perf_counter()
    clf.fit(X_train, y_train)
    t1 = time.perf_counter()
    acc = clf.score(X_test, y_test)

    print(f"[{run_name}] Accuracy: {acc:.4f}, Training time: {t1 - t0:.2f}s")


def benchmark_loader() -> None:
    """
    Compare serial vs parallel dataset loading.
    """
    print("=== Benchmark: Serial vs Parallel Feature Extraction ===")

    # Warm-up serial (helps OS caching; optional)
    _ = load_dataset_serial()

    # --- Serial ---
    t0 = time.perf_counter()
    X_s, y_s = load_dataset_serial()
    t1 = time.perf_counter()
    serial_time = t1 - t0
    print(f"Serial: loaded {len(X_s)} samples in {serial_time:.2f}s")

    # --- Parallel ---
    t2 = time.perf_counter()
    X_p, y_p = load_dataset_parallel()
    t3 = time.perf_counter()
    parallel_time = t3 - t2
    print(f"Parallel: loaded {len(X_p)} samples in {parallel_time:.2f}s")

    # Sanity check
    assert X_s.shape == X_p.shape
    assert (y_s == y_p).all()

    speedup = serial_time / parallel_time if parallel_time > 0 else float("inf")
    print(f"Speedup: {speedup:.2f}x")

    # Optional: train model on one of them
    train_and_eval(X_p, y_p, run_name="Parallel features")


def main() -> None:
    benchmark_loader()


if __name__ == "__main__":
    # On Windows, this guard is **required** for ProcessPoolExecutor
    main()
