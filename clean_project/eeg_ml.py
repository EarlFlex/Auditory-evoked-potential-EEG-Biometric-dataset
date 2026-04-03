"""Lightweight EEG classification demo.

This script loads preprocessed MNE epoch files for eye open/closed and trains
a logistic regression classifier using PSD band-power features.
"""

import os
import numpy as np
import pandas as pd
import mne
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


def load_epochs(epochs_path):
    if not os.path.exists(epochs_path):
        raise FileNotFoundError(f"Epoch file not found: {epochs_path}")
    return mne.read_epochs(epochs_path, preload=True)


def extract_psd_features(epochs, fmin=1.0, fmax=40.0, n_fft=256, bands=None):
    """Extract band power features from epochs using PSD."""
    if bands is None:
        bands = {
            "delta": (1, 4),
            "theta": (4, 8),
            "alpha": (8, 12),
            "beta": (12, 30),
            "gamma": (30, 40),
        }

    # Compute PSD for all epochs (n_epochs, n_channels, n_freqs)
    psd_obj = epochs.compute_psd(
        method='welch',
        fmin=fmin,
        fmax=fmax,
        n_fft=n_fft,
        n_overlap=n_fft // 2,
        verbose=False,
    )
    psds = psd_obj.get_data()
    freqs = psd_obj.freqs

    # PSDs are in power units, convert to dB to reduce scale effects
    psds_db = 10 * np.log10(psds + np.finfo(float).eps)

    features = []
    for epoch_idx in range(psds_db.shape[0]):
        epoch_feats = []
        for ch_idx in range(psds_db.shape[1]):
            ch_psd = psds_db[epoch_idx, ch_idx, :]
            for band_name, (low, high) in bands.items():
                band_mask = (freqs >= low) & (freqs < high)
                if not np.any(band_mask):
                    epoch_feats.append(0.0)
                else:
                    band_power = np.mean(ch_psd[band_mask])
                    epoch_feats.append(band_power)

        features.append(epoch_feats)

    features = np.array(features)
    channel_count = psds_db.shape[1]
    feature_names = []
    for ch in epochs.ch_names:
        for band_name in bands.keys():
            feature_names.append(f"{ch}_{band_name}")

    return features, feature_names


def build_dataset(open_epochs_path, closed_epochs_path):
    open_epochs = load_epochs(open_epochs_path)
    closed_epochs = load_epochs(closed_epochs_path)

    open_features, feature_names = extract_psd_features(open_epochs)
    closed_features, _ = extract_psd_features(closed_epochs)

    X = np.vstack([open_features, closed_features])
    y = np.hstack([np.zeros(open_features.shape[0], dtype=int), np.ones(closed_features.shape[0], dtype=int)])

    # Check shapes
    assert X.shape[0] == y.shape[0]

    return X, y, feature_names


def train_logistic_regression(X, y):
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(solver="liblinear", max_iter=500))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["open", "closed"])
    cm = confusion_matrix(y_test, y_pred)

    # cross-validation for additional robustness
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")

    return {
        "model": pipeline,
        "accuracy": acc,
        "classification_report": report,
        "confusion_matrix": cm,
        "cv_scores": cv_scores,
        "cv_mean": np.mean(cv_scores),
        "cv_std": np.std(cv_scores),
    }


def train_knn(X, y, n_neighbors=5):
    """Train and evaluate a KNN classifier on PSD feature data."""
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("knn", KNeighborsClassifier(n_neighbors=n_neighbors))
    ])

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, target_names=["open", "closed"])
    cm = confusion_matrix(y_test, y_pred)
    cv_scores = cross_val_score(pipeline, X, y, cv=5, scoring="accuracy")

    return {
        "name": "KNN",
        "model": pipeline,
        "accuracy": acc,
        "classification_report": report,
        "confusion_matrix": cm,
        "cv_scores": cv_scores,
        "cv_mean": np.mean(cv_scores),
        "cv_std": np.std(cv_scores),
    }


# CNN support removed from this pipeline to simplify workflow and avoid missing TensorFlow dependency.


def main():
    project_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
    epochs_dir = os.path.join(project_root, "Epochs")
    open_path = os.path.join(epochs_dir, "epochs_eye_open-epo.fif")
    closed_path = os.path.join(epochs_dir, "epochs_eye_closed-epo.fif")

    print("Loading epochs and generating PSD features...")
    X, y, feature_names = build_dataset(open_path, closed_path)

    print(f"Total epochs: {X.shape[0]}, features per epoch: {X.shape[1]}")

    # Logistic Regression (PSD-based features)
    log_stats = train_logistic_regression(X, y)

    # K-Nearest Neighbors (PSD-based features)
    knn_stats = train_knn(X, y, n_neighbors=5)

    # CNN on raw time-series epoch data
    open_epochs = load_epochs(open_path)
    closed_epochs = load_epochs(closed_path)
    cnn_stats = train_cnn(open_epochs, closed_epochs, epochs=12, batch_size=32)

    # Print results
    print("\n=== Logistic Regression Evaluation ===")
    print(f"Test accuracy: {log_stats['accuracy']:.4f}")
    print(f"CV mean accuracy: {log_stats['cv_mean']:.4f} (std={log_stats['cv_std']:.4f})")
    print("Confusion Matrix:\n", log_stats["confusion_matrix"])
    print("\nClassification Report:\n", log_stats["classification_report"])

    print("\n=== KNN Evaluation ===")
    print(f"Test accuracy: {knn_stats['accuracy']:.4f}")
    print(f"CV mean accuracy: {knn_stats['cv_mean']:.4f} (std={knn_stats['cv_std']:.4f})")
    print("Confusion Matrix:\n", knn_stats["confusion_matrix"])
    print("\nClassification Report:\n", knn_stats["classification_report"])

    # Save results table to CSV
    summary = [
        {"model": "LogisticRegression", "test_accuracy": log_stats["accuracy"], "cv_mean": log_stats["cv_mean"], "cv_std": log_stats["cv_std"]},
        {"model": "KNN", "test_accuracy": knn_stats["accuracy"], "cv_mean": knn_stats["cv_mean"], "cv_std": knn_stats["cv_std"]},
    ]

    out_csv = os.path.join(project_root, "eeg_ml_results.csv")
    pd.DataFrame(summary).to_csv(out_csv, index=False)
    print(f"Saved summary results to {out_csv}")


if __name__ == "__main__":
    main()
